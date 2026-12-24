import json
import torch
from torch import nn
import torch.nn.functional as F
from .adapter_modules import SimpleAdapter, SimpleProj, SimpleLoRA, ConvAdapterProj
from .config import LoraConfig, MixLoraConfig
from typing import Dict, Optional, Tuple, List
import math
from tools.frequency_cache import EXPERT_ORDERS, THREE_BANDS
from .expert_attention import ExpertOutputAttention, fuse_expert_features

def etf_loss(
    expert_outputs: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:

    num_tokens, num_experts, _ = expert_outputs.shape

    if num_experts <= 1:
        return torch.tensor(0.0, device=expert_outputs.device)


    norm_outputs = F.normalize(expert_outputs, p=2, dim=-1, eps=eps)
    
    gram_matrix = torch.bmm(norm_outputs, norm_outputs.transpose(1, 2))

    target_val = -1.0 / (num_experts - 1)
    target_matrix = torch.full(
        (num_experts, num_experts), 
        target_val, 
        device=expert_outputs.device, 
        dtype=expert_outputs.dtype
    )

    target_matrix.fill_diagonal_(1.0)

    loss = F.mse_loss(gram_matrix, target_matrix.unsqueeze(0).expand_as(gram_matrix))
    
    return loss

class SimpleLoraExpert(nn.Module):
    def __init__(
        self,
        in_features: int, 
        out_features: int,
        config: LoraConfig,
        weight: Tuple[torch.Tensor, torch.Tensor] = (None, None),
        device: str = None,
    ):
        super().__init__()

        self.config_ = config
        self.initializer_ = config.lora_init_

        self.dtype_ = config.dtype_
        self.r_ = config.lora_r_
        self.alpha_ = config.lora_alpha_
        self.device_ = torch.device(device) if device is not None else torch.device("cpu")
        
        if config.use_rslora_:
            self.scaling_ = self.alpha_ / math.sqrt(self.r_)
        else:
            self.scaling_ = self.alpha_ / self.r_

        if config.lora_dropout_ > 0.0:
            self.dropout_ = nn.Dropout(p=config.lora_dropout_)
        else:
            self.dropout_ = nn.Identity()

        self.lora_A = nn.Linear(in_features, self.r_, bias=False, dtype=self.dtype_, device=self.device_)
        self.lora_B = nn.Linear(self.r_, out_features, bias=False, dtype=self.dtype_, device=self.device_)
        
        self.use_dora_: bool = config.use_dora_
        self.magnitude_vector_: nn.Parameter = None
        self.reset_parameters(weight)

    def reset_parameters(
        self, weight: Tuple[torch.Tensor, torch.Tensor] = (None, None)
    ) -> None:
        assert isinstance(weight, Tuple)
        assert len(weight) == 2
        assert ((weight[0] is None) and (weight[1] is None)) or (
            isinstance(weight[0], torch.Tensor)
        )

        if weight[0] is None and weight[1] is None:
            if self.initializer_ == "original":
                nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            elif self.initializer_ == "gaussian":
                nn.init.normal_(self.lora_A.weight, std=1 / self.r_)
            else:
                raise ValueError(f"Unknown initialization {self.initializer_}")
            nn.init.zeros_(self.lora_B.weight)
        else:
            with torch.no_grad():
                if weight[0] is not None:
                    self.lora_A.weight.copy_(weight[0])
                    self.lora_A.weight.requires_grad = False
                
                if weight[1] is not None:
                    self.lora_B.weight.copy_(weight[1])
                else:
                    nn.init.zeros_(self.lora_B.weight)
    
    def get_lora_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lora_B(self.lora_A(self.dropout_(hidden_states))) * self.scaling_

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        lora_output = self.get_lora_output(hidden_states)
        return lora_output
    
def expert_order(count, names=None):
    defaults = {2: ['high','low'], 3: THREE_BANDS, 4: ['band1','band2','band3','band4']}
    order = defaults[count] if names is None else list(names)
    if order != defaults[count] and not (count == 4 and order == EXPERT_ORDERS['S2']):
        raise ValueError('Invalid band/expert order')
    return list(order)


class FrequencyExpertAttention(nn.Module):
    """One expert per ordered frequency branch; no router."""
    def __init__(self,d_model,config,use_fofs=True,attention_heads=1,attention_mass_threshold=1.0,branch_names=None):
        super().__init__()
        if config.num_experts_ not in (2,3,4) or attention_heads!=1 or attention_mass_threshold!=1.0:
            raise ValueError('FFT requires 2, 3 or 4 experts and dense single-head attention')
        self.config,self.d_model=config,d_model
        self.branch_names = expert_order(config.num_experts_, branch_names)
        self.attention=ExpertOutputAttention(d_model,attention_dim=64,num_heads=1,attention_mass_threshold=1.0)
        matrices=[]
        if use_fofs:
            # Each frequency expert sees ALL channels; no 512-channel partition.
            for _ in range(config.num_experts_):
                q,_=torch.linalg.qr(torch.randn(d_model,config.lora_r_,dtype=config.dtype_))
                matrices.append(q.T.contiguous())
        self.experts=nn.ModuleList([SimpleLoraExpert(d_model,d_model,config,
            weight=(matrices[i] if use_fofs else None,None)) for i in range(config.num_experts_)])

    def configure_text_router(self,hidden_dim=256,condition_dim=None):
        from .text_guided_router import TextGuidedRouter
        if len(self.experts)!=2:raise ValueError('Text-guided routing currently supports high/low dual experts only')
        self.router=TextGuidedRouter(self.d_model,hidden_dim,condition_dim)
        del self.attention
        self.routing_type='text_mlp'

    def forward(self,hidden_states,*frequency_inputs,text_features=None):
        length,batch,dim=hidden_states.shape
        original=hidden_states.reshape(-1,dim)
        # The S2 original expert sees this block's live state (including CLS).
        # Gradients can flow back through earlier MoE layers, never into the cache.
        frequency_inputs = tuple(features.detach() for features in frequency_inputs)
        if self.branch_names[0] == 'original':
            frequency_inputs = (hidden_states, *frequency_inputs)
        if len(frequency_inputs)!=len(self.experts) or any(f.shape!=hidden_states.shape for f in frequency_inputs):
            raise ValueError('One matching [tokens,batch,channels] input is required per frequency expert')
        candidates=torch.stack([expert(features.reshape(-1,dim).to(original))
                                for expert,features in zip(self.experts,frequency_inputs)],dim=1)
        if getattr(self,'routing_type','attention')=='text_mlp':
            if text_features is None:raise ValueError('Projected text condition is required')
            routing=self.router
            enhanced,weights=routing(hidden_states,text_features,candidates)
        else:
            routing=self.attention
            enhanced,weights=routing(original,candidates)
        tracker=getattr(self,'expert_diagnostics',None)
        if tracker is not None:tracker.update(candidates,weights,length,batch,routing.last_dense_weights,routing.last_selected_mask,routing.last_retained_mass)
        mode=getattr(self,'attention_log_mode','off')
        if mode!='off':
            self.attention_call=getattr(self,'attention_call',0)+1
            record={'layer_index':self.attention_layer,'call':self.attention_call,
                    'context':getattr(self,'attention_context',{}),
                    'input_layout':'sequence,batch,hidden','input_shape':list(hidden_states.shape),
                    'expert_order':self.branch_names,'routing_type':getattr(self,'routing_type','attention'),
                    'expert_mean_attention':weights.detach().float().mean((0,1)).cpu().tolist(),
                    'attention_mass_threshold':1.0,
                    'selected_k_mean':routing.last_selected_mask.sum(-1).float().mean().item(),
                    'retained_attention_mass_mean':routing.last_retained_mass.mean().item()}
            if mode=='full':
                record['dense_attention_weights']=routing.last_dense_weights.reshape(length,batch,1,-1).cpu().tolist()
                record['selected_expert_mask']=routing.last_selected_mask.reshape(length,batch,1,-1).cpu().tolist()
                record['attention_weights']=weights.detach().float().reshape(length,batch,1,-1).cpu().tolist()
                record['expert_output_norms']=candidates.detach().float().norm(dim=-1).reshape(length,batch,-1).cpu().tolist()
            print(('TEXT_ROUTER ' if getattr(self,'routing_type','attention')=='text_mlp' else 'ATTENTION ')+json.dumps(record,separators=(',',':')),flush=True)
        # Sum these live per-layer CV^2 losses in the model, as in original MoECLIP.
        return enhanced.reshape(length,batch,dim),routing.balance_loss,candidates if self.training else None,weights

class MoECLIP(nn.Module):
    def __init__(
        self,
        clip_model,
        use_paa: bool = True,
        seg_proj_sharing_strategy: str = "shared",
        image_adapt_weight: float = 0.1,
        levels: list = [6, 12, 18, 24],
        moe_r: int = 8,
        moe_lora_alpha: int = 16,
        moe_num_experts: int = 2,
        moe_top_k: int = 2,
        frequency_band_names: Optional[List[str]] = None,
        routing_type: str = "attention",
        router_hidden_dim: int = 256,
        dynamic_text=False,
        direct_beta=False,
        attention_heads: int = 1,
        attention_mass_threshold: float = 1.0,
        fusion_mode: str = "norm_blend",
        use_fofs: bool = True,
        moe_layers: Optional[List[int]] = None,
        relu: bool = True,
        **kwargs,
    ):
        super().__init__()
        if moe_num_experts not in (2,3,4) or moe_top_k!=moe_num_experts or attention_heads!=1 or attention_mass_threshold!=1.0:
            raise ValueError('FFT requires all configured experts and single-head attention; no Top-k routing')
        if fusion_mode!='norm_blend':raise ValueError('FFT architecture requires original norm_blend fusion')
        self.frequency_band_names = expert_order(moe_num_experts, frequency_band_names)
        self.cached_band_names = [name for name in self.frequency_band_names if name != 'original']
        if routing_type not in ('attention','text_mlp'):raise ValueError('Unsupported routing type')
        if routing_type=='text_mlp' and moe_num_experts!=2:raise ValueError('Text router requires high/low dual experts')
        if router_hidden_dim<1:raise ValueError('Router hidden dimension must be positive')
        self.routing_type=routing_type
        if direct_beta and not dynamic_text:
            raise ValueError('direct_beta requires dynamic_text')
        self.direct_beta=direct_beta
        self.dynamic_text=dynamic_text
        if dynamic_text and (routing_type!='text_mlp' or seg_proj_sharing_strategy!='shared'):
            raise ValueError('Dynamic text requires text_mlp with shared segmentation projections')
        self.router_hidden_dim=router_hidden_dim
        self.router_text_dim=int(clip_model.text_projection.shape[-1])
        self.router_text_policy_id=None
        self.router_config={'hidden_dim':router_hidden_dim,'text_dim':self.router_text_dim,'visual_dim':clip_model.visual.conv1.out_channels,
                            'state_order':['normal','abnormal'],'shared_text_projection':True} if routing_type=='text_mlp' else None
        self.architecture='moeclip_fft_text_router_v1' if routing_type=='text_mlp' else ('moeclip_fft_v1' if moe_num_experts==2 else 'moeclip_fft_fourband_v2')
        if self.frequency_band_names == EXPERT_ORDERS['S1']:
            self.architecture = 'moeclip_fft_threeband_v1'
        elif self.frequency_band_names == EXPERT_ORDERS['S2']:
            self.architecture = 'moeclip_fft_original_threeband_v1'
        self.frequency_cache_config_id=None
        self.frequency_cache_config=None
        self.clipmodel = clip_model
        self.image_encoder = clip_model.visual
        self.i_w = image_adapt_weight
        if not 0 < attention_mass_threshold <= 1:raise ValueError("attention_mass_threshold must be in (0, 1]")
        self.attention_mass_threshold = attention_mass_threshold
        self.attention_heads = attention_heads
        self.attention_value_mode = "raw"
        if fusion_mode not in {"norm_blend","residual"}:raise ValueError(fusion_mode)
        self.fusion_mode = fusion_mode
        self.levels = levels
        self.moe_layers = moe_layers if moe_layers is not None else [5, 11, 17, 23]
        if self.moe_layers!=[5,11,17,23]:raise ValueError('FFT cache expects MoE layers [5,11,17,23]')
        self.frequency_layers=[6,12,18,24]
        
        self.use_paa = use_paa
        
        self.seg_proj_sharing_strategy = seg_proj_sharing_strategy
        if self.use_paa:
            assert seg_proj_sharing_strategy in ["separate", "shared"], \
                "seg_proj_sharing_strategy must be 'separate' or 'shared' when using paa"
            
            if self.seg_proj_sharing_strategy == "separate":
                num_seg_projs = len(levels) * 3
            else:
                num_seg_projs = len(levels)
            
            self._create_gaussian_kernels()
        else:
            num_seg_projs = len(levels)
        
        d_model = 1024
        
        moe_config = MixLoraConfig.from_config(
            {
                "bias": "none",
                "peft_type": "MIXLORA",
                "r": moe_r,
                "lora_alpha": moe_lora_alpha,
                "lora_dropout": 0.05,
                "target_modules": ["c_fc", "c_proj"],
                "routing_strategy": "mixlora",
                "num_experts": moe_num_experts,
                "num_lora_experts": moe_num_experts,
                "top_k": moe_top_k,
                "act_fn": "silu",
                "base_model_name_or_path": "CLIP_VIT",
                "task_type": "VISION",
            }
        )


        moe_adapters = nn.ModuleList([
            FrequencyExpertAttention(d_model=d_model, config=moe_config, use_fofs=use_fofs, attention_heads=attention_heads, attention_mass_threshold=attention_mass_threshold,branch_names=self.frequency_band_names)
            for _ in self.moe_layers
        ])

        seg_proj = nn.ModuleList(
            [SimpleProj(1024, 768, relu) for _ in range(num_seg_projs)]
        )
        
        
        det_proj = ConvAdapterProj(1024, 768)
        self.image_adapter = nn.ModuleDict(
            {
                "seg_proj": seg_proj,
                "det_proj": det_proj,
                "moe_adapters": moe_adapters,
            }
        )
        self.text_adapter = nn.ModuleList(
            [SimpleProj(768, 768, relu=True)]
        )
        if self.routing_type=='text_mlp':
            from .text_guided_router import TextPrototypeProjection
            self.image_adapter['router_text_projection']=TextPrototypeProjection(self.router_text_dim,d_model)
            if dynamic_text:
                self.architecture='moeclip_patch_text_v1'
                self.router_config.update(temperature=0.07,visual_projection='shared_seg',dynamic_text=True)
                if direct_beta:
                    del self.image_adapter['router_text_projection']
                    self.architecture='moeclip_direct_beta_v1'
                    self.router_config.update(shared_text_projection=False,condition='normal_abnormal_probabilities')
                else:
                    self.image_adapter['router_text_projection']=nn.Sequential(
                        nn.Linear(self.router_text_dim,d_model,bias=False),nn.LayerNorm(d_model))
            for layer in self.image_adapter['moe_adapters']:
                layer.configure_text_router(router_hidden_dim,2 if direct_beta else None)

        
    @staticmethod
    def _gaussian_kernel(size: int, sigma: float = 2.0) -> torch.Tensor:
        x_coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
        y_coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
        x, y = torch.meshgrid(x_coords, y_coords, indexing='ij')
        
        kernel = torch.exp(-(x**2 + y**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        return kernel

    def _create_gaussian_kernels(self):
        kernel_3x3 = self._gaussian_kernel(3)
        kernel_5x5 = self._gaussian_kernel(5)
        self.register_buffer('gaussian_kernel_3', kernel_3x3)
        self.register_buffer('gaussian_kernel_5', kernel_5x5)

    def _aggregate_neighbor(self, x: torch.Tensor, r: int) -> torch.Tensor:
        if r == 1:
            return x
        
        cls_token = x[:, :1, :]
        patch_tokens = x[:, 1:, :]
        
        b, l, c = patch_tokens.shape
        h = w = int(math.sqrt(l))
        
        patch_tokens = patch_tokens.reshape(b, h, w, c).permute(0, 3, 1, 2)
        
        padding = r // 2
        unfolded_patches = F.unfold(patch_tokens, kernel_size=r, padding=padding, stride=1)
        
        unfolded_patches = unfolded_patches.permute(0, 2, 1)
        unfolded_patches = unfolded_patches.reshape(b * l, c, r * r).permute(0, 2, 1)


        aggregated_features = torch.mean(unfolded_patches, dim=1)
            
        aggregated_patches = aggregated_features.reshape(b, l, c)
        
        return torch.cat([cls_token, aggregated_patches], dim=1)

    def _aggregate_neighbors(self, tokens_from_layers: list) -> list:
        aggregated_token_list = []
        for token_map in tokens_from_layers:
            for r in [1, 3, 5]:
                permuted_token_map = token_map.permute(1, 0, 2)
                aggregated_token = self._aggregate_neighbor(permuted_token_map, r)
                aggregated_token_list.append(aggregated_token.permute(1, 0, 2))
        return aggregated_token_list

    def forward_original(self, x, modality="visual"):
        if modality == "visual":
            cls_features, patch_features = self.clipmodel.encode_image(x, [24])
            patch_features = [
                self.clipmodel.visual._global_pool(t)[1] for t in patch_features
            ]
            patch_features = [self.clipmodel.visual.ln_post(t) for t in patch_features]
            patch_features = [t @ self.clipmodel.visual.proj for t in patch_features]
            return patch_features, cls_features
        else:
            raise ValueError("modality must be visual")

    def forward(self,x,frequency_features=None,router_text=None):
        projected_text=None
        if self.routing_type=='text_mlp':
            if router_text is None:raise ValueError("Provide frozen normal/abnormal text prototypes for each image")
            if self.dynamic_text:
                self.semantic_logits=[]
                prototypes=F.normalize(router_text.detach().float(),dim=-1)
            else:
                projected_text=self.image_adapter["router_text_projection"](router_text)
        if not isinstance(frequency_features,dict) or set(frequency_features)!=set(self.cached_band_names):
            raise ValueError(f'Expected cached features for {self.cached_band_names} only')
        expected=(x.shape[0],4,self.image_encoder.positional_embedding.shape[0],1024)
        for branch in self.cached_band_names:
            if tuple(frequency_features[branch].shape)!=expected:raise ValueError(f'Invalid {branch} feature shape; expected {expected}')
        x = self.image_encoder.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)

        x = torch.cat(
            [
                self.image_encoder.class_embedding.to(x.dtype)
                + torch.zeros(
                    x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
                ),
                x,
            ],
            dim=1,
        )
        x = x + self.image_encoder.positional_embedding.to(x.dtype)

        x = self.image_encoder.patch_dropout(x)
        x = self.image_encoder.ln_pre(x)

        x = x.permute(1, 0, 2)
        
        tokens = []
        total_load_balance_loss = torch.tensor(0.0, device=x.device)
        total_etf_loss = torch.tensor(0.0, device=x.device)

        for i in range(24):
            x, attn, _ = self.image_encoder.transformer.resblocks[i](x, attn_mask=None)
            
            if i in self.moe_layers:
                moe_idx = self.moe_layers.index(i)
                if self.dynamic_text:
                    visual=self.image_adapter['seg_proj'][moe_idx](self.image_encoder.ln_post(x.transpose(0,1)))
                    scores=torch.bmm(F.normalize(visual.float(),dim=-1),prototypes.transpose(1,2))/self.router_config['temperature']
                    if self.training:
                        self.semantic_logits.append(scores[:,1:,1]-scores[:,1:,0])
                    beta=scores.softmax(-1)
                    if self.direct_beta:
                        projected_text=beta.transpose(0,1)
                    else:
                        local=torch.bmm(beta,prototypes)
                        projected_text=self.image_adapter['router_text_projection'](local).transpose(0,1)
                
                moe_output, moe_lb_loss, all_expert_outputs, selected_experts = \
                    self.image_adapter["moe_adapters"][moe_idx](
                        x,*(frequency_features[branch][:,moe_idx].permute(1,0,2) for branch in self.cached_band_names),text_features=projected_text)
                
                if self.training and all_expert_outputs is not None and getattr(self,'etf_loss_lambda',0.01)>0:
                    moe_etf_l = etf_loss(all_expert_outputs)
                    total_etf_loss += moe_etf_l
                x = fuse_expert_features(x,moe_output,self.i_w,self.fusion_mode)
                
                total_load_balance_loss += moe_lb_loss
                
            if i + 1 in self.levels:
                if self.use_paa:
                    tokens.append(x)
                else:
                    tokens.append(x)
                
        if self.use_paa:
            tokens = self._aggregate_neighbors(tokens)

        x = x.permute(1, 0, 2)
        tokens = [t.permute(1, 0, 2) for t in tokens]
        tokens = [self.image_encoder.ln_post(t) for t in tokens]
        tokens = [t[:, 1:, :] for t in tokens]
        if self.use_paa and self.seg_proj_sharing_strategy == "shared":
            seg_tokens = [
                self.image_adapter["seg_proj"][i // 3](t)
                for i, t in enumerate(tokens)
            ]
        else:
            seg_tokens = [
                self.image_adapter["seg_proj"][i](t) for i, t in enumerate(tokens)
            ]

        seg_tokens = [F.normalize(t, dim=-1) for t in seg_tokens]

        det_token = self.image_adapter["det_proj"](tokens[-3])
        det_token = F.normalize(det_token, dim=-1).mean(1)

        total_aux_loss = total_load_balance_loss
        special_loss = total_etf_loss
        
        return seg_tokens, det_token, total_aux_loss, special_loss

    def encode_text(self, text, adapt_text=True):
        if not adapt_text:
            return self.clipmodel.encode_text(text)
        cast_dtype = self.clipmodel.transformer.get_cast_dtype()
        x = self.clipmodel.token_embedding(text).to(
            cast_dtype
        )  # [batch_size, n_ctx, d_model]

        x = x + self.clipmodel.positional_embedding.to(cast_dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND

        for i in range(12):
            x, attn, _ = self.clipmodel.transformer.resblocks[i](
                x, attn_mask=self.clipmodel.attn_mask
            )

        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.clipmodel.ln_final(x)  # [batch_size, n_ctx, transformer.width]
        x = self.text_adapter[-1](x[torch.arange(x.shape[0]), text.argmax(dim=-1)])
        return x
