"""Detached streaming patch statistics; no learned parameters or checkpoint state."""
import json
import math
from datetime import datetime,timezone
from pathlib import Path
import torch

class ExpertDiagnostics:
    def __init__(self,path,context,interval=50,emit=True):
        if interval<1:raise ValueError('diagnostics interval must be positive')
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.context=dict(context);self.interval=interval;self.emit=emit
        self.calls=0;self.window_calls=0;self.patch_count=0;self.stats=None

    @torch.no_grad()
    def update(self,candidates,weights,length,batch,dense_weights=None,selected_mask=None,retained_mass=None):
        # Flattening upstream is sequence-major. Token 0 is CLS, excluded here.
        if length<=1:return
        experts=candidates.shape[1];heads=weights.shape[1]
        values=candidates.detach().float().reshape(length,batch,experts,-1)[1:].reshape(-1,experts,candidates.shape[-1])
        probabilities=weights.detach().float().reshape(length,batch,heads,experts)[1:].reshape(-1,heads,experts)
        entropy=-(probabilities*probabilities.clamp_min(1e-30).log()).sum(-1)
        norms=values.norm(dim=-1)
        valid=norms>1e-12
        normalized=values/norms.clamp_min(1e-12).unsqueeze(-1)
        cosines=torch.einsum('ned,nfd->nef',normalized,normalized).clamp(-1,1)
        pairs=valid.unsqueeze(2)&valid.unsqueeze(1)
        observations=probabilities.shape[0]*heads
        selected=(selected_mask if selected_mask is not None else weights>0).detach().reshape(length,batch,heads,experts)[1:].reshape(-1,heads,experts)
        counts=selected.sum(-1)
        dense=(dense_weights if dense_weights is not None else weights).detach().float().reshape(length,batch,heads,experts)[1:].reshape(-1,heads,experts)
        dense_entropy=-(dense*dense.clamp_min(1e-30).log()).sum(-1)
        mass=(dense*selected).sum(-1)
        stats={
            'selection_count':selected.sum((0,1)).double(),
            'dense_probability_sum':dense.sum((0,1)).double(),
            'selected_k_sum':counts.sum().double(),
            'selected_k_histogram':torch.stack([(counts==k).sum() for k in range(1,experts+1)]).double(),
            'retained_mass_sum':mass.sum().double(),'retained_mass_min':mass.min(),
            'dense_entropy_sum':dense_entropy.sum().double(),
            'entropy_sum':entropy.sum().double(),'entropy_square':entropy.square().sum().double(),
            'entropy_min':entropy.min(),'entropy_max':entropy.max(),
            'probability_sum':probabilities.sum((0,1)).double(),
            'top1_count':((probabilities==probabilities.max(-1,keepdim=True).values).float()/(probabilities==probabilities.max(-1,keepdim=True).values).sum(-1,keepdim=True)).sum((0,1)).double(),
            'norm_sum':norms.sum(0).double(),'norm_square':norms.square().sum(0).double(),
            'norm_min':norms.min(0).values,'norm_max':norms.max(0).values,
            'zero_count':(~valid).sum(0).double(),
            'cosine_sum':(cosines*pairs).sum(0).double(),'pair_count':pairs.sum(0).double()}
        if self.stats is None:self.stats=stats
        else:
            for key,value in stats.items():
                if key.endswith('_min'):self.stats[key]=torch.minimum(self.stats[key],value)
                elif key.endswith('_max'):self.stats[key]=torch.maximum(self.stats[key],value)
                else:self.stats[key]+=value
        self.calls+=1;self.window_calls+=1;self.patch_count+=len(values)
        self.heads,self.experts=heads,experts
        if self.window_calls>=self.interval:self.flush()

    def flush(self):
        if self.stats is None:return None
        s={key:value.cpu().tolist() for key,value in self.stats.items()}
        patches=self.patch_count;observations=patches*self.heads
        entropy=s['entropy_sum']/observations
        norm_mean=[v/patches for v in s['norm_sum']]
        cosine=[[s['cosine_sum'][i][j]/s['pair_count'][i][j] if s['pair_count'][i][j]>0 else None
                 for j in range(self.experts)] for i in range(self.experts)]
        selection_total=sum(s['selection_count'])
        shares=[v/selection_total for v in s['selection_count']]
        utilization_cv=(sum((v-1/self.experts)**2 for v in shares)/self.experts)**.5*self.experts
        record=dict(self.context,timestamp_utc=datetime.now(timezone.utc).isoformat(),step_start=self.calls-self.window_calls+1,step_end=self.calls,
            forward_calls=self.window_calls,patch_tokens=patches,heads=self.heads,experts=self.experts,
            expert_selection_fraction=[v/observations for v in s['selection_count']],
            expert_selection_count=s['selection_count'],
            expert_selection_share=shares,
            selection_load_cv=utilization_cv,
            selection_load_normalized_entropy=-sum(v*math.log(v) for v in shares if v>0)/math.log(self.experts) if self.experts>1 else 0.,
            expert_dense_mean_attention=[v/observations for v in s['dense_probability_sum']],
            active_expert_fraction=s['selected_k_sum']/observations/self.experts,
            selected_k_mean=s['selected_k_sum']/observations,
            selected_k_histogram=s['selected_k_histogram'],
            retained_attention_mass_mean=s['retained_mass_sum']/observations,
            retained_attention_mass_min=s['retained_mass_min'],
            dense_normalized_entropy=s['dense_entropy_sum']/observations/math.log(self.experts) if self.experts>1 else 0.,
            excludes_cls=True,entropy_mean=entropy,
            normalized_entropy=entropy/math.log(self.experts) if self.experts>1 else 0.,
            entropy_std=max(0.,s['entropy_square']/observations-entropy**2)**.5,
            entropy_min=s['entropy_min'],entropy_max=s['entropy_max'],
            expert_mean_attention=[v/observations for v in s['probability_sum']],
            expert_top1_fraction=[v/observations for v in s['top1_count']],
            expert_norm_mean=norm_mean,
            expert_norm_std=[max(0.,v/patches-m*m)**.5 for v,m in zip(s['norm_square'],norm_mean)],
            expert_norm_min=s['norm_min'],expert_norm_max=s['norm_max'],
            expert_zero_norm_fraction=[v/patches for v in s['zero_count']],
            expert_pairwise_cosine=cosine,expert_pairwise_valid_count=s['pair_count'])
        encoded=json.dumps(record,separators=(',',':'),allow_nan=False)
        with self.path.open('a') as f:f.write(encoded+'\n')
        if self.emit:print('EXPERT_DIAGNOSTICS '+encoded,flush=True)
        self.stats=None;self.window_calls=0;self.patch_count=0
        return record


def start_expert_diagnostics(model,save_path,phase,epoch,dataset,interval=50,checkpoint=None,class_name=None,enabled=True):
    finish_expert_diagnostics(model)
    for layer_index,layer in zip(model.moe_layers,model.image_adapter['moe_adapters']):
        if not enabled:
            layer.expert_diagnostics=None;continue
        context={'phase':phase,'epoch':int(epoch),'dataset':dataset,'class_name':class_name,
                 'checkpoint':str(checkpoint) if checkpoint else None,'layer_index':layer_index,
                 'layer_number':layer_index+1,'attention_heads':model.attention_heads,
                 'attention_value_mode':model.attention_value_mode,'fusion_mode':model.fusion_mode,
                 'attention_mass_threshold':getattr(model,'attention_mass_threshold',1.0),
                 'architecture':model.architecture,'expert_order':model.frequency_band_names,
                 'routing_type':getattr(model,'routing_type','attention'),
                 'router_text_policy_id':getattr(model,'router_text_policy_id',None),
                 'frequency_cache_config_id':getattr(model,'frequency_cache_config_id',None)}
        layer.expert_diagnostics=ExpertDiagnostics(Path(save_path)/'expert_diagnostics'/f'{phase}.jsonl',context,interval)


def finish_expert_diagnostics(model):
    for layer in model.image_adapter['moe_adapters']:
        tracker=getattr(layer,'expert_diagnostics',None)
        if tracker is not None:tracker.flush()
        layer.expert_diagnostics=None
