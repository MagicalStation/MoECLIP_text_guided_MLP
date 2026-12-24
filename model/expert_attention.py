"""Per-token cross-attention over the candidate outputs of all experts."""
import math
import torch
from torch import nn

class ExpertOutputAttention(nn.Module):
    def __init__(self,d_model,attention_dim=64,num_heads=1,value_mode="raw",attention_mass_threshold=1.0):
        super().__init__()
        if attention_dim % num_heads:raise ValueError('Attention dimension must divide into heads')
        if value_mode not in {'raw','projected'}:raise ValueError(value_mode)
        if value_mode=='raw' and num_heads!=1:raise ValueError('Raw expert values require single-head attention')
        if not 0 < attention_mass_threshold <= 1:raise ValueError("attention_mass_threshold must be in (0, 1]")
        self.attention_mass_threshold=float(attention_mass_threshold)
        self.value_mode=value_mode
        self.attention_dim,self.num_heads=attention_dim,num_heads
        self.head_dim=attention_dim//num_heads
        self.query_norm=nn.LayerNorm(d_model)
        self.key_norm=nn.LayerNorm(d_model)
        self.query_proj=nn.Linear(d_model,attention_dim,bias=False)
        self.key_proj=nn.Linear(d_model,attention_dim,bias=False)
        if value_mode=='projected':
            self.value_proj=nn.Linear(d_model,attention_dim,bias=False)
            self.output_proj=nn.Linear(attention_dim,d_model,bias=False)

    def forward(self,original,expert_outputs):
        # original [N,D]; candidates [N,E,D]. Each N has its own E candidates.
        n,experts,_=expert_outputs.shape
        q=self.query_proj(self.query_norm(original)).reshape(n,self.num_heads,self.head_dim)
        k=self.key_proj(self.key_norm(expert_outputs)).reshape(n,experts,self.num_heads,self.head_dim).transpose(1,2)
        logits=(q.unsqueeze(2)*k).sum(-1)/math.sqrt(self.head_dim)
        probabilities=torch.softmax(logits.float(),dim=-1)
        self.balance_loss=attention_balance_loss(probabilities) if self.training else probabilities.new_zeros(())
        if experts not in (2,3,4) or self.num_heads!=1 or self.value_mode!='raw':
            raise ValueError('FFT attention requires 2, 3 or 4 raw-value experts and one head')
        weights=probabilities
        selected=torch.ones_like(probabilities,dtype=torch.bool)
        retained_mass=probabilities.sum(-1)
        self.last_dense_weights=probabilities.detach()
        self.last_selected_mask=selected.detach()
        self.last_retained_mass=retained_mass.detach()
        weights=weights.to(expert_outputs.dtype)
        if self.value_mode=='raw':
            # One scalar per expert, applied directly to all 1024 original channels.
            return (weights[:,0,:,None]*expert_outputs).sum(1),weights
        v=self.value_proj(expert_outputs).reshape(n,experts,self.num_heads,self.head_dim).transpose(1,2)
        output=(weights.unsqueeze(-1)*v).sum(2).reshape(n,self.attention_dim)
        return self.output_proj(output),weights


def attention_balance_loss(probabilities):
    """Original MoECLIP CV^2, averaged over heads, before sparse selection.

    Includes all tokens (CLS included), as in the original router loss.
    Sample std (correction=1) matches the original implementation.
    """
    if probabilities.shape[-1]<=1:return probabilities.sum()*0.
    importance=probabilities.float().sum(dim=0)  # [heads, experts]
    mean=importance.mean(dim=-1)
    std=importance.std(dim=-1,unbiased=True)
    return (std/(mean+1e-6)).square().mean()


def fuse_expert_features(original,enhanced,alpha=0.1,mode='norm_blend'):
    """Match original MoECLIP norm alignment, or replay legacy residual runs."""
    if mode=='residual':
        return original+alpha*enhanced
    if mode!='norm_blend':raise ValueError(f'Unknown fusion mode: {mode}')
    aligned=enhanced*original.norm(dim=-1,keepdim=True)/(enhanced.norm(dim=-1,keepdim=True)+1e-6)
    return (1-alpha)*original+alpha*aligned


def restore_attention_configuration(model,checkpoint):
    """Reject incompatible router/attention checkpoints; preserve FFT cache identity."""
    if checkpoint.get('architecture')!=model.architecture:raise ValueError('Expected FFT checkpoint, not an old router/attention checkpoint')
    if checkpoint.get('routing_type','attention')!=model.routing_type:raise ValueError('Checkpoint routing type mismatch')
    if model.routing_type=='text_mlp':
        if checkpoint.get('router_config')!=model.router_config:raise ValueError('Router architecture configuration mismatch')
        if not model.router_text_policy_id or checkpoint.get('router_text_policy_id')!=model.router_text_policy_id:raise ValueError('Frozen text prototype policy mismatch')
    for key,expected in [('attention_heads',1),('attention_dim',64 if model.routing_type=='attention' else None),('attention_value_mode','raw'),
                         ('attention_mass_threshold',1.0),('fusion_mode','norm_blend')]:
        if checkpoint.get(key)!=expected:raise ValueError('Incompatible FFT checkpoint: '+key)
    if checkpoint.get('frequency_expert_order')!=model.frequency_band_names:raise ValueError('Frequency expert order mismatch')
    if checkpoint.get('frequency_layers')!=model.frequency_layers:raise ValueError('Frequency layers mismatch')
    config_id=checkpoint.get('frequency_cache_config_id')
    if not config_id or config_id!=model.frequency_cache_config_id:raise ValueError('Checkpoint/cache configuration mismatch')
    model.i_w=checkpoint['image_adapt_weight']
