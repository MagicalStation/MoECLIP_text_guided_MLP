"""Text-conditioned dense two-expert routing, without Q/K attention."""
import torch
from torch import nn
from .expert_attention import attention_balance_loss

class TextPrototypeProjection(nn.Module):
    def __init__(self,text_dim,visual_dim):
        super().__init__()
        self.text_dim=text_dim;self.visual_dim=visual_dim
        self.projection=nn.Linear(2*text_dim,visual_dim,bias=False)
        self.norm=nn.LayerNorm(visual_dim)
    def forward(self,prototypes):
        if prototypes.ndim!=3 or tuple(prototypes.shape[1:])!=(2,self.text_dim):
            raise ValueError('Expected paired normal/abnormal frozen prototypes [batch,2,text_dim]')
        # Fixed CLIP prototypes; only projection/norm is trained here.
        pairs=prototypes.detach().to(self.projection.weight)
        return self.norm(self.projection(pairs.reshape(len(pairs),2*self.text_dim)))

class TextGuidedRouter(nn.Module):
    def __init__(self,visual_dim,hidden_dim=256,condition_dim=None):
        super().__init__()
        self.visual_dim=visual_dim
        self.condition_dim=condition_dim or visual_dim
        self.visual_norm=nn.LayerNorm(visual_dim)
        self.mlp=nn.Sequential(nn.Linear(visual_dim+self.condition_dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,2))
    def forward(self,visual,projected_text,expert_outputs):
        length,batch,dim=visual.shape
        if dim!=self.visual_dim or projected_text.shape not in ((batch,self.condition_dim),(length,batch,self.condition_dim)) or expert_outputs.shape!=(length*batch,2,dim):
            raise ValueError('Router visual/text/expert shapes are incompatible')
        text=projected_text if projected_text.ndim==3 else projected_text.unsqueeze(0).expand(length,-1,-1)
        joint=torch.cat((self.visual_norm(visual),text),dim=-1)
        logits=self.mlp(joint).reshape(length*batch,2)
        probabilities=torch.softmax(logits.float(),dim=-1).unsqueeze(1)
        self.balance_loss=attention_balance_loss(probabilities) if self.training else probabilities.new_zeros(())
        self.last_dense_weights=probabilities.detach()
        self.last_selected_mask=torch.ones_like(probabilities,dtype=torch.bool)
        self.last_retained_mass=probabilities.detach().sum(-1)
        weights=probabilities.to(expert_outputs.dtype)
        enhanced=(weights[:,0,:,None]*expert_outputs).sum(1)
        return enhanced,weights
