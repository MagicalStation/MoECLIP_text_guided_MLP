"""Frozen category normal/abnormal CLIP prototypes; labels are never inputs."""
import json
from pathlib import Path
import torch
from dataset.constants import CLASS_NAMES,REAL_NAMES,PROMPTS
from forward_utils import get_adapted_single_class_text_embedding
from tools.frequency_cache import sha256_file,digest,atomic_save

class FrozenTextPrototypeBank:
    def __init__(self,clip_model,dataset,root='cache/router_text'):
        self.dataset=dataset;self.text_dim=int(clip_model.text_projection.shape[-1])
        self.policy={'schema':'frozen_normal_abnormal_text_v1','weights_sha256':sha256_file('model/ViT-L-14-336px.pt'),
            'prompts':PROMPTS,'state_order':['normal','abnormal'],'text_dim':self.text_dim,
            'encoder':'original_frozen_CLIP_no_text_adapter',
            'aggregation':'normalize_each_then_mean_then_normalize',
            'tokenizer_sha256':sha256_file('model/tokenizer.py'),
            'bank_code_sha256':sha256_file(__file__)}
        self.policy_id=digest(self.policy)
        category_map={name:REAL_NAMES[dataset][name] for name in CLASS_NAMES[dataset]}
        self.bank_id=digest({'policy_id':self.policy_id,'dataset':dataset,'category_names':category_map})
        self.path=Path(root)/(dataset+'_'+self.bank_id[:16]+'.pt')
        if self.path.exists():
            payload=torch.load(self.path,map_location='cpu')
            if payload['policy']!=self.policy or payload['bank_id']!=self.bank_id:raise ValueError('Text cache policy mismatch')
            self.prototypes=payload['prototypes']
        else:
            device=clip_model.text_projection.device
            clip_model.eval();self.prototypes={}
            with torch.no_grad():
                for name in CLASS_NAMES[dataset]:
                    # Passing ORIGINAL CLIP deliberately bypasses the trained task text adapter.
                    features=get_adapted_single_class_text_embedding(clip_model,dataset,name,device)
                    self.prototypes[name]=features.T.detach().float().cpu().contiguous()
            atomic_save({'policy':self.policy,'bank_id':self.bank_id,'dataset':dataset,'prototypes':self.prototypes},self.path)
        if set(self.prototypes)!=set(category_map):raise ValueError('Text cache category mismatch')
        for features in self.prototypes.values():
            if features.shape!=(2,self.text_dim) or not torch.isfinite(features).all():raise ValueError('Invalid cached text prototypes')
            if not torch.allclose(features.norm(dim=-1),torch.ones(2),atol=1e-4):raise ValueError('Text prototypes must be normalized')
        self.prototypes={name:features.detach() for name,features in self.prototypes.items()}
    def batch(self,class_names,device):
        # API takes category names only, never normal/anomaly labels or masks.
        return torch.stack([self.prototypes[name] for name in class_names]).to(device)

def prepare_router_text(model,dataset,root=None):
    if getattr(model,'routing_type','attention')!='text_mlp':return None
    if not hasattr(model,'_router_text_banks'):model._router_text_banks={}
    if dataset not in model._router_text_banks:
        model._router_text_banks[dataset]=FrozenTextPrototypeBank(model.clipmodel,dataset,root or getattr(model,'router_text_cache_dir','cache/router_text'))
    bank=model._router_text_banks[dataset]
    if getattr(model,'router_text_policy_id',None) not in (None,bank.policy_id):raise ValueError('Text policy changed across datasets')
    model.router_text_policy_id=bank.policy_id;model.router_text_policy=bank.policy
    return bank
