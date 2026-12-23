"""Installed only in an isolated training copy."""
import os,json,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F

def ksize():
    k=int(os.environ.get("BANK_K","8"))
    if k not in (8,):raise ValueError(k)
    return k

class Bank:
    def __init__(self):
        root=Path(os.environ['ATTR_ROOT'])
        k=ksize()
        file=root/f'embeddings_{k}.pt'
        data=torch.load(file,map_location='cpu',weights_only=True)
        bank=json.loads((root/f'bank_{k}.json').read_text())
        assert hashlib.sha256(json.dumps(bank,sort_keys=True).encode()).hexdigest()==data['bank']
        self.p=data['p']
        assert self.p.shape==(k,768) and torch.isfinite(self.p).all()
        mode=os.getenv('PRIOR','clip')
        self.bias={}
        prior=data['clip_prior']
        if mode=='llm':
            aux=json.loads((root/f'llm_{k}.json').read_text())
            assert aux['bank']==data['bank']
            prior=aux['scores']
        strength=float(os.getenv('PRIOR_WEIGHT','0.5'))
        for name,values in prior.items():
            raw=torch.as_tensor(values,dtype=torch.float32)
            if mode=='none':bias=torch.zeros_like(raw)
            elif mode=='top8':
                bias=torch.full_like(raw,-1e4)
                bias[raw.topk(8).indices]=0
            elif mode in ('clip','llm'):
                bias=strength*(raw-raw.mean())/raw.std(unbiased=False).clamp_min(1e-6)
            else:raise ValueError(mode)
            self.bias[name]=bias
        self.policy=dict(k=k,mode=mode,strength=strength,bank=data['bank'],
            sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            priors={n:x.tolist() for n,x in self.bias.items()})
        self.policy_id=hashlib.sha256(json.dumps(self.policy,sort_keys=True).encode()).hexdigest()
    def batch(self,names,device):
        return self.p.to(device),torch.stack([self.bias[self.ds+'/'+n] for n in names]).to(device)

def prepare_router_text(model,dataset,root=None):
    if not model.direct_beta:raise ValueError("Need direct_beta for attribute route")
    if not hasattr(model,'attribute_bank'):
        model.attribute_bank=Bank()
    bank=model.attribute_bank
    bank.ds=dataset
    model.router_text_policy_id=bank.policy_id
    model.router_text_policy=bank.policy
    return bank

def attribute_weights(visual,router_text,temperature):
    p,bias=router_text
    logits=F.normalize(visual.float(),dim=-1)@p.T/temperature
    return (logits+bias[:,None,:]).softmax(-1)
