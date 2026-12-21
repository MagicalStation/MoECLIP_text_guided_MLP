import sys,inspect
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from types import SimpleNamespace
from model.text_guided_router import TextPrototypeProjection,TextGuidedRouter
from model.moe_adapter import FrequencyExpertAttention
from tools.text_router_features import FrozenTextPrototypeBank

def main():
    torch.set_num_threads(2);torch.manual_seed(111);torch.use_deterministic_algorithms(True)
    projection=TextPrototypeProjection(8,16)
    router=TextGuidedRouter(16,12)
    prototypes=torch.randn(2,2,8,requires_grad=True)
    visual=torch.randn(3,2,16)
    candidates=torch.randn(6,2,16)
    projected=projection(prototypes)
    enhanced,weights=router(visual,projected,candidates)
    assert weights.shape==(6,1,2) and torch.allclose(weights.sum(-1),torch.ones(6,1))
    changed=prototypes.detach().clone();changed[0,1,0]+=3
    other,other_weights=router(visual,projection(changed),candidates)
    assert torch.equal(weights[[1,3,5]],other_weights[[1,3,5]]),'Cross-image text mixing'
    assert not torch.allclose(weights[[0,2,4]],other_weights[[0,2,4]]),'Text condition ignored'
    assert torch.equal(weights,router(visual,projected,candidates+1)[1]),'MLP gate must not read expert outputs'
    changed_v=visual.clone();changed_v[0,0,0]+=4
    assert not torch.allclose(weights[0],router(changed_v,projected,candidates)[1][0]),'Visual condition ignored'
    enhanced.square().mean().backward()
    assert prototypes.grad is None
    assert projection.projection.weight.grad.abs().sum()>0
    assert router.mlp[0].weight.grad.abs().sum()>0 and router.mlp[2].weight.grad.abs().sum()>0
    cfg=SimpleNamespace(num_experts_=2,lora_init_='original',dtype_=torch.float32,lora_r_=2,lora_alpha_=4,lora_dropout_=0.,use_rslora_=False,use_dora_=False)
    expert_layer=FrequencyExpertAttention(16,cfg);expert_layer.configure_text_router(12)
    assert not hasattr(expert_layer,'attention')
    for e in expert_layer.experts:
        e.lora_A.weight.requires_grad_(True);torch.nn.init.normal_(e.lora_B.weight,std=.1)
    high=torch.randn_like(visual,requires_grad=True);low=torch.randn_like(visual,requires_grad=True)
    out,aux,values,w=expert_layer(visual,high,low,text_features=projection(prototypes))
    out.square().mean().backward()
    for e in expert_layer.experts:assert e.lora_A.weight.grad.abs().sum()>0 and e.lora_B.weight.grad.abs().sum()>0
    assert high.grad is None and low.grad is None
    assert list(inspect.signature(FrozenTextPrototypeBank.batch).parameters)==['self','class_names','device']
    try:expert_layer(visual,high,low)
    except ValueError:pass
    else:raise AssertionError('Missing text accepted')
    print('TEXT_ROUTER_CPU_PASS: paired text projection, text/visual dependence, image isolation, expert-independent gate, all gradients, no label input, no attention module')
if __name__=='__main__':main()
