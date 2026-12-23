from common import *
import torch
import torch.nn.functional as F
from model.tokenizer import tokenize
from model.clip import create_model

names = 'smooth gradient discoloration shape texture edge scratch granularity'.split()
prompts = ['a smooth and uniform surface','a region with gradual changes in brightness',
           'a broad region of discoloration','a large-scale shape or structural pattern',
           'a finely textured surface','a sharp and distinct boundary',
           'a thin scratch on the surface','small granular details on a surface']
from dataset.constants import CLASS_NAMES
from attribute_router import Bank,attribute_weights
from model.text_guided_router import TextGuidedRouter

def create(smoke):
    if smoke and not os.getenv('T7A_SMOKE_DIR'):
        raise ValueError("Use bash t7a/run.sh check for isolated smoke tests")
    target=Path(os.environ['ATTR_ROOT'])
    target.mkdir(parents=True,exist_ok=True)
    bank=[dict(id=i,name=n,phrase=p) for i,(n,p) in enumerate(zip(names,prompts))]
    assert len(bank)==8 and tokenize(prompts).shape==(8,77)
    if smoke:
        p=F.normalize(torch.randn(8,768),dim=-1)
    else:
        with torch.no_grad():
            clip=create_model(model_name='ViT-L-14-336',img_size=518,device='cuda',pretrained='openai',require_pretrained=True).eval()
            p=F.normalize(clip.encode_text(tokenize(prompts).cuda()).float(),dim=-1).cpu()
        mean=float((p@p.T)[~torch.eye(8,dtype=torch.bool)].mean())
        print('8 prompts, mean cosine',mean,flush=True)
        assert abs(mean-.7912284)<.002
    save(target/'bank_8.json',bank)
    prior={ds+'/'+c:torch.zeros(8) for ds in ['VisA','MVTec'] for c in CLASS_NAMES[ds]}
    torch.save(dict(bank=fingerprint(bank),p=p,clip_prior=prior),target/'embeddings_8.pt')
    b=Bank()
    for ds in ['VisA','MVTec']:
        b.ds=ds
        v=torch.randn(2,7,768,requires_grad=True)
        beta=attribute_weights(v,b.batch(CLASS_NAMES[ds][:2],'cpu'),.07)
        torch.testing.assert_close(beta,(F.normalize(v,dim=-1)@p.T/.07).softmax(-1))
        router=TextGuidedRouter(1024,256,8)
        assert router.mlp[0].in_features==1032
        out=router(torch.randn(7,2,1024),beta.transpose(0,1),torch.randn(14,2,1024))[0]
        out.sum().backward()
        assert torch.isfinite(v.grad).all() and v.grad.abs().sum()>0
    print('T7-A router checks OK')
if __name__=='__main__':create('--smoke' in sys.argv)
