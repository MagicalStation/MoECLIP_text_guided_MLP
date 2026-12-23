"""Build an isolated T7 copy. Fail if the source no longer matches."""
from common import *
import shutil,py_compile
def replace(path,old,new):
    s=path.read_text()
    if s.count(old)!=1:raise RuntimeError(f'Unexpected source {path}: {old}')
    path.write_text(s.replace(old,new))

def build(dst):
    dst.mkdir(parents=True,exist_ok=False)
    for name in ['model','dataset','tools']:
        shutil.copytree(SRC/name,dst/name,ignore=shutil.ignore_patterns('*.pt','*.pth','__pycache__'))
    weight='model/ViT-L-14-336px.pt'
    (dst/weight).symlink_to((SRC/weight).resolve())
    for f in SRC.glob('*.py'):shutil.copy2(f,dst/f.name)
    shutil.copy2(ROOT/'attribute_router.py',dst/'tools/text_router_features.py')
    a=dst/'model/moe_adapter.py'
    replace(a,'2 if direct_beta else None','ksize() if direct_beta else None')
    replace(a,'moeclip_direct_beta_v1','moeclip_attribute_bank_v1')
    replace(a,"condition='normal_abnormal_probabilities'","condition='attributes',attribute_count=ksize()")
    replace(a,'prototypes=F.normalize(router_text.detach().float(),dim=-1)','assert self.direct_beta')
    s=a.read_text()
    begin=s.index('                    scores=torch.bmm(F.normalize(visual')
    end=s.index('                moe_output,',begin)
    a.write_text(s[:begin]+'                    projected_text=attribute_weights(visual,router_text,self.router_config["temperature"]).transpose(0,1)\n'+s[end:]+'\nfrom tools.text_router_features import attribute_weights,ksize\n')
    train=dst/'train.py'
    replace(train,'if getattr(adapted_model,"dynamic_text",False):','if getattr(adapted_model,"dynamic_text",False) and not adapted_model.direct_beta:')
    replace(train,'if not np.isfinite(args.semantic_weight)', 'if args.semantic_weight!=0 or not np.isfinite(args.semantic_weight)')
    replace(dst/'test.py','args.dataset, test_epoch, df.iloc[-1][numeric_cols],',
            'args.dataset, test_epoch, df.iloc[-1][numeric_cols], method="T7-A manual8 softmax",')
    for f in [a,train,dst/'test.py',dst/'tools/text_router_features.py']:py_compile.compile(str(f),doraise=True)
if __name__=='__main__':build(Path(sys.argv[1]))
