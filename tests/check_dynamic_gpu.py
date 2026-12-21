import sys,os,json,logging
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader
from model.clip import create_model
from model.moe_adapter import MoECLIP
from model.expert_attention import restore_attention_configuration
from dataset import get_dataset
from dataset.frequency import FrequencyCacheStore,CachedFrequencyDataset
from tools.text_router_features import prepare_router_text
from train import train_adapter
from test import get_predictions
from forward_utils import get_adapted_text_embedding
from model.expert_diagnostics import start_expert_diagnostics,finish_expert_diagnostics
from utils import setup_seed

setup_seed(111);assert torch.cuda.is_available()
cache=FrequencyCacheStore(sys.argv[1],allow_partial=True)
assert cache.band_names==['high','low']
clip=create_model(model_name='ViT-L-14-336',img_size=518,device='cuda',pretrained='openai',require_pretrained=True).eval()
model=MoECLIP(clip_model=clip,routing_type='text_mlp',dynamic_text=True).cuda();cache.bind(model)
model.train_lora_a=True
model.semantic_weight=float(sys.argv[2])
model.requires_grad_(False);model.image_adapter.requires_grad_(True);model.text_adapter.requires_grad_(True)
logger=logging.getLogger('text_router_smoke');logger.addHandler(logging.StreamHandler());logger.setLevel(logging.INFO)
bank=prepare_router_text(model,'VisA')
before_proto={k:v.clone() for k,v in bank.prototypes.items()}
policy_id=bank.policy_id
_,base=get_dataset('VisA',518,'full_shot',-1,'train',logger);base.meta=base.meta[:2]
data=CachedFrequencyDataset(base,cache,'VisA');loader=DataLoader(data,batch_size=1,num_workers=0)
optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=5e-5)
out=Path('ckpt')/('smoke_dynamic_'+sys.argv[2]+'_'+os.environ['SLURM_JOB_ID']);out.mkdir(parents=True,exist_ok=True)
train_adapter(model,loader,optimizer,None,'cuda',0,str(out),1,'VisA',518,logger,0.,0.)
assert all(p.grad is None for p in clip.parameters())
assert model.image_adapter['router_text_projection'][0].weight.grad.abs().sum()>0
for layer in model.image_adapter['moe_adapters']:
    assert not hasattr(layer,'attention') and hasattr(layer,'router')
    assert layer.router.mlp[0].weight.grad.abs().sum()>0 and layer.router.mlp[2].weight.grad.abs().sum()>0
    for e in layer.experts:assert e.lora_A.weight.grad.abs().sum()>0 and e.lora_B.weight.grad.abs().sum()>0
assert all(torch.equal(before_proto[k],bank.prototypes[k]) for k in bank.prototypes)
reused=type(bank)(clip,'VisA');assert reused.policy_id==policy_id
assert all(torch.equal(bank.prototypes[k],reused.prototypes[k]) for k in bank.prototypes)
model.eval();batch=next(iter(loader));text=bank.batch(batch['class_name'],'cuda')
with torch.no_grad():before=model(batch['image'].cuda(),batch['frequency_features'],text)
payload=torch.load(out/'moe_last.pth',map_location='cpu')
assert payload['routing_type']=='text_mlp' and payload['router_text_policy_id']==policy_id
assert payload['architecture']=='moeclip_patch_text_v1'
restore_attention_configuration(model,payload)
model.image_adapter.load_state_dict(payload['image_adapter'],strict=True);model.text_adapter.load_state_dict(payload['text_adapter'],strict=True)
with torch.no_grad():after=model(batch['image'].cuda(),batch['frequency_features'],text)
assert all(torch.equal(a,b) for a,b in zip(before[0],after[0])) and torch.equal(before[1],after[1])
try:restore_attention_configuration(model,dict(payload,router_text_policy_id='bad'))
except ValueError:pass
else:raise AssertionError('Wrong text policy accepted')
try:model(batch['image'].cuda(),batch['frequency_features'])
except ValueError:pass
else:raise AssertionError('Missing text accepted')
sets=get_dataset('MVTec',518,None,-1,'test',logger);name=next(iter(cache.index('MVTec').values()))['class_name']
base=sets[name];base.meta=[r for r in base.meta if r['image_path'] in cache.index('MVTec')]
testdata=CachedFrequencyDataset(base,cache,'MVTec')
start_expert_diagnostics(model,out,'test',1,'MVTec',class_name=name)
with torch.no_grad():
    embeddings=get_adapted_text_embedding(model,'MVTec','cuda')
    predictions=get_predictions(model,embeddings[name],DataLoader(testdata,batch_size=1),'cuda',518,'MVTec')
finish_expert_diagnostics(model)
assert len(predictions[1])==2 and model._router_text_banks['MVTec'].policy_id==policy_id
for phase in ('train','test'):
    rows=[json.loads(line) for line in (out/'expert_diagnostics'/f'{phase}.jsonl').read_text().splitlines()]
    assert len(rows)==4 and all(r['routing_type']=='text_mlp' and r['expert_order']==['high','low'] for r in rows)
loss=json.loads((out/'loss_components.jsonl').read_text().splitlines()[-1]);assert loss['weighted_balance_loss_mean']==0 and loss['weighted_etf_loss_mean']==0
assert loss['semantic_bce']>0 and payload['semantic_weight']==model.semantic_weight
assert abs(loss['total_loss_mean']-loss['task_loss_mean']-model.semantic_weight*loss['semantic_bce'])<1e-4
assert not model.semantic_logits
report={'semantic_weight':model.semantic_weight,'architecture':model.architecture,'resolution':518,'steps':2,'test_images':2,
        'no_expert_attention':True,'frozen_normal_abnormal_text':True,'text_policy_consistent_across_datasets':True,
        'text_cache_reload_exact':True,'all_A_B_MLP_projection_gradients':True,'checkpoint_reload_exact':True,
        'shared_text_projection':True,'router_config':model.router_config,'text_policy_id':policy_id,
        'max_allocated_gpu_bytes':torch.cuda.max_memory_allocated()}
(out/'verification.json').write_text(json.dumps(report,indent=2))
print('TEXT_ROUTER_GPU_PASS',json.dumps(report),flush=True)
