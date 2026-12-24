"""Post-hoc, label-dependent diagnostic. Never used for prediction or model selection."""
from pathlib import Path
from contextlib import contextmanager, ExitStack
from math import isqrt
import csv
import numpy as np
import torch

def compare(w, y, coverage):
    """w: [images, patches, experts]. Leave each normal comparator out of both references."""
    normal=w[y==0].astype(np.float64)
    ref=(normal.sum(0)-normal)/(len(normal)-1)
    natural=.5*np.abs(normal-ref).sum(-1)
    avg=normal.mean(0)
    for i in np.flatnonzero((y==1)&(coverage.sum(1)>0)):
        ids=np.flatnonzero(coverage[i]>0)
        weight=coverage[i,ids].astype(float)
        weight/=weight.sum()
        # Average over all held-out controls per patch, then GT area within image.
        stats=[]
        for j in range(0,len(ids),128):
            p=ids[j:j+128]
            dist=.5*np.abs(w[i,p]-ref[:,p]).sum(-1)
            null=natural[:,p]
            diff=dist-null
            win=(diff>1e-7)+.5*(np.abs(diff)<=1e-7)
            stats.append(np.stack([v.mean(0) for v in (win,dist,null)],1))
        win,defect,control=weight @ np.concatenate(stats)
        a=weight @ w[i,ids]
        b=weight @ avg[ids]
        vals=dict(win_pct=100*win,defect_tv=defect,normal_tv=control,excess_tv=defect-control)
        for k,(u,v) in enumerate(zip(a,b)):
            vals.update({f'defect_{k}':u,f'normal_{k}':v,f'delta_{k}':u-v})
        yield i,vals

def mean(rows,keys):
    return {k:float(np.mean([r[k] for r in rows])) for k in keys}

class RouteAudit:
    def __init__(self,model,args,epoch,checkpoint):
        self.model=model
        self.dst=Path(args.save_path)/'route_discrimination'/args.dataset/Path(checkpoint).stem
        self.dst.mkdir(parents=True,exist_ok=True)
        self.info=dict(dataset=args.dataset,epoch=int(epoch),checkpoint=str(checkpoint))
        self.rows=[]
        self.images=[]
        self.skip=[]
        self.keys=[]

    @contextmanager
    def capture(self):
        self.data={}
        self.names={}
        with ExitStack() as stack:
            for idx,module in zip(self.model.moe_layers,self.model.image_adapter['moe_adapters']):
                layer=int(idx)+1
                data=self.data[layer]=[]
                self.names[layer]=getattr(module,'branch_names',None)
                def record(m,inputs,out,data=data):
                    length,batch=inputs[0].shape[:2]
                    # Sequence-major in every supported MoE branch. Drop CLS.
                    w=out[-1].detach().float().reshape(length,batch,-1,out[-1].shape[-1])
                    data.append(w[1:].mean(2).transpose(0,1).cpu())
                if hasattr(module,'gate'):
                    # Original sparse router returns no eval weights. Recover post-TopK mixture.
                    def gate(m,inputs,out,module=module):
                        p=out.detach().float().softmax(-1)
                        v,k=p.topk(module.config.top_k_,dim=-1)
                        module._audit_mix=torch.zeros_like(p).scatter_(1,k,v/v.sum(-1,keepdim=True))
                    def sparse(m,inputs,out,record=record):
                        record(m,inputs,(m._audit_mix,))
                        del m._audit_mix
                    stack.callback(module.gate.register_forward_hook(gate).remove)
                    fn=sparse
                else:
                    fn=record
                stack.callback(module.register_forward_hook(fn).remove)
            yield

    def category(self,c,masks,labels,paths):
        y=np.asarray(labels).reshape(-1)
        n=int((y==0).sum())
        if n<2 or not (y==1).any():
            self.skip.append(dict(category=c,reason='need two normals and one anomaly'))
            return
        coverage=None
        for layer,chunks in self.data.items():
            w=torch.cat(chunks).numpy()
            side=isqrt(w.shape[1])
            if side**2!=w.shape[1] or len(w)!=len(y) or not np.allclose(w.sum(-1),1,atol=.003):
                raise ValueError('Unexpected routing shape or probabilities')
            if coverage is None:
                gt=torch.as_tensor(masks).reshape(len(y),1,*masks.shape[-2:])
                coverage=torch.nn.functional.adaptive_avg_pool2d((gt>.5).float(),side).flatten(1).numpy()
                for i in np.flatnonzero((y==1)&(coverage.sum(1)==0)):
                    self.skip.append(dict(category=c,reason='empty mask: '+str(paths[i])))
            info=dict(category=c,layer=layer,normal_images=n,
                      order='|'.join(self.names[layer] or [str(i) for i in range(w.shape[-1])]))
            scores=[]
            for i,values in compare(w,y,coverage):
                scores.append(values)
                self.images.append(dict(**info,path=paths[i],**values))
            if scores:
                self.keys=list(scores[0])
                self.rows.append(dict(**info,defect_images=len(scores),**mean(scores,self.keys)))
        self.data.clear()

    def finish(self,logger):
        summary=[]
        for layer in sorted({r['layer'] for r in self.rows}):
            rows=[r for r in self.rows if r['layer']==layer]
            summary.append(dict(layer=layer,categories=len(rows),order=rows[0]['order'],**mean(rows,self.keys)))
        if summary:
            summary.append(dict(layer='macro',categories=len(rows),order=rows[0]['order'],**mean(summary,self.keys)))
        for name,rows in [('summary',summary),('categories',self.rows),('images',self.images),('skipped',self.skip)]:
            with (self.dst/(name+'.csv')).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(self.info)+(list(rows[0]) if rows else []))
                writer.writeheader()
                writer.writerows(dict(**self.info,**row) for row in rows)
        logger.info('Matched routing win %% (50 = parity), excess TV: %s | %s',
                    [(r['layer'],round(r['win_pct'],3),round(r['excess_tv'],5)) for r in summary],self.dst)
