"""Offline cache builder. Does not import or change train.py/test.py."""
import sys,argparse,json,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image
from torchvision.transforms import functional as TF,InterpolationMode
from model.clip import create_model
from dataset.constants import DATA_PATH
from utils import setup_seed
from tools.frequency_cache import THREE_BANDS,three_frequency_bands,square_frequency_bands,normalize_clip,extract_tokens,sha256_file,digest,atomic_save,load_cached

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--datasets',nargs='+',choices=['VisA','MVTec'],default=['VisA','MVTec'])
    parser.add_argument('--output',required=True)
    parser.add_argument('--three-band',action='store_true',help='Build only the three S1/S2 inputs')
    parser.add_argument('--boundaries',type=float,nargs=3)
    parser.add_argument('--image-size',type=int,default=518)
    parser.add_argument('--batch-size',type=int,default=2)
    parser.add_argument('--limit',type=int,default=0,help='per dataset; zero means complete metadata')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--layers',type=int,nargs='+',default=[6,12,18,24])
    args=parser.parse_args()
    if args.three_band and (args.boundaries or args.image_size!=518 or args.layers!=[6,12,18,24]):
        parser.error('S1/S2 use fixed boundaries, resolution and layers')
    args.boundaries = args.boundaries or [.05,.10,.20]
    if not 0<args.boundaries[0]<args.boundaries[1]<args.boundaries[2]<.5 or args.image_size%14 or args.batch_size<1 or args.limit<0:parser.error('Invalid boundaries, size, batch or limit')
    args.layers=sorted(set(args.layers));setup_seed(111)
    weights=Path('model/ViT-L-14-336px.pt').resolve()
    config={'schema':'frequency_cache_fourband_v2','model':'ViT-L-14-336','weights_sha256':sha256_file(weights),
        'image_size':args.image_size,'layers':args.layers,'boundaries_cycles_per_pixel':args.boundaries,'band_names':['band1','band2','band3','band4'],
        'filter':'disjoint_concentric_square_bands','band_input_offsets':[0,.5,.5,.5],
        'band_input':'signed_ifft_no_abs_no_clamp',
        'preprocess':'PIL_RGB_bicubic_square_resize_then_fft_then_CLIP_normalize',
        'augmentation':'none','gaussian_blur':'none','backbone_precision':'fp32',
        'storage_dtype':'float16','layout':'layers,tokens,channels','includes_cls':True,
        'capture':'after_block_before_MoE_no_ln_post_no_PAA','seed':111,
        'feature_code_sha256':sha256_file(Path(__file__).with_name('frequency_cache.py')),
        'builder_code_sha256':sha256_file(__file__)}
    if args.three_band:
        config.update(schema='frequency_cache_threeband_v1',band_names=THREE_BANDS,
                      boundaries_cycles_per_pixel=[.05,.10],band_input_offsets=[0,.5,.5])
    config_id=digest(config);output=Path(args.output)/config_id[:16];output.mkdir(parents=True,exist_ok=True)
    manifest=output/'config.json'
    if manifest.exists() and json.loads(manifest.read_text())!=config:raise RuntimeError('Configuration collision')
    manifest.write_text(json.dumps(config,indent=2))
    model=create_model(model_name='ViT-L-14-336',img_size=args.image_size,device=args.device,pretrained='openai',require_pretrained=True)
    model.eval().requires_grad_(False)
    visual=model.visual
    total_written=total_reused=0;started=time.time()
    for dataset in args.datasets:
        meta=Path(f'dataset/metadata/{dataset}/full-shot.jsonl')
        rows=[json.loads(line) for line in meta.read_text().splitlines() if line.strip()]
        if args.limit:rows=rows[:args.limit]
        seen=set();items=[];reused=0;written=0;pending=[]
        def process(batch):
            if not batch:return
            images=[]
            for item in batch:
                with Image.open(item['source']) as image:
                    image=image.convert('RGB');image=TF.resize(image,[args.image_size,args.image_size],interpolation=InterpolationMode.BICUBIC)
                    images.append(TF.to_tensor(image))
            images=torch.stack(images).to(args.device)
            views=three_frequency_bands(images) if args.three_band else square_frequency_bands(images,args.boundaries)
            all_features={name:extract_tokens(visual,normalize_clip(view),args.layers) for name,view in views.items()}
            for i,item in enumerate(batch):
                payload={'schema':config['schema'],'band_names':config['band_names'],'config_id':config_id,'dataset':dataset,
                    'image_path':item['image_path'],'source_sha256':item['source_sha256'],
                    'label':item['label'],'class_name':item['class_name'],'mask_path':item.get('mask_path'),
                    'image_size':args.image_size,'layers':args.layers}
                for name,view in views.items():
                    features=all_features[name]
                    payload[name]={'rgb':view[i].cpu().half(),
                        'tokens':torch.stack([features[layer][i].cpu().half() for layer in args.layers])}
                atomic_save(payload,item['cache_file'])
        for row in rows:
            key=row['image_path']
            if key in seen:raise RuntimeError('Duplicate metadata image: '+key)
            seen.add(key)
            source=Path(DATA_PATH[dataset])/key
            if not source.is_file():raise FileNotFoundError(source)
            relative=Path(dataset)/(digest({'image_path':key})+'.pt');target=output/relative
            item=dict(row,source=str(source),source_sha256=sha256_file(source),cache_file=str(target),cache_relative=str(relative))
            if target.exists():
                load_cached(target,config_id,item['source_sha256']);reused+=1
            else:
                pending.append(item)
                if len(pending)>=args.batch_size:
                    process(pending);written+=len(pending);pending=[]
                    print(json.dumps({'dataset':dataset,'written':written,'reused':reused,'total':len(rows),'seconds':round(time.time()-started,1)}),flush=True)
            items.append({k:v for k,v in item.items() if k not in ('source','cache_file')})
        process(pending);written+=len(pending)
        index=output/(dataset+'.index.jsonl');temporary=index.with_suffix('.tmp')
        temporary.write_text(''.join(json.dumps(item)+'\n' for item in items));os.replace(temporary,index)
        summary={'dataset':dataset,'config_id':config_id,'metadata_sha256':sha256_file(meta),
            'index_images':len(items),'written':written,'reused':reused,'complete_metadata':not args.limit,
            'purpose':'VisA training' if dataset=='VisA' else 'MVTec testing'}
        (output/(dataset+'.complete.json')).write_text(json.dumps(summary,indent=2))
        total_written+=written;total_reused+=reused;print('DATASET_CACHE_COMPLETE',json.dumps(summary),flush=True)
    print('FREQUENCY_CACHE_COMPLETE',json.dumps({'output':str(output.resolve()),'written':total_written,'reused':total_reused,'seconds':time.time()-started}),flush=True)

if __name__=='__main__':main()
