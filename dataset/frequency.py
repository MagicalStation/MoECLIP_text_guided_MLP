"""Aligned original-image + frozen high/low cache dataset."""
import json
from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms import functional as TF,InterpolationMode
from tools.frequency_cache import load_cached,digest,sha256_file,MEAN,STD

class FrequencyCacheStore:
    def __init__(self,root,image_size=518,allow_partial=False):
        root=Path(root).resolve()
        if not (root/'config.json').is_file():
            choices=list(root.glob('*/config.json'))
            if len(choices)!=1:raise ValueError('Specify the unique cache configuration directory containing config.json')
            root=choices[0].parent
        self.root=root;self.config=json.loads((root/'config.json').read_text());self.config_id=digest(self.config)
        if self.config.get('image_size')!=image_size or self.config.get('layers')!=[6,12,18,24]:raise ValueError('Cache image size/layers incompatible with FFT model')
        if self.config.get('model')!='ViT-L-14-336' or self.config.get('capture')!='after_block_before_MoE_no_ln_post_no_PAA':raise ValueError('Wrong cache backbone or capture point')
        if self.config.get('augmentation')!='none':raise ValueError('Expected deterministic unaugmented cache')
        if self.config['weights_sha256']!=sha256_file('model/ViT-L-14-336px.pt'):raise ValueError('Cache model weights do not match local backbone')
        self.band_names=self.config.get('band_names',['high','low'])
        if self.band_names not in (['high','low'],['band1','band2','band3','band4']):raise ValueError('Unsupported frequency band names')
        self.allow_partial=allow_partial;self.indices={}
    def index(self,dataset):
        if dataset not in self.indices:
            completion=self.root/(dataset+'.complete.json')
            if not completion.exists():raise FileNotFoundError('Dataset cache not complete: '+str(completion))
            info=json.loads(completion.read_text())
            if info['config_id']!=self.config_id:raise ValueError('Completion/cache configuration mismatch')
            if not self.allow_partial and not info.get('complete_metadata'):raise ValueError('Partial cache is only allowed in explicit smoke tests')
            meta=Path(f'dataset/metadata/{dataset}/full-shot.jsonl')
            if info.get('metadata_sha256')!=sha256_file(meta):raise ValueError('Dataset metadata changed since caching')
            rows=[json.loads(line) for line in (self.root/(dataset+'.index.jsonl')).read_text().splitlines()]
            if len(rows)!=info['index_images']:raise ValueError('Cache index count mismatch')
            result={row['image_path']:row for row in rows}
            if len(result)!=len(rows):raise ValueError('Duplicate cache keys')
            self.indices[dataset]=result
        return self.indices[dataset]
    def bind(self,model):
        if model.frequency_band_names!=self.band_names:raise ValueError('Model/cache expert band order mismatch')
        model.frequency_cache_config_id=self.config_id
        model.frequency_cache_config=self.config

class CachedFrequencyDataset(torch.utils.data.Dataset):
    def __init__(self,base,store,dataset):
        self.meta=base.meta;self.data_path=base.data_path;self.img_size=base.img_size
        self.store=store;self.dataset=dataset;self.lookup=store.index(dataset)
        missing=[row['image_path'] for row in self.meta if row['image_path'] not in self.lookup]
        if missing:raise FileNotFoundError(f'{len(missing)} images missing from cache, e.g. {missing[0]}')
        # Verify source-image identities once up front, not on every epoch read.
        for row in self.meta:
            path=Path(self.data_path)/row['image_path']
            if sha256_file(path)!=self.lookup[row['image_path']]['source_sha256']:raise ValueError('Source image changed: '+str(path))
    def __len__(self):return len(self.meta)
    def __getitem__(self,index):
        row=self.meta[index];entry=self.lookup[row['image_path']]
        payload=load_cached(self.store.root/entry['cache_relative'],self.store.config_id,entry['source_sha256'])
        if payload['image_path']!=row['image_path'] or payload['dataset']!=self.dataset:raise ValueError('Wrong cached image identity')
        if payload['layers']!=self.store.config['layers'] or payload['image_size']!=self.img_size:raise ValueError('Cached tensor layer order/size mismatch')
        with Image.open(Path(self.data_path)/row['image_path']) as im:
            rgb=TF.to_tensor(TF.resize(im.convert('RGB'),[self.img_size,self.img_size],interpolation=InterpolationMode.BICUBIC))
        image=TF.normalize(rgb,MEAN,STD)
        mask=torch.zeros(1,self.img_size,self.img_size)
        if row['label'] and row.get('mask_path'):
            with Image.open(Path(self.data_path)/row['mask_path']) as im:
                mask=(TF.to_tensor(TF.resize(im.convert('L'),[self.img_size,self.img_size],interpolation=InterpolationMode.NEAREST))!=0).float()
        return {'image':image,'mask':mask,'label':torch.tensor(row['label'],dtype=torch.int64),
                'file_name':row['image_path'],'class_name':row['class_name'],
                'frequency_features':{branch:payload[branch]['tokens'] for branch in self.store.band_names}}
