"""Original image and aligned frozen frequency inputs."""
import json
from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms import functional as TF,InterpolationMode
from tools.frequency_cache import THREE_BANDS,EXPERT_ORDERS,load_cached,digest,sha256_file,MEAN,STD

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
        if self.band_names not in (['high','low'],THREE_BANDS,['band1','band2','band3','band4']):raise ValueError('Unsupported frequency band names')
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
    def features(self, dataset, key, selected=None):
        entry = self.index(dataset)[key]
        payload = load_cached(self.root / entry['cache_relative'], self.config_id,
                              entry['source_sha256'], selected=selected)
        if payload['image_path'] != key or payload['dataset'] != dataset:
            raise ValueError('Wrong cached image identity')
        if payload['layers'] != self.config['layers'] or payload['image_size'] != self.config['image_size']:
            raise ValueError('Cached tensor layer order/size mismatch')
        return {name: payload[name]['tokens'] for name in (selected or self.band_names)}

    def bind(self,model):
        if model.frequency_band_names!=self.band_names:raise ValueError('Model/cache expert band order mismatch')
        model.frequency_cache_config_id=self.config_id
        model.frequency_cache_config=self.config

class ThreeBandStore(FrequencyCacheStore):
    """Native three-band cache or a join of existing four-band and dual caches."""
    def __init__(self, setting, primary, four=None):
        self.band_names = EXPERT_ORDERS[setting]
        self.primary, self.four = primary, four
        self.indices = {}
        common = dict(image_size=518, includes_cls=True, layout='layers,tokens,channels',
                      storage_dtype='float16', backbone_precision='fp32', gaussian_blur='none',
                      preprocess='PIL_RGB_bicubic_square_resize_then_fft_then_CLIP_normalize')
        bands = dict(filter='disjoint_concentric_square_bands', band_input='signed_ifft_no_abs_no_clamp')
        def require(store, expected):
            for key, value in {**common, **expected}.items():
                if store.config.get(key) != value:
                    raise ValueError(f'Incompatible {key} for {setting} in {store.root}')
        if four is None:
            require(primary, dict(**bands, schema='frequency_cache_threeband_v1',
                    band_names=THREE_BANDS, boundaries_cycles_per_pixel=[.05,.1],
                    band_input_offsets=[0,.5,.5]))
            self.config = primary.config
        else:
            require(four, dict(**bands, schema='frequency_cache_fourband_v2',
                    boundaries_cycles_per_pixel=[.05,.1,.2], band_input_offsets=[0,.5,.5,.5],
                    band_names=['band1','band2','band3','band4']))
            require(primary, dict(schema='frequency_cache_v1', cutoff_cycles_per_pixel=.1,
                    filter='complementary_square_fft_mask', high_input='signed_residual_plus_0.5_no_clamp'))
            # No sample lies exactly on 0.10 cycles/pixel at resolution 518.
            self.config = dict(schema='joined_threeband_v1', band_names=THREE_BANDS,
                               layers=primary.config['layers'], image_size=518,
                               fourband=four.config_id, dual=primary.config_id)
        self.config_id = digest(self.config)

    def index(self, dataset):
        if dataset not in self.indices:
            rows = self.primary.index(dataset)
            if self.four is not None:
                other = self.four.index(dataset)
                if rows.keys() != other.keys():
                    raise ValueError(f'{dataset} cache image sets differ')
                for key, row in rows.items():
                    if row['source_sha256'] != other[key]['source_sha256']:
                        raise ValueError(f'Cache source mismatch for {key}')
            self.indices[dataset] = rows
        return self.indices[dataset]

    def features(self, dataset, key):
        self.index(dataset)
        if self.four is None:
            return self.primary.features(dataset, key, THREE_BANDS)
        features = self.four.features(dataset, key, ['band1','band2'])
        features.update(self.primary.features(dataset, key, ['high']))
        return features


def cache_from_args(args):
    def open_store(root):
        return FrequencyCacheStore(root, args.img_size, args.allow_partial_cache)
    if args.frequency_setting:
        if args.routing_type != 'attention' or args.moe_num_experts != len(EXPERT_ORDERS[args.frequency_setting]):
            raise ValueError('S1 requires three attention experts and S2 requires four')
        return ThreeBandStore(args.frequency_setting, open_store(args.frequency_cache),
                              open_store(args.fourband_cache) if args.fourband_cache else None)
    if args.fourband_cache:
        raise ValueError('--fourband_cache requires --frequency_setting S1 or S2')
    store = open_store(args.frequency_cache)
    if store.band_names == THREE_BANDS:
        raise ValueError('Specify --frequency_setting S1 or S2 for three-band features')
    return store


class CachedFrequencyDataset(torch.utils.data.Dataset):
    def __init__(self,base,store,dataset):
        if base.img_size != store.config['image_size']:
            raise ValueError('Dataset and cache resolution mismatch')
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
        row=self.meta[index]
        features=self.store.features(self.dataset,row['image_path'])
        with Image.open(Path(self.data_path)/row['image_path']) as im:
            rgb=TF.to_tensor(TF.resize(im.convert('RGB'),[self.img_size,self.img_size],interpolation=InterpolationMode.BICUBIC))
        image=TF.normalize(rgb,MEAN,STD)
        mask=torch.zeros(1,self.img_size,self.img_size)
        if row['label'] and row.get('mask_path'):
            with Image.open(Path(self.data_path)/row['mask_path']) as im:
                mask=(TF.to_tensor(TF.resize(im.convert('L'),[self.img_size,self.img_size],interpolation=InterpolationMode.NEAREST))!=0).float()
        return {'image':image,'mask':mask,'label':torch.tensor(row['label'],dtype=torch.int64),
                'file_name':row['image_path'],'class_name':row['class_name'],
                'frequency_features':features}
