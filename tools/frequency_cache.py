"""Deterministic Fourier views and frozen CLIP block outputs; no MoE injection."""
import hashlib,json,os
from pathlib import Path
import torch
from torch import nn

MEAN=(0.48145466,0.4578275,0.40821073)
STD=(0.26862954,0.26130258,0.27577711)

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

THREE_BANDS = ['band1', 'band2', 'high']
EXPERT_ORDERS = {'S1': THREE_BANDS, 'S2': ['original', *THREE_BANDS]}


def three_frequency_bands(images):
    """S1/S2, square radius in cycles/pixel. Filter before the nonlinear ViT."""
    if images.shape[-2:] != (518, 518):
        raise ValueError('S1/S2 require the 518 x 518 grid')
    inner, middle = square_band_masks(518, 518, device=images.device)[:2]
    masks = (inner, middle, ~(inner | middle))
    spectrum = torch.fft.fft2(images.float(), dim=(-2, -1))
    return {name: torch.fft.ifft2(spectrum * mask, dim=(-2, -1)).real + offset
            for name, mask, offset in zip(THREE_BANDS, masks, (0, .5, .5))}


def frequency_views(images,cutoff=0.1):
    """Square mask in cycles/pixel. high_input=0.5+signed high residual.

    No abs/min-max/clamp: preserve sign and low+high_residual=input exactly.
    Filtering follows deterministic RGB resize and precedes CLIP normalization.
    """
    if not 0<cutoff<0.5:raise ValueError('cutoff must be in (0, 0.5) cycles/pixel')
    h,w=images.shape[-2:]
    fy=torch.fft.fftfreq(h,device=images.device)
    fx=torch.fft.fftfreq(w,device=images.device)
    mask=(fy[:,None].abs()<=cutoff)&(fx[None,:].abs()<=cutoff)
    spectrum=torch.fft.fft2(images.float(),dim=(-2,-1))
    low=torch.fft.ifft2(spectrum*mask,dim=(-2,-1)).real
    high=torch.fft.ifft2(spectrum*(~mask),dim=(-2,-1)).real
    return low,high+0.5

def square_band_masks(height,width,boundaries=(.05,.10,.20),device=None):
    if len(boundaries)!=3 or not 0<boundaries[0]<boundaries[1]<boundaries[2]<.5:
        raise ValueError('Require three increasing boundaries in (0,0.5) cycles/pixel')
    fy=torch.fft.fftfreq(height,device=device).abs()
    fx=torch.fft.fftfreq(width,device=device).abs()
    rho=torch.maximum(fy[:,None],fx[None,:])
    a,b,c=boundaries
    return torch.stack((rho<a,(rho>=a)&(rho<b),(rho>=b)&(rho<c),rho>=c))

def square_frequency_bands(images,boundaries=(.05,.10,.20)):
    """Non-overlapping concentric square bands, ordered from DC to Nyquist.

    band1 retains DC; bands2-4 contain signed residuals, shifted by +0.5
    for CLIP input. Subtract those offsets before summing reconstructions.
    """
    masks=square_band_masks(*images.shape[-2:],boundaries,images.device)
    spectrum=torch.fft.fft2(images.float(),dim=(-2,-1))
    return {f'band{i+1}':torch.fft.ifft2(spectrum*mask,dim=(-2,-1)).real+(0 if i==0 else .5)
            for i,mask in enumerate(masks)}


def normalize_clip(x):
    return (x-x.new_tensor(MEAN)[None,:,None,None])/x.new_tensor(STD)[None,:,None,None]

@torch.inference_mode()
def extract_tokens(visual,images,layers=(6,12,18,24)):
    """[B,3,H,W] -> {human_block_number: [B,1+patches,1024]}.

    Capture AFTER each residual block and BEFORE the corresponding MoE slot.
    No ln_post, PAA, projection or pooling. CLS is retained at token zero.
    """
    if not layers or min(layers)<1 or max(layers)>len(visual.transformer.resblocks):raise ValueError('Invalid layers')
    x=visual.conv1(images.to(visual.conv1.weight.dtype))
    x=x.flatten(2).transpose(1,2)
    cls=visual.class_embedding.to(x.dtype)[None,None,:].expand(x.shape[0],1,-1)
    x=torch.cat((cls,x),dim=1)+visual.positional_embedding.to(x.dtype)
    x=visual.ln_pre(visual.patch_dropout(x)).permute(1,0,2)
    result={}
    for i,block in enumerate(visual.transformer.resblocks,1):
        x,_,_=block(x,attn_mask=None)
        if i in layers:result[i]=x.permute(1,0,2).contiguous()
        if i==max(layers):break
    return result

def atomic_save(payload,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    torch.save(payload,temporary);os.replace(temporary,path)

def load_cached(path,expected_config_id=None,expected_source_sha256=None,*,selected=None):
    # Only fault in the requested tensor pages when reusing larger cache files.
    payload=torch.load(path,map_location='cpu',mmap=selected is not None)
    orders = {'frequency_cache_v1': ['high','low'],
              'frequency_cache_fourband_v2': ['band1','band2','band3','band4'],
              'frequency_cache_threeband_v1': THREE_BANDS}
    branches = orders.get(payload.get('schema'))
    if branches is None:raise ValueError('Unknown cache schema')
    if selected is not None and not set(selected).issubset(branches):
        raise ValueError('Requested bands missing from cache')
    if payload.get('band_names',branches)!=branches:raise ValueError('Cache band order mismatch')
    if expected_config_id and payload['config_id']!=expected_config_id:raise ValueError('Cache configuration mismatch')
    if expected_source_sha256 and payload['source_sha256']!=expected_source_sha256:raise ValueError('Source image changed')
    layers=payload['layers'];expected=(len(layers),(payload['image_size']//14)**2+1,1024)
    for branch in (branches if selected is None else selected):
        features=payload[branch]['tokens']
        if tuple(features.shape)!=expected or not torch.isfinite(features).all():raise ValueError('Invalid cached features')
    return payload


class FrequencyCacheDataset(torch.utils.data.Dataset):
    """Return cached per-image tensors, preserving spatial/token correspondence."""
    def __init__(self,root,dataset):
        self.root=Path(root)
        self.config=json.loads((self.root/'config.json').read_text())
        self.config_id=digest(self.config)
        self.rows=[json.loads(line) for line in (self.root/(dataset+'.index.jsonl')).read_text().splitlines()]
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        return load_cached(self.root/row['cache_relative'],self.config_id,row['source_sha256'])
