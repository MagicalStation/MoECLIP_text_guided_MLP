"""CPU smoke test for both experiment settings. --cache also checks real data."""
import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from dataset.constants import DATA_PATH
from dataset.frequency import CachedFrequencyDataset, cache_from_args
from model.moe_adapter import MoECLIP
from model.expert_attention import restore_attention_configuration
from route_audit import RouteAudit
from tools.frequency_cache import (EXPERT_ORDERS, THREE_BANDS, frequency_views,
                                   square_frequency_bands, three_frequency_bands)


class Block(nn.Module):
    def forward(self, x, attn_mask=None):
        return x + .01, None, None


def check_model(setting, order, folder):
    # Small spatial grid and stub backbone. Real adapters, attention, PAA and heads.
    visual = NS(conv1=nn.Conv2d(3,1024,1), class_embedding=torch.randn(1024),
                positional_embedding=torch.randn(5,1024), patch_dropout=nn.Identity(),
                ln_pre=nn.LayerNorm(1024), ln_post=nn.LayerNorm(1024),
                transformer=NS(resblocks=[Block() for _ in range(24)]))
    clip = NS(visual=visual, text_projection=torch.empty(768,768))
    model = MoECLIP(clip, moe_num_experts=len(order), moe_top_k=len(order),
                    frequency_band_names=order)
    model.image_adapter.requires_grad_(True)
    model.etf_loss_lambda = 0
    features = {k: torch.randn(3,4,5,1024,requires_grad=True) for k in THREE_BANDS}
    observed = []
    def inspect(layer, inputs, output):
        mixed, _, candidates, weights = output
        assert weights.shape == (15,1,len(order))
        torch.testing.assert_close(weights.sum(-1), torch.ones(15,1))
        expected = (weights[:,0,:,None]*candidates).sum(1)
        torch.testing.assert_close(mixed.reshape(15,1024), expected)
        for j, name in enumerate(order):
            x = inputs[0] if name == 'original' else features[name][:,len(observed)].transpose(0,1)
            torch.testing.assert_close(candidates[:,j], layer.experts[j](x.reshape(-1,1024)))
        observed.append(True)

    for layer in model.image_adapter['moe_adapters']:
        assert layer.branch_names == order and not hasattr(layer,'router')
        layer.register_forward_hook(inspect)
        for expert in layer.experts:
            expert.dropout_.eval()
            # B starts at zero in training. Use nonzero B to test the full gradient path.
            nn.init.normal_(expert.lora_B.weight, std=.01)

    audit = RouteAudit(model, NS(save_path=folder,dataset='MVTec'), 1, setting+'.pth')
    with audit.capture():
        seg, det, _, _ = model(torch.randn(3,3,2,2), features)
    assert len(observed)==4 and len(seg)==12 and det.shape==(3,768)
    (det[:,0].sum()+sum(x[:,:,0].mean() for x in seg)).backward()
    for layer in model.image_adapter['moe_adapters']:
        for param in layer.parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum()>0
    assert all(t.grad is None for t in features.values())
    audit.category('sample',torch.ones(3,2,2).numpy(),[0,0,1],['a','b','c'])
    audit.finish(logging.getLogger('s12'))
    assert len(audit.rows)==4 and all(row['order']=='|'.join(order) for row in audit.rows)

    model.frequency_cache_config_id = 'fixture'
    ckpt = dict(architecture=model.architecture, routing_type='attention', attention_heads=1,
                attention_dim=64, attention_value_mode='raw', attention_mass_threshold=1.,
                frequency_expert_order=order, frequency_layers=[6,12,18,24],
                frequency_cache_config_id='fixture', fusion_mode='norm_blend', image_adapt_weight=.1)
    restore_attention_configuration(model,ckpt)
    for bad in [dict(frequency_expert_order=order[::-1]),dict(frequency_cache_config_id='wrong'),
                dict(architecture='moeclip_fft_fourband_v2')]:
        try:
            restore_attention_configuration(model,dict(ckpt,**bad))
        except ValueError:
            continue
        raise AssertionError('Mismatched checkpoint accepted')
    print(setting, model.architecture, order, 'forward/backward, audit and checkpoint checks passed')


def check_cache():
    four = os.getenv('FOURBAND_CACHE')
    if four and os.getenv('THREEBAND_CACHE'):
        raise ValueError('Choose native or joined cache')
    root = (os.getenv('FREQUENCY_CACHE','cache/frequency_views') if four else
            os.getenv('THREEBAND_CACHE','cache/threeband_005_010'))
    store = cache_from_args(NS(frequency_setting='S1', routing_type='attention', moe_num_experts=3,
                               frequency_cache=root, fourband_cache=four, img_size=518, allow_partial_cache=False))
    for name in ('VisA','MVTec'):
        rows = store.index(name)
        meta = Path(f'dataset/metadata/{name}/full-shot.jsonl')
        expected = {json.loads(line)['image_path'] for line in meta.read_text().splitlines() if line.strip()}
        assert expected == rows.keys()
        base = NS(meta=[next(iter(rows.values()))], data_path=DATA_PATH[name], img_size=518)
        features = CachedFrequencyDataset(base,store,name)[0]['frequency_features']
        assert list(features)==THREE_BANDS
        assert all(t.shape==(4,1370,1024) and t.dtype==torch.float16 for t in features.values())
        print(name, len(rows), 'index and first sample passed', store.config_id)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(111)
    image = torch.rand(1,3,518,518)
    views = three_frequency_bands(image)
    four = square_frequency_bands(image)
    for key in ('band1','band2'):
        torch.testing.assert_close(views[key],four[key])
    torch.testing.assert_close(views['high'],frequency_views(image)[1])
    torch.testing.assert_close(sum(views.values())-1,image,atol=2e-6,rtol=0)
    with tempfile.TemporaryDirectory() as folder:
        for setting,order in EXPERT_ORDERS.items():
            check_model(setting,order,folder)
    if args.cache:
        check_cache()
