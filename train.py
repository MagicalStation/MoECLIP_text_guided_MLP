from tools.text_router_features import prepare_router_text
from dataset.frequency import cache_from_args, CachedFrequencyDataset
import json
from model.expert_diagnostics import start_expert_diagnostics, finish_expert_diagnostics
import os
import argparse
import numpy as np
from tqdm import tqdm
import logging
from glob import glob
from datetime import datetime
import secrets
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import ipdb
from utils import setup_seed
from model.moe_adapter import MoECLIP
from model.clip import create_model
from dataset import get_dataset
from forward_utils import (
    get_adapted_single_class_text_embedding,
    calculate_similarity_map,
    calculate_seg_loss,
)
import warnings

warnings.filterwarnings("ignore")

cpu_num = 4

os.environ["OMP_NUM_THREADS"] = str(cpu_num)
os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_num)
os.environ["MKL_NUM_THREADS"] = str(cpu_num)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_num)
os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_num)
torch.set_num_threads(cpu_num)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, save_path: str):
    
    if not model.frequency_cache_config_id:raise ValueError("Bind a frequency cache before saving FFT checkpoint")
    checkpoint = {
        "balance_loss_type": "dense_attention_cv_squared_v1",
        "balance_loss_lambda": getattr(model,"balance_loss_lambda",0.0),
        "etf_loss_lambda": getattr(model,"etf_loss_lambda",0.01),
        "train_lora_a": getattr(model,"train_lora_a",False),
        "architecture": model.architecture,
        "routing_type": model.routing_type,
        "semantic_weight": getattr(model,"semantic_weight",0.),
        "router_config": model.router_config,
        "router_text_policy_id": getattr(model,'router_text_policy_id',None),
        "router_text_policy": getattr(model,'router_text_policy',None),
        "frequency_expert_order": model.frequency_band_names,
        "frequency_layers": model.frequency_layers,
        "frequency_cache_config_id": model.frequency_cache_config_id,
        "frequency_cache_config": model.frequency_cache_config,
        "frequency_input_policy": "deterministic_original_plus_cached_frozen_frequency_branches",
        "attention_mass_threshold": model.attention_mass_threshold,
        "attention_heads": model.attention_heads,
        "attention_dim": 64 if model.routing_type=="attention" else None,
        "attention_value_mode": model.attention_value_mode,
        "fusion_mode": model.fusion_mode,
        "image_adapt_weight": model.i_w,
        "epoch": epoch + 1,
        "optimizer_state_dict": optimizer.state_dict(),
        "text_adapter": model.text_adapter.state_dict(),
        "image_adapter": model.image_adapter.state_dict(),
    }
    
    ckp_path = os.path.join(save_path, f"moe_epoch_{epoch + 1}.pth")
    torch.save(checkpoint, ckp_path)
    last_ckp_path = os.path.join(save_path, "moe_last.pth")
    torch.save(checkpoint, last_ckp_path)
    
    print(f"Successfully saved checkpoint for epoch {epoch + 1} to {last_ckp_path}")

def train_adapter(
    adapted_model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler,
    device: str,
    start_epoch: int,
    save_path: str,
    end_epoch: int,
    dataset_name: str,
    img_size: int,
    logger: logging.Logger,
    balance_loss_lambda: float,
    etf_loss_lambda: float,
    diagnostics_interval: int = 50,
    record_diagnostics: bool = True,
):

    if not np.isfinite(balance_loss_lambda) or balance_loss_lambda<0:raise ValueError("balance_loss_lambda must be finite and nonnegative")
    adapted_model.balance_loss_lambda=balance_loss_lambda
    adapted_model.etf_loss_lambda=etf_loss_lambda
    logger.info(f"Loss configuration: balance=dense_attention_cv_squared_v1 lambda={balance_loss_lambda}; ETF lambda={etf_loss_lambda}")
    router_bank=prepare_router_text(adapted_model,dataset_name)
    for epoch in range(start_epoch, end_epoch):
        adapted_model.train()
        adapted_model.clipmodel.eval()
        start_expert_diagnostics(adapted_model,save_path,'train',epoch+1,dataset_name,
                                 interval=diagnostics_interval,enabled=record_diagnostics)

        logger.info(f"training epoch {epoch+1}:")

        loss_list = []
        semantic_values=[]
        balance_values=[];etf_values=[];task_values=[]
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{end_epoch}")
        for step, input_data in enumerate(pbar):
            image = input_data["image"].to(device)
            mask = input_data["mask"].to(device)
            label = input_data["label"].to(device)
            class_names = input_data["class_name"]

            epoch_text_feature_dict = {}
            for class_name in list(set(class_names)):
                text_embedding = get_adapted_single_class_text_embedding(
                    adapted_model, dataset_name, class_name, device
                )
                epoch_text_feature_dict[class_name] = text_embedding
            epoch_text_feature = torch.stack(
                [epoch_text_feature_dict[class_name] for class_name in class_names],
                dim=0,
            )
            
            patch_features, det_feature, aux_loss, special_loss = adapted_model(image,frequency_features=input_data["frequency_features"],
                router_text=router_bank.batch(class_names,device) if router_bank is not None else None)
            loss = 0.0
            det_feature = det_feature.unsqueeze(1)  # (B,1,D)
            cls_preds = torch.matmul(det_feature, epoch_text_feature)[:, 0]
            loss += F.cross_entropy(cls_preds, label)

            for f in patch_features:
                # f: (B, patch_num, D)
                patch_preds = calculate_similarity_map(f, epoch_text_feature, img_size)  # (B,C,H,W)
                # segmentation loss
                loss += calculate_seg_loss(patch_preds, mask)

            task_values.append(loss.detach().item())
            if getattr(adapted_model,"dynamic_text",False):
                logits=torch.stack(adapted_model.semantic_logits)
                target=F.avg_pool2d(mask.float().reshape(image.size(0),1,518,518),14,14).flatten(1)
                semantic=F.binary_cross_entropy_with_logits(logits,target.expand_as(logits))
                semantic_values.append(semantic.detach().item())
                if adapted_model.semantic_weight:
                    loss=loss+adapted_model.semantic_weight*semantic
                adapted_model.semantic_logits.clear()
                del logits,semantic
            balance_values.append(aux_loss.detach().item())
            etf_values.append(special_loss.detach().item())
            loss += aux_loss * balance_loss_lambda
            loss += special_loss * etf_loss_lambda
            # backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if scheduler:
                scheduler.step()
            
            loss_item = loss.item()
            loss_list.append(loss_item)
            pbar.set_postfix({"loss": loss_item,"balance":balance_values[-1]})

        finish_expert_diagnostics(adapted_model)
        avg_epoch_loss = np.mean(loss_list)
        logger.info(f"Average loss for epoch {epoch+1}: {avg_epoch_loss}")
        
        components={"epoch":epoch+1,"balance_loss_type":"dense_attention_cv_squared_v1",
                    "balance_loss_lambda":balance_loss_lambda,"etf_loss_lambda":etf_loss_lambda,
                    "task_loss_mean":float(np.mean(task_values)),
                    "balance_loss_mean":float(np.mean(balance_values)),
                    "weighted_balance_loss_mean":float(np.mean(balance_values))*balance_loss_lambda,
                    "etf_loss_mean":float(np.mean(etf_values)),
                    "weighted_etf_loss_mean":float(np.mean(etf_values))*etf_loss_lambda,
                    "total_loss_mean":float(avg_epoch_loss)}
        if semantic_values:
            components.update(semantic_bce=float(np.mean(semantic_values)),semantic_weight=adapted_model.semantic_weight)
        logger.info("LOSS_COMPONENTS "+json.dumps(components))
        with open(os.path.join(save_path,"loss_components.jsonl"),"a") as handle:
            handle.write(json.dumps(components)+"\n")
        save_checkpoint(
            model=adapted_model, 
            optimizer=optimizer, 
            epoch=epoch, 
            save_path=save_path
        )
        
    return adapted_model


def main():
    
    parser = argparse.ArgumentParser(description="Training")
    # model
    parser.add_argument(
        "--model_name",
        type=str,
        default="ViT-L-14-336",
        help="clip model to use (default: ViT-L-14-336)",
    )
    parser.add_argument("--img_size", type=int, default=518)
    parser.add_argument("--relu", action="store_true", help="use relu after projection")
    # MoE hyperparameters
    parser.add_argument("--moe_r", type=int, default=8, help="LoRA rank r for MoE experts")
    parser.add_argument("--moe_lora_alpha", type=int, default=16, help="LoRA alpha for MoE experts")
    parser.add_argument("--moe_num_experts", type=int, default=2, help="Number of experts in MoE")
    parser.add_argument("--moe_top_k", type=int, default=2, help="Legacy option; ignored: all experts are used")
    parser.add_argument("--no_use_fofs", action="store_false", help="Use fixed-A LoRA partitioning (default: True)")
    parser.add_argument("--balance_loss_lambda", type=float, default=0.01, help="Weight of differentiable pre-selection attention CV-squared balance loss; 0 disables")
    parser.add_argument("--etf_loss_lambda", type=float, default=0.01, help="Weight for ETF Loss")
    parser.add_argument(
        "--moe_layers",
        type=str,
        default="5,11,17,23",
        help="Comma-separated layer indices where MoE is applied (e.g., '5,11,17,23')",
    )
    # training
    parser.add_argument("--dataset", type=str, default="VisA")
    parser.add_argument(
        "--training_mode",
        type=str,
        default="full_shot",
        choices=["few_shot", "full_shot"],
    )
    parser.add_argument("--shot", type=int, default=32, help="number of shots (0 means full shot)")
    parser.add_argument("--image_batch_size", type=int, default=2)
    parser.add_argument("--epoch", type=int, default=20, help="epochs for stage2")
    parser.add_argument("--lr", type=float, default=0.00005, help="learning rate")
    # exp
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--save_path", type=str, default="ckpt/baseline")
    # hyper-parameters
    parser.add_argument("--image_adapt_weight", type=float, default=0.1)
    parser.add_argument("--image_adapt_until", type=int, default=6)
    # spatial aggregation controls
    parser.add_argument(
        "--no_use_paa",
        action="store_false",
        help="Whether to use patch average aggregation (true/false)",
    )
    parser.add_argument(
        "--seg_proj_sharing_strategy",
        type=str,
        choices=["separate", "shared"],
        default="shared",
        help="Projector sharing strategy when using spatial aggregation",
    )
    parser.add_argument('--diagnostics_interval',type=int,default=50)
    parser.add_argument('--no_expert_diagnostics',action='store_true')
    parser.add_argument('--attention_mass_threshold',type=float,default=1.0,help='FFT architecture fixes this compatibility argument at 1: all experts included')
    parser.add_argument('--frequency_setting', choices=['S1','S2'], help='Three bands, optionally with a live original-image expert')
    parser.add_argument('--fourband_cache', help='Join band1/2 from this cache with high from the dual --frequency_cache')
    parser.add_argument('--frequency_cache',required=True,help='Frozen frequency cache configuration directory, or parent containing exactly one configuration')
    parser.add_argument('--allow_partial_cache',action='store_true',help='Smoke tests only')
    parser.add_argument('--data_workers',type=int,default=2)
    parser.add_argument('--train_lora_a',action='store_true',help='Train all full-width A matrices, retaining orthogonal initialization')
    parser.add_argument('--routing_type',choices=['attention','text_mlp'],default='attention')
    parser.add_argument('--router_hidden_dim',type=int,default=256)
    parser.add_argument('--router_text_cache',default='cache/router_text')
    parser.add_argument('--direct_beta',action='store_true')
    parser.add_argument('--dynamic_text',action='store_true')
    parser.add_argument('--semantic_weight',type=float,default=0.)
    args = parser.parse_args()
    if not np.isfinite(args.semantic_weight) or args.semantic_weight<0 or (args.semantic_weight and not args.dynamic_text):
        parser.error('semantic_weight requires dynamic text and a finite nonnegative value')
    if args.moe_num_experts not in (2,3,4) or args.moe_top_k!=args.moe_num_experts or args.attention_mass_threshold!=1.:parser.error('FFT uses all configured frequency experts without sparse routing')
    if args.data_workers<0:parser.error('data_workers must be nonnegative')
    if not 0 < args.attention_mass_threshold <= 1:parser.error('attention_mass_threshold must be in (0, 1]')
    if not np.isfinite(args.balance_loss_lambda) or args.balance_loss_lambda<0:parser.error("balance_loss_lambda must be finite and nonnegative")
    if args.diagnostics_interval<1:parser.error('diagnostics_interval must be positive')
    # ========================================================

    setup_seed(args.seed)
    cache_store=cache_from_args(args)
    if len(cache_store.band_names)!=args.moe_num_experts:parser.error('Cache band count does not match expert count')

    os.makedirs(args.save_path, exist_ok=True)
    
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    logger.propagate = False
    
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    log_file = os.path.join(args.save_path, "train.log")
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setFormatter(formatter)
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
    logger.info("args: %s", vars(args))

    # set device
    use_cuda = torch.cuda.is_available()

    device = torch.device("cuda:0" if use_cuda else "cpu")

    clip_model = create_model(
        model_name=args.model_name,
        img_size=args.img_size,
        device=device,
        pretrained="openai",
        require_pretrained=True,
    )
    clip_model.eval()
    try:
        moe_layers = [int(x.strip()) for x in args.moe_layers.split(',') if x.strip() != ""]
    except Exception:
        moe_layers = [5, 11, 17, 23]

    model = MoECLIP( 
        clip_model=clip_model,
        direct_beta=args.direct_beta,dynamic_text=args.dynamic_text,routing_type=args.routing_type,router_hidden_dim=args.router_hidden_dim,
        frequency_band_names=cache_store.band_names,
        attention_mass_threshold=args.attention_mass_threshold,
        use_paa=args.no_use_paa,
        seg_proj_sharing_strategy=args.seg_proj_sharing_strategy,
        image_adapt_weight=args.image_adapt_weight,
        moe_r=args.moe_r,
        use_fofs=args.no_use_fofs,
        moe_lora_alpha=args.moe_lora_alpha,
        moe_num_experts=args.moe_num_experts,
        moe_top_k=args.moe_top_k,
        moe_layers=moe_layers,
        relu=args.relu,
    ).to(device)
    model.semantic_weight=args.semantic_weight
    model.router_text_cache_dir=args.router_text_cache
    prepare_router_text(model,args.dataset,args.router_text_cache)
    model.eval()
    
    for param in model.parameters():
        param.requires_grad = False
    params_to_train = []
    
    for param in model.text_adapter.parameters():
        param.requires_grad = True
    params_to_train.append({"params": model.text_adapter.parameters()})    

    model.train_lora_a=bool(args.train_lora_a or not args.no_use_fofs)
    image_params=[]
    for name,param in model.image_adapter.named_parameters():
        param.requires_grad=('lora_A' not in name or model.train_lora_a)
        if param.requires_grad:image_params.append(param)
        if 'lora_A' in name:logger.info('%s: requires_grad=%s',name,param.requires_grad)
    params_to_train.append({'params':image_params})

    cache_store.bind(model)
    optimizer = torch.optim.Adam(
        params_to_train,
        lr=args.lr,
        betas=(0.5, 0.999),
    )

    image_scheduler = MultiStepLR(optimizer, milestones=[16000, 32000], gamma=0.5)
    # ========================================================
    # load checkpoints if exists        
    start_epoch = 0
    last_ckp_path = os.path.join(args.save_path, "moe_last.pth")
    if os.path.exists(last_ckp_path):
        logger.info(f"Resuming from checkpoint: {last_ckp_path}")
        checkpoint = torch.load(last_ckp_path, map_location=device)
        if checkpoint.get("semantic_weight",0.)!=model.semantic_weight:
            raise ValueError("Semantic supervision weight changed")
        from model.expert_attention import restore_attention_configuration
        restore_attention_configuration(model,checkpoint)
        if checkpoint.get('etf_loss_lambda')!=args.etf_loss_lambda:raise ValueError('ETF coefficient differs from checkpoint')
        if checkpoint.get('train_lora_a',False)!=model.train_lora_a:raise ValueError('A trainability differs from checkpoint; use a fresh output directory')
        if checkpoint.get('fusion_mode','residual')!=model.fusion_mode:
            raise ValueError('Fusion mode differs from checkpoint; use a fresh training directory')
        if checkpoint.get('attention_mass_threshold',1.0)!=model.attention_mass_threshold:
            raise ValueError('Attention threshold differs from checkpoint; use a fresh training directory')
        if checkpoint.get('attention_heads',4)!=model.attention_heads:
            raise ValueError('Checkpoint head count differs; use a fresh directory for single-head training')
        
        if checkpoint.get('balance_loss_lambda',0.0)!=args.balance_loss_lambda:
            raise ValueError('Balance coefficient differs from checkpoint; use a fresh training directory')
        if args.balance_loss_lambda>0 and checkpoint.get('balance_loss_type')!='dense_attention_cv_squared_v1':
            raise ValueError('Balance loss definition differs from checkpoint; use a fresh training directory')
        model.text_adapter.load_state_dict(checkpoint["text_adapter"])
        model.image_adapter.load_state_dict(checkpoint["image_adapter"])
        
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"]
        
        logger.info(f"Resumed from epoch {start_epoch}.")
    else:
        logger.info("No checkpoint found, starting from scratch.")
        
    # ========================================================
    # load dataset
    if args.training_mode == "full_shot":
        args.shot = -1
    kwargs = {"num_workers": args.data_workers, "pin_memory": True} if use_cuda else {"num_workers":args.data_workers}
    logger.info("loading dataset ...")
    text_dataset, image_dataset = get_dataset(
        args.dataset,
        args.img_size,
        args.training_mode,
        args.shot,
        "train",
        logger,
    )
    
    image_dataset=CachedFrequencyDataset(image_dataset,cache_store,args.dataset)
    logger.info("FFT cache %s; frequency expert order from cache; random image augmentations disabled",cache_store.config_id)
    logger.info("loading image adaptation dataset ...")
    all_dataloader = torch.utils.data.DataLoader(
        image_dataset, batch_size=args.image_batch_size, shuffle=True, **kwargs
    )
    # ========================================================
    # training
    #torch.cuda.empty_cache()

    model = train_adapter(
        adapted_model=model,
        train_loader=all_dataloader,
        optimizer=optimizer,
        scheduler=image_scheduler,
        device=device,
        start_epoch=start_epoch,
        dataset_name=args.dataset,
        end_epoch=args.epoch,
        save_path=args.save_path,
        img_size=args.img_size,
        logger=logger,
        balance_loss_lambda=args.balance_loss_lambda,
        etf_loss_lambda=args.etf_loss_lambda,
        diagnostics_interval=args.diagnostics_interval,
        record_diagnostics=not args.no_expert_diagnostics,
    )


if __name__ == "__main__":
    main()
