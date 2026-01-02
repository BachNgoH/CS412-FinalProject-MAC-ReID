
import argparse
import os
import time
import datetime
import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from irra_datasets import build_dataloader
from model.mac_reid_phase12 import build_mac_reid_phase12
from solver import build_optimizer, build_lr_scheduler
from utils.iotools import save_train_configs, load_train_configs
from utils.logger import setup_logger
from utils.metrics import Evaluator
from utils.options import get_args as get_irra_args
from utils.comm import get_rank, synchronize

def get_args():
    parser = argparse.ArgumentParser(description="MAC-ReID Phase 1 & 2 Training")
    # Inherit standard Args if possible, but let's copy vital ones for clarity
    
    # Dataset
    parser.add_argument("--root_dir", type=str, default="data")
    parser.add_argument("--dataset_name", type=str, default="RSTPReid")
    parser.add_argument("--img_size", type=int, nargs=2, default=[384, 128])
    parser.add_argument("--text_length", type=int, default=77)
    parser.add_argument("--vocab_size", type=int, default=49408)
    parser.add_argument("--avg_aug", action='store_true') # If any augmentation flags needed?
    parser.add_argument("--img_aug", action='store_true')

    # Training
    parser.add_argument("--name", type=str, default="mac_reid_phase12")
    parser.add_argument("--output_dir", type=str, default="logs/mac_reid_phase12")
    parser.add_argument("--num_epoch", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--test_batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--eval_period", type=int, default=1)
    parser.add_argument("--log_period", type=int, default=10)
    
    # Optimization
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--optimizer", type=str, default="Adam")
    parser.add_argument("--weight_decay", type=float, default=0.0004)
    parser.add_argument("--weight_decay_bias", type=float, default=0.0)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--beta", type=float, default=0.999)
    parser.add_argument("--warmup_epochs", type=int, default=1) # Short warmup
    parser.add_argument("--lr_factor", type=float, default=5.0)
    parser.add_argument("--bias_lr_factor", type=float, default=2.0)
    parser.add_argument("--lrscheduler", type=str, default="cosine")
    parser.add_argument("--target_lr", type=float, default=0)
    parser.add_argument("--warmup_factor", type=float, default=0.01)
    parser.add_argument("--warmup_method", type=str, default="linear")
    parser.add_argument("--milestones", type=int, nargs='+', default=[20, 40])
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--power", type=float, default=0.9)

    # Model / Components
    parser.add_argument("--pretrain_choice", type=str, default="ViT-B/16")
    parser.add_argument("--stride_size", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.02)
    parser.add_argument("--cmt_depth", type=int, default=4)
    
    # Loss Config
    parser.add_argument("--loss_names", type=str, default="sdm+id+attr") # Focus on these for Phase 1/2
    parser.add_argument("--MLM", action='store_true', help="Use Masked Language Modeling")
    parser.add_argument("--id_loss_weight", type=float, default=1.0)
    parser.add_argument("--attr_loss_weight", type=float, default=1.0)
    parser.add_argument("--attr_cons_weight", type=float, default=0.5)
    parser.add_argument("--pga_weight", type=float, default=0.5, help="Weight for Part-Guided Alignment Loss")
    parser.add_argument("--fg_weight", type=float, default=1.0, help="Weight for Fine-Grained CMA Loss")
    
    # Ablation Flags
    parser.add_argument("--use_soft_attr", action='store_true', default=True)
    parser.add_argument("--no_soft_attr", action='store_false', dest='use_soft_attr')
    parser.set_defaults(use_soft_attr=True)
    
    # Misc
    parser.add_argument("--resume", action='store_true')
    parser.add_argument("--training", action='store_true', default=True)
    parser.add_argument("--distributed", action='store_true')
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampler", type=str, default="random")
    parser.add_argument("--num_instance", type=int, default=4)
    parser.add_argument("--val_dataset", type=str, default="test")

    return parser.parse_args()

def train(args):
    # Setup
    num_gpus = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
    args.distributed = num_gpus > 1
    
    if args.distributed:
        torch.cuda.set_device(args.local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        synchronize()
        
    logger = setup_logger("MAC-ReID-P12", args.output_dir, if_train=True)
    logger.info(f"Args: {args}")
    
    # Data
    train_loader, val_img_loader, val_txt_loader, num_classes = build_dataloader(args)

    # Model
    model = build_mac_reid_phase12(args, num_classes)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    # Optimizer
    optimizer = build_optimizer(args, model)
    lr_scheduler = build_lr_scheduler(args, optimizer)
    
    # Scaler
    scaler = torch.amp.GradScaler('cuda')
    
    # Checkpointer
    from utils.checkpoint import Checkpointer
    checkpointer = Checkpointer(model, optimizer, lr_scheduler, args.output_dir, save_to_disk=True)
    
    # Evaluator
    evaluator = Evaluator(img_loader=val_img_loader, txt_loader=val_txt_loader)
    
    best_top1 = 0
    start_epoch = 1
    
    # Train Loop
    logger.info("Start Training Phase 1 & 2")
    
    for epoch in range(start_epoch, args.num_epoch + 1):
        model.train()
        loss_meter = 0.0
        num_batches = 0
        
        for n_iter, batch in enumerate(train_loader):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k,v in batch.items()}
            
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                ret = model(batch)
                total_loss = sum([v for k,v in ret.items() if "loss" in k])
            
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            loss_meter += total_loss.item()
            num_batches += 1
            
            if (n_iter + 1) % args.log_period == 0:
                def get_val(d, k):
                    v = d.get(k, 0)
                    return v.item() if hasattr(v, 'item') else v
                logger.info(f"Epoch[{epoch}] Iter[{n_iter+1}/{len(train_loader)}] Loss: {total_loss.item():.4f} "
                            f"IdLoss: {get_val(ret, 'id_loss'):.3f} "
                            f"PGA: {get_val(ret, 'pga_loss'):.3f} "
                            f"FG: {get_val(ret, 'fg_loss'):.3f} "
                            f"Attr: {get_val(ret, 'attr_cls_loss'):.3f} "
                            f"Lr: {optimizer.param_groups[0]['lr']:.2e}")
        
        lr_scheduler.step()
        avg_loss = loss_meter / max(num_batches, 1)
        logger.info(f"Epoch {epoch} Avg Loss: {avg_loss:.4f}")
        
        # Eval
        if epoch % args.eval_period == 0:
            logger.info(f"Evaluating Epoch {epoch}...")
            model.eval()
            top1 = evaluator.eval(model.eval())
            logger.info(f"Epoch {epoch} Rank-1: {top1:.2f}%")
            if top1 > best_top1:
                best_top1 = top1
                checkpointer.save("best_p12")
                logger.info(f"New Best Rank-1: {top1:.2f}%")
                
    logger.info(f"Training Done. Best Rank-1: {best_top1:.2f}%")

if __name__ == "__main__":
    args = get_args()
    train(args)
