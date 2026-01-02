"""
Training script for MAC-ReID (MLLM-Augmented Attribute-Consistent ReID).
Extends IRRA with attribute prediction and consistency loss.
"""
import os
import sys
import logging
import time
import torch
import argparse
from datetime import timedelta

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.logger import setup_logger
from utils.checkpoint import Checkpointer
from utils.iotools import save_train_configs
from utils.meter import AverageMeter
from utils.metrics import Evaluator
from utils.comm import get_rank, synchronize
from irra_datasets.build import build_dataloader
from solver.build import build_optimizer, build_lr_scheduler
from model.mac_reid import build_mac_reid
from torch.utils.tensorboard import SummaryWriter


def get_args():
    parser = argparse.ArgumentParser(description="MAC-ReID Training")

    # Basic settings
    parser.add_argument("--name", default="mac_reid", help="Experiment name")
    parser.add_argument("--output_dir", default="./output", help="Output directory")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")

    # Dataset
    parser.add_argument("--root_dir", default="../data", help="Root directory for datasets")
    parser.add_argument("--dataset_name", default="RSTPReid-Aug", help="Dataset name")
    parser.add_argument("--img_size", nargs=2, type=int, default=[384, 128], help="Image size (H, W)")
    parser.add_argument("--text_length", type=int, default=77, help="Max text length")
    parser.add_argument("--img_aug", action="store_true", help="Use image augmentation")
    parser.add_argument("--val_dataset", default="test", choices=["val", "test"])

    # Model
    parser.add_argument("--pretrain_choice", default="ViT-B/16", help="CLIP pretrained model")
    parser.add_argument("--stride_size", type=int, default=16, help="Stride size for ViT")
    parser.add_argument("--temperature", type=float, default=0.02, help="Temperature for contrastive loss")
    parser.add_argument("--cmt_depth", type=int, default=4, help="Cross-modal transformer depth")
    parser.add_argument("--vocab_size", type=int, default=49408)

    # Training
    parser.add_argument("--training", type=lambda x: x.lower() == 'true', default=True, help="Enable training (True/False)")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--test_batch_size", type=int, default=512)
    parser.add_argument("--num_epoch", type=int, default=10, help="Number of epochs")
    parser.add_argument("--num_workers", type=int, default=8, help="Dataloader workers")
    parser.add_argument("--sampler", default="random", choices=["identity", "random"])
    parser.add_argument("--num_instance", type=int, default=4, help="Instances per identity")

    # Loss functions
    parser.add_argument("--loss_names", default="sdm+id+mlm+attr",
                        help="Loss functions: sdm, itc, cmpm, id, mlm, attr")
    parser.add_argument("--id_loss_weight", type=float, default=1.0)
    parser.add_argument("--mlm_loss_weight", type=float, default=1.0)
    parser.add_argument("--attr_loss_weight", type=float, default=1.0, help="Attribute classification loss weight")
    parser.add_argument("--attr_cons_weight", type=float, default=0.5, help="Attribute consistency loss weight")
    parser.add_argument("--attr_dropout", type=float, default=0.1, help="Attribute head dropout")

    # Optimizer
    parser.add_argument("--optimizer", type=str, default="Adam", help="[SGD, Adam, Adamw]")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.0004)
    parser.add_argument("--weight_decay_bias", type=float, default=0.)
    parser.add_argument("--lr_factor", type=float, default=5.0)
    parser.add_argument("--bias_lr_factor", type=float, default=2.0)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--beta", type=float, default=0.999)

    # Scheduler
    parser.add_argument("--warmup_factor", type=float, default=0.1)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--warmup_method", type=str, default="linear")
    parser.add_argument("--milestones", nargs="+", type=int, default=[20, 40])
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--lrscheduler", type=str, default="cosine")
    parser.add_argument("--target_lr", type=float, default=0)
    parser.add_argument("--power", type=float, default=0.9)

    # Cross Modal Transformer
    parser.add_argument("--masked_token_rate", type=float, default=0.8)
    parser.add_argument("--masked_token_unchanged_rate", type=float, default=0.1)

    # Logging
    parser.add_argument("--log_period", type=int, default=10)
    parser.add_argument("--eval_period", type=int, default=1)

    # Distributed training
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--local_rank", type=int, default=0)

    # Attributes
    parser.add_argument("--use_attributes", action="store_true", default=True,
                        help="Use attribute labels for training")
    parser.add_argument("--MLM", action="store_true", default=True,
                        help="Use masked language modeling")

    args = parser.parse_args()

    # Set output directory
    args.output_dir = os.path.join(args.output_dir, args.name)
    os.makedirs(args.output_dir, exist_ok=True)

    return args


def do_train(start_epoch, args, model, train_loader, evaluator, optimizer,
             scheduler, checkpointer):
    """Training loop for MAC-ReID."""
    log_period = args.log_period
    eval_period = args.eval_period
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_epoch = args.num_epoch

    logger = logging.getLogger("MAC-ReID.train")
    logger.info('Start MAC-ReID training')

    # Meters for logging
    meters = {
        "loss": AverageMeter(),
        "sdm_loss": AverageMeter(),
        "itc_loss": AverageMeter(),
        "id_loss": AverageMeter(),
        "mlm_loss": AverageMeter(),
        "attr_cls_loss": AverageMeter(),
        "attr_cons_loss": AverageMeter(),
        "img_acc": AverageMeter(),
        "txt_acc": AverageMeter(),
        "mlm_acc": AverageMeter(),
        "img_attr_acc": AverageMeter(),
        "txt_attr_acc": AverageMeter(),
    }

    tb_writer = SummaryWriter(log_dir=args.output_dir)
    best_top1 = 0.0
    arguments = {"num_epoch": num_epoch, "iteration": 0}

    model.to(device)
    scaler = torch.amp.GradScaler('cuda')

    for epoch in range(start_epoch, num_epoch + 1):
        start_time = time.time()
        for meter in meters.values():
            meter.reset()
        model.train()

        for n_iter, batch in enumerate(train_loader):
            # Move batch to device
            batch_device = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch_device[k] = v.to(device)
                elif isinstance(v, dict):
                    batch_device[k] = {kk: vv.to(device) for kk, vv in v.items()}
                else:
                    batch_device[k] = v

            # Forward pass
            with torch.amp.autocast('cuda', enabled=True):
                ret = model(batch_device)
                # Compute total loss
                total_loss = sum([v for k, v in ret.items() if "loss" in k])

            batch_size = batch_device['images'].shape[0]
            meters['loss'].update(total_loss.item(), batch_size)

            # Update individual loss meters
            for k in ['sdm_loss', 'itc_loss', 'id_loss', 'mlm_loss',
                      'attr_cls_loss', 'attr_cons_loss']:
                if k in ret:
                    val = ret[k].item() if torch.is_tensor(ret[k]) else ret[k]
                    meters[k].update(val, batch_size)

            # Update accuracy meters
            for k in ['img_acc', 'txt_acc', 'mlm_acc', 'img_attr_acc', 'txt_attr_acc']:
                if k in ret:
                    val = ret[k].item() if torch.is_tensor(ret[k]) else ret[k]
                    meters[k].update(val, batch_size)

            # Backward pass
            optimizer.zero_grad()
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            synchronize()

            # Logging
            if (n_iter + 1) % log_period == 0:
                info_str = f"Epoch[{epoch}] Iteration[{n_iter + 1}/{len(train_loader)}]"
                for k, v in meters.items():
                    if v.avg > 0:
                        info_str += f", {k}: {v.avg:.4f}"
                info_str += f", Lr: {scheduler.get_last_lr()[0]:.2e}"
                logger.info(info_str)

        # Tensorboard logging
        tb_writer.add_scalar('lr', scheduler.get_last_lr()[0], epoch)
        tb_writer.add_scalar('temperature', ret['temperature'], epoch)
        for k, v in meters.items():
            if v.avg > 0:
                tb_writer.add_scalar(k, v.avg, epoch)

        scheduler.step()

        # Epoch timing
        if get_rank() == 0:
            end_time = time.time()
            time_per_batch = (end_time - start_time) / (n_iter + 1)
            logger.info(
                f"Epoch {epoch} done. Time per batch: {time_per_batch:.3f}s "
                f"Speed: {train_loader.batch_size / time_per_batch:.1f} samples/s"
            )

        # Evaluation
        if epoch % eval_period == 0:
            if get_rank() == 0:
                logger.info(f"Validation Results - Epoch: {epoch}")
                if args.distributed:
                    top1 = evaluator.eval(model.module.eval())
                else:
                    top1 = evaluator.eval(model.eval())

                torch.cuda.empty_cache()
                if best_top1 < top1:
                    best_top1 = top1
                    arguments["epoch"] = epoch
                    checkpointer.save("best", **arguments)
                    logger.info(f"New best model saved with R@1: {top1:.4f}")
    
    if get_rank() == 0:
        logger.info(f"Training complete. Best R@1: {best_top1:.4f} at epoch {arguments['epoch']}")

    tb_writer.close()


def main():
    args = get_args()

    # Setup logging
    logger = setup_logger('MAC-ReID', args.output_dir, if_train=True)
    logger.info(f"Running with config:\n{args}")

    # Save config
    save_train_configs(args.output_dir, args)

    # Build dataloader
    logger.info("Building dataloader...")
    train_loader, val_img_loader, val_txt_loader, num_classes = build_dataloader(args)
    logger.info(f"Dataset: {args.dataset_name}, Classes: {num_classes}")

    # Build model
    logger.info("Building MAC-ReID model...")
    model = build_mac_reid(args, num_classes)
    logger.info(f"Model built with loss functions: {args.loss_names}")

    # Build optimizer and scheduler
    optimizer = build_optimizer(args, model)
    scheduler = build_lr_scheduler(args, optimizer)

    # Setup evaluator
    evaluator = Evaluator(val_img_loader, val_txt_loader)

    # Setup checkpointer
    checkpointer = Checkpointer(model, optimizer, scheduler, args.output_dir)

    # Resume from checkpoint
    start_epoch = 1
    if args.resume:
        checkpoint = checkpointer.load()
        if checkpoint:
            start_epoch = checkpoint.get('epoch', 0) + 1
            logger.info(f"Resuming from epoch {start_epoch}")

    # Train
    do_train(start_epoch, args, model, train_loader, evaluator, optimizer,
             scheduler, checkpointer)


if __name__ == "__main__":
    main()
