"""Stage 2 experiment trainer for E6 (moderate positive mining) and E7 (gamma + downscale aug).

Reuses training/train.py's exact OSNetReID architecture, splits, optimizer, scheduler,
and hyperparameters (seed 42, 60 epochs, P=16 x K=4, AMP) with one change per run.
Never modifies training/train.py or touches official test sets.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

from training.data import filter_by_pids, get_dataset_dir, load_folder, load_id_list
from training.train import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_H,
    IMG_W,
    MarketEvalDataset,
    OSNetReID,
    PKBatchSampler,
    TeeLogger,
    batch_hard_triplet_loss,
    evaluate_validation,
    load_imagenet_into_backbone,
    make_lr_scheduler,
    random_erasing,
    save_checkpoint,
    seed_everything,
)


def apply_domain_aug(img: Image.Image) -> Image.Image:
    """E7 augmentation borrowed from ATNet intuition: random gamma + random downscale-upscale."""
    # Random gamma (lighting variation)
    if random.random() < 0.5:
        gamma = random.uniform(0.6, 1.6)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.clip(arr, 0.0, 1.0) ** gamma
        img = Image.fromarray((arr * 255.0).astype(np.uint8), mode="RGB")

    # Random downscale-then-upscale (resolution variation)
    if random.random() < 0.5:
        scale = random.uniform(0.35, 0.75)
        w, h = img.size
        sw, sh = max(8, int(w * scale)), max(8, int(h * scale))
        img = img.resize((sw, sh), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    return img


class ExpTrainDataset(Dataset):
    """Exact same augmentations as MarketTrainDataset, plus optional E7 domain_aug."""

    def __init__(self, samples: List[Tuple[Path, int, int]], domain_aug: bool = False) -> None:
        self.samples = samples
        self.domain_aug = domain_aug

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label, _ = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
            if self.domain_aug:
                img = apply_domain_aug(img)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.15))
                img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.15))
            arr = np.asarray(img, dtype=np.float32) / 255.0

        pad = 10
        padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=0.0)
        y0 = random.randint(0, 2 * pad)
        x0 = random.randint(0, 2 * pad)
        arr = padded[y0 : y0 + IMG_H, x0 : x0 + IMG_W, :]
        arr = arr.transpose(2, 0, 1)
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        arr = random_erasing(arr, p=0.5)
        return torch.from_numpy(arr.copy()), label


def moderate_positive_triplet_loss(
    feats: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.3,
) -> Tuple[torch.Tensor, float]:
    """E6: Shi et al. (2016) moderate positive mining triplet loss in fp32.

    Per anchor:
      1. Take the hardest negative (min distance among different IDs).
      2. Among positives (different image, same ID) with dist <= hardest_neg,
         pick the farthest (moderate positive).
      3. If no positive qualifies, fall back to the closest non-self positive.
    """
    feats = feats.float()
    b = feats.size(0)
    dist = torch.cdist(feats, feats, p=2)

    same_id = labels.unsqueeze(0) == labels.unsqueeze(1)
    eye = torch.eye(b, dtype=torch.bool, device=feats.device)
    pos_mask = same_id & (~eye)

    big = dist.detach().max() + 1e3
    hardest_neg = (dist + same_id.float() * big).min(dim=1).values  # (B,)

    # Positives no farther than hardest_neg
    qualifying = pos_mask & (dist <= hardest_neg.unsqueeze(1))
    has_qual = qualifying.any(dim=1)

    # Farthest qualifying positive
    mod_pos = (dist * qualifying.float()).max(dim=1).values
    # Fallback: closest non-self positive
    easy_pos = (dist + (~pos_mask).float() * big).min(dim=1).values
    chosen_pos = torch.where(has_qual, mod_pos, easy_pos)

    losses = F.relu(chosen_pos - hardest_neg + margin)
    active_frac = float((losses > 0).float().mean().item())
    return losses.mean(), active_frac


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--moderate-positive", action="store_true", help="E6: moderate positive mining.")
    parser.add_argument("--domain-aug", action="store_true", help="E7: random gamma + downscale aug.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--p", type=int, default=16)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=15)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", type=Path, default=Path("weights/osnet_x1_0_imagenet.pth"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--log-dir", type=Path, default=Path("training/logs"))
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    logger = TeeLogger(args.log_dir / f"{args.run_name}.log")
    csv_path = args.log_dir / f"{args.run_name}.csv"
    logger.log("=" * 72)
    logger.log(f"EXP RUN: {args.run_name} | moderate_pos={args.moderate_positive} | domain_aug={args.domain_aug}")
    logger.log(f"device={device} | amp={use_amp} | args={vars(args)}")

    root = get_dataset_dir()
    all_train, _, _ = load_folder(root / "bounding_box_train", keep_distractors=False)
    train_pid_list = load_id_list(Path("splits/train_ids.txt"))
    val_pid_list = load_id_list(Path("splits/val_ids.txt"))
    assert not (set(train_pid_list) & set(val_pid_list))

    train_samples = filter_by_pids(all_train, train_pid_list)
    val_samples = filter_by_pids(all_train, val_pid_list)
    pid_to_label = {pid: idx for idx, pid in enumerate(sorted(train_pid_list))}
    num_classes = len(pid_to_label)

    train_items = [(s.path, pid_to_label[s.pid], s.camid) for s in train_samples]
    train_labels = [x[1] for x in train_items]

    train_ds = ExpTrainDataset(train_items, domain_aug=args.domain_aug)
    sampler = PKBatchSampler(train_labels, p=args.p, k=args.k)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )

    val_ds = MarketEvalDataset([s.path for s in val_samples])
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=args.workers, pin_memory=(device.type == "cuda"))
    val_pids = [s.pid for s in val_samples]
    val_cams = [s.camid for s in val_samples]

    model = OSNetReID(num_classes=num_classes).to(device)
    load_imagenet_into_backbone(model, args.weights, logger)

    criterion_ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_lr_scheduler(optimizer, epochs=args.epochs, warmup_epochs=args.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_map = -1.0
    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["epoch", "lr", "loss", "ce_loss", "tri_loss", "tri_active_frac", "val_rank1", "val_map", "epoch_sec"])

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        sum_loss = sum_ce = sum_tri = sum_active = 0.0
        steps = 0

        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, feat = model(imgs)
                loss_ce = criterion_ce(logits, labels)
            if args.moderate_positive:
                loss_tri, act = moderate_positive_triplet_loss(feat, labels, margin=args.margin)
            else:
                loss_tri, act = batch_hard_triplet_loss(feat, labels, margin=args.margin)
            loss = loss_ce + loss_tri
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            sum_loss += float(loss.item())
            sum_ce += float(loss_ce.item())
            sum_tri += float(loss_tri.item())
            sum_active += act
            steps += 1

        lr_now = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        epoch_sec = time.perf_counter() - t0
        avg_loss = sum_loss / max(1, steps)
        avg_ce = sum_ce / max(1, steps)
        avg_tri = sum_tri / max(1, steps)
        avg_act = sum_active / max(1, steps)

        val_r1_str = val_map_str = ""
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_r1, val_map = evaluate_validation(model, val_loader, val_pids, val_cams, device, use_amp)
            val_r1_str = f"{val_r1:.6f}"
            val_map_str = f"{val_map:.6f}"
            is_best = val_map > best_map
            if is_best:
                best_map = val_map
                save_checkpoint(args.ckpt_dir / f"{args.run_name}_best.pt", model, optimizer, scheduler, scaler, epoch, best_map, args)
            logger.log(
                f"Epoch {epoch:03d}/{args.epochs} | lr={lr_now:.2e} | "
                f"loss={avg_loss:.4f} (ce={avg_ce:.4f}, tri={avg_tri:.4f}, act={avg_act:.3f}) | "
                f"VAL R1={val_r1*100:.2f}% mAP={val_map*100:.2f}%{' *BEST*' if is_best else ''} | {epoch_sec:.1f}s"
            )
        else:
            logger.log(
                f"Epoch {epoch:03d}/{args.epochs} | lr={lr_now:.2e} | "
                f"loss={avg_loss:.4f} (ce={avg_ce:.4f}, tri={avg_tri:.4f}, act={avg_act:.3f}) | {epoch_sec:.1f}s"
            )

        csv_writer.writerow([epoch, f"{lr_now:.8f}", f"{avg_loss:.6f}", f"{avg_ce:.6f}", f"{avg_tri:.6f}", f"{avg_act:.6f}", val_r1_str, val_map_str, f"{epoch_sec:.2f}"])
        csv_file.flush()

        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(args.ckpt_dir / f"{args.run_name}_last.pt", model, optimizer, scheduler, scaler, epoch, best_map, args)

    csv_file.close()
    logger.close()


if __name__ == "__main__":
    main()
