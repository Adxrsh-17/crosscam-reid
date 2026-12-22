"""Train OSNet x1.0 on the 601 Market-1501 train IDs with CE + batch-hard triplet loss.

Run locally on GPU (replaces Colab):
    $env:MARKET1501_DIR = "<path-to-Market-1501-v15.09.15>"
    python -m training.train --smoke
    python -m training.train --epochs 60 --p 16 --k 4 --workers 4
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset, Sampler

from training.data import filter_by_pids, get_dataset_dir, load_folder, load_id_list
from training.evaluate import (
    build_val_query_gallery_indices,
    cosine_distance_matrix,
    evaluate_closed_set,
    l2_normalize,
)
from training.osnet import osnet_x1_0

IMG_W, IMG_H = 128, 256  # Pillow (W, H) -> tensor (3, 256, 128)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class TeeLogger:
    """Write stdout lines to both console and a log file."""

    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path
        self._file = log_path.open("a", encoding="utf-8")

    def log(self, msg: str) -> None:
        print(msg, flush=True)
        self._file.write(msg + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def random_erasing(img: np.ndarray, p: float = 0.5, sl: float = 0.02, sh: float = 0.4, r1: float = 0.3) -> np.ndarray:
    """Random erasing on CHW float32 normalised image tensor."""
    if random.random() >= p:
        return img
    c, h, w = img.shape
    area = h * w
    for _ in range(10):
        target_area = random.uniform(sl, sh) * area
        aspect = random.uniform(r1, 1.0 / r1)
        eh = int(round(math.sqrt(target_area * aspect)))
        ew = int(round(math.sqrt(target_area / aspect)))
        if eh < h and ew < w:
            y = random.randint(0, h - eh)
            x = random.randint(0, w - ew)
            img[:, y : y + eh, x : x + ew] = 0.0
            break
    return img


class MarketTrainDataset(Dataset):
    """Training dataset with flip, pad+crop, mild brightness/contrast, random erasing."""

    def __init__(self, samples: List[Tuple[Path, int, int]]) -> None:
        # Each item: (path, label_idx, camid)
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label, _ = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            # Mild brightness/contrast only (no hue shift; clothing colour is a key cue).
            if random.random() < 0.5:
                img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.15))
                img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.15))
            arr = np.asarray(img, dtype=np.float32) / 255.0

        # Pad 10 px on each side (zero-pad) and random crop back to (IMG_H, IMG_W).
        pad = 10
        padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=0.0)
        y0 = random.randint(0, 2 * pad)
        x0 = random.randint(0, 2 * pad)
        arr = padded[y0 : y0 + IMG_H, x0 : x0 + IMG_W, :]

        arr = arr.transpose(2, 0, 1)  # HWC -> CHW
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        arr = random_erasing(arr, p=0.5)
        return torch.from_numpy(arr.copy()), label


class MarketEvalDataset(Dataset):
    """Deterministic resize + ImageNet normalisation matching serving preprocessing."""

    def __init__(self, paths: List[Path]) -> None:
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as img:
            img = img.convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(arr.copy())


class PKBatchSampler(Sampler[List[int]]):
    """Yield batches of exactly P distinct identities x K images each."""

    def __init__(self, labels: List[int], p: int = 16, k: int = 4) -> None:
        self.p = p
        self.k = k
        self.by_label: Dict[int, List[int]] = defaultdict(list)
        for idx, lbl in enumerate(labels):
            self.by_label[lbl].append(idx)
        self.labels = sorted(self.by_label.keys())
        if len(self.labels) < p:
            raise ValueError(f"Need at least P={p} IDs, got {len(self.labels)}.")
        # Roughly one pass over all identities per epoch (similar step count to standard shuffling).
        self.num_batches = max(1, len(labels) // (p * k))

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        available = list(self.labels)
        random.shuffle(available)
        ptr = 0
        for _ in range(self.num_batches):
            if ptr + self.p > len(available):
                random.shuffle(available)
                ptr = 0
            chosen = available[ptr : ptr + self.p]
            ptr += self.p
            batch: List[int] = []
            for lbl in chosen:
                idxs = self.by_label[lbl]
                if len(idxs) >= self.k:
                    batch.extend(random.sample(idxs, self.k))
                else:
                    batch.extend(random.choices(idxs, k=self.k))
            yield batch


class OSNetReID(nn.Module):
    """OSNet x1.0 backbone + BNNeck + identity classifier.

    - Training forward returns (logits, pre_bnneck_feat).
      Triplet loss operates on pre_bnneck_feat; cross-entropy on logits = classifier(bnneck(feat)).
    - Eval forward returns bnneck_feat (matches section 4 & ONNX export).
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.backbone = osnet_x1_0(num_classes=num_classes, pretrained=False, loss="softmax")
        feat_dim = self.backbone.feature_dim
        self.bnneck = nn.BatchNorm1d(feat_dim)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(feat_dim, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)

    def extract_pre_bnneck(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.featuremaps(x)
        v = self.backbone.global_avgpool(x).view(x.size(0), -1)
        if self.backbone.fc is not None:
            v = self.backbone.fc(v)
        return v

    def forward(self, x: torch.Tensor):
        feat = self.extract_pre_bnneck(x)
        bn_feat = self.bnneck(feat)
        if not self.training:
            return bn_feat
        logits = self.classifier(bn_feat)
        return logits, feat


def load_imagenet_into_backbone(model: OSNetReID, weights_path: Path, logger: TeeLogger) -> None:
    """Load ImageNet weights into model.backbone; assert only classifier.* keys are skipped."""
    # osnet_x1_0_imagenet.pth uses legacy pre-PyTorch-1.6 pickle format.
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]

    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in ckpt.items()}
    backbone_dict = model.backbone.state_dict()

    to_load = {}
    skipped_ckpt = []
    for k, v in cleaned.items():
        if k in backbone_dict and backbone_dict[k].shape == v.shape:
            to_load[k] = v
        else:
            skipped_ckpt.append(k)

    missing_model = [k for k in backbone_dict if k not in to_load]
    bad_ckpt = [k for k in skipped_ckpt if not k.startswith("classifier.")]
    bad_model = [k for k in missing_model if not k.startswith("classifier.")]
    assert not bad_ckpt, f"Unexpected skipped checkpoint keys: {bad_ckpt}"
    assert not bad_model, f"Unexpected missing backbone keys: {bad_model}"

    model.backbone.load_state_dict(to_load, strict=False)
    logger.log(
        f"Loaded {len(to_load)}/{len(backbone_dict)} backbone keys from {weights_path.name} "
        f"(skipped classifier only: ckpt={skipped_ckpt}, model={missing_model})"
    )


def batch_hard_triplet_loss(
    feats: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.3,
) -> Tuple[torch.Tensor, float]:
    """Compute batch-hard triplet loss and active-triplet fraction in fp32."""
    feats = feats.float()
    dist = torch.cdist(feats, feats, p=2)  # (B, B)

    same_id = labels.unsqueeze(0) == labels.unsqueeze(1)
    diff_id = ~same_id

    # Hardest positive: max distance among same-ID samples.
    hardest_pos = (dist * same_id.float()).max(dim=1).values
    # Hardest negative: min distance among different-ID samples.
    big = dist.detach().max() + 1e3
    hardest_neg = (dist + same_id.float() * big).min(dim=1).values

    losses = F.relu(hardest_pos - hardest_neg + margin)
    active_frac = float((losses > 0).float().mean().item())
    return losses.mean(), active_frac


def make_lr_scheduler(optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int):
    """Linear warm-up followed by cosine decay to 0.01 * base_lr."""

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(max(1, warmup_epochs))
        progress = float(epoch_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return 0.01 + 0.99 * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate_validation(
    model: OSNetReID,
    val_loader: DataLoader,
    val_pids: List[int],
    val_cams: List[int],
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float]:
    """Compute closed-set Rank-1 and mAP on the 150 validation IDs."""
    model.eval()
    all_feats: List[np.ndarray] = []
    for imgs in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            feats = model(imgs)
        all_feats.append(feats.float().cpu().numpy())
    feats_np = l2_normalize(np.concatenate(all_feats, axis=0))
    dist_mat = cosine_distance_matrix(feats_np, feats_np)
    q_idx, g_idx = build_val_query_gallery_indices(val_pids, val_cams, seed=42)
    res = evaluate_closed_set(
        dist_mat[np.ix_(q_idx, g_idx)],
        q_pids=[val_pids[i] for i in q_idx],
        q_cams=[val_cams[i] for i in q_idx],
        g_pids=[val_pids[i] for i in g_idx],
        g_cams=[val_cams[i] for i in g_idx],
    )
    return res.rank1, res.mAP


def save_checkpoint(
    path: Path,
    model: OSNetReID,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_map: float,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_map": best_map,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "args": vars(args),
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OSNet x1.0 on Market-1501 (601 train IDs).")
    parser.add_argument("--weights", type=Path, default=Path("weights/osnet_x1_0_imagenet.pth"))
    parser.add_argument("--train-ids", type=Path, default=Path("splits/train_ids.txt"))
    parser.add_argument("--val-ids", type=Path, default=Path("splits/val_ids.txt"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--p", type=int, default=16, help="Identities per batch.")
    parser.add_argument("--k", type=int, default=4, help="Images per identity.")
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="osnet_x1_0_s42")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--log-dir", type=Path, default=Path("training/logs"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run 1 epoch with P x K check and exit.")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)

    log_name = f"{args.run_name}_smoke" if args.smoke else args.run_name
    logger = TeeLogger(args.log_dir / f"{log_name}.log")
    csv_path = args.log_dir / f"{log_name}.csv"

    logger.log("=" * 72)
    logger.log(f"Run: {log_name} | device={device} | amp={use_amp}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        logger.log(f"GPU: {props.name} | VRAM: {props.total_memory / 1024**3:.2f} GB")
    logger.log(f"Args: {vars(args)}")

    # Load ONLY bounding_box_train and split strictly by splits/*.txt.
    root = get_dataset_dir()
    all_train, _, _ = load_folder(root / "bounding_box_train", keep_distractors=False)
    train_pid_list = load_id_list(args.train_ids)
    val_pid_list = load_id_list(args.val_ids)
    assert not (set(train_pid_list) & set(val_pid_list)), "Train/val ID overlap detected!"

    train_samples = filter_by_pids(all_train, train_pid_list)
    val_samples = filter_by_pids(all_train, val_pid_list)
    pid_to_label = {pid: idx for idx, pid in enumerate(sorted(train_pid_list))}
    num_classes = len(pid_to_label)

    train_items = [(s.path, pid_to_label[s.pid], s.camid) for s in train_samples]
    train_labels = [item[1] for item in train_items]
    logger.log(f"Train: {len(train_items)} images, {num_classes} IDs")
    logger.log(f"Val:   {len(val_samples)} images, {len(val_pid_list)} IDs")

    train_ds = MarketTrainDataset(train_items)
    sampler = PKBatchSampler(train_labels, p=args.p, k=args.k)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )

    val_ds = MarketEvalDataset([s.path for s in val_samples])
    val_loader = DataLoader(
        val_ds,
        batch_size=128,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )
    val_pids = [s.pid for s in val_samples]
    val_cams = [s.camid for s in val_samples]

    model = OSNetReID(num_classes=num_classes).to(device)
    if args.resume is None:
        load_imagenet_into_backbone(model, args.weights, logger)

    criterion_ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_lr_scheduler(optimizer, epochs=args.epochs, warmup_epochs=args.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_map = -1.0
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_map = float(ckpt["best_map"])
        logger.log(f"Resumed from {args.resume} at epoch {start_epoch} (best_map={best_map*100:.2f}%)")

    write_header = not csv_path.exists()
    csv_file = csv_path.open("a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if write_header:
        csv_writer.writerow(["epoch", "lr", "loss", "ce_loss", "tri_loss", "tri_active_frac", "val_rank1", "val_map", "epoch_sec"])

    end_epoch = start_epoch if args.smoke else args.epochs
    for epoch in range(start_epoch, end_epoch + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        model.train()
        t0 = time.perf_counter()
        sum_loss = sum_ce = sum_tri = sum_active = 0.0
        steps = 0

        for step_idx, (imgs, labels) in enumerate(train_loader):
            if args.smoke and step_idx == 0:
                uniq, counts = torch.unique(labels, return_counts=True)
                assert len(uniq) == args.p, f"Expected P={args.p} IDs, got {len(uniq)}"
                assert bool((counts == args.k).all()), f"Expected K={args.k} per ID, got {counts.tolist()}"
                assert imgs.shape == (args.p * args.k, 3, IMG_H, IMG_W), f"Bad batch shape {imgs.shape}"
                logger.log(
                    f"P x K check PASSED: batch={tuple(imgs.shape)}, "
                    f"unique_ids={len(uniq)}, counts_per_id={counts.unique().tolist()}"
                )

            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, feat = model(imgs)
                loss_ce = criterion_ce(logits, labels)
            loss_tri, active_frac = batch_hard_triplet_loss(feat, labels, margin=args.margin)
            loss = loss_ce + loss_tri

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            sum_loss += float(loss.item())
            sum_ce += float(loss_ce.item())
            sum_tri += float(loss_tri.item())
            sum_active += active_frac
            steps += 1

        lr_now = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        epoch_sec = time.perf_counter() - t0
        peak_mb = (torch.cuda.max_memory_allocated() / 1024**2) if device.type == "cuda" else 0.0

        avg_loss = sum_loss / max(1, steps)
        avg_ce = sum_ce / max(1, steps)
        avg_tri = sum_tri / max(1, steps)
        avg_active = sum_active / max(1, steps)

        val_r1_str = val_map_str = ""
        do_eval = args.smoke or (epoch % args.eval_every == 0) or (epoch == end_epoch)
        if do_eval:
            val_r1, val_map = evaluate_validation(model, val_loader, val_pids, val_cams, device, use_amp)
            val_r1_str = f"{val_r1:.6f}"
            val_map_str = f"{val_map:.6f}"
            is_best = val_map > best_map
            if is_best and not args.smoke:
                best_map = val_map
                save_checkpoint(args.ckpt_dir / f"{args.run_name}_best.pt", model, optimizer, scheduler, scaler, epoch, best_map, args)
            logger.log(
                f"Epoch {epoch:03d}/{args.epochs} | lr={lr_now:.2e} | "
                f"loss={avg_loss:.4f} (ce={avg_ce:.4f}, tri={avg_tri:.4f}, act={avg_active:.3f}) | "
                f"VAL R1={val_r1*100:.2f}% mAP={val_map*100:.2f}%{' *BEST*' if (is_best and not args.smoke) else ''} | "
                f"{epoch_sec:.1f}s | peak_vram={peak_mb:.0f} MiB"
            )
        else:
            logger.log(
                f"Epoch {epoch:03d}/{args.epochs} | lr={lr_now:.2e} | "
                f"loss={avg_loss:.4f} (ce={avg_ce:.4f}, tri={avg_tri:.4f}, act={avg_active:.3f}) | "
                f"{epoch_sec:.1f}s | peak_vram={peak_mb:.0f} MiB"
            )

        csv_writer.writerow([epoch, f"{lr_now:.8f}", f"{avg_loss:.6f}", f"{avg_ce:.6f}", f"{avg_tri:.6f}", f"{avg_active:.6f}", val_r1_str, val_map_str, f"{epoch_sec:.2f}"])
        csv_file.flush()

        if not args.smoke and ((epoch % args.save_every == 0) or (epoch == end_epoch)):
            save_checkpoint(args.ckpt_dir / f"{args.run_name}_last.pt", model, optimizer, scheduler, scaler, epoch, best_map, args)
            save_checkpoint(args.ckpt_dir / f"{args.run_name}_ep{epoch:03d}.pt", model, optimizer, scheduler, scaler, epoch, best_map, args)

        if args.smoke:
            proj_min = (epoch_sec * args.epochs) / 60.0
            logger.log("-" * 72)
            logger.log(f"SMOKE RUN COMPLETE: 1 epoch = {epoch_sec:.1f}s | peak VRAM = {peak_mb:.0f} MiB")
            logger.log(f"Projected {args.epochs}-epoch total (train only): ~{proj_min:.1f} min")

    csv_file.close()
    logger.close()


if __name__ == "__main__":
    main()
