"""Export OSNet x1.0 (baseline ImageNet or trained checkpoint) to ONNX.

Verifies PyTorch vs ONNX Runtime cosine similarity on 20 real Market-1501 val crops
(when MARKET1501_DIR is set) or random tensors otherwise.

Usage:
    # Baseline placeholder:
    python -m training.export_onnx --baseline --weights weights/osnet_x1_0_imagenet.pth

    # Trained checkpoint:
    python -m training.export_onnx --checkpoint checkpoints/osnet_x1_0_s42_best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

from training.baseline_eval import IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD, load_imagenet_backbone
from training.data import filter_by_pids, get_dataset_dir, load_folder, load_id_list
from training.train import OSNetReID


class EmbedWrapper(torch.nn.Module):
    """Wrap an eval-mode feature extractor with L2 normalisation."""

    def __init__(self, net: torch.nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=1)


def load_test_batch(n: int = 20) -> np.ndarray:
    """Load up to n real validation crops if MARKET1501_DIR is available."""
    try:
        root = get_dataset_dir()
        samples, _, _ = load_folder(root / "bounding_box_train", keep_distractors=False)
        val_pids = load_id_list(Path("splits/val_ids.txt"))
        val_samples = filter_by_pids(samples, val_pids)[:n]
        imgs = []
        for s in val_samples:
            with Image.open(s.path) as img:
                img = img.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
                arr = np.asarray(img, dtype=np.float32) / 255.0
            arr = arr.transpose(2, 0, 1)
            imgs.append((arr - IMAGENET_MEAN) / IMAGENET_STD)
        return np.stack(imgs, axis=0)
    except Exception:
        rng = np.random.default_rng(42)
        return rng.standard_normal((n, 3, 256, 128)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--baseline", action="store_true", help="Export untrained ImageNet baseline.")
    group.add_argument("--checkpoint", type=Path, help="Path to trained OSNetReID checkpoint.")
    parser.add_argument("--weights", type=Path, default=Path("weights/osnet_x1_0_imagenet.pth"))
    parser.add_argument("--out", type=Path, default=Path("model_service/model.onnx"))
    args = parser.parse_args()

    if args.baseline:
        net = load_imagenet_backbone(args.weights, num_classes=1000)
        label = "baseline ImageNet OSNet x1.0"
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = ckpt["model_state"]
        num_classes = state["classifier.weight"].shape[0]
        net = OSNetReID(num_classes=num_classes)
        net.load_state_dict(state)
        net.eval()
        label = f"trained OSNetReID ({args.checkpoint.name}, epoch={ckpt.get('epoch')})"

    embedder = EmbedWrapper(net).eval()
    dummy = torch.randn(1, 3, 256, 128)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        embedder,
        dummy,
        str(args.out),
        input_names=["images"],
        output_names=["features"],
        dynamic_axes={"images": {0: "n"}, "features": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Exported {label} -> {args.out} ({size_mb:.2f} MB)")

    # Verify PyTorch vs ONNX Runtime outputs.
    batch = load_test_batch(20)
    with torch.no_grad():
        pt_out = embedder(torch.from_numpy(batch)).numpy()

    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["features"], {"images": batch})[0]

    cos_sims = np.sum(pt_out * ort_out, axis=1)
    min_sim = float(cos_sims.min())
    max_sim = float(cos_sims.max())
    print(f"Verification on {len(batch)} crops: min cosine={min_sim:.6f}, max cosine={max_sim:.6f}")
    assert min_sim > 0.999, f"ONNX mismatch: min cosine similarity {min_sim:.6f} <= 0.999"
    print("OK: ONNX output matches PyTorch (> 0.999 cosine).")


if __name__ == "__main__":
    main()
