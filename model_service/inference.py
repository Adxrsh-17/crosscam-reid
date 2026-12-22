"""ONNX Runtime CPU inference and validated image preprocessing."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_FILE_BYTES = 8 * 1024 * 1024  # 8 MB per image
MAX_PIXELS = 40_000_000           # 40 MP safety guard against decompression bombs
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class BadImageError(ValueError):
    """Raised when an uploaded image fails validation or decoding."""


def decode_and_validate_image(raw: bytes, filename: str = "upload") -> Image.Image:
    """Validate size, decode with Pillow, apply EXIF orientation, and convert to RGB."""
    if not raw:
        raise BadImageError(f"File '{filename}' is empty.")
    if len(raw) > MAX_FILE_BYTES:
        mb = len(raw) / (1024 * 1024)
        raise BadImageError(f"File '{filename}' is too large ({mb:.1f} MB). Max allowed is 8 MB.")

    try:
        with Image.open(io.BytesIO(raw)) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                raise BadImageError(f"File '{filename}' has invalid dimensions.")
            if w * h > MAX_PIXELS:
                raise BadImageError(
                    f"File '{filename}' has too many pixels ({w}x{h}). Max allowed is 40 MP."
                )
            img.load()
            img = ImageOps.exif_transpose(img)
            return img.convert("RGB")
    except BadImageError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise BadImageError(f"File '{filename}' is not a valid readable image.") from exc


class ONNXEmbedder:
    """CPU-only ONNX Runtime wrapper driven entirely by model_config.json."""

    def __init__(self, model_path: Path, config: Dict[str, Any]) -> None:
        self.config = config
        self.model_version = str(config["model_version"])
        self.input_w, self.input_h = int(config["input_size"][0]), int(config["input_size"][1])
        self.mean = np.array(config["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(config["std"], dtype=np.float32).reshape(3, 1, 1)

        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found at {model_path}")

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Exact same Pillow bilinear resize and ImageNet normalisation as evaluation."""
        resized = image.convert("RGB").resize((self.input_w, self.input_h), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)  # HWC -> CHW
        arr = (arr - self.mean) / self.std
        return np.expand_dims(arr, axis=0)  # (1, 3, H, W)

    def embed(self, image: Image.Image) -> np.ndarray:
        """Return an L2-normalised float32 embedding vector of shape (D,)."""
        inp = self.preprocess(image)
        out = self.session.run([self.output_name], {self.input_name: inp})[0]
        vec = np.asarray(out[0], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        return vec
