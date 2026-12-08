"""Frozen DINOv3 ViT-S/16 encoder of the manuscript: pinned public weights, CLS token, L2-normalized."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

DINOV3_MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"
DINOV3_REVISION = "114c1379950215c8b35dfcd4e90a5c251dde0d32"


def _sha256(path: str | Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_device(requested: str = "auto"):
    """CUDA, then Apple MPS (native macOS only), then CPU."""
    import torch

    choice = requested.strip().lower()
    if choice not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError(f"unsupported device {requested!r}")
    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "mps" if mps else "cpu"
    elif (choice == "cuda" and not torch.cuda.is_available()) or (choice == "mps" and not mps):
        raise RuntimeError(f"device {choice!r} is not available to PyTorch")
    return torch.device(choice)


class DinoV3:
    """Maps a batch of BGR images to L2-normalized float32 descriptors."""

    def __init__(self, device: str = "auto") -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoImageProcessor, AutoModel

        self._torch, self._device = torch, resolve_device(device)
        try:
            self._processor = AutoImageProcessor.from_pretrained(DINOV3_MODEL, revision=DINOV3_REVISION)
            self._model = AutoModel.from_pretrained(DINOV3_MODEL, revision=DINOV3_REVISION).to(self._device).eval()
        except OSError as error:
            raise RuntimeError(f"Cannot load {DINOV3_MODEL}: request access on Hugging Face and run "
                               "`hf auth login` (or set HF_TOKEN), or cache the pinned revision.") from error
        checkpoint = hf_hub_download(DINOV3_MODEL, "model.safetensors", revision=DINOV3_REVISION,
                                     local_files_only=True)
        self.identity = {"model": DINOV3_MODEL, "revision": DINOV3_REVISION, "output": "pooler_cls",
                         "checkpoint_sha256": _sha256(checkpoint), "processor": self._processor.to_dict(),
                         "torch": torch.__version__, "device": str(self._device)}

    def encode(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        from PIL import Image

        torch = self._torch
        with torch.inference_mode():
            pil = [Image.fromarray(np.ascontiguousarray(image[:, :, ::-1])) for image in images_bgr]
            inputs = {k: v.to(self._device) for k, v in self._processor(images=pil, return_tensors="pt").items()}
            features = self._model(**inputs).pooler_output  # CLS token, registers excluded
            return torch.nn.functional.normalize(features, dim=-1).cpu().numpy().astype(np.float32)


def encode_paths(encoder: DinoV3, paths: list[Path], batch_size: int = 8, label: str = "") -> np.ndarray:
    """Encode images from disk in batches, logging throughput."""
    import cv2

    out, started = [], time.perf_counter()
    for first in range(0, len(paths), batch_size):
        images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in paths[first:first + batch_size]]
        if any(image is None for image in images):
            raise ValueError(f"{label}: unreadable image near frame {first}")
        out.append(encoder.encode(images))
        done = first + len(images)
        if done % (batch_size * 50) < batch_size or done == len(paths):
            print(f"{label}: {done}/{len(paths)} frames ({done / (time.perf_counter() - started):.1f}/s)",
                  flush=True)
    descriptors = np.concatenate(out)
    if not np.isfinite(descriptors).all() or np.max(np.abs(np.linalg.norm(descriptors, axis=1) - 1)) > 1e-3:
        raise ValueError(f"{label}: encoder produced invalid descriptors")
    return descriptors
