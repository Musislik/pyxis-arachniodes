"""Order-independent cosine-distance deduplication for 05_bg_pool."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

cv2.setNumThreads(0)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REPO_ROOT = Path(__file__).resolve().parents[2]


def compute_embeddings(paths: list[Path], batch_size: int = 32) -> np.ndarray:
    """Compute L2-normalized MobileNetV2 ImageNet embeddings (N, 1280)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model = nn.Sequential(base.features, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(1)).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    chunks = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            imgs = []
            for p in paths[start : start + batch_size]:
                rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                imgs.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
            batch = (torch.stack(imgs).to(device) - mean) / std
            chunks.append(F.normalize(model(batch), p=2, dim=1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def dedup_mask(embs: np.ndarray, threshold: float) -> np.ndarray:
    """Iteratively drop the more redundant image from the globally closest pair."""
    sim = np.clip(embs @ embs.T, -1.0, 1.0)
    dist = 1.0 - sim
    keep = np.ones(len(embs), dtype=bool)
    while True:
        idx = np.flatnonzero(keep)
        if len(idx) < 2:
            break
        d = dist[np.ix_(idx, idx)]
        np.fill_diagonal(d, np.inf)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        if d[i, j] >= threshold:
            break
        s = sim[np.ix_(idx, idx)]
        drop = idx[i] if s[i].sum() >= s[j].sum() else idx[j]
        keep[drop] = False
    return keep


def main() -> None:
    parser = argparse.ArgumentParser(description="Order-independent cosine-distance dedup of 05_bg_pool.")
    parser.add_argument("--bg-dir", type=Path, default=REPO_ROOT / "photo" / "re-id_work" / "05_bg_pool")
    parser.add_argument("--dups-dir", type=Path, default=REPO_ROOT / "photo" / "re-id_work" / "05_bg_pool_dups")
    parser.add_argument("--threshold", type=float, default=0.12, help="Min cosine distance between kept images.")
    parser.add_argument("--dry-run", action="store_true", help="Print counts without moving files.")
    args = parser.parse_args()

    paths = [p for p in args.bg_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not paths:
        raise RuntimeError(f"No images found in {args.bg_dir}")

    keep = dedup_mask(compute_embeddings(paths), args.threshold)
    removed = [paths[i] for i in np.flatnonzero(~keep)]
    print(f"Threshold {args.threshold}: kept {int(keep.sum())} / {len(paths)}, removed {len(removed)}")

    if args.dry_run:
        return
    for src in removed:
        dst = args.dups_dir / src.relative_to(args.bg_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    print(f"Moved {len(removed)} duplicates to {args.dups_dir}")


if __name__ == "__main__":
    main()
