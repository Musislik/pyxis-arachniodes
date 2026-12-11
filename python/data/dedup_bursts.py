"""Sequentially deduplicate each tortoise burst into visually distinct views."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

# Prevent OpenCV thread pool deadlocks when PyTorch initializes.
cv2.setNumThreads(0)

try:
    from _reid_utils import (
        REPO_ROOT,
        discover_identities,
        natural_sort_key,
        parse_exif_seconds,
        read_exif_timestamp,
        render_contact_sheet,
    )
except ImportError:
    from python.data._reid_utils import (
        REPO_ROOT,
        discover_identities,
        natural_sort_key,
        parse_exif_seconds,
        read_exif_timestamp,
        render_contact_sheet,
    )


def _clear_dir(directory: Path) -> None:
    """Create directory or remove existing files inside it so re-runs stay clean."""
    directory.mkdir(parents=True, exist_ok=True)
    for item in directory.iterdir():
        if item.is_file() or item.is_symlink():
            item.unlink()


def _resolve_device(device_arg: str):
    """Resolve PyTorch device string ('auto', 'cpu', 'cuda', 'cuda:0', etc.)."""
    import torch

    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _load_embedding_extractor(backbone: str, device):
    """Load an ImageNet-pretrained feature extractor returning L2-normalized vectors."""
    import torch
    import torch.nn as nn
    from torchvision import models

    if backbone == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT
        base = models.mobilenet_v2(weights=weights)
        extractor = nn.Sequential(
            base.features,
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(1),
        )
    elif backbone == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT
        base = models.resnet18(weights=weights)
        base.fc = nn.Identity()
        extractor = base
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    extractor.to(device=device, dtype=torch.float32)
    extractor.eval()
    return extractor


def _compute_embeddings(
    paths: list[Path],
    extractor,
    device,
    batch_size: int,
) -> np.ndarray:
    """Compute L2-normalized FP32 embeddings (N, D) for a list of BGR images."""
    import torch
    import torch.nn.functional as F

    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    all_embs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            tensors = []
            for p in batch_paths:
                bgr = cv2.imread(str(p))
                if bgr is None:
                    raise RuntimeError(f"Could not read image: {p}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                t = torch.from_numpy(resized).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
                tensors.append(t)

            batch_tensor = torch.stack(tensors, dim=0).to(device=device, dtype=torch.float32)
            batch_tensor = (batch_tensor - mean) / std
            feats = extractor(batch_tensor)
            feats = F.normalize(feats, p=2, dim=1)
            all_embs.append(feats.detach().cpu().numpy())

    return np.concatenate(all_embs, axis=0)


def _align_crop_horizontal(img_bgr: np.ndarray, body_mask: np.ndarray | None) -> np.ndarray:
    """Rotate top-down tortoise crop so the body_mask major axis lies horizontal."""
    if body_mask is None or not np.any(body_mask > 0):
        return img_bgr

    ys, xs = np.where(body_mask > 0)
    pts = np.column_stack((xs, ys)).astype(np.float32)
    if len(pts) < 5:
        return img_bgr

    (cx, cy), (rw, rh), angle = cv2.minAreaRect(pts)
    if rw < rh:
        angle += 90.0

    h, w = img_bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((float(cx), float(cy)), float(angle), 1.0)
    cos_a = abs(mat[0, 0])
    sin_a = abs(mat[0, 1])
    new_w = max(1, int(round(h * sin_a + w * cos_a)))
    new_h = max(1, int(round(h * cos_a + w * sin_a)))
    mat[0, 2] += new_w / 2.0 - cx
    mat[1, 2] += new_h / 2.0 - cy
    return cv2.warpAffine(
        img_bgr,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def _prepare_ssim_gray(img_path: Path, body_mask_path: Path | None) -> np.ndarray:
    """Load crop, align horizontally if mask exists, and convert to 160x160 float32 gray."""
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"Could not read image: {img_path}")
    mask = (
        cv2.imread(str(body_mask_path), cv2.IMREAD_GRAYSCALE)
        if body_mask_path is not None and body_mask_path.is_file()
        else None
    )
    aligned = _align_crop_horizontal(img, mask)
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (160, 160), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32)


def _compute_ssim_pair(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute Wang-Bovik SSIM between two float32 grayscale images in [0, 255]."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(img_a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img_b, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img_a * img_a, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img_b * img_b, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img_a * img_b, (11, 11), 1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-6)
    return float(np.mean(ssim_map))


def _max_oriented_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Return max SSIM across 0-deg and 180-deg rotations (handles ellipse 180-deg symmetry)."""
    s0 = _compute_ssim_pair(img_a, img_b)
    s180 = _compute_ssim_pair(img_a, cv2.rotate(img_b, cv2.ROTATE_180))
    return max(s0, s180)


def _farthest_point_indices(embs: np.ndarray, candidate_indices: list[int], max_k: int) -> list[int]:
    """Deterministically select max_k maximally diverse indices via farthest-point sampling."""
    if len(candidate_indices) <= max_k:
        return list(candidate_indices)

    sub_embs = embs[candidate_indices]
    sim_matrix = np.clip(sub_embs @ sub_embs.T, -1.0, 1.0)
    dist_matrix = 1.0 - sim_matrix

    chosen_pos = [0]
    min_dists = dist_matrix[0].copy()
    min_dists[0] = -1.0

    while len(chosen_pos) < max_k:
        next_pos = int(np.argmax(min_dists))
        chosen_pos.append(next_pos)
        min_dists = np.minimum(min_dists, dist_matrix[next_pos])
        for p in chosen_pos:
            min_dists[p] = -1.0

    chosen_pos.sort()
    return [candidate_indices[p] for p in chosen_pos]


def _sort_burst_paths(paths: list[Path]) -> tuple[list[Path], list[str | None], list[float | None]]:
    """Sort identity burst frames by EXIF timestamp if all have valid EXIF, else naturally."""
    nat_paths = sorted(paths, key=natural_sort_key)
    exif_strs = [read_exif_timestamp(p) for p in nat_paths]
    exif_secs = [parse_exif_seconds(ts) for ts in exif_strs]

    if all(sec is not None for sec in exif_secs):
        order = sorted(
            range(len(nat_paths)),
            key=lambda i: (exif_secs[i], natural_sort_key(nat_paths[i])),
        )
        return (
            [nat_paths[i] for i in order],
            [exif_strs[i] for i in order],
            [exif_secs[i] for i in order],
        )
    return nat_paths, exif_strs, exif_secs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sequentially deduplicate tortoise bursts into diverse views."
    )
    parser.add_argument(
        "--cropped-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "01_cropped" / "cropped",
        help="Directory with per-identity cropped images.",
    )
    parser.add_argument(
        "--body-masks-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "01_cropped" / "body_masks",
        help="Directory with per-identity body masks (optional for embedding, used for ssim).",
    )
    parser.add_argument(
        "--tag-masks-dir",
        type=Path,
        default=None,
        help="Optional directory with per-identity tag masks (for Postup 2 after SAM2).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "02_dedup",
        help="Output directory for deduplicated images, manifest.csv, and previews.",
    )
    parser.add_argument(
        "--method",
        choices=["embedding", "ssim"],
        default="embedding",
        help="Dissimilarity metric: pretrained ImageNet embedding distance or aligned SSIM.",
    )
    parser.add_argument(
        "--backbone",
        choices=["mobilenet_v2", "resnet18"],
        default="mobilenet_v2",
        help="Backbone for --method embedding.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Min cosine distance (default 0.12 for embedding) or max SSIM (default 0.85 for ssim).",
    )
    parser.add_argument(
        "--compare-to",
        choices=["all_kept", "last_kept"],
        default="all_kept",
        help="Compare candidate frame against all kept frames or only the most recent kept frame.",
    )
    parser.add_argument(
        "--max-per-id",
        type=int,
        default=30,
        help="Maximum frames to keep per identity (<= 0 disables cap).",
    )
    parser.add_argument(
        "--min-time-gap",
        type=float,
        default=0.0,
        help="Optional minimum EXIF timestamp gap in seconds when EXIF timestamps exist.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for embeddings.")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device ('auto', 'cuda', 'cpu').")
    args = parser.parse_args()

    if not args.cropped_dir.is_dir():
        raise FileNotFoundError(f"Cropped directory not found: {args.cropped_dir}")

    identities = discover_identities(args.cropped_dir)
    if not identities:
        raise RuntimeError(f"No images discovered under {args.cropped_dir}")

    threshold = args.threshold
    if threshold is None:
        threshold = 0.12 if args.method == "embedding" else 0.85

    extractor = None
    device = None
    if args.method == "embedding":
        device = _resolve_device(args.device)
        extractor = _load_embedding_extractor(args.backbone, device)

    has_body_masks = args.body_masks_dir is not None and args.body_masks_dir.is_dir()
    has_tag_masks = args.tag_masks_dir is not None and args.tag_masks_dir.is_dir()

    previews_dir = args.out_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str | int]] = []
    total_input = 0
    total_kept = 0
    metric_name = f"min_cos_dist_{args.backbone}" if args.method == "embedding" else "max_aligned_ssim"

    for identity, raw_paths in identities.items():
        paths, exif_strs, exif_secs = _sort_burst_paths(raw_paths)
        total_input += len(paths)

        embs: np.ndarray | None = None
        ssim_grays: list[np.ndarray] | None = None
        if args.method == "embedding":
            embs = _compute_embeddings(paths, extractor, device, args.batch_size)
        else:
            ssim_grays = []
            for p in paths:
                bm = (args.body_masks_dir / identity / p.name) if has_body_masks else None
                ssim_grays.append(_prepare_ssim_gray(p, bm))

        kept_indices: list[int] = [0]
        frame_metrics: dict[int, float] = {0: 1.0 if args.method == "embedding" else 0.0}
        last_kept_sec = exif_secs[0]

        for idx in range(1, len(paths)):
            if args.min_time_gap > 0.0 and last_kept_sec is not None and exif_secs[idx] is not None:
                if (exif_secs[idx] - last_kept_sec) < args.min_time_gap:
                    frame_metrics[idx] = -1.0
                    continue

            ref_indices = kept_indices if args.compare_to == "all_kept" else [kept_indices[-1]]
            if args.method == "embedding":
                assert embs is not None
                sims = embs[ref_indices] @ embs[idx]
                dists = 1.0 - np.clip(sims, -1.0, 1.0)
                val = float(np.min(dists))
                frame_metrics[idx] = val
                is_distinct = val >= threshold
            else:
                assert ssim_grays is not None
                cand = ssim_grays[idx]
                vals = [_max_oriented_ssim(ssim_grays[r], cand) for r in ref_indices]
                val = float(max(vals))
                frame_metrics[idx] = val
                is_distinct = val <= threshold

            if is_distinct:
                kept_indices.append(idx)
                if exif_secs[idx] is not None:
                    last_kept_sec = exif_secs[idx]

        if args.max_per_id > 0 and len(kept_indices) > args.max_per_id:
            if args.method == "embedding" and embs is not None:
                kept_indices = _farthest_point_indices(embs, kept_indices, args.max_per_id)
            else:
                step_pos = sorted(
                    {round(i * (len(kept_indices) - 1) / (args.max_per_id - 1)) for i in range(args.max_per_id)}
                )
                kept_indices = [kept_indices[p] for p in step_pos]

        kept_set = set(kept_indices)
        total_kept += len(kept_indices)

        out_crop_id_dir = args.out_dir / "cropped" / identity
        _clear_dir(out_crop_id_dir)
        if has_body_masks:
            out_body_id_dir = args.out_dir / "body_masks" / identity
            _clear_dir(out_body_id_dir)
        if has_tag_masks:
            out_tag_id_dir = args.out_dir / "tag_masks" / identity
            _clear_dir(out_tag_id_dir)

        preview_tiles: list[tuple[np.ndarray, str]] = []
        for idx, src_path in enumerate(paths):
            is_kept = idx in kept_set
            manifest_rows.append(
                {
                    "identity": identity,
                    "filename": src_path.name,
                    "burst_index": idx,
                    "kept": 1 if is_kept else 0,
                    "metric_name": metric_name,
                    "metric_value": f"{frame_metrics.get(idx, 0.0):.4f}",
                    "exif_ts": exif_strs[idx] or "",
                }
            )
            if not is_kept:
                continue

            shutil.copy2(src_path, out_crop_id_dir / src_path.name)
            if has_body_masks:
                src_bm = args.body_masks_dir / identity / src_path.name
                if src_bm.is_file():
                    shutil.copy2(src_bm, out_body_id_dir / src_path.name)
            if has_tag_masks:
                src_tm = args.tag_masks_dir / identity / src_path.name
                if src_tm.is_file():
                    shutil.copy2(src_tm, out_tag_id_dir / src_path.name)

            img_vis = cv2.imread(str(src_path))
            preview_tiles.append((img_vis, f"#{idx} {src_path.stem}"))

        grid = render_contact_sheet(preview_tiles, cols=5, tile_size=(224, 224))
        cv2.imwrite(str(previews_dir / f"{identity}_selected.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"  {identity}: kept {len(kept_indices)} / {len(paths)}")

    manifest_path = args.out_dir / "manifest.csv"
    fieldnames = [
        "identity",
        "filename",
        "burst_index",
        "kept",
        "metric_name",
        "metric_value",
        "exif_ts",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(
        f"Deduplication complete: kept {total_kept} / {total_input} frames across {len(identities)} identities.\n"
        f"  method={args.method}, threshold={threshold}, compare_to={args.compare_to}\n"
        f"  manifest={manifest_path}\n"
        f"  previews={previews_dir}"
    )


if __name__ == "__main__":
    main()
