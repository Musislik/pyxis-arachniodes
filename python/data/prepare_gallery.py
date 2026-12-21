"""Deterministically prepare enclosure gallery crops (YOLOv8n + SAM2.1) and a background patch pool."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

# Prevent OpenCV thread pool deadlocks when PyTorch/Ultralytics initializes.
cv2.setNumThreads(0)

try:
    from _reid_utils import (
        IMAGE_EXTS,
        REPO_ROOT,
        natural_sort_key,
        render_contact_sheet,
    )
except ImportError:
    from python.data._reid_utils import (
        IMAGE_EXTS,
        REPO_ROOT,
        natural_sort_key,
        render_contact_sheet,
    )


def _resolve_model_ref(model_arg: str) -> str:
    """Resolve model checkpoint path relative to REPO_ROOT if present."""
    candidate = Path(model_arg)
    if candidate.is_file():
        return str(candidate)
    repo_candidate = REPO_ROOT / model_arg
    if repo_candidate.is_file():
        return str(repo_candidate)
    return model_arg


def _clear_dir(directory: Path) -> None:
    """Create directory or clear existing files inside it so re-runs stay deterministic."""
    directory.mkdir(parents=True, exist_ok=True)
    for item in directory.iterdir():
        if item.is_file() or item.is_symlink():
            item.unlink()


def _detect_and_segment_tortoise(
    img_bgr: np.ndarray,
    yolo_model: object,
    sam_model: object,
    imgsz: int,
    min_det_conf: float,
) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None, float]:
    """Detect best tortoise bbox with YOLOv8n and refine it to a clean binary mask with SAM2.1."""
    h, w = img_bgr.shape[:2]
    det_results = yolo_model.predict(img_bgr, conf=min_det_conf, imgsz=imgsz, verbose=False)
    boxes = det_results[0].boxes if det_results else None
    if boxes is None or len(boxes) == 0:
        return None, None, 0.0

    confs = boxes.conf.detach().cpu().numpy()
    best_idx = int(np.argmax(confs))
    best_conf = float(confs[best_idx])
    xyxy = boxes.xyxy[best_idx].detach().cpu().numpy()
    x1, y1, x2, y2 = (int(round(v)) for v in xyxy[:4])
    x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
    x2, y2 = max(x1 + 1, min(x2, w)), max(y1 + 1, min(y2, h))

    # Downscale very large images before SAM2 for speed and determinism, then map mask back.
    max_sam_side = 1280
    scale = min(1.0, max_sam_side / float(max(h, w)))
    if scale < 1.0:
        sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        sam_img = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        sb = [x1 * scale, y1 * scale, x2 * scale, y2 * scale]
    else:
        sam_img = img_bgr
        sb = [float(x1), float(y1), float(x2), float(y2)]

    sam_res = sam_model.predict(sam_img, bboxes=[sb], verbose=False)
    mask_bin = np.zeros((h, w), dtype=np.uint8)
    if sam_res and sam_res[0].masks is not None and len(sam_res[0].masks.data) > 0:
        arr = (sam_res[0].masks.data[0].detach().cpu().numpy() > 0.5).astype(np.uint8) * 255
        if arr.shape[:2] != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
        mask_bin = arr

    if not np.any(mask_bin):
        mask_bin[y1:y2, x1:x2] = 255

    # Keep largest connected component and fill internal holes.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((mask_bin > 0).astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return None, (x1, y1, x2, y2), best_conf
    largest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    clean = np.where(labels == largest, np.uint8(255), np.uint8(0))
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        filled = np.zeros_like(clean)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        clean = filled
    return clean, (x1, y1, x2, y2), best_conf


def _expand_bbox(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    img_w: int,
    img_h: int,
    pad_ratio: float,
) -> tuple[int, int, int, int]:
    """Expand bounding box by pad_ratio of max(bw, bh), clamped to image bounds."""
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad = max(0, int(round(pad_ratio * max(bw, bh))))
    return (
        max(0, x1 - pad),
        max(0, y1 - pad),
        min(img_w, x2 + pad),
        min(img_h, y2 + pad),
    )


def _quality_metrics(img_bgr: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Return (overexposed_ratio, mean_v) inside mask."""
    active = mask > 0
    total = int(np.count_nonzero(active))
    if total == 0:
        return 1.0, 0.0
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v_vals = hsv[:, :, 2][active]
    blown = (hsv[:, :, 2] >= 246) & (hsv[:, :, 1] <= 24) & active
    return float(np.count_nonzero(blown)) / float(total), float(v_vals.mean())


def _compute_mobilenet_embeddings(paths: list[Path], device_arg: str, batch_size: int = 16) -> np.ndarray:
    """Compute deterministic L2-normalized FP32 MobileNetV2 embeddings for gallery deduplication."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models

    device = torch.device(
        "cuda"
        if (device_arg == "auto" and torch.cuda.is_available())
        else ("cpu" if device_arg == "auto" else device_arg)
    )
    base = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    extractor = nn.Sequential(base.features, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(1)).to(
        device=device, dtype=torch.float32
    )
    extractor.eval()

    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    embs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            tensors = []
            for p in paths[start : start + batch_size]:
                bgr = cv2.imread(str(p))
                if bgr is None:
                    raise RuntimeError(f"Could not read crop: {p}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                tensors.append(torch.from_numpy(resized).permute(2, 0, 1).to(dtype=torch.float32) / 255.0)
            batch = (torch.stack(tensors, dim=0).to(device=device) - mean) / std
            feat = F.normalize(extractor(batch), p=2, dim=1)
            embs.append(feat.detach().cpu().numpy())
    return np.concatenate(embs, axis=0)


def _select_diverse_indices(embs: np.ndarray, min_dist: float, max_selected: int) -> list[int]:
    """Deterministically select visually diverse indices via thresholded pass + farthest-first pruning."""
    n = len(embs)
    if n == 0:
        return []
    if n <= max_selected and min_dist <= 0.0:
        return list(range(n))

    selected = [0]
    for idx in range(1, n):
        sims = embs[selected] @ embs[idx]
        min_cos_dist = float(1.0 - np.max(sims))
        if min_cos_dist >= min_dist:
            selected.append(idx)

    if len(selected) > max_selected:
        pool = list(selected)
        chosen = [pool[0]]
        remaining = pool[1:]
        while len(chosen) < max_selected and remaining:
            sub_embs = embs[remaining]
            chosen_embs = embs[chosen]
            min_dists = 1.0 - np.max(sub_embs @ chosen_embs.T, axis=1)
            best_pos = int(np.argmax(min_dists))
            chosen.append(remaining.pop(best_pos))
        selected = sorted(chosen)
    return selected


def _extract_grid_patches(
    img_bgr: np.ndarray,
    patch_size: int,
    max_patches: int,
    forbidden_boxes: list[tuple[int, int, int, int]] | None = None,
    margin_px: int = 24,
) -> list[np.ndarray]:
    """Deterministically slice non-overlapping square patches avoiding forbidden boxes."""
    h, w = img_bgr.shape[:2]
    if h < patch_size or w < patch_size:
        return []

    expanded_forbidden = [
        (x1 - margin_px, y1 - margin_px, x2 + margin_px, y2 + margin_px)
        for (x1, y1, x2, y2) in (forbidden_boxes or [])
    ]

    def _overlaps(px1: int, py1: int, px2: int, py2: int) -> bool:
        for fx1, fy1, fx2, fy2 in expanded_forbidden:
            if px1 < fx2 and px2 > fx1 and py1 < fy2 and py2 > fy1:
                return True
        return False

    stride_y = max(patch_size, (h - patch_size) // 2 + 1) if h > patch_size else patch_size
    stride_x = max(patch_size, (w - patch_size) // 3 + 1) if w > patch_size else patch_size

    patches: list[np.ndarray] = []
    for y in range(0, h - patch_size + 1, stride_y):
        for x in range(0, w - patch_size + 1, stride_x):
            if _overlaps(x, y, x + patch_size, y + patch_size):
                continue
            patch = img_bgr[y : y + patch_size, x : x + patch_size]
            mean_val = float(patch.mean())
            if mean_val < 18.0 or mean_val > 240.0:
                continue
            patches.append(patch)
            if len(patches) >= max_patches:
                return patches
    return patches


def _build_video_bg_pool(yolo_dataset_dir: Path, out_dir: Path, patch_size: int, max_patches_per_img: int) -> int:
    """Extract deterministic tortoise-free background patches from labeled enclosure YOLO frames."""
    _clear_dir(out_dir)
    saved = 0
    for split in ("train", "valid"):
        img_dir = yolo_dataset_dir / split / "images"
        lbl_dir = yolo_dataset_dir / split / "labels"
        if not img_dir.is_dir():
            continue
        img_paths = sorted(
            (p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
            key=natural_sort_key,
        )
        for img_path in img_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            boxes: list[tuple[int, int, int, int]] = []
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.is_file():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cx, cy, bw, bh = (float(v) for v in parts[1:5])
                        x1 = int(round((cx - bw / 2.0) * w))
                        y1 = int(round((cy - bh / 2.0) * h))
                        x2 = int(round((cx + bw / 2.0) * w))
                        y2 = int(round((cy + bh / 2.0) * h))
                        boxes.append((x1, y1, x2, y2))
            patches = _extract_grid_patches(
                img,
                patch_size=patch_size,
                max_patches=max_patches_per_img,
                forbidden_boxes=boxes,
                margin_px=24,
            )
            for idx, patch in enumerate(patches):
                out_path = out_dir / f"{split}_{img_path.stem}_p{idx:02d}.jpg"
                cv2.imwrite(str(out_path), patch, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                saved += 1
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deterministically crop/filter enclosure gallery photos (YOLOv8n + SAM2.1) and build bg pool."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id" / "encloser",
        help="Directory of raw enclosure tortoise photos (auto-falls back to photo/gallery/<identity>_raw).",
    )
    parser.add_argument("--identity", type=str, default="turtle_A")
    parser.add_argument("--gallery-root", type=Path, default=REPO_ROOT / "photo" / "gallery")
    parser.add_argument("--bg-pool-dir", type=Path, default=REPO_ROOT / "photo" / "re-id_work" / "05_bg_pool")
    parser.add_argument(
        "--enclosure-yolo-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "enclosure" / "finetune_roi960",
    )
    parser.add_argument("--move-raw", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--yolo-model",
        type=str,
        default="artifacts/runs/yolov8n_tortoise/weights/best.pt",
        help="Close-up tortoise YOLOv8n detector checkpoint.",
    )
    parser.add_argument("--sam-model", type=str, default="sam2.1_t.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.50, help="Min YOLOv8n confidence for accepted gallery crops.")
    parser.add_argument("--bg-max-conf", type=float, default=0.15, help="Max YOLOv8n conf to treat photo as grass bg.")
    parser.add_argument("--min-area-ratio", type=float, default=0.025, help="Min mask area fraction of full photo.")
    parser.add_argument("--max-area-ratio", type=float, default=0.65, help="Max mask area fraction of full photo.")
    parser.add_argument("--max-overexposed", type=float, default=0.22, help="Max blown-white pixel fraction inside mask.")
    parser.add_argument("--min-mean-v", type=float, default=65.0, help="Min mean HSV-V inside mask (rejects dark straw).")
    parser.add_argument("--min-centroid-sim", type=float, default=0.58, help="Min cosine sim to median gallery embedding (rejects non-tortoise outliers).")
    parser.add_argument("--pad-ratio", type=float, default=0.06, help="Padding ratio around segmented tortoise.")
    parser.add_argument("--max-crop-dim", type=int, default=1024)
    parser.add_argument("--min-dist", type=float, default=0.08, help="Min cosine distance for gallery deduplication.")
    parser.add_argument("--max-selected", type=int, default=25, help="Max selected diverse views for gallery/selected/.")
    parser.add_argument("--bg-patch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    src_dir = args.input_dir
    raw_target = args.gallery_root / f"{args.identity}_raw"
    if args.move_raw and src_dir.is_dir() and src_dir.resolve() != raw_target.resolve():
        if raw_target.exists():
            raise FileExistsError(f"Target raw directory already exists: {raw_target}")
        raw_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src_dir), str(raw_target))
        print(f"Moved raw input {src_dir} -> {raw_target}")
        src_dir = raw_target
    elif not src_dir.is_dir() and raw_target.is_dir():
        src_dir = raw_target

    if not src_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {src_dir}")

    image_paths = sorted(
        (p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=natural_sort_key,
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {src_dir}")

    from ultralytics import SAM, YOLO

    yolo_model = YOLO(_resolve_model_ref(args.yolo_model))
    sam_model = SAM(_resolve_model_ref(args.sam_model))

    id_root = args.gallery_root / args.identity
    cropped_dir = id_root / "cropped"
    masks_dir = id_root / "body_masks"
    selected_dir = id_root / "selected"
    previews_dir = id_root / "previews"
    bg_encloser_dir = args.bg_pool_dir / "from_encloser"

    for d in (cropped_dir, masks_dir, selected_dir, previews_dir, bg_encloser_dir):
        _clear_dir(d)

    records: list[dict[str, object]] = []
    accepted_paths: list[Path] = []
    accepted_tiles: list[tuple[np.ndarray, str]] = []
    rejected_tiles: list[tuple[np.ndarray, str]] = []
    bg_encloser_patches = 0

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Could not read image: {img_path}")
        h, w = img.shape[:2]

        mask, _, conf = _detect_and_segment_tortoise(
            img,
            yolo_model=yolo_model,
            sam_model=sam_model,
            imgsz=args.imgsz,
            min_det_conf=0.05,
        )

        area_ratio = 0.0
        overexp = 0.0
        mean_v = 0.0
        edge_touches = 0
        status = "accepted"

        if mask is None or conf < args.conf:
            status = "rejected_no_det"
        else:
            area_ratio = float(np.count_nonzero(mask > 0)) / float(h * w)
            overexp, mean_v = _quality_metrics(img, mask)
            ys, xs = np.where(mask > 0)
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            edge_touches = int(x1 <= 4) + int(y1 <= 4) + int(x2 >= w - 4) + int(y2 >= h - 4)

            if area_ratio < args.min_area_ratio:
                status = "rejected_too_small"
            elif area_ratio > args.max_area_ratio:
                status = "rejected_too_large"
            elif overexp > args.max_overexposed:
                status = "rejected_overexposed"
            elif mean_v < args.min_mean_v:
                status = "rejected_too_dark"
            elif edge_touches >= 2:
                status = "rejected_clipped"

        crop_rel = ""
        if status == "accepted" and mask is not None:
            ys, xs = np.where(mask > 0)
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            cx1, cy1, cx2, cy2 = _expand_bbox(x1, y1, x2, y2, w, h, args.pad_ratio)
            crop_img = img[cy1:cy2, cx1:cx2].copy()
            crop_mask = mask[cy1:cy2, cx1:cx2].copy()

            ch, cw = crop_img.shape[:2]
            if max(ch, cw) > args.max_crop_dim:
                scale = args.max_crop_dim / float(max(ch, cw))
                nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
                crop_img = cv2.resize(crop_img, (nw, nh), interpolation=cv2.INTER_AREA)
                crop_mask = cv2.resize(crop_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

            out_img_path = cropped_dir / f"{img_path.stem}.png"
            out_mask_path = masks_dir / f"{img_path.stem}.png"
            cv2.imwrite(str(out_img_path), crop_img)
            cv2.imwrite(str(out_mask_path), crop_mask)
            accepted_paths.append(out_img_path)
            crop_rel = out_img_path.name

            vis = crop_img.copy()
            contours, _ = cv2.findContours((crop_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, (0, 255, 0), 2, cv2.LINE_AA)
            accepted_tiles.append((vis, f"{img_path.stem} c={conf:.2f}"))
        else:
            rejected_tiles.append((img, f"{img_path.stem} [{status.replace('rejected_', '')}:{conf:.2f}]"))
            if conf <= args.bg_max_conf:
                small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                patches = _extract_grid_patches(small, patch_size=args.bg_patch_size, max_patches=4)
                for pidx, patch in enumerate(patches):
                    cv2.imwrite(
                        str(bg_encloser_dir / f"{img_path.stem}_p{pidx:02d}.jpg"),
                        patch,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 92],
                    )
                    bg_encloser_patches += 1

        records.append(
            {
                "filename": img_path.name,
                "status": status,
                "conf": f"{conf:.4f}",
                "area_ratio": f"{area_ratio:.4f}",
                "overexposed_ratio": f"{overexp:.4f}",
                "mean_v": f"{mean_v:.1f}",
                "edge_touches": edge_touches,
                "crop_file": crop_rel,
                "selected": 0,
            }
        )

    selected_names: set[str] = set()
    selected_tiles: list[tuple[np.ndarray, str]] = []
    centroid_rejected: set[str] = set()
    if accepted_paths:
        embs = _compute_mobilenet_embeddings(accepted_paths, device_arg=args.device)
        centroid = np.median(embs, axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 0.0:
            centroid = centroid / norm
        sims_to_centroid = embs @ centroid
        keep_mask = sims_to_centroid >= args.min_centroid_sim
        if not np.any(keep_mask):
            keep_mask = np.ones(len(accepted_paths), dtype=bool)

        kept_paths: list[Path] = []
        kept_embs_list: list[np.ndarray] = []
        kept_tiles: list[tuple[np.ndarray, str]] = []
        for idx, (p, sim_val) in enumerate(zip(accepted_paths, sims_to_centroid)):
            if keep_mask[idx]:
                kept_paths.append(p)
                kept_embs_list.append(embs[idx])
                kept_tiles.append(accepted_tiles[idx])
            else:
                centroid_rejected.add(p.name)
                p.unlink(missing_ok=True)
                (masks_dir / p.name).unlink(missing_ok=True)
                rejected_tiles.append((accepted_tiles[idx][0], f"{p.stem} [outlier_sim:{sim_val:.2f}]"))

        accepted_paths = kept_paths
        accepted_tiles = kept_tiles
        if accepted_paths:
            kept_embs = np.stack(kept_embs_list, axis=0)
            sel_indices = _select_diverse_indices(kept_embs, min_dist=args.min_dist, max_selected=args.max_selected)
            for idx in sel_indices:
                src_crop = accepted_paths[idx]
                shutil.copy2(src_crop, selected_dir / src_crop.name)
                selected_names.add(src_crop.name)
                crop_vis = cv2.imread(str(src_crop))
                if crop_vis is not None:
                    selected_tiles.append((crop_vis, src_crop.stem))

    for rec in records:
        if rec["crop_file"] and rec["crop_file"] in centroid_rejected:
            rec["status"] = "rejected_outlier_sim"
            rec["crop_file"] = ""
        elif rec["crop_file"] and rec["crop_file"] in selected_names:
            rec["selected"] = 1

    manifest_path = id_root / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    cv2.imwrite(
        str(previews_dir / "accepted_grid.jpg"),
        render_contact_sheet(accepted_tiles, cols=6, tile_size=(220, 220)),
        [int(cv2.IMWRITE_JPEG_QUALITY), 88],
    )
    cv2.imwrite(
        str(previews_dir / "selected_grid.jpg"),
        render_contact_sheet(selected_tiles, cols=5, tile_size=(240, 240)),
        [int(cv2.IMWRITE_JPEG_QUALITY), 90],
    )
    cv2.imwrite(
        str(previews_dir / "rejected_grid.jpg"),
        render_contact_sheet(rejected_tiles, cols=6, tile_size=(220, 150)),
        [int(cv2.IMWRITE_JPEG_QUALITY), 85],
    )

    video_bg_patches = 0
    if args.enclosure_yolo_dir and args.enclosure_yolo_dir.is_dir():
        video_bg_patches = _build_video_bg_pool(
            args.enclosure_yolo_dir,
            args.bg_pool_dir / "from_enclosure_video",
            patch_size=args.bg_patch_size,
            max_patches_per_img=3,
        )

    print(
        f"Gallery '{args.identity}' done: total={len(image_paths)}, accepted={len(accepted_paths)}, "
        f"selected={len(selected_names)}, rejected={len(image_paths) - len(accepted_paths)}"
    )
    print(
        f"Background pool built at {args.bg_pool_dir}: "
        f"encloser_grass={bg_encloser_patches} patches, enclosure_video={video_bg_patches} patches"
    )


if __name__ == "__main__":
    main()
