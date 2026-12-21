"""Deterministically generate clean tortoise body masks (YOLOv8n + SAM2.1) and flag SOPTOM outliers."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# Prevent OpenCV thread pool deadlocks when PyTorch/Ultralytics initializes.
cv2.setNumThreads(0)

try:
    from _reid_utils import (
        REPO_ROOT,
        natural_sort_key,
        render_contact_sheet,
    )
except ImportError:
    from python.data._reid_utils import (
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


def _segment_soptom_tortoise(
    img_bgr: np.ndarray,
    old_mask: np.ndarray,
    yolo_model: object,
    sam_model: object,
    imgsz: int,
    box_conf_thresh: float,
) -> tuple[np.ndarray | None, float, str]:
    """Segment tortoise on SOPTOM crop via YOLOv8n bbox -> SAM2.1 (or distance-transform center fallback)."""
    h, w = img_bgr.shape[:2]
    det_res = yolo_model.predict(img_bgr, conf=0.05, imgsz=imgsz, verbose=False)
    boxes = det_res[0].boxes if det_res else None
    best_conf = 0.0
    best_box: list[float] | None = None
    if boxes is not None and len(boxes) > 0:
        confs = boxes.conf.detach().cpu().numpy()
        best_idx = int(np.argmax(confs))
        best_conf = float(confs[best_idx])
        xyxy = boxes.xyxy[best_idx].detach().cpu().numpy()
        best_box = [float(v) for v in xyxy[:4]]

    # Downscale large 2000px crops to <= 1024px for fast, deterministic SAM2 inference.
    max_sam_side = 1024
    scale = min(1.0, max_sam_side / float(max(h, w)))
    if scale < 1.0:
        sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        sam_img = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sam_img = img_bgr

    if best_box is not None and best_conf >= box_conf_thresh:
        sb = [v * scale for v in best_box]
        sam_res = sam_model.predict(sam_img, bboxes=[sb], verbose=False)
        prompt_mode = "yolo_box"
    else:
        dist = cv2.distanceTransform((old_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
        cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
        sam_res = sam_model.predict(
            sam_img,
            points=[[int(round(cx * scale)), int(round(cy * scale))]],
            labels=[1],
            verbose=False,
        )
        prompt_mode = "center_pt"

    if not sam_res or sam_res[0].masks is None or len(sam_res[0].masks.data) == 0:
        return None, best_conf, prompt_mode

    arr = (sam_res[0].masks.data[0].detach().cpu().numpy() > 0.5).astype(np.uint8) * 255
    if arr.shape[:2] != (h, w):
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
    return arr, best_conf, prompt_mode


def _postprocess_mask(mask: np.ndarray, old_mask: np.ndarray | None) -> np.ndarray:
    """Intersect with old non-black foreground, keep largest component, and fill interior holes."""
    work = mask.copy()
    if old_mask is not None and old_mask.shape == work.shape and np.any(old_mask > 0):
        work = cv2.bitwise_and(work, old_mask)

    binary = (work > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(mask)

    largest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    clean = np.where(labels == largest, np.uint8(255), np.uint8(0))

    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        filled = np.zeros_like(clean)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        clean = filled
    return clean


def _count_heavy_edge_touches(mask: np.ndarray, edge_margin: int = 3, frac_thresh: float = 0.25) -> int:
    """Count how many image borders the mask touches along >= frac_thresh of that border's length."""
    b = mask > 0
    touches = 0
    if b[:edge_margin, :].any(axis=0).mean() >= frac_thresh:
        touches += 1
    if b[-edge_margin:, :].any(axis=0).mean() >= frac_thresh:
        touches += 1
    if b[:, :edge_margin].any(axis=1).mean() >= frac_thresh:
        touches += 1
    if b[:, -edge_margin:].any(axis=1).mean() >= frac_thresh:
        touches += 1
    return touches


def _render_compare_tile(img_bgr: np.ndarray, old_mask: np.ndarray, new_mask: np.ndarray) -> np.ndarray:
    """Create side-by-side comparison: left=old(red)+new(green) contours, right=clean masked tortoise."""
    left = img_bgr.copy()
    old_cnts, _ = cv2.findContours((old_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    new_cnts, _ = cv2.findContours((new_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(left, old_cnts, -1, (0, 0, 255), 4, cv2.LINE_AA)
    cv2.drawContours(left, new_cnts, -1, (0, 255, 0), 4, cv2.LINE_AA)

    right = img_bgr.copy()
    right[new_mask == 0] = 0

    h, w = img_bgr.shape[:2]
    target_h = 240
    scale = target_h / float(max(1, h))
    tw = max(1, int(round(w * scale)))
    l_small = cv2.resize(left, (tw, target_h), interpolation=cv2.INTER_AREA)
    r_small = cv2.resize(right, (tw, target_h), interpolation=cv2.INTER_AREA)
    sep = np.full((target_h, 3, 3), 80, dtype=np.uint8)
    return np.hstack((l_small, sep, r_small))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate clean SOPTOM tortoise body masks (YOLOv8n + SAM2.1) and flag outliers."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "04_sanitized" / "manifest.csv",
    )
    parser.add_argument(
        "--cropped-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "02_dedup" / "cropped",
    )
    parser.add_argument(
        "--old-masks-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "02_dedup" / "body_masks",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "05_clean_masks",
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default="artifacts/runs/yolov8n_tortoise/weights/best.pt",
    )
    parser.add_argument("--sam-model", type=str, default="sam2.1_t.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--box-conf", type=float, default=0.25, help="Min YOLOv8n conf to use bbox prompt for SAM2.")
    parser.add_argument("--flag-conf", type=float, default=0.35, help="Flag frames below this YOLOv8n confidence.")
    parser.add_argument("--min-keep-ratio", type=float, default=0.25, help="Fallback to old mask if new/old area < this.")
    parser.add_argument("--dark-mean-v", type=float, default=42.0, help="Flag frames with mean HSV-V below this.")
    args = parser.parse_args()

    if not args.manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    rows_by_id: dict[str, list[str]] = defaultdict(list)
    with args.manifest.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows_by_id[row["identity"]].append(row["filename"])

    ordered_ids = sorted(rows_by_id.keys(), key=natural_sort_key)
    for ident in ordered_ids:
        rows_by_id[ident] = sorted(rows_by_id[ident], key=natural_sort_key)

    from ultralytics import SAM, YOLO

    yolo_model = YOLO(_resolve_model_ref(args.yolo_model))
    sam_model = SAM(_resolve_model_ref(args.sam_model))

    masks_out_root = args.out_dir / "body_masks"
    previews_dir = args.out_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, object]] = []
    outlier_rows: list[dict[str, object]] = []
    outlier_tiles: list[tuple[np.ndarray, str]] = []

    total = 0
    fallbacks = 0

    for ident in ordered_ids:
        out_id_dir = masks_out_root / ident
        out_id_dir.mkdir(parents=True, exist_ok=True)
        compare_tiles: list[tuple[np.ndarray, str]] = []

        for filename in rows_by_id[ident]:
            total += 1
            img_path = args.cropped_dir / ident / filename
            img = cv2.imread(str(img_path))
            if img is None:
                raise RuntimeError(f"Could not read image: {img_path}")
            h, w = img.shape[:2]
            img_area = float(h * w)

            old_mask_path = args.old_masks_dir / ident / f"{Path(filename).stem}.png"
            old_mask = cv2.imread(str(old_mask_path), cv2.IMREAD_GRAYSCALE) if old_mask_path.is_file() else None
            if old_mask is None or old_mask.shape[:2] != (h, w):
                old_mask = (np.max(img, axis=2) > 15).astype(np.uint8) * 255
            else:
                old_mask = (old_mask > 0).astype(np.uint8) * 255

            old_pixels = max(1, int(np.count_nonzero(old_mask > 0)))

            raw_new_mask, conf, prompt_mode = _segment_soptom_tortoise(
                img,
                old_mask=old_mask,
                yolo_model=yolo_model,
                sam_model=sam_model,
                imgsz=args.imgsz,
                box_conf_thresh=args.box_conf,
            )

            flags: list[str] = []
            status = "ok"
            if raw_new_mask is not None:
                new_mask = _postprocess_mask(raw_new_mask, old_mask)
                new_pixels = int(np.count_nonzero(new_mask > 0))
                keep_ratio = float(new_pixels) / float(old_pixels)
                if keep_ratio < args.min_keep_ratio:
                    new_mask = old_mask.copy()
                    status = "fallback_small_mask"
                    flags.append("fallback_small_mask")
                    fallbacks += 1
            else:
                new_mask = old_mask.copy()
                status = "fallback_no_mask"
                flags.append("fallback_no_mask")
                fallbacks += 1

            new_pixels = int(np.count_nonzero(new_mask > 0))
            keep_ratio = float(new_pixels) / float(old_pixels)
            old_area_ratio = float(old_pixels) / img_area
            new_area_ratio = float(new_pixels) / img_area

            hsv_v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
            active_v = hsv_v[new_mask > 0]
            mean_v = float(active_v.mean()) if active_v.size > 0 else 0.0
            p90_v = float(np.percentile(active_v, 90)) if active_v.size > 0 else 0.0

            if mean_v < args.dark_mean_v or p90_v < 65.0:
                flags.append("dark_or_empty")
            if conf < args.flag_conf:
                flags.append("low_det_conf")
            if status == "ok" and keep_ratio < 0.50:
                flags.append("large_area_drop")
            edge_touches = _count_heavy_edge_touches(new_mask)
            if edge_touches >= 2:
                flags.append(f"edge_clipped_{edge_touches}")

            cv2.imwrite(str(out_id_dir / f"{Path(filename).stem}.png"), new_mask)

            tile = _render_compare_tile(img, old_mask, new_mask)
            label = f"{Path(filename).stem} c={conf:.2f} k={keep_ratio:.2f}"
            compare_tiles.append((tile, label))

            rec = {
                "identity": ident,
                "filename": filename,
                "status": status,
                "prompt_mode": prompt_mode,
                "yolo_conf": f"{conf:.4f}",
                "old_area_ratio": f"{old_area_ratio:.4f}",
                "new_area_ratio": f"{new_area_ratio:.4f}",
                "area_keep_ratio": f"{keep_ratio:.4f}",
                "mean_v": f"{mean_v:.1f}",
                "p90_v": f"{p90_v:.1f}",
                "edge_touches": edge_touches,
                "flags": ";".join(flags),
            }
            manifest_rows.append(rec)
            if flags:
                outlier_rows.append(rec)
                outlier_tiles.append((tile, f"{Path(filename).stem} [{','.join(flags)}]"))

        cv2.imwrite(
            str(previews_dir / f"{ident}_compare.jpg"),
            render_contact_sheet(compare_tiles, cols=3, tile_size=(460, 240)),
            [int(cv2.IMWRITE_JPEG_QUALITY), 86],
        )

    with (args.out_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    with (args.out_dir / "outliers.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(outlier_rows)

    cv2.imwrite(
        str(previews_dir / "_outliers_grid.jpg"),
        render_contact_sheet(outlier_tiles, cols=3, tile_size=(460, 240)),
        [int(cv2.IMWRITE_JPEG_QUALITY), 88],
    )

    print(
        f"Clean body masks done: total={total}, ok={total - fallbacks}, "
        f"fallbacks={fallbacks}, flagged_outliers={len(outlier_rows)}"
    )
    print(f"Outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
