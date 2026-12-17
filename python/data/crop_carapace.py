"""Clean background remnants and produce tight carapace crops and solid body masks."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path

import cv2
import numpy as np

try:
    from _reid_utils import (
        REPO_ROOT,
        discover_identities,
        render_contact_sheet,
        select_evenly_spaced,
        unique_output_stems,
    )
except ImportError:
    from python.data._reid_utils import (
        REPO_ROOT,
        discover_identities,
        render_contact_sheet,
        select_evenly_spaced,
        unique_output_stems,
    )


def _expand_bbox(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    img_w: int,
    img_h: int,
    pad_ratio: float,
) -> tuple[int, int, int, int]:
    """Expand bounding box by pad_ratio of max(bw, bh), clamped to image dimensions."""
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad = max(0, int(round(pad_ratio * max(bw, bh))))
    return (
        max(0, x1 - pad),
        max(0, y1 - pad),
        min(img_w, x2 + pad),
        min(img_h, y2 + pad),
    )


def segment_black_bg(
    img_bgr: np.ndarray,
    black_thresh: int,
    open_kernel: int,
    close_kernel: int,
    erode_px: int,
    pad_ratio: float,
    clean_bg: bool,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], str]:
    """Isolate largest foreground component on near-black background and crop tightly."""
    h, w = img_bgr.shape[:2]
    fg = (np.max(img_bgr, axis=2) > black_thresh).astype(np.uint8) * 255

    if open_kernel > 1:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (fg > 0).astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        full_mask = np.full((h, w), 255, dtype=np.uint8)
        return img_bgr.copy(), full_mask, (0, 0, w, h), "fallback_empty"

    areas = stats[1:, cv2.CC_STAT_AREA]
    best_label = int(np.argmax(areas)) + 1
    body_mask = np.where(labels == best_label, np.uint8(255), np.uint8(0))

    if close_kernel > 1:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_CLOSE, k_close)

    # Fill interior holes so dark carapace pigment spots remain inside body_mask.
    contours, _ = cv2.findContours(body_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        filled = np.zeros_like(body_mask)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        body_mask = filled

    if erode_px > 0:
        k_erode = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1)
        )
        eroded = cv2.erode(body_mask, k_erode)
        if np.any(eroded):
            body_mask = eroded

    ys, xs = np.where(body_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        full_mask = np.full((h, w), 255, dtype=np.uint8)
        return img_bgr.copy(), full_mask, (0, 0, w, h), "fallback_empty"

    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max()) + 1
    y2 = int(ys.max()) + 1
    cx1, cy1, cx2, cy2 = _expand_bbox(x1, y1, x2, y2, w, h, pad_ratio)

    cropped_img = img_bgr[cy1:cy2, cx1:cx2].copy()
    cropped_mask = body_mask[cy1:cy2, cx1:cx2].copy()
    if clean_bg:
        cropped_img[cropped_mask == 0] = 0

    return cropped_img, cropped_mask, (cx1, cy1, cx2, cy2), "ok"


def segment_yolo(
    img_bgr: np.ndarray,
    yolo_model: object,
    conf: float,
    pad_ratio: float,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], str]:
    """Crop the highest-confidence tortoise detection from a trained YOLO detector."""
    h, w = img_bgr.shape[:2]
    results = yolo_model.predict(img_bgr, conf=conf, half=False, verbose=False)
    boxes = results[0].boxes if results else None

    if boxes is None or len(boxes) == 0:
        full_mask = np.full((h, w), 255, dtype=np.uint8)
        return img_bgr.copy(), full_mask, (0, 0, w, h), "fallback_no_det"

    confs = boxes.conf.detach().cpu().numpy()
    best_idx = int(np.argmax(confs))
    xyxy = boxes.xyxy[best_idx].detach().cpu().numpy()
    x1, y1, x2, y2 = (int(round(v)) for v in xyxy[:4])
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))

    cx1, cy1, cx2, cy2 = _expand_bbox(x1, y1, x2, y2, w, h, pad_ratio)
    cropped_img = img_bgr[cy1:cy2, cx1:cx2].copy()
    cropped_mask = np.full(cropped_img.shape[:2], 255, dtype=np.uint8)
    return cropped_img, cropped_mask, (cx1, cy1, cx2, cy2), "ok"


def _draw_mask_contour(img_bgr: np.ndarray, body_mask: np.ndarray) -> np.ndarray:
    """Draw a thin green contour of body_mask onto img_bgr for visual crop inspection."""
    vis = img_bgr.copy()
    contours, _ = cv2.findContours(
        (body_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 2, cv2.LINE_AA)
    return vis


def _read_bgr_image(src_path: Path) -> np.ndarray:
    """Read an image file and normalize grayscale/BGRA inputs to 3-channel BGR."""
    img = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Could not read image: {src_path}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _init_worker() -> None:
    """Pin OpenCV to a single thread inside each worker process to avoid oversubscription."""
    cv2.setNumThreads(1)


def _build_manifest_row(
    identity: str,
    out_name: str,
    src_path: Path,
    src_w: int,
    src_h: int,
    bbox: tuple[int, int, int, int],
    crop_img: np.ndarray,
    crop_mask: np.ndarray,
    status: str,
) -> dict[str, str | int | float]:
    """Create one CSV manifest row for a cropped image."""
    cx1, cy1, cx2, cy2 = bbox
    crop_h, crop_w = crop_img.shape[:2]
    body_ratio = float(np.count_nonzero(crop_mask)) / float(max(1, crop_h * crop_w))
    return {
        "identity": identity,
        "filename": out_name,
        "src_path": str(src_path),
        "src_w": src_w,
        "src_h": src_h,
        "crop_x1": cx1,
        "crop_y1": cy1,
        "crop_x2": cx2,
        "crop_y2": cy2,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "body_ratio": f"{body_ratio:.4f}",
        "status": status,
    }


def _process_black_bg_task(
    task: tuple[str, Path, Path, Path, int, int, int, int, float, bool],
) -> tuple[str, dict[str, str | int | float], Path, Path, str]:
    """Worker entrypoint for black_bg cropping and PNG writing."""
    (
        identity,
        src_path,
        out_img_path,
        out_mask_path,
        black_thresh,
        open_kernel,
        close_kernel,
        erode_px,
        pad_ratio,
        clean_bg,
    ) = task
    img = _read_bgr_image(src_path)
    src_h, src_w = img.shape[:2]
    crop_img, crop_mask, bbox, status = segment_black_bg(
        img_bgr=img,
        black_thresh=black_thresh,
        open_kernel=open_kernel,
        close_kernel=close_kernel,
        erode_px=erode_px,
        pad_ratio=pad_ratio,
        clean_bg=clean_bg,
    )
    cv2.imwrite(str(out_img_path), crop_img)
    cv2.imwrite(str(out_mask_path), crop_mask)
    row = _build_manifest_row(
        identity=identity,
        out_name=out_img_path.name,
        src_path=src_path,
        src_w=src_w,
        src_h=src_h,
        bbox=bbox,
        crop_img=crop_img,
        crop_mask=crop_mask,
        status=status,
    )
    return identity, row, out_img_path, out_mask_path, status


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean background remnants and produce tight carapace crops + body masks."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id",
        help="Input dataset root (e.g., photo/re-id or photo/gallery).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "01_cropped",
        help="Output directory for cropped/, body_masks/, crop_manifest.csv, and previews/.",
    )
    parser.add_argument(
        "--mode",
        choices=["black_bg", "yolo"],
        default="black_bg",
        help="Cropping mode: black_bg for masked SOPTOM photos, yolo for enclosure gallery photos.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=REPO_ROOT / "artifacts" / "runs" / "yolov8n_tortoise_roi960" / "weights" / "best.pt",
        help="Path to trained Stage-1 YOLO weights (used when --mode yolo).",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument(
        "--black-thresh",
        type=int,
        default=15,
        help="Max-channel threshold separating foreground from near-black background.",
    )
    parser.add_argument(
        "--open-kernel",
        type=int,
        default=7,
        help="Morphological open kernel size (pixels) to remove isolated background specks.",
    )
    parser.add_argument(
        "--close-kernel",
        type=int,
        default=15,
        help="Morphological close kernel size (pixels) to seal edge notches.",
    )
    parser.add_argument(
        "--erode-px",
        type=int,
        default=0,
        help="Optional inward erosion (pixels) to trim thin background halos around the shell.",
    )
    parser.add_argument(
        "--pad-ratio",
        type=float,
        default=0.05,
        help="Padding ratio relative to max(bbox_w, bbox_h) around the cropped carapace.",
    )
    parser.add_argument(
        "--clean-bg",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Zero out pixels outside the cleaned body_mask in black_bg mode.",
    )
    parser.add_argument(
        "--preview-samples",
        type=int,
        default=3,
        help="Number of preview tiles per identity in crop_grid.jpg.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes for black_bg mode (1 disables multiprocessing).",
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    identities = discover_identities(args.input_dir)
    if not identities:
        raise RuntimeError(f"No images discovered under {args.input_dir}")

    yolo_model: object | None = None
    if args.mode == "yolo":
        cv2.setNumThreads(0)
        if not args.model.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {args.model}")
        from ultralytics import YOLO

        yolo_model = YOLO(str(args.model))

    cropped_root = args.out_dir / "cropped"
    masks_root = args.out_dir / "body_masks"
    previews_dir = args.out_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str | int | float]] = []
    preview_tiles: list[tuple[np.ndarray, str]] = []
    saved_by_id: dict[str, list[tuple[Path, Path, str]]] = {identity: [] for identity in identities}
    total_images = 0
    fallback_count = 0

    for identity in identities:
        (cropped_root / identity).mkdir(parents=True, exist_ok=True)
        (masks_root / identity).mkdir(parents=True, exist_ok=True)

    if args.mode == "black_bg":
        tasks: list[tuple[str, Path, Path, Path, int, int, int, int, float, bool]] = []
        for identity, paths in identities.items():
            id_crop_dir = cropped_root / identity
            id_mask_dir = masks_root / identity
            for src_path, stem in zip(paths, unique_output_stems(paths)):
                out_name = f"{stem}.png"
                tasks.append(
                    (
                        identity,
                        src_path,
                        id_crop_dir / out_name,
                        id_mask_dir / out_name,
                        args.black_thresh,
                        args.open_kernel,
                        args.close_kernel,
                        args.erode_px,
                        args.pad_ratio,
                        args.clean_bg,
                    )
                )

        workers = max(1, args.workers)
        if workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(
                max_workers=min(workers, len(tasks)),
                initializer=_init_worker,
            ) as executor:
                results = executor.map(_process_black_bg_task, tasks, chunksize=8)
                for identity, row, out_img_path, out_mask_path, status in results:
                    if status != "ok":
                        fallback_count += 1
                    manifest_rows.append(row)
                    saved_by_id[identity].append((out_img_path, out_mask_path, status))
                    total_images += 1
        else:
            for task in tasks:
                identity, row, out_img_path, out_mask_path, status = _process_black_bg_task(task)
                if status != "ok":
                    fallback_count += 1
                manifest_rows.append(row)
                saved_by_id[identity].append((out_img_path, out_mask_path, status))
                total_images += 1
    else:
        for identity, paths in identities.items():
            id_crop_dir = cropped_root / identity
            id_mask_dir = masks_root / identity
            for src_path, stem in zip(paths, unique_output_stems(paths)):
                img = _read_bgr_image(src_path)
                src_h, src_w = img.shape[:2]
                crop_img, crop_mask, bbox, status = segment_yolo(
                    img_bgr=img,
                    yolo_model=yolo_model,
                    conf=args.conf,
                    pad_ratio=args.pad_ratio,
                )
                if status != "ok":
                    fallback_count += 1

                out_name = f"{stem}.png"
                out_img_path = id_crop_dir / out_name
                out_mask_path = id_mask_dir / out_name
                cv2.imwrite(str(out_img_path), crop_img)
                cv2.imwrite(str(out_mask_path), crop_mask)

                manifest_rows.append(
                    _build_manifest_row(
                        identity=identity,
                        out_name=out_name,
                        src_path=src_path,
                        src_w=src_w,
                        src_h=src_h,
                        bbox=bbox,
                        crop_img=crop_img,
                        crop_mask=crop_mask,
                        status=status,
                    )
                )
                saved_by_id[identity].append((out_img_path, out_mask_path, status))
                total_images += 1

    for identity, id_saved in saved_by_id.items():
        for img_p, mask_p, status in select_evenly_spaced(id_saved, args.preview_samples):
            vis_img = cv2.imread(str(img_p))
            vis_mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
            annotated = _draw_mask_contour(vis_img, vis_mask) if vis_mask is not None else vis_img
            suffix = "" if status == "ok" else f" [{status}]"
            preview_tiles.append((annotated, f"{identity}: {img_p.stem}{suffix}"))

    manifest_path = args.out_dir / "crop_manifest.csv"
    fieldnames = [
        "identity",
        "filename",
        "src_path",
        "src_w",
        "src_h",
        "crop_x1",
        "crop_y1",
        "crop_x2",
        "crop_y2",
        "crop_w",
        "crop_h",
        "body_ratio",
        "status",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    preview_path = previews_dir / "crop_grid.jpg"
    grid = render_contact_sheet(preview_tiles, cols=max(1, min(args.preview_samples * 2, 6)))
    cv2.imwrite(str(preview_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])

    print(
        f"Cropped {total_images} images across {len(identities)} identities -> {args.out_dir}\n"
        f"  mode={args.mode}, fallbacks={fallback_count}\n"
        f"  manifest={manifest_path}\n"
        f"  preview={preview_path}"
    )


if __name__ == "__main__":
    main()
