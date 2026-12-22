"""Generate YOLOv8n + SAM2.1 body masks for selected gallery photos and render a visual check sheet.

Uses the same detection/segmentation logic as `_detect_and_segment_tortoise()` in `prepare_gallery.py`:
- Runs YOLOv8n to find the best bounding box in each image under `photo/gallery/<identity>/selected/`.
- If YOLOv8n finds no detection on a tight crop, passes the full image frame `[0, 0, w, h]` to SAM2.1.
- Saves binary PNG masks (255 = tortoise, 0 = background) to `photo/gallery/<identity>/body_masks/<stem>.png`.
- Skips photos whose mask already exists with matching resolution (unless `--overwrite` is passed).
- Renders a contact sheet with green mask contours over every processed (or all selected) photo.
"""

from __future__ import annotations

import argparse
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
        resolve_model_ref,
    )
except ImportError:
    from python.data._reid_utils import (
        IMAGE_EXTS,
        REPO_ROOT,
        natural_sort_key,
        render_contact_sheet,
        resolve_model_ref,
    )


def _segment_with_bbox_or_full(
    img_bgr: np.ndarray,
    yolo_model: object,
    sam_model: object,
    imgsz: int,
    min_det_conf: float,
    max_sam_side: int = 1280,
) -> tuple[np.ndarray | None, tuple[int, int, int, int], float, str]:
    """Detect best tortoise bbox with YOLOv8n (or fall back to full frame) and segment with SAM2.1."""
    h, w = img_bgr.shape[:2]
    det_results = yolo_model.predict(img_bgr, conf=min_det_conf, imgsz=imgsz, verbose=False)
    boxes = det_results[0].boxes if det_results else None

    if boxes is not None and len(boxes) > 0:
        confs = boxes.conf.detach().cpu().numpy()
        best_idx = int(np.argmax(confs))
        best_conf = float(confs[best_idx])
        xyxy = boxes.xyxy[best_idx].detach().cpu().numpy()
        x1, y1, x2, y2 = (int(round(v)) for v in xyxy[:4])
        x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
        x2, y2 = max(x1 + 1, min(x2, w)), max(y1 + 1, min(y2, h))
        source = "yolo"
    else:
        # Fallback for tight crops where YOLOv8n may miss the tortoise: pass full frame to SAM2.1.
        x1, y1, x2, y2 = 0, 0, w, h
        best_conf = 0.0
        source = "full_frame"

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

    # Keep largest connected component and fill internal holes (same as prepare_gallery.py).
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((mask_bin > 0).astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return None, (x1, y1, x2, y2), best_conf, source
    largest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    clean = np.where(labels == largest, np.uint8(255), np.uint8(0))
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        filled = np.zeros_like(clean)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        clean = filled
    return clean, (x1, y1, x2, y2), best_conf, source


def _render_contour_tile(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Draw green mask contour and subtle tint over img_bgr for visual QA."""
    vis = img_bgr.copy()
    active = mask > 0
    if np.any(active):
        tint = np.array([0, 200, 0], dtype=np.float32)
        vis[active] = np.clip(vis[active].astype(np.float32) * 0.82 + tint * 0.18, 0, 255).astype(np.uint8)
        thickness = max(2, int(round(max(img_bgr.shape[:2]) / 320.0)))
        contours, _ = cv2.findContours(active.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 0), thickness, cv2.LINE_AA)
    return vis


def _list_selected_images(selected_dir: Path) -> list[Path]:
    if not selected_dir.is_dir():
        return []
    return sorted(
        (p for p in selected_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")),
        key=natural_sort_key,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-generate YOLOv8n + SAM2.1 body masks for selected gallery photos."
    )
    parser.add_argument("--gallery-root", type=Path, default=REPO_ROOT / "photo" / "gallery")
    parser.add_argument(
        "--identities",
        nargs="+",
        default=["tortoise_A", "tortoise_B"],
        help="Identity subdirectories under --gallery-root.",
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default="artifacts/runs/yolov8n_tortoise/weights/best.pt",
        help="Close-up tortoise YOLOv8n detector checkpoint.",
    )
    parser.add_argument("--sam-model", type=str, default="sam2.1_t.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.05, help="Min YOLOv8n conf before falling back to full frame.")
    parser.add_argument("--max-sam-side", type=int, default=1280)
    parser.add_argument("--overwrite", action="store_true", help="Regenerate masks even if they already exist.")
    parser.add_argument(
        "--sheet-out",
        type=Path,
        default=None,
        help="Contact sheet path (default: <gallery-root>/selected_masks_sheet.jpg).",
    )
    parser.add_argument(
        "--sheet-only-new",
        action="store_true",
        help="Include only newly generated/regenerated masks in the contact sheet.",
    )
    parser.add_argument("--cols", type=int, default=5)
    args = parser.parse_args()

    sheet_out = args.sheet_out or (args.gallery_root / "selected_masks_sheet.jpg")

    to_process: list[tuple[str, Path, Path, str]] = []
    all_items: list[tuple[str, Path, Path]] = []

    for ident in args.identities:
        sel_dir = args.gallery_root / ident / "selected"
        masks_dir = args.gallery_root / ident / "body_masks"
        images = _list_selected_images(sel_dir)
        if not images:
            print(f"[WARN] No images found in {sel_dir}")
            continue
        masks_dir.mkdir(parents=True, exist_ok=True)
        for img_path in images:
            mask_path = masks_dir / f"{img_path.stem}.png"
            all_items.append((ident, img_path, mask_path))
            if args.overwrite or not mask_path.is_file():
                reason = "overwrite" if mask_path.is_file() else "missing"
                to_process.append((ident, img_path, mask_path, reason))
            else:
                img_hdr = cv2.imread(str(img_path))
                msk_hdr = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if img_hdr is None:
                    print(f"[WARN] Could not read image: {img_path}")
                elif msk_hdr is None or msk_hdr.shape[:2] != img_hdr.shape[:2]:
                    to_process.append((ident, img_path, mask_path, "shape_mismatch"))

    print(f"Total selected images: {len(all_items)} | To generate: {len(to_process)}")

    generated_keys: set[tuple[str, str]] = set()
    meta_by_key: dict[tuple[str, str], str] = {}

    if to_process:
        from ultralytics import SAM, YOLO

        yolo_ref = resolve_model_ref(args.yolo_model)
        sam_ref = resolve_model_ref(args.sam_model)
        print(f"Loading YOLOv8n: {yolo_ref}")
        print(f"Loading SAM2.1:  {sam_ref}")
        yolo_model = YOLO(yolo_ref)
        sam_model = SAM(sam_ref)

        for idx, (ident, img_path, mask_path, reason) in enumerate(to_process, start=1):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[{idx}/{len(to_process)}] SKIP unreadable: {img_path}")
                continue
            h, w = img.shape[:2]
            mask, bbox, conf, source = _segment_with_bbox_or_full(
                img,
                yolo_model=yolo_model,
                sam_model=sam_model,
                imgsz=args.imgsz,
                min_det_conf=args.conf,
                max_sam_side=args.max_sam_side,
            )
            if mask is None:
                print(f"[{idx}/{len(to_process)}] FAILED empty mask: {ident}/{img_path.name}")
                continue
            ok = cv2.imwrite(str(mask_path), mask)
            if not ok:
                raise RuntimeError(f"Failed to write mask: {mask_path}")
            area_pct = 100.0 * float(np.count_nonzero(mask > 0)) / float(h * w)
            tag = f"{source} c={conf:.2f}" if source == "yolo" else "FULL"
            meta_by_key[(ident, img_path.stem)] = tag
            generated_keys.add((ident, img_path.stem))
            print(
                f"[{idx}/{len(to_process)}] {ident}/{img_path.name} -> {mask_path.name} "
                f"({reason}, {tag}, area={area_pct:.1f}%, bbox={bbox})"
            )
    else:
        print("All selected images already have matching body masks. Rendering contact sheet only.")

    tiles: list[tuple[np.ndarray, str]] = []
    for ident, img_path, mask_path in all_items:
        key = (ident, img_path.stem)
        if args.sheet_only_new and key not in generated_keys:
            continue
        if not mask_path.is_file():
            continue
        img = cv2.imread(str(img_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        if mask.shape[:2] != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        vis = _render_contour_tile(img, mask)
        short_id = ident.replace("tortoise_", "")
        extra = f" [{meta_by_key[key]}]" if key in meta_by_key else " [existing]"
        tiles.append((vis, f"{short_id}:{img_path.stem}{extra}"))

    sheet = render_contact_sheet(tiles, cols=args.cols, tile_size=(300, 260))
    sheet_out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(sheet_out), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"Contact sheet saved ({len(tiles)} tiles): {sheet_out}")


if __name__ == "__main__":
    main()
