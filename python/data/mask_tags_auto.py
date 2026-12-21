"""Automatically propose masks for artificial color marks (HSV) and metal tags (YOLOE)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

# Prevent OpenCV thread pool deadlocks when PyTorch/Ultralytics initializes.
cv2.setNumThreads(0)

try:
    from _reid_utils import (
        REPO_ROOT,
        discover_identities,
        overlay_mask_bgr,
        render_contact_sheet,
    )
except ImportError:
    from python.data._reid_utils import (
        REPO_ROOT,
        discover_identities,
        overlay_mask_bgr,
        render_contact_sheet,
    )


def _resolve_model_ref(model_ref: str) -> str:
    """Resolve model path against repo root or artifacts/models before Ultralytics lookup."""
    candidate = Path(model_ref)
    if candidate.is_file():
        return str(candidate)
    repo_candidate = REPO_ROOT / model_ref
    if repo_candidate.is_file():
        return str(repo_candidate)
    artifacts_candidate = REPO_ROOT / "artifacts" / "models" / candidate.name
    if artifacts_candidate.is_file():
        return str(artifacts_candidate)
    return model_ref


def _filter_components_by_area(mask: np.ndarray, min_area: float, max_area: float) -> np.ndarray:
    """Keep connected components whose pixel area lies within [min_area, max_area]."""
    binary = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = np.zeros_like(mask, dtype=np.uint8)
    for label_idx in range(1, num_labels):
        area = float(stats[label_idx, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            out[labels == label_idx] = 255
    return out


def _detect_color_marks(
    inside_body: np.ndarray,
    body_mask: np.ndarray,
    h_ch: np.ndarray,
    s_ch: np.ndarray,
    v_ch: np.ndarray,
    a_ch: np.ndarray,
    med_a: float,
    sat_min: int,
    val_min: int,
    natural_h_min: int,
    natural_h_max: int,
    green_sat_min: int,
    green_delta_a: float,
    min_area: float,
    max_area: float,
) -> np.ndarray:
    """Detect vivid unnatural paint hues and faded green paint relative to body LAB-a."""
    unnatural_hue = (h_ch < natural_h_min) | (h_ch > natural_h_max)
    vivid = inside_body & (s_ch >= sat_min) & (v_ch >= val_min) & unnatural_hue

    # Suppress cool/cyan-lit dark scute false positives unless saturation is very high.
    cool_cast = (h_ch >= natural_h_max) & (h_ch <= 105) & (s_ch < 160) & (a_ch > med_a - green_delta_a)
    vivid = vivid & (~cool_cast)

    green = (
        inside_body
        & (h_ch >= natural_h_max)
        & (h_ch <= 92)
        & (s_ch >= green_sat_min)
        & (v_ch >= max(val_min, 60))
        & (a_ch <= min(122.0, med_a - green_delta_a))
    )

    mask = (vivid | green).astype(np.uint8) * 255
    if not np.any(mask):
        return mask

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.bitwise_and(mask, body_mask)
    return _filter_components_by_area(mask, min_area=min_area, max_area=max_area)


def _detect_white_marks(
    inside_body: np.ndarray,
    body_mask: np.ndarray,
    s_ch: np.ndarray,
    v_ch: np.ndarray,
    l_ch: np.ndarray,
    med_l: float,
    white_sat_max: int,
    white_val_min: int,
    white_delta_l: float,
    white_local_bg_diff: float,
    min_area: float,
    max_area: float,
) -> np.ndarray:
    """Detect smooth, opaque white paint/glue/tags that stand out from local shell lightness."""
    l_blur = cv2.GaussianBlur(l_ch, (11, 11), 0)
    l2_blur = cv2.GaussianBlur(l_ch * l_ch, (11, 11), 0)
    local_std = np.sqrt(np.maximum(0.0, l2_blur - l_blur * l_blur))

    raw = (
        inside_body
        & (s_ch <= white_sat_max)
        & (v_ch >= white_val_min)
        & (l_ch >= max(float(white_val_min - 3), med_l + white_delta_l))
        & (local_std <= 12.0)
    )
    mask = raw.astype(np.uint8) * 255
    if not np.any(mask):
        return mask

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.bitwise_and(mask, body_mask)

    bg_ksize = max(51, (min(l_ch.shape[:2]) // 8) | 1)
    local_bg_l = cv2.GaussianBlur(l_ch, (bg_ksize, bg_ksize), 0)
    bg_diff = l_ch - local_bg_l

    binary = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = np.zeros_like(mask, dtype=np.uint8)
    for label_idx in range(1, num_labels):
        area = float(stats[label_idx, cv2.CC_STAT_AREA])
        if not (min_area <= area <= max_area):
            continue
        comp = labels == label_idx
        if float(np.mean(bg_diff[comp])) >= white_local_bg_diff:
            out[comp] = 255
    return out


def detect_hsv_marks(
    img_bgr: np.ndarray,
    body_mask: np.ndarray,
    sat_min: int,
    val_min: int,
    natural_h_min: int,
    natural_h_max: int,
    min_area: float,
    max_area: float,
    green_sat_min: int = 38,
    green_delta_a: float = 10.0,
    detect_white: bool = True,
    white_sat_max: int = 18,
    white_val_min: int = 218,
    white_delta_l: float = 60.0,
    white_local_bg_diff: float = 24.0,
) -> np.ndarray:
    """Detect unnatural paint/lacquer (including faded green and opaque white) inside body_mask."""
    inside_body = body_mask > 0
    if not np.any(inside_body):
        return np.zeros(img_bgr.shape[:2], dtype=np.uint8)

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch, a_ch, _ = cv2.split(lab)

    med_l = float(np.median(l_ch[inside_body]))
    med_a = float(np.median(a_ch[inside_body]))

    color_mask = _detect_color_marks(
        inside_body=inside_body,
        body_mask=body_mask,
        h_ch=h_ch,
        s_ch=s_ch,
        v_ch=v_ch,
        a_ch=a_ch,
        med_a=med_a,
        sat_min=sat_min,
        val_min=val_min,
        natural_h_min=natural_h_min,
        natural_h_max=natural_h_max,
        green_sat_min=green_sat_min,
        green_delta_a=green_delta_a,
        min_area=min_area,
        max_area=max_area,
    )

    if not detect_white:
        return color_mask

    white_mask = _detect_white_marks(
        inside_body=inside_body,
        body_mask=body_mask,
        s_ch=s_ch,
        v_ch=v_ch,
        l_ch=l_ch,
        med_l=med_l,
        white_sat_max=white_sat_max,
        white_val_min=white_val_min,
        white_delta_l=white_delta_l,
        white_local_bg_diff=white_local_bg_diff,
        min_area=min_area,
        max_area=max_area,
    )
    return cv2.bitwise_or(color_mask, white_mask)


def _extract_yoloe_instances(result: object, height: int, width: int) -> list[np.ndarray]:
    """Return one binary (H, W) uint8 mask per predicted YOLOE instance."""
    instances: list[np.ndarray] = []
    masks = getattr(result, "masks", None)
    if masks is not None:
        data = getattr(masks, "data", None)
        if data is not None and len(data) > 0 and tuple(data.shape[-2:]) == (height, width):
            arr = data.detach().cpu().numpy()
            for idx in range(arr.shape[0]):
                inst = (arr[idx] > 0.5).astype(np.uint8) * 255
                if np.any(inst):
                    instances.append(inst)
            if instances:
                return instances

        polys = getattr(masks, "xy", None)
        if polys:
            for poly in polys:
                inst = np.zeros((height, width), dtype=np.uint8)
                if poly is not None and len(poly) >= 3:
                    pts = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
                    cv2.fillPoly(inst, [pts], 255)
                if np.any(inst):
                    instances.append(inst)
            if instances:
                return instances

        if data is not None and len(data) > 0:
            arr = data.detach().cpu().numpy()
            for idx in range(arr.shape[0]):
                inst = (arr[idx] > 0.5).astype(np.uint8) * 255
                if inst.shape[:2] != (height, width):
                    inst = cv2.resize(inst, (width, height), interpolation=cv2.INTER_NEAREST)
                if np.any(inst):
                    instances.append(inst)
            return instances

    boxes = getattr(result, "boxes", None)
    if boxes is not None and getattr(boxes, "xyxy", None) is not None and len(boxes.xyxy) > 0:
        for box in boxes.xyxy.detach().cpu().numpy():
            x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            x2 = max(x1, min(x2, width))
            y2 = max(y1, min(y2, height))
            if x2 > x1 and y2 > y1:
                inst = np.zeros((height, width), dtype=np.uint8)
                inst[y1:y2, x1:x2] = 255
                instances.append(inst)
    return instances


def detect_yoloe_tags(
    img_bgr: np.ndarray,
    body_mask: np.ndarray,
    yoloe_model: object,
    conf: float,
    min_area: float,
    max_area: float,
) -> np.ndarray:
    """Run text-prompted YOLOE segmentation and keep instances within valid tag area bounds."""
    h, w = img_bgr.shape[:2]
    results = yoloe_model.predict(img_bgr, conf=conf, half=False, verbose=False)
    merged = np.zeros((h, w), dtype=np.uint8)
    if not results:
        return merged

    for inst in _extract_yoloe_instances(results[0], height=h, width=w):
        clipped = cv2.bitwise_and(inst, body_mask)
        area = float(np.count_nonzero(clipped))
        if min_area <= area <= max_area:
            merged = cv2.bitwise_or(merged, clipped)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Propose tag and paint masks automatically via HSV + text-prompted YOLOE."
    )
    parser.add_argument(
        "--cropped-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "02_dedup" / "cropped",
        help="Directory containing deduplicated cropped tortoise images.",
    )
    parser.add_argument(
        "--body-masks-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "02_dedup" / "body_masks",
        help="Directory containing matching body masks (fallback thresholding used if absent).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "03_masks_auto",
        help="Output root for HSV, YOLOE, merged masks, and visual previews.",
    )
    parser.add_argument(
        "--hsv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable HSV unnatural-hue detection branch.",
    )
    parser.add_argument(
        "--yoloe",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable text-prompted YOLOE segmentation branch.",
    )
    parser.add_argument(
        "--yoloe-model",
        type=str,
        default="yoloe-11l-seg.pt",
        help="YOLOE segmentation checkpoint name or path.",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=["metal tag", "number plate", "paint mark", "colored sticker", "label"],
        help="Text prompts passed to YOLOE open-vocabulary segmentation.",
    )
    parser.add_argument("--conf", type=float, default=0.15, help="YOLOE confidence threshold.")
    parser.add_argument(
        "--min-area-ratio",
        type=float,
        default=0.0005,
        help="Minimum candidate area as fraction of body_mask area.",
    )
    parser.add_argument(
        "--max-area-ratio",
        type=float,
        default=0.25,
        help="Maximum candidate area as fraction of body_mask area (rejects whole shell).",
    )
    parser.add_argument("--hsv-sat-min", type=int, default=95, help="Min HSV saturation [0..255].")
    parser.add_argument("--hsv-val-min", type=int, default=55, help="Min HSV value [0..255].")
    parser.add_argument(
        "--hsv-natural-h-min",
        type=int,
        default=10,
        help="Lower bound of natural Hermann's yellow-brown hue [0..179].",
    )
    parser.add_argument(
        "--hsv-natural-h-max",
        type=int,
        default=38,
        help="Upper bound of natural Hermann's yellow-brown hue [0..179].",
    )
    parser.add_argument(
        "--hsv-green-sat-min",
        type=int,
        default=38,
        help="Min HSV saturation for green paint branch [0..255].",
    )
    parser.add_argument(
        "--hsv-green-delta-a",
        type=float,
        default=10.0,
        help="Required LAB-a drop below body median for faded green paint.",
    )
    parser.add_argument(
        "--white",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable opaque white paint/glue detection branch inside HSV detector.",
    )
    parser.add_argument(
        "--hsv-white-sat-max",
        type=int,
        default=18,
        help="Max HSV saturation for opaque white paint/glue [0..255].",
    )
    parser.add_argument(
        "--hsv-white-val-min",
        type=int,
        default=218,
        help="Min HSV value for opaque white paint/glue [0..255].",
    )
    parser.add_argument(
        "--hsv-white-delta-l",
        type=float,
        default=60.0,
        help="Required LAB-L elevation above body median for white paint/glue.",
    )
    parser.add_argument(
        "--hsv-white-bg-diff",
        type=float,
        default=24.0,
        help="Required mean LAB-L contrast above local background for white components.",
    )
    args = parser.parse_args()

    if not args.cropped_dir.is_dir():
        raise FileNotFoundError(f"Cropped directory not found: {args.cropped_dir}")
    if not args.hsv and not args.yoloe:
        raise ValueError("At least one of --hsv or --yoloe must be enabled.")

    identities = discover_identities(args.cropped_dir)
    if not identities:
        raise RuntimeError(f"No images discovered under {args.cropped_dir}")

    yoloe_model = None
    if args.yoloe:
        from ultralytics import YOLOE

        model_ref = _resolve_model_ref(args.yoloe_model)
        yoloe_model = YOLOE(model_ref)
        yoloe_model.set_classes(args.prompts, yoloe_model.get_text_pe(args.prompts))

    hsv_root = args.out_dir / "tag_masks_hsv"
    yoloe_root = args.out_dir / "tag_masks_yoloe"
    merged_root = args.out_dir / "tag_masks_merged"
    previews_dir = args.out_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    has_body_masks = args.body_masks_dir is not None and args.body_masks_dir.is_dir()
    summary_rows: list[dict[str, str | int]] = []
    total_images = 0
    total_flagged = 0

    for identity, paths in identities.items():
        (hsv_root / identity).mkdir(parents=True, exist_ok=True)
        (yoloe_root / identity).mkdir(parents=True, exist_ok=True)
        (merged_root / identity).mkdir(parents=True, exist_ok=True)

        preview_tiles: list[tuple[np.ndarray, str]] = []
        id_flagged = 0

        for path in paths:
            img = cv2.imread(str(path))
            if img is None:
                raise RuntimeError(f"Could not read image: {path}")
            h, w = img.shape[:2]

            body_mask = None
            if has_body_masks:
                bm_path = args.body_masks_dir / identity / f"{path.stem}.png"
                if bm_path.is_file():
                    body_mask = cv2.imread(str(bm_path), cv2.IMREAD_GRAYSCALE)
            if body_mask is None or body_mask.shape[:2] != (h, w):
                body_mask = (np.max(img, axis=2) > 15).astype(np.uint8) * 255

            body_area = max(1.0, float(np.count_nonzero(body_mask)))
            min_area = max(9.0, args.min_area_ratio * body_area)
            max_area = max(min_area, args.max_area_ratio * body_area)

            if args.hsv:
                hsv_mask = detect_hsv_marks(
                    img_bgr=img,
                    body_mask=body_mask,
                    sat_min=args.hsv_sat_min,
                    val_min=args.hsv_val_min,
                    natural_h_min=args.hsv_natural_h_min,
                    natural_h_max=args.hsv_natural_h_max,
                    min_area=min_area,
                    max_area=max_area,
                    green_sat_min=args.hsv_green_sat_min,
                    green_delta_a=args.hsv_green_delta_a,
                    detect_white=args.white,
                    white_sat_max=args.hsv_white_sat_max,
                    white_val_min=args.hsv_white_val_min,
                    white_delta_l=args.hsv_white_delta_l,
                    white_local_bg_diff=args.hsv_white_bg_diff,
                )
            else:
                hsv_mask = np.zeros((h, w), dtype=np.uint8)

            if args.yoloe and yoloe_model is not None:
                yoloe_mask = detect_yoloe_tags(
                    img_bgr=img,
                    body_mask=body_mask,
                    yoloe_model=yoloe_model,
                    conf=args.conf,
                    min_area=min_area,
                    max_area=max_area,
                )
            else:
                yoloe_mask = np.zeros((h, w), dtype=np.uint8)

            merged_mask = cv2.bitwise_or(hsv_mask, yoloe_mask)
            out_name = f"{path.stem}.png"
            cv2.imwrite(str(hsv_root / identity / out_name), hsv_mask)
            cv2.imwrite(str(yoloe_root / identity / out_name), yoloe_mask)
            cv2.imwrite(str(merged_root / identity / out_name), merged_mask)

            hsv_px = int(np.count_nonzero(hsv_mask))
            yoloe_px = int(np.count_nonzero(yoloe_mask))
            merged_px = int(np.count_nonzero(merged_mask))
            cov_pct = 100.0 * merged_px / body_area

            sources: list[str] = []
            if hsv_px > 0:
                sources.append("HSV")
            if yoloe_px > 0:
                sources.append("YOLOE")
            tag_label = "+".join(sources) if sources else "clean"

            if merged_px > 0:
                id_flagged += 1
                total_flagged += 1
            total_images += 1

            summary_rows.append(
                {
                    "identity": identity,
                    "filename": out_name,
                    "source_flags": tag_label,
                    "hsv_px": hsv_px,
                    "yoloe_px": yoloe_px,
                    "merged_px": merged_px,
                    "body_cov_pct": f"{cov_pct:.2f}",
                }
            )

            vis = overlay_mask_bgr(img, merged_mask, draw_bboxes=True)
            caption = f"{path.stem} [{tag_label} {cov_pct:.1f}%]"
            preview_tiles.append((vis, caption))

        grid = render_contact_sheet(preview_tiles, cols=5, tile_size=(224, 224))
        cv2.imwrite(str(previews_dir / f"{identity}_auto_grid.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"  {identity}: flagged {id_flagged} / {len(paths)} frames")

    summary_path = args.out_dir / "auto_summary.csv"
    fieldnames = [
        "identity",
        "filename",
        "source_flags",
        "hsv_px",
        "yoloe_px",
        "merged_px",
        "body_cov_pct",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(
        f"Auto tag masking complete: flagged {total_flagged} / {total_images} frames -> {args.out_dir}\n"
        f"  merged_masks={merged_root}\n"
        f"  previews={previews_dir}\n"
        f"  summary={summary_path}"
    )


if __name__ == "__main__":
    main()
