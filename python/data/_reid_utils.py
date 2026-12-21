"""Shared helper utilities for Stage-2 Re-ID photo preparation scripts."""

from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path
from typing import TypeVar

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Neutral fill color close to ImageNet mean (RGB: 124, 116, 104 -> BGR: 104, 116, 124).
NEUTRAL_FILL_RGB = (124, 116, 104)
NEUTRAL_FILL_BGR = (104, 116, 124)

_DIGIT_RE = re.compile(r"(\d+)")
T = TypeVar("T")


def resolve_model_ref(model_ref: str) -> str:
    """Resolve model checkpoint path from cwd, python/data, repo root, or artifacts/models."""
    candidate = Path(model_ref)
    if candidate.is_file():
        return str(candidate)
    script_dir_candidate = Path(__file__).resolve().parent / candidate.name
    if script_dir_candidate.is_file():
        return str(script_dir_candidate)
    repo_candidate = REPO_ROOT / model_ref
    if repo_candidate.is_file():
        return str(repo_candidate)
    artifacts_candidate = REPO_ROOT / "artifacts" / "models" / candidate.name
    if artifacts_candidate.is_file():
        return str(artifacts_candidate)
    return model_ref


def natural_sort_key(path: Path | str) -> list[int | str]:
    """Return a natural sort key splitting on digit runs (e.g., img_2 < img_10)."""
    text = path.as_posix().lower() if isinstance(path, Path) else str(path).lower()
    parts = _DIGIT_RE.split(text)
    key: list[int | str] = []
    for part in parts:
        if not part:
            continue
        key.append(int(part) if part.isdigit() else part)
    return key


def _is_hidden_or_cache(path: Path, root: Path) -> bool:
    """Return True if any path component relative to root is hidden or __pycache__."""
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        rel_parts = path.parts
    return any(p.startswith(".") or p == "__pycache__" for p in rel_parts)


def _list_images_recursive(directory: Path) -> list[Path]:
    """Return all non-hidden image files recursively under directory, naturally sorted."""
    images = [
        p
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not _is_hidden_or_cache(p, directory)
    ]
    return sorted(images, key=natural_sort_key)


def _list_direct_images(directory: Path) -> list[Path]:
    """Return non-hidden image files directly inside directory, naturally sorted."""
    images = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")
    ]
    return sorted(images, key=natural_sort_key)


def _non_hidden_subdirs(directory: Path) -> list[Path]:
    """Return non-hidden immediate subdirectories sorted naturally."""
    dirs = [
        d
        for d in directory.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name != "__pycache__"
    ]
    return sorted(dirs, key=natural_sort_key)


def discover_identities(root_dir: Path) -> dict[str, list[Path]]:
    """Discover {identity: [image_paths]} under root_dir, handling wrapper/category/nested/flat layouts."""
    if not root_dir.is_dir():
        return {}

    identities: dict[str, list[Path]] = {}

    def _walk(directory: Path) -> None:
        direct_imgs = _list_direct_images(directory)
        subdirs = _non_hidden_subdirs(directory)

        if direct_imgs and directory != root_dir:
            imgs = _list_images_recursive(directory)
            if imgs:
                identities[directory.name] = imgs
            return

        if not subdirs:
            if direct_imgs:
                identities[directory.name] = direct_imgs
            return

        for sub in subdirs:
            _walk(sub)

        if not identities and direct_imgs:
            identities[directory.name] = direct_imgs

    _walk(root_dir)
    return dict(sorted(identities.items(), key=lambda kv: natural_sort_key(kv[0])))


def unique_output_stems(paths: list[Path], identity_root: Path | None = None) -> list[str]:
    """Return unique filename stems for paths, disambiguating nested subfolder collisions."""
    raw_stems = [p.stem for p in paths]
    if len(set(raw_stems)) == len(raw_stems):
        return raw_stems

    stems: list[str] = []
    seen: dict[str, int] = {}
    for path in paths:
        if identity_root is not None:
            try:
                rel = path.relative_to(identity_root).with_suffix("")
                candidate = "__".join(rel.parts)
            except ValueError:
                candidate = f"{path.parent.name}__{path.stem}"
        else:
            candidate = f"{path.parent.name}__{path.stem}"

        count = seen.get(candidate, 0)
        seen[candidate] = count + 1
        stems.append(candidate if count == 0 else f"{candidate}_{count}")
    return stems


def select_evenly_spaced(items: list[T], k: int) -> list[T]:
    """Return up to k evenly spaced items from a sequence (preserving first and last)."""
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)
    if k == 1:
        return [items[0]]
    indices = sorted({round(i * (len(items) - 1) / (k - 1)) for i in range(k)})
    return [items[i] for i in indices]


def _clean_exif_str(val: object) -> str | None:
    """Convert raw EXIF tag value to a stripped string or None."""
    if val is None:
        return None
    if isinstance(val, bytes):
        text = val.decode("utf-8", errors="ignore")
    else:
        text = str(val)
    text = text.replace("\x00", "").strip()
    return text or None


def read_exif_timestamp(image_path: Path) -> str | None:
    """Read EXIF DateTimeOriginal/DateTimeDigitized/DateTime (+SubSec) if present."""
    try:
        with Image.open(image_path) as img:
            exif = img.getexif()
            if not exif:
                return None

            exif_ifd = exif.get_ifd(0x8769)
            dt_str: str | None = None
            subsec: str | None = None

            if exif_ifd:
                dt_str = _clean_exif_str(exif_ifd.get(36867)) or _clean_exif_str(exif_ifd.get(36868))
                if 36867 in exif_ifd:
                    subsec = _clean_exif_str(exif_ifd.get(37521))
                elif 36868 in exif_ifd:
                    subsec = _clean_exif_str(exif_ifd.get(37522))

            if not dt_str:
                dt_str = _clean_exif_str(exif.get(36867)) or _clean_exif_str(exif.get(306))
                if not subsec and 37520 in exif:
                    subsec = _clean_exif_str(exif.get(37520))

            if not dt_str:
                return None
            if subsec and subsec.isdigit():
                return f"{dt_str}.{subsec}"
            return dt_str
    except Exception:
        return None


def parse_exif_seconds(ts: str | None) -> float | None:
    """Parse 'YYYY:MM:DD HH:MM:SS[.fff]' into POSIX seconds, or None if invalid."""
    if not ts:
        return None
    try:
        base, *frac_parts = ts.strip().split(".", 1)
        dt = datetime.strptime(base, "%Y:%m:%d %H:%M:%S")
        sec = dt.timestamp()
        if frac_parts and frac_parts[0].isdigit():
            frac = float(f"0.{frac_parts[0]}")
            sec += frac
        return sec
    except Exception:
        return None


def render_contact_sheet(
    tiles: list[tuple[np.ndarray, str]],
    cols: int = 5,
    tile_size: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Assemble labeled BGR images into a letterboxed contact sheet grid."""
    tile_w, tile_h = tile_size
    caption_h = 26
    cell_h = tile_h + caption_h

    if not tiles:
        canvas = np.full((120, 420, 3), 32, dtype=np.uint8)
        cv2.putText(
            canvas,
            "No images to preview",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 200),
            2,
            cv2.LINE_AA,
        )
        return canvas

    cols = max(1, min(cols, len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    canvas = np.full((rows * cell_h, cols * tile_w, 3), 24, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.43
    thickness = 1
    max_chars = max(10, (tile_w - 12) // 8)

    for idx, (img, caption) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        x0 = c * tile_w
        y0 = r * cell_h

        cell_img = np.full((tile_h, tile_w, 3), 32, dtype=np.uint8)
        if img is not None and img.size > 0:
            src = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            ih, iw = src.shape[:2]
            scale = min(tile_w / iw, tile_h / ih)
            nw = max(1, int(round(iw * scale)))
            nh = max(1, int(round(ih * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            resized = cv2.resize(src, (nw, nh), interpolation=interp)
            ox = (tile_w - nw) // 2
            oy = (tile_h - nh) // 2
            cell_img[oy : oy + nh, ox : ox + nw] = resized

        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = cell_img
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w - 1, y0 + cell_h - 1), (55, 55, 55), 1)

        label = caption if len(caption) <= max_chars else caption[: max_chars - 3] + "..."
        cv2.putText(
            canvas,
            label,
            (x0 + 6, y0 + tile_h + 18),
            font,
            font_scale,
            (230, 230, 230),
            thickness,
            cv2.LINE_AA,
        )

    return canvas


def compute_mask_bboxes(
    mask: np.ndarray,
    pad_px: int = 4,
    min_area: int = 16,
) -> list[tuple[int, int, int, int]]:
    """Return padded (x1, y1, x2, y2) bounding boxes for connected mask components."""
    if mask is None or mask.size == 0:
        return []
    h, w = mask.shape[:2]
    binary = (mask > 0).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    bboxes: list[tuple[int, int, int, int]] = []
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        bw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        x1 = max(0, x - pad_px)
        y1 = max(0, y - pad_px)
        x2 = min(w, x + bw + pad_px)
        y2 = min(h, y + bh + pad_px)
        if x2 > x1 and y2 > y1:
            bboxes.append((x1, y1, x2, y2))
    return bboxes


def overlay_mask_bgr(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    color_bgr: tuple[int, int, int] = (0, 0, 255),
    alpha: float = 0.45,
    draw_bboxes: bool = False,
    bbox_pad: int = 4,
    min_area: int = 16,
) -> np.ndarray:
    """Blend mask overlay and optional green component bounding boxes onto image_bgr."""
    vis = image_bgr.copy()
    if mask is not None and mask.size > 0:
        active = mask > 0
        if np.any(active):
            overlay_color = np.array(color_bgr, dtype=np.float32)
            blended = vis[active].astype(np.float32) * (1.0 - alpha) + overlay_color * alpha
            vis[active] = np.clip(blended, 0, 255).astype(np.uint8)

            contours, _ = cv2.findContours(
                active.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(vis, contours, -1, color_bgr, 1, cv2.LINE_AA)

        if draw_bboxes:
            for x1, y1, x2, y2 in compute_mask_bboxes(mask, pad_px=bbox_pad, min_area=min_area):
                cv2.rectangle(vis, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), (0, 255, 0), 2)
    return vis


def apply_bbox_mask(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    fill_bgr: tuple[int, int, int] = NEUTRAL_FILL_BGR,
    pad_px: int = 4,
    min_area: int = 16,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Fill rectangular bounding boxes of mask components with a uniform neutral color."""
    sanitized = image_bgr.copy()
    bboxes = compute_mask_bboxes(mask, pad_px=pad_px, min_area=min_area)
    for x1, y1, x2, y2 in bboxes:
        sanitized[y1:y2, x1:x2] = fill_bgr
    return sanitized, bboxes


def rasterize_ultralytics_result_mask(result: object, height: int, width: int) -> np.ndarray:
    """Convert an Ultralytics segmentation/detection Result into a binary (H, W) uint8 mask."""
    combined = np.zeros((height, width), dtype=np.uint8)
    masks = getattr(result, "masks", None)
    if masks is not None:
        data = getattr(masks, "data", None)
        if data is not None and len(data) > 0 and tuple(data.shape[-2:]) == (height, width):
            merged = (data.detach().cpu().numpy() > 0.5).any(axis=0).astype(np.uint8) * 255
            return merged

        polys = getattr(masks, "xy", None)
        if polys:
            for poly in polys:
                if poly is not None and len(poly) >= 3:
                    pts = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
                    cv2.fillPoly(combined, [pts], 255)
            if np.any(combined):
                return combined

        if data is not None and len(data) > 0:
            merged = (data.detach().cpu().numpy() > 0.5).any(axis=0).astype(np.uint8) * 255
            if merged.shape[:2] != (height, width):
                merged = cv2.resize(merged, (width, height), interpolation=cv2.INTER_NEAREST)
            return merged

    boxes = getattr(result, "boxes", None)
    if boxes is not None and getattr(boxes, "xyxy", None) is not None and len(boxes.xyxy) > 0:
        for box in boxes.xyxy.detach().cpu().numpy():
            x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))
            if x2 > x1 and y2 > y1:
                combined[y1:y2, x1:x2] = 255
    return combined
