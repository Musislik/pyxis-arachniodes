"""Review/edit tag masks and apply neutral-gray rectangular bounding-box masking."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    from _reid_utils import (
        NEUTRAL_FILL_BGR,
        REPO_ROOT,
        apply_bbox_mask,
        discover_identities,
        overlay_mask_bgr,
        render_contact_sheet,
    )
except ImportError:
    from python.data._reid_utils import (
        NEUTRAL_FILL_BGR,
        REPO_ROOT,
        apply_bbox_mask,
        discover_identities,
        overlay_mask_bgr,
        render_contact_sheet,
    )


@dataclass
class FrameItem:
    """Single frame record paired with its mutable tag mask."""

    identity: str
    img_path: Path
    mask: np.ndarray
    height: int
    width: int
    dirty: bool = False


def _mask_rel_key(item: FrameItem) -> str:
    """Return stable relative key '<identity>/<stem>.png' for progress tracking."""
    return f"{item.identity}/{item.img_path.stem}.png"


def _save_mask_atomic(path: Path, mask: np.ndarray) -> None:
    """Atomically save a binary PNG mask without losing existing data on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", mask)
    if not ok:
        raise RuntimeError(f"Failed to encode mask PNG: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".png.tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(buf.tobytes())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_review_progress(progress_path: Path) -> dict[str, object]:
    """Load interactive review progress JSON, returning empty defaults if missing/corrupt."""
    if not progress_path.is_file():
        return {"last_frame": None, "reviewed": []}
    try:
        data = json.loads(progress_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"last_frame": None, "reviewed": []}


def _save_review_progress(
    progress_path: Path,
    last_frame: str | None,
    reviewed: set[str],
) -> None:
    """Atomically persist interactive review progress JSON."""
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "last_frame": last_frame,
        "reviewed": sorted(reviewed),
    }
    fd, tmp_name = tempfile.mkstemp(prefix=".review_progress_", suffix=".tmp", dir=progress_path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        os.replace(tmp_path, progress_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_mask_from_dir(
    masks_dir: Path | None,
    identity: str,
    img_path: Path,
    height: int,
    width: int,
) -> np.ndarray | None:
    """Load matching binary tag mask from masks_dir, or return None if not found."""
    if masks_dir is not None and masks_dir.is_dir():
        for candidate in (
            masks_dir / identity / f"{img_path.stem}.png",
            masks_dir / identity / img_path.name,
        ):
            if candidate.is_file():
                loaded = cv2.imread(str(candidate), cv2.IMREAD_GRAYSCALE)
                if loaded is not None:
                    if loaded.shape[:2] != (height, width):
                        loaded = cv2.resize(loaded, (width, height), interpolation=cv2.INTER_NEAREST)
                    return (loaded > 0).astype(np.uint8) * 255
    return None


def _load_tag_mask(
    tag_masks_dir: Path | None,
    identity: str,
    img_path: Path,
    height: int,
    width: int,
) -> np.ndarray:
    """Load matching binary tag mask or return an all-zero mask if missing."""
    loaded = _load_mask_from_dir(tag_masks_dir, identity, img_path, height=height, width=width)
    if loaded is not None:
        return loaded
    return np.zeros((height, width), dtype=np.uint8)


def _render_pair_canvas(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    bbox_pad: int,
    min_area: int,
    max_half_w: int = 620,
    max_h: int = 760,
) -> tuple[np.ndarray, float, int]:
    """Render side-by-side (left: overlay+bbox, right: sanitized) and return (canvas, scale, panel_w)."""
    left = overlay_mask_bgr(
        img_bgr,
        mask,
        draw_bboxes=True,
        bbox_pad=bbox_pad,
        min_area=min_area,
    )
    right, _ = apply_bbox_mask(
        img_bgr,
        mask,
        fill_bgr=NEUTRAL_FILL_BGR,
        pad_px=bbox_pad,
        min_area=min_area,
    )

    h, w = img_bgr.shape[:2]
    scale = min(max_half_w / max(1, w), max_h / max(1, h), 2.5)
    disp_w = max(1, int(round(w * scale)))
    disp_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    left_disp = cv2.resize(left, (disp_w, disp_h), interpolation=interp)
    right_disp = cv2.resize(right, (disp_w, disp_h), interpolation=interp)

    sep = np.full((disp_h, 4, 3), 80, dtype=np.uint8)
    pair = np.hstack((left_disp, sep, right_disp))
    return pair, scale, disp_w


def _find_cluster_at(
    mask: np.ndarray,
    x: int,
    y: int,
    bbox_pad: int,
    min_area: int,
) -> tuple[np.ndarray, int] | None:
    """Locate the connected mask component at (x, y), preferring an exact pixel hit."""
    if mask is None or mask.size == 0:
        return None
    h, w = mask.shape[:2]
    if x < 0 or y < 0 or x >= w or y >= h:
        return None
    binary = (mask > 0).astype(np.uint8)
    if not np.any(binary):
        return None

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    hit_label = int(labels[y, x])
    if hit_label > 0:
        return labels, hit_label

    best_label = 0
    best_box_area: int | None = None
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bx = int(stats[label_idx, cv2.CC_STAT_LEFT])
        by = int(stats[label_idx, cv2.CC_STAT_TOP])
        bw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        x1 = max(0, bx - bbox_pad)
        y1 = max(0, by - bbox_pad)
        x2 = min(w, bx + bw + bbox_pad)
        y2 = min(h, by + bh + bbox_pad)
        if x1 <= x < x2 and y1 <= y < y2:
            box_area = (x2 - x1) * (y2 - y1)
            if best_box_area is None or box_area < best_box_area:
                best_box_area = box_area
                best_label = label_idx

    if best_label > 0:
        return labels, best_label
    return None


def _delete_mask_cluster(
    mask: np.ndarray,
    x: int,
    y: int,
    bbox_pad: int,
    min_area: int,
) -> int:
    """Erase the connected mask component at (x, y) in place; return erased pixel count."""
    found = _find_cluster_at(mask, x, y, bbox_pad=bbox_pad, min_area=min_area)
    if found is None:
        return 0
    labels, target_label = found
    cluster_pixels = labels == target_label
    erased = int(np.count_nonzero(cluster_pixels))
    mask[cluster_pixels] = 0
    return erased


def run_interactive_review(
    items: list[FrameItem],
    review_indices: list[int],
    bbox_pad: int,
    min_area: int,
    brush_radius: int,
    save_masks_dir: Path | None = None,
    progress_path: Path | None = None,
    start_pos: int = 0,
    reviewed_keys: set[str] | None = None,
) -> int:
    """Interactively inspect and paint/erase masks in an OpenCV window.

    Returns the number of masks saved to disk during the session.
    """
    if not review_indices:
        print("No frames match interactive review filter.")
        return 0

    window_name = "Review & Edit Tag Masks"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE | getattr(cv2, "WINDOW_GUI_NORMAL", 0))

    pos = max(0, min(start_pos, len(review_indices) - 1))
    radius = max(1, brush_radius)
    painting_val: int | None = None
    suppress_erase_drag = False
    last_pt: tuple[int, int] | None = None
    hover_pt: tuple[int, int] | None = None
    status_note = ""
    reviewed = set(reviewed_keys) if reviewed_keys is not None else set()
    saved_count = 0

    state: dict[str, object] = {
        "scale": 1.0,
        "panel_w": 1,
        "item_idx": review_indices[pos],
    }

    def _save_item(item: FrameItem, force: bool = False) -> bool:
        nonlocal saved_count
        if save_masks_dir is None:
            return False
        if not force and not item.dirty:
            return False
        out_path = save_masks_dir / item.identity / f"{item.img_path.stem}.png"
        _save_mask_atomic(out_path, item.mask)
        item.dirty = False
        saved_count += 1
        return True

    def _persist_progress(cur_item: FrameItem, mark_reviewed: bool = False) -> None:
        if mark_reviewed:
            reviewed.add(_mask_rel_key(cur_item))
        if progress_path is not None:
            _save_review_progress(progress_path, last_frame=_mask_rel_key(cur_item), reviewed=reviewed)

    def _map_to_orig(mx: int, my: int) -> tuple[int, int] | None:
        scale = float(state["scale"])
        panel_w = int(state["panel_w"])
        item = items[int(state["item_idx"])]
        if mx < 0 or mx >= panel_w or my < 0:
            return None
        ox = int(round(mx / scale))
        oy = int(round(my / scale))
        if ox < 0 or oy < 0 or ox >= item.width or oy >= item.height:
            return None
        return ox, oy

    def _erase_cluster_at(pt: tuple[int, int] | None) -> None:
        nonlocal status_note
        if pt is None:
            status_note = "Move cursor over left panel to delete a cluster"
            return
        item = items[int(state["item_idx"])]
        erased = _delete_mask_cluster(
            item.mask,
            pt[0],
            pt[1],
            bbox_pad=bbox_pad,
            min_area=min_area,
        )
        if erased > 0:
            item.dirty = True
            status_note = f"Deleted cluster ({erased} px)"
        else:
            status_note = "No mask cluster at cursor"

    def _reset_pointer_state() -> None:
        nonlocal painting_val, suppress_erase_drag, last_pt, hover_pt, status_note
        painting_val = None
        suppress_erase_drag = False
        last_pt = None
        hover_pt = None
        status_note = ""

    def on_mouse(event: int, mx: int, my: int, flags: int, _param: object) -> None:
        nonlocal painting_val, suppress_erase_drag, last_pt, hover_pt
        item = items[int(state["item_idx"])]
        pt = _map_to_orig(mx, my)
        hover_pt = pt

        if event == cv2.EVENT_MBUTTONDOWN:
            painting_val = None
            last_pt = None
            _erase_cluster_at(pt)
        elif event == cv2.EVENT_LBUTTONDOWN:
            suppress_erase_drag = False
            painting_val = 255
            if pt is not None:
                cv2.circle(item.mask, pt, radius, 255, -1)
                item.dirty = True
                last_pt = pt
        elif event == cv2.EVENT_RBUTTONDOWN:
            if flags & cv2.EVENT_FLAG_SHIFTKEY:
                painting_val = None
                last_pt = None
                suppress_erase_drag = True
                _erase_cluster_at(pt)
                return
            suppress_erase_drag = False
            painting_val = 0
            if pt is not None:
                cv2.circle(item.mask, pt, radius, 0, -1)
                item.dirty = True
                last_pt = pt
        elif event == cv2.EVENT_MOUSEMOVE:
            if suppress_erase_drag:
                return
            active_val = painting_val
            if active_val is None:
                if flags & cv2.EVENT_FLAG_LBUTTON:
                    active_val = 255
                elif flags & cv2.EVENT_FLAG_RBUTTON:
                    active_val = 0
            if active_val is not None and pt is not None:
                if last_pt is not None:
                    cv2.line(item.mask, last_pt, pt, active_val, thickness=max(1, radius * 2))
                cv2.circle(item.mask, pt, radius, active_val, -1)
                item.dirty = True
                last_pt = pt
        elif event == cv2.EVENT_RBUTTONUP:
            painting_val = None
            last_pt = None
            suppress_erase_drag = False
        elif event == cv2.EVENT_LBUTTONUP:
            painting_val = None
            last_pt = None

    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while 0 <= pos < len(review_indices):
            item_idx = review_indices[pos]
            state["item_idx"] = item_idx
            item = items[item_idx]
            img = cv2.imread(str(item.img_path))
            if img is None:
                raise RuntimeError(f"Could not read image: {item.img_path}")

            while True:
                pair, disp_scale, panel_w = _render_pair_canvas(
                    img_bgr=img,
                    mask=item.mask,
                    bbox_pad=bbox_pad,
                    min_area=min_area,
                )
                state["scale"] = disp_scale
                state["panel_w"] = panel_w

                bar_h = 74
                canvas = np.zeros((pair.shape[0] + bar_h, pair.shape[1], 3), dtype=np.uint8)
                canvas[: pair.shape[0]] = pair
                canvas[pair.shape[0] :] = (28, 28, 28)

                dirty_mark = " *" if item.dirty else ""
                line1 = (
                    f"[{pos + 1}/{len(review_indices)}] {item.identity}/{item.img_path.name}{dirty_mark} | "
                    f"Brush: {radius}px | Left: paint/boxes | Right: neutral fill"
                )
                line2 = (
                    "LMB:paint | RMB:erase | MMB/Shift+RMB/x:del cluster | "
                    "+/- or [/]:brush | c:clear | s:save"
                )
                line3 = "Enter/Space/n:save & next | b/Backspace:save & prev | q/Esc:save & exit"
                if status_note:
                    line3 = f"{line3} | {status_note}"

                cv2.putText(
                    canvas,
                    line1,
                    (10, pair.shape[0] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    line2,
                    (10, pair.shape[0] + 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (180, 210, 240),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    line3,
                    (10, pair.shape[0] + 63),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (150, 230, 170) if status_note else (180, 210, 240),
                    1,
                    cv2.LINE_AA,
                )

                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(25) & 0xFF
                try:
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        _save_item(item)
                        _persist_progress(item, mark_reviewed=False)
                        return saved_count
                except cv2.error:
                    pass
                if key == 255:
                    continue
                if key in (ord("q"), 27):
                    _save_item(item)
                    _persist_progress(item, mark_reviewed=False)
                    return saved_count
                if key in (13, 10, 32, ord("n")):
                    _save_item(item)
                    _persist_progress(item, mark_reviewed=True)
                    pos += 1
                    _reset_pointer_state()
                    break
                if key in (ord("b"), 8, 127):
                    _save_item(item)
                    if pos > 0:
                        pos -= 1
                        _persist_progress(items[review_indices[pos]], mark_reviewed=False)
                        _reset_pointer_state()
                        break
                    _persist_progress(item, mark_reviewed=False)
                elif key == ord("s"):
                    if _save_item(item, force=True):
                        _persist_progress(item, mark_reviewed=False)
                        status_note = f"Saved {item.img_path.stem}.png"
                elif key == ord("x"):
                    _erase_cluster_at(hover_pt)
                elif key == ord("c"):
                    item.mask.fill(0)
                    item.dirty = True
                    status_note = "Cleared full mask"
                elif key in (ord("+"), ord("="), ord("]")):
                    radius = min(80, radius + 2)
                elif key in (ord("-"), ord("_"), ord("[")):
                    radius = max(1, radius - 2)
    finally:
        for it in items:
            if it.dirty:
                _save_item(it)
        if 0 <= pos < len(review_indices):
            _persist_progress(items[review_indices[pos]], mark_reviewed=False)
        cv2.destroyAllWindows()

    return saved_count


def _init_worker() -> None:
    """Pin OpenCV to a single thread inside each worker process to avoid oversubscription."""
    cv2.setNumThreads(1)


def _export_identity_task(
    task: tuple[
        str,
        list[Path],
        Path | None,
        Path | None,
        Path,
        Path,
        Path | None,
        Path,
        Path,
        int,
        int,
        bool,
    ],
) -> tuple[str, int, int, list[dict[str, str | int]]]:
    """Export sanitized crops, masks, preview grid, and manifest rows for one identity."""
    (
        identity,
        paths,
        primary_masks_dir,
        fallback_masks_dir,
        reviewed_root,
        sanitized_root,
        body_masks_dir,
        body_out_root,
        previews_dir,
        bbox_pad,
        min_area,
        write_all_masks,
    ) = task

    has_body_masks = body_masks_dir is not None and body_masks_dir.is_dir()
    (reviewed_root / identity).mkdir(parents=True, exist_ok=True)
    (sanitized_root / identity).mkdir(parents=True, exist_ok=True)
    if has_body_masks:
        (body_out_root / identity).mkdir(parents=True, exist_ok=True)

    preview_tiles: list[tuple[np.ndarray, str]] = []
    id_masked = 0
    rows: list[dict[str, str | int]] = []

    for img_path in paths:
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Could not read image: {img_path}")
        h, w = img.shape[:2]

        mask = _load_mask_from_dir(primary_masks_dir, identity, img_path, height=h, width=w)
        if mask is None and fallback_masks_dir is not None:
            mask = _load_mask_from_dir(fallback_masks_dir, identity, img_path, height=h, width=w)
        if mask is None:
            mask = np.zeros((h, w), dtype=np.uint8)

        out_name = f"{img_path.stem}.png"
        mask_out_path = reviewed_root / identity / out_name
        if write_all_masks or not mask_out_path.is_file():
            _save_mask_atomic(mask_out_path, mask)

        sanitized, bboxes = apply_bbox_mask(
            image_bgr=img,
            mask=mask,
            fill_bgr=NEUTRAL_FILL_BGR,
            pad_px=bbox_pad,
            min_area=min_area,
        )
        cv2.imwrite(str(sanitized_root / identity / out_name), sanitized)

        if has_body_masks and body_masks_dir is not None:
            for bm_cand in (
                body_masks_dir / identity / out_name,
                body_masks_dir / identity / img_path.name,
            ):
                if bm_cand.is_file():
                    shutil.copy2(bm_cand, body_out_root / identity / out_name)
                    break

        masked_px = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in bboxes)
        area_ratio = float(masked_px) / float(max(1, h * w))
        if bboxes:
            id_masked += 1

        rows.append(
            {
                "identity": identity,
                "filename": out_name,
                "num_bboxes": len(bboxes),
                "masked_area_ratio": f"{area_ratio:.4f}",
                "bboxes_json": json.dumps(bboxes),
            }
        )

        left_vis = overlay_mask_bgr(
            img,
            mask,
            draw_bboxes=True,
            bbox_pad=bbox_pad,
            min_area=min_area,
        )
        sep = np.full((h, max(2, w // 60), 3), 80, dtype=np.uint8)
        pair_tile = np.hstack((left_vis, sep, sanitized))
        preview_tiles.append((pair_tile, f"{img_path.stem} [{len(bboxes)} boxes]"))

    grid = render_contact_sheet(preview_tiles, cols=3, tile_size=(384, 192))
    cv2.imwrite(str(previews_dir / f"{identity}_review_grid.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return identity, id_masked, len(paths), rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Review/edit tag masks and apply neutral-gray rectangular bbox masking."
    )
    parser.add_argument(
        "--cropped-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "02_dedup" / "cropped",
        help="Directory with cropped images to sanitize.",
    )
    parser.add_argument(
        "--tag-masks-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "03_masks_auto" / "tag_masks_merged",
        help="Directory with proposed tag masks (auto or SAM2).",
    )
    parser.add_argument(
        "--body-masks-dir",
        type=Path,
        default=None,
        help="Optional body_masks directory to carry forward alongside sanitized crops.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "04_sanitized",
        help="Output root for sanitized/, reviewed_masks/, previews/, and manifest.csv.",
    )
    parser.add_argument(
        "--save-masks-dir",
        type=Path,
        default=None,
        help="Dedicated directory for saving editable masks incrementally (default: <out-dir>/reviewed_masks).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Prefer existing masks in --save-masks-dir over --tag-masks-dir and resume at last saved frame.",
    )
    parser.add_argument(
        "--masks-only",
        action="store_true",
        help="Only save editable masks (skip generating sanitized/, previews/, and manifest.csv).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open interactive OpenCV mask editor before exporting final sanitized images.",
    )
    parser.add_argument(
        "--only-masked",
        action="store_true",
        help="In interactive mode, only step through frames that already have a non-empty mask.",
    )
    parser.add_argument(
        "--ids",
        nargs="*",
        default=None,
        help="Optional subset of identity names to process.",
    )
    parser.add_argument(
        "--bbox-pad",
        type=int,
        default=4,
        help="Padding (pixels) around each connected mask component bounding box.",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=16,
        help="Minimum mask component area (pixels) to convert into a masked bounding box.",
    )
    parser.add_argument(
        "--brush-radius",
        type=int,
        default=12,
        help="Initial brush radius (pixels) in interactive mode.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Worker processes for export/sanitization (1 disables multiprocessing).",
    )
    args = parser.parse_args()

    if not args.cropped_dir.is_dir():
        raise FileNotFoundError(f"Cropped directory not found: {args.cropped_dir}")

    identities = discover_identities(args.cropped_dir)
    if args.ids:
        selected = set(args.ids)
        identities = {k: v for k, v in identities.items() if k in selected}
    if not identities:
        raise RuntimeError(f"No images discovered under {args.cropped_dir}")

    reviewed_root = args.save_masks_dir if args.save_masks_dir is not None else args.out_dir / "reviewed_masks"
    progress_path = reviewed_root / ".review_progress.json"

    if not args.resume and reviewed_root.is_dir() and any(reviewed_root.rglob("*.png")):
        print(
            f"Note: {reviewed_root} already contains mask PNGs. "
            f"Pass --resume to continue from them instead of reloading --tag-masks-dir."
        )

    need_preload = args.interactive or args.masks_only
    items: list[FrameItem] = []
    if need_preload:
        loaded_from_saved = 0
        loaded_from_input = 0
        for identity, paths in identities.items():
            for p in paths:
                img = cv2.imread(str(p))
                if img is None:
                    raise RuntimeError(f"Could not read image: {p}")
                h, w = img.shape[:2]
                saved_mask = (
                    _load_mask_from_dir(reviewed_root, identity, p, height=h, width=w)
                    if args.resume
                    else None
                )
                if saved_mask is not None:
                    mask = saved_mask
                    loaded_from_saved += 1
                else:
                    input_mask = _load_mask_from_dir(args.tag_masks_dir, identity, p, height=h, width=w)
                    if input_mask is not None:
                        mask = input_mask
                        loaded_from_input += 1
                    else:
                        mask = np.zeros((h, w), dtype=np.uint8)
                items.append(FrameItem(identity=identity, img_path=p, mask=mask, height=h, width=w))

        if args.resume:
            print(
                f"Resume load: {loaded_from_saved} masks from {reviewed_root}, "
                f"{loaded_from_input} fallback masks from {args.tag_masks_dir}"
            )

    if args.interactive:
        if args.only_masked:
            review_indices = [i for i, it in enumerate(items) if np.any(it.mask > 0)]
        else:
            review_indices = list(range(len(items)))

        start_pos = 0
        reviewed_keys: set[str] = set()
        if args.resume:
            progress = _load_review_progress(progress_path)
            raw_reviewed = progress.get("reviewed", [])
            if isinstance(raw_reviewed, list):
                reviewed_keys = {str(k) for k in raw_reviewed}
            last_frame = progress.get("last_frame")
            if isinstance(last_frame, str):
                for pos_idx, item_idx in enumerate(review_indices):
                    if _mask_rel_key(items[item_idx]) == last_frame:
                        start_pos = pos_idx
                        print(f"Resuming interactive review at [{start_pos + 1}/{len(review_indices)}] {last_frame}")
                        break

        try:
            saved_count = run_interactive_review(
                items=items,
                review_indices=review_indices,
                bbox_pad=args.bbox_pad,
                min_area=args.min_area,
                brush_radius=args.brush_radius,
                save_masks_dir=reviewed_root,
                progress_path=progress_path,
                start_pos=start_pos,
                reviewed_keys=reviewed_keys,
            )
        except KeyboardInterrupt:
            print(f"\nInterrupted — edited masks and progress were saved to {reviewed_root}")
            return
        print(f"Interactive review saved {saved_count} edited mask(s) to {reviewed_root}")

    if args.masks_only:
        written = 0
        for it in items:
            out_path = reviewed_root / it.identity / f"{it.img_path.stem}.png"
            if it.dirty or not out_path.is_file():
                _save_mask_atomic(out_path, it.mask)
                it.dirty = False
                written += 1
        print(f"Masks-only export complete: {written} mask(s) written -> {reviewed_root}")
        return

    if args.interactive:
        # Flush any in-memory edits before worker processes read masks from disk.
        for it in items:
            out_path = reviewed_root / it.identity / f"{it.img_path.stem}.png"
            if it.dirty or not out_path.is_file():
                _save_mask_atomic(out_path, it.mask)
                it.dirty = False
        primary_masks_dir: Path | None = reviewed_root
        fallback_masks_dir: Path | None = None
        write_all_masks = False
    elif args.resume:
        primary_masks_dir = reviewed_root
        fallback_masks_dir = args.tag_masks_dir
        write_all_masks = False
    else:
        primary_masks_dir = args.tag_masks_dir
        fallback_masks_dir = None
        write_all_masks = args.tag_masks_dir.resolve() != reviewed_root.resolve()

    sanitized_root = args.out_dir / "sanitized"
    body_out_root = args.out_dir / "body_masks"
    previews_dir = args.out_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            identity,
            paths,
            primary_masks_dir,
            fallback_masks_dir,
            reviewed_root,
            sanitized_root,
            args.body_masks_dir,
            body_out_root,
            previews_dir,
            args.bbox_pad,
            args.min_area,
            write_all_masks,
        )
        for identity, paths in identities.items()
    ]

    manifest_rows: list[dict[str, str | int]] = []
    total_masked_frames = 0
    total_frames = sum(len(paths) for paths in identities.values())

    workers = max(1, args.workers)
    if workers > 1 and len(tasks) > 1:
        max_workers = min(workers, len(tasks))
        print(f"Exporting {len(tasks)} identities ({total_frames} frames) using {max_workers} worker processes...")
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as executor:
            results = list(executor.map(_export_identity_task, tasks))
    else:
        _init_worker()
        results = [_export_identity_task(task) for task in tasks]

    for identity, id_masked, id_total, rows in results:
        total_masked_frames += id_masked
        manifest_rows.extend(rows)
        print(f"  {identity}: masked {id_masked} / {id_total} frames")

    manifest_path = args.out_dir / "manifest.csv"
    fieldnames = [
        "identity",
        "filename",
        "num_bboxes",
        "masked_area_ratio",
        "bboxes_json",
    ]
    fd, tmp_manifest_name = tempfile.mkstemp(prefix=".manifest_", suffix=".csv.tmp", dir=args.out_dir)
    tmp_manifest_path = Path(tmp_manifest_name)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(manifest_rows)
        os.replace(tmp_manifest_path, manifest_path)
    except Exception:
        tmp_manifest_path.unlink(missing_ok=True)
        raise

    print(
        f"Sanitization complete: {total_masked_frames} / {total_frames} frames had tag boxes filled "
        f"with neutral RGB (124, 116, 104) -> {sanitized_root}\n"
        f"  masks={reviewed_root}\n"
        f"  manifest={manifest_path}\n"
        f"  previews={previews_dir}"
    )


if __name__ == "__main__":
    main()
