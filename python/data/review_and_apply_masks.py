"""Review/edit tag masks and apply neutral-gray rectangular bounding-box masking."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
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


def _load_tag_mask(
    tag_masks_dir: Path | None,
    identity: str,
    img_path: Path,
    height: int,
    width: int,
) -> np.ndarray:
    """Load matching binary tag mask or return an all-zero mask if missing."""
    if tag_masks_dir is not None and tag_masks_dir.is_dir():
        for candidate in (
            tag_masks_dir / identity / f"{img_path.stem}.png",
            tag_masks_dir / identity / img_path.name,
        ):
            if candidate.is_file():
                loaded = cv2.imread(str(candidate), cv2.IMREAD_GRAYSCALE)
                if loaded is not None:
                    if loaded.shape[:2] != (height, width):
                        loaded = cv2.resize(loaded, (width, height), interpolation=cv2.INTER_NEAREST)
                    return (loaded > 0).astype(np.uint8) * 255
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


def run_interactive_review(
    items: list[FrameItem],
    review_indices: list[int],
    bbox_pad: int,
    min_area: int,
    brush_radius: int,
) -> None:
    """Interactively inspect and paint/erase masks in an OpenCV window."""
    if not review_indices:
        print("No frames match interactive review filter.")
        return

    window_name = "Review & Edit Tag Masks"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE | getattr(cv2, "WINDOW_GUI_NORMAL", 0))

    pos = 0
    radius = max(1, brush_radius)
    painting_val: int | None = None
    last_pt: tuple[int, int] | None = None

    state: dict[str, object] = {
        "scale": 1.0,
        "panel_w": 1,
        "item_idx": review_indices[0],
    }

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

    def on_mouse(event: int, mx: int, my: int, flags: int, _param: object) -> None:
        nonlocal painting_val, last_pt
        item = items[int(state["item_idx"])]

        if event == cv2.EVENT_LBUTTONDOWN:
            painting_val = 255
            pt = _map_to_orig(mx, my)
            if pt is not None:
                cv2.circle(item.mask, pt, radius, 255, -1)
                last_pt = pt
        elif event == cv2.EVENT_RBUTTONDOWN:
            painting_val = 0
            pt = _map_to_orig(mx, my)
            if pt is not None:
                cv2.circle(item.mask, pt, radius, 0, -1)
                last_pt = pt
        elif event == cv2.EVENT_MOUSEMOVE:
            active_val = painting_val
            if active_val is None:
                if flags & cv2.EVENT_FLAG_LBUTTON:
                    active_val = 255
                elif flags & cv2.EVENT_FLAG_RBUTTON:
                    active_val = 0
            if active_val is not None:
                pt = _map_to_orig(mx, my)
                if pt is not None:
                    if last_pt is not None:
                        cv2.line(item.mask, last_pt, pt, active_val, thickness=max(1, radius * 2))
                    cv2.circle(item.mask, pt, radius, active_val, -1)
                    last_pt = pt
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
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

                bar_h = 54
                canvas = np.zeros((pair.shape[0] + bar_h, pair.shape[1], 3), dtype=np.uint8)
                canvas[: pair.shape[0]] = pair
                canvas[pair.shape[0] :] = (28, 28, 28)

                line1 = (
                    f"[{pos + 1}/{len(review_indices)}] {item.identity}/{item.img_path.name} | "
                    f"Brush: {radius}px | Left: paint/boxes | Right: neutral fill"
                )
                line2 = (
                    "LMB:paint RMB:erase | +/- or [/]:brush | c:clear | "
                    "Enter/Space/n:next | b/Backspace:prev | q/Esc:save & exit"
                )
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
                    (10, pair.shape[0] + 43),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (180, 210, 240),
                    1,
                    cv2.LINE_AA,
                )

                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(25) & 0xFF
                if key == 255:
                    continue
                if key in (ord("q"), 27):
                    return
                if key in (13, 10, 32, ord("n")):
                    pos += 1
                    painting_val = None
                    last_pt = None
                    break
                if key in (ord("b"), 8, 127):
                    if pos > 0:
                        pos -= 1
                        painting_val = None
                        last_pt = None
                        break
                elif key == ord("c"):
                    item.mask.fill(0)
                elif key in (ord("+"), ord("="), ord("]")):
                    radius = min(80, radius + 2)
                elif key in (ord("-"), ord("_"), ord("[")):
                    radius = max(1, radius - 2)
    finally:
        cv2.destroyAllWindows()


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
    args = parser.parse_args()

    if not args.cropped_dir.is_dir():
        raise FileNotFoundError(f"Cropped directory not found: {args.cropped_dir}")

    identities = discover_identities(args.cropped_dir)
    if args.ids:
        selected = set(args.ids)
        identities = {k: v for k, v in identities.items() if k in selected}
    if not identities:
        raise RuntimeError(f"No images discovered under {args.cropped_dir}")

    items: list[FrameItem] = []
    for identity, paths in identities.items():
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                raise RuntimeError(f"Could not read image: {p}")
            h, w = img.shape[:2]
            mask = _load_tag_mask(args.tag_masks_dir, identity, p, height=h, width=w)
            items.append(FrameItem(identity=identity, img_path=p, mask=mask, height=h, width=w))

    if args.interactive:
        if args.only_masked:
            review_indices = [i for i, it in enumerate(items) if np.any(it.mask > 0)]
        else:
            review_indices = list(range(len(items)))
        run_interactive_review(
            items=items,
            review_indices=review_indices,
            bbox_pad=args.bbox_pad,
            min_area=args.min_area,
            brush_radius=args.brush_radius,
        )

    reviewed_root = args.out_dir / "reviewed_masks"
    sanitized_root = args.out_dir / "sanitized"
    body_out_root = args.out_dir / "body_masks"
    previews_dir = args.out_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    has_body_masks = args.body_masks_dir is not None and args.body_masks_dir.is_dir()
    items_by_id: dict[str, list[FrameItem]] = {}
    for it in items:
        items_by_id.setdefault(it.identity, []).append(it)

    manifest_rows: list[dict[str, str | int]] = []
    total_masked_frames = 0

    for identity, id_items in items_by_id.items():
        (reviewed_root / identity).mkdir(parents=True, exist_ok=True)
        (sanitized_root / identity).mkdir(parents=True, exist_ok=True)
        if has_body_masks:
            (body_out_root / identity).mkdir(parents=True, exist_ok=True)

        preview_tiles: list[tuple[np.ndarray, str]] = []
        id_masked = 0

        for it in id_items:
            img = cv2.imread(str(it.img_path))
            if img is None:
                raise RuntimeError(f"Could not read image: {it.img_path}")

            out_name = f"{it.img_path.stem}.png"
            cv2.imwrite(str(reviewed_root / identity / out_name), it.mask)

            sanitized, bboxes = apply_bbox_mask(
                image_bgr=img,
                mask=it.mask,
                fill_bgr=NEUTRAL_FILL_BGR,
                pad_px=args.bbox_pad,
                min_area=args.min_area,
            )
            cv2.imwrite(str(sanitized_root / identity / out_name), sanitized)

            if has_body_masks and args.body_masks_dir is not None:
                for bm_cand in (
                    args.body_masks_dir / identity / out_name,
                    args.body_masks_dir / identity / it.img_path.name,
                ):
                    if bm_cand.is_file():
                        shutil.copy2(bm_cand, body_out_root / identity / out_name)
                        break

            masked_px = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in bboxes)
            area_ratio = float(masked_px) / float(max(1, it.height * it.width))
            if bboxes:
                id_masked += 1
                total_masked_frames += 1

            manifest_rows.append(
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
                it.mask,
                draw_bboxes=True,
                bbox_pad=args.bbox_pad,
                min_area=args.min_area,
            )
            sep = np.full((it.height, max(2, it.width // 60), 3), 80, dtype=np.uint8)
            pair_tile = np.hstack((left_vis, sep, sanitized))
            preview_tiles.append((pair_tile, f"{it.img_path.stem} [{len(bboxes)} boxes]"))

        grid = render_contact_sheet(preview_tiles, cols=3, tile_size=(384, 192))
        cv2.imwrite(str(previews_dir / f"{identity}_review_grid.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"  {identity}: masked {id_masked} / {len(id_items)} frames")

    manifest_path = args.out_dir / "manifest.csv"
    fieldnames = [
        "identity",
        "filename",
        "num_bboxes",
        "masked_area_ratio",
        "bboxes_json",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(
        f"Sanitization complete: {total_masked_frames} / {len(items)} frames had tag boxes filled "
        f"with neutral RGB (124, 116, 104) -> {sanitized_root}\n"
        f"  manifest={manifest_path}\n"
        f"  previews={previews_dir}"
    )


if __name__ == "__main__":
    main()
