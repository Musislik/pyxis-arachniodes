"""Interactive body-mask reviewer/editor for gallery selected/ photos (SAM2 clicks + brush/eraser).

Follows the exact same interaction model as `edit_body_masks.py`, adapted directly to
`photo/gallery/<identity>/selected/` and `photo/gallery/<identity>/body_masks/<stem>.png`.
Unlike `edit_body_masks.py`, SAM2 predictions are NOT clipped to the previous mask so you
can freely add back missed tortoise parts (head, legs, shell edge) with left-click.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Prevent OpenCV thread pool deadlocks when PyTorch/Ultralytics initializes.
cv2.setNumThreads(0)

try:
    from _reid_utils import IMAGE_EXTS, REPO_ROOT, natural_sort_key, resolve_model_ref
    from edit_body_masks import (
        InteractiveSAM2Helper,
        _erase_component_at,
        _fill_holes,
        _keep_largest_component,
        _render_canvas,
        _save_png_atomic,
    )
except ImportError:
    from python.data._reid_utils import IMAGE_EXTS, REPO_ROOT, natural_sort_key, resolve_model_ref
    from python.data.edit_body_masks import (
        InteractiveSAM2Helper,
        _erase_component_at,
        _fill_holes,
        _keep_largest_component,
        _render_canvas,
        _save_png_atomic,
    )


@dataclass
class GalleryFrame:
    identity: str
    filename: str
    img_path: Path
    mask_path: Path

    @property
    def key(self) -> str:
        return f"{self.identity}/{Path(self.filename).stem}.png"


def _load_mask_binary(mask_path: Path, img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if mask_path.is_file():
        loaded = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if loaded is not None:
            if loaded.shape[:2] != (h, w):
                loaded = cv2.resize(loaded, (w, h), interpolation=cv2.INTER_NEAREST)
            return (loaded > 0).astype(np.uint8) * 255
    return np.zeros((h, w), dtype=np.uint8)


def _discover_frames(gallery_root: Path, identities: list[str], only_names: list[str] | None) -> list[GalleryFrame]:
    name_filter = {n.lower() for n in only_names} if only_names else None
    frames: list[GalleryFrame] = []
    for ident in identities:
        sel_dir = gallery_root / ident / "selected"
        masks_dir = gallery_root / ident / "body_masks"
        if not sel_dir.is_dir():
            continue
        imgs = sorted(
            (p for p in sel_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")),
            key=natural_sort_key,
        )
        for p in imgs:
            if name_filter is not None and p.name.lower() not in name_filter and p.stem.lower() not in name_filter:
                continue
            frames.append(
                GalleryFrame(
                    identity=ident,
                    filename=p.name,
                    img_path=p,
                    mask_path=masks_dir / f"{p.stem}.png",
                )
            )
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactively inspect/edit gallery body masks (SAM2 point-click + brush)."
    )
    parser.add_argument("--gallery-root", type=Path, default=REPO_ROOT / "photo" / "gallery")
    parser.add_argument(
        "--identities",
        nargs="+",
        default=["tortoise_A", "tortoise_B"],
        help="Identity subdirectories under --gallery-root.",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional filename(s) or stem(s) to open (e.g. 7265.jpg 20190330_155430).",
    )
    parser.add_argument("--sam", action=argparse.BooleanOptionalAction, default=True, help="Enable SAM2 click assistance.")
    parser.add_argument("--sam-model", type=str, default="sam2.1_t.pt")
    parser.add_argument("--sam-max-side", type=int, default=768)
    args = parser.parse_args()

    frames = _discover_frames(args.gallery_root, args.identities, args.only)
    if not frames:
        raise RuntimeError("No gallery frames matched the given filters.")

    sam_helper: InteractiveSAM2Helper | None = None
    if args.sam:
        print(f"Loading SAM2 helper ({args.sam_model})...")
        sam_helper = InteractiveSAM2Helper(resolve_model_ref(args.sam_model), max_side=args.sam_max_side)
        print("SAM2 ready.")

    window_name = "Gallery Body Mask Editor (SAM2 + Brush)"
    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0) | getattr(cv2, "WINDOW_GUI_NORMAL", 0),
    )

    idx = 0
    mode = "sam2" if sam_helper is not None else "brush"
    brush_radius = 28
    bg_mode = 1  # Magenta chroma-key for easy inspection
    saved_count = 0

    state: dict[str, object] = {
        "img": None,
        "orig_mask": None,
        "mask": None,
        "undo": [],
        "points": [],
        "labels": [],
        "scale": 1.0,
        "panel_w": 620,
        "ox": 0,
        "oy": 0,
        "dw": 1,
        "dh": 1,
        "bar_h": 56,
        "drawing": 0,
        "last_pt": None,
        "dirty": False,
        "needs_redraw": True,
    }

    def _load_frame(frame_idx: int) -> None:
        rec = frames[frame_idx]
        img = cv2.imread(str(rec.img_path))
        if img is None:
            raise RuntimeError(f"Could not read image: {rec.img_path}")
        mask = _load_mask_binary(rec.mask_path, img)
        state["img"] = img
        state["orig_mask"] = mask.copy()
        state["mask"] = mask
        state["undo"] = []
        state["points"] = []
        state["labels"] = []
        state["drawing"] = 0
        state["last_pt"] = None
        state["dirty"] = False
        state["needs_redraw"] = True
        if sam_helper is not None:
            sam_helper.set_image(img)

    def _push_undo() -> None:
        stack: list[np.ndarray] = state["undo"]  # type: ignore[assignment]
        stack.append(state["mask"].copy())  # type: ignore[union-attr]
        if len(stack) > 25:
            stack.pop(0)

    def _canvas_to_img_xy(cx: int, cy: int) -> tuple[int, int] | None:
        bar_h = int(state["bar_h"])
        panel_w = int(state["panel_w"])
        ox = int(state["ox"])
        oy = int(state["oy"])
        dw = int(state["dw"])
        dh = int(state["dh"])
        scale = float(state["scale"])
        img: np.ndarray = state["img"]  # type: ignore[assignment]
        if cy < bar_h:
            return None
        py = cy - bar_h - oy
        if cx < panel_w:
            px = cx - ox
        elif cx >= panel_w + 4:
            px = cx - (panel_w + 4) - ox
        else:
            return None
        if not (0 <= px < dw and 0 <= py < dh):
            return None
        ix = int(round(px / scale))
        iy = int(round(py / scale))
        h, w = img.shape[:2]
        if 0 <= ix < w and 0 <= iy < h:
            return ix, iy
        return None

    def _on_mouse(event: int, x: int, y: int, flags: int, _param: object) -> None:
        nonlocal brush_radius
        if event == cv2.EVENT_MOUSEWHEEL:
            delta = 6 if flags > 0 else -6
            brush_radius = max(4, min(200, brush_radius + delta))
            state["needs_redraw"] = True
            return

        pt = _canvas_to_img_xy(x, y)
        if pt is None:
            if event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
                state["drawing"] = 0
                state["last_pt"] = None
            return

        ix, iy = pt
        if event == cv2.EVENT_MBUTTONDOWN:
            _push_undo()
            if _erase_component_at(state["mask"], ix, iy):  # type: ignore[arg-type]
                state["dirty"] = True
                state["needs_redraw"] = True
            return

        if mode == "sam2" and sam_helper is not None:
            if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
                is_left = event == cv2.EVENT_LBUTTONDOWN
                shift_held = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
                _push_undo()
                if shift_held:
                    part = sam_helper.predict([(ix, iy)], [1], old_mask=None)
                    if part is not None and np.any(part > 0):
                        if is_left:
                            state["mask"] = cv2.bitwise_or(state["mask"], part)  # type: ignore[arg-type]
                        else:
                            state["mask"] = cv2.bitwise_and(state["mask"], cv2.bitwise_not(part))  # type: ignore[arg-type]
                        state["dirty"] = True
                else:
                    lbl = 1 if is_left else 0
                    state["points"].append((ix, iy))  # type: ignore[union-attr]
                    state["labels"].append(lbl)  # type: ignore[union-attr]
                    pred = sam_helper.predict(
                        state["points"],  # type: ignore[arg-type]
                        state["labels"],  # type: ignore[arg-type]
                        old_mask=None,
                    )
                    if pred is not None and np.any(pred > 0):
                        state["mask"] = pred
                        state["dirty"] = True
                state["needs_redraw"] = True
        else:
            img_r = max(2, int(round(brush_radius / float(state["scale"]))))
            if event == cv2.EVENT_LBUTTONDOWN:
                _push_undo()
                state["drawing"] = 1
                state["last_pt"] = (ix, iy)
                cv2.circle(state["mask"], (ix, iy), img_r, 255, -1)  # type: ignore[arg-type]
                state["dirty"] = True
                state["needs_redraw"] = True
            elif event == cv2.EVENT_RBUTTONDOWN:
                _push_undo()
                state["drawing"] = 2
                state["last_pt"] = (ix, iy)
                cv2.circle(state["mask"], (ix, iy), img_r, 0, -1)  # type: ignore[arg-type]
                state["dirty"] = True
                state["needs_redraw"] = True
            elif event == cv2.EVENT_MOUSEMOVE and state["drawing"] in (1, 2):
                val = 255 if state["drawing"] == 1 else 0
                prev = state["last_pt"]
                if prev is not None:
                    cv2.line(state["mask"], prev, (ix, iy), val, thickness=2 * img_r)  # type: ignore[arg-type]
                cv2.circle(state["mask"], (ix, iy), img_r, val, -1)  # type: ignore[arg-type]
                state["last_pt"] = (ix, iy)
                state["dirty"] = True
                state["needs_redraw"] = True
            elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
                state["drawing"] = 0
                state["last_pt"] = None

    cv2.setMouseCallback(window_name, _on_mouse)
    _load_frame(idx)

    while True:
        rec = frames[idx]
        if state["needs_redraw"]:
            dirty_flag = " *" if state["dirty"] else ""
            header = f"[{idx + 1}/{len(frames)}] {rec.identity}/{rec.filename}{dirty_flag}  (saved={saved_count})"
            canvas, scale, panel_w, ox, oy, dw, dh = _render_canvas(
                img_bgr=state["img"],  # type: ignore[arg-type]
                mask=state["mask"],  # type: ignore[arg-type]
                points=state["points"],  # type: ignore[arg-type]
                labels=state["labels"],  # type: ignore[arg-type]
                mode=mode,
                brush_radius=brush_radius,
                bg_mode=bg_mode,
                header_text=header,
                dropped=False,
            )
            state["scale"] = scale
            state["panel_w"] = panel_w
            state["ox"] = ox
            state["oy"] = oy
            state["dw"] = dw
            state["dh"] = dh
            cv2.imshow(window_name, canvas)
            state["needs_redraw"] = False

        raw_key = cv2.waitKeyEx(20)
        if raw_key == -1:
            continue
        key = raw_key & 0xFF

        is_left_arrow = raw_key in (81, 65361, 2424832)
        is_right_arrow = raw_key in (83, 65363, 2555904)

        if key in (ord("q"), 27):
            if state["dirty"]:
                _save_png_atomic(rec.mask_path, state["mask"])  # type: ignore[arg-type]
                saved_count += 1
            break
        elif key in (32, 13, ord("s")):
            if state["dirty"] or key == ord("s"):
                _save_png_atomic(rec.mask_path, state["mask"])  # type: ignore[arg-type]
                saved_count += 1
                state["dirty"] = False
            if key in (32, 13):
                if idx + 1 < len(frames):
                    idx += 1
                    _load_frame(idx)
                else:
                    print("Reached the last frame!")
                    state["needs_redraw"] = True
            else:
                state["needs_redraw"] = True
        elif key in (ord("d"), ord(".")) or is_right_arrow:
            if state["dirty"]:
                _save_png_atomic(rec.mask_path, state["mask"])  # type: ignore[arg-type]
                saved_count += 1
            if idx + 1 < len(frames):
                idx += 1
                _load_frame(idx)
        elif key in (ord("a"), ord(",")) or is_left_arrow:
            if state["dirty"]:
                _save_png_atomic(rec.mask_path, state["mask"])  # type: ignore[arg-type]
                saved_count += 1
            if idx > 0:
                idx -= 1
                _load_frame(idx)
        elif key == ord("m"):
            if sam_helper is not None:
                mode = "brush" if mode == "sam2" else "sam2"
                state["needs_redraw"] = True
        elif key == ord("b"):
            bg_mode = (bg_mode + 1) % 3
            state["needs_redraw"] = True
        elif key in (ord("["), ord("-")):
            brush_radius = max(4, brush_radius - 6)
            state["needs_redraw"] = True
        elif key in (ord("]"), ord("="), ord("+")):
            brush_radius = min(200, brush_radius + 6)
            state["needs_redraw"] = True
        elif key in (ord("u"), ord("z")):
            stack: list[np.ndarray] = state["undo"]  # type: ignore[assignment]
            if stack:
                state["mask"] = stack.pop()
                if mode == "sam2" and state["points"]:
                    state["points"].pop()  # type: ignore[union-attr]
                    state["labels"].pop()  # type: ignore[union-attr]
                state["dirty"] = True
                state["needs_redraw"] = True
        elif key == ord("c"):
            state["points"] = []
            state["labels"] = []
            state["needs_redraw"] = True
        elif key == ord("o"):
            _push_undo()
            state["mask"] = state["orig_mask"].copy()  # type: ignore[union-attr]
            state["points"] = []
            state["labels"] = []
            state["dirty"] = False
            state["needs_redraw"] = True
        elif key == ord("f"):
            _push_undo()
            state["mask"] = _fill_holes(state["mask"])  # type: ignore[arg-type]
            state["dirty"] = True
            state["needs_redraw"] = True
        elif key == ord("k"):
            _push_undo()
            state["mask"] = _keep_largest_component(state["mask"])  # type: ignore[arg-type]
            state["dirty"] = True
            state["needs_redraw"] = True

    cv2.destroyAllWindows()
    print(f"Done. Saved {saved_count} mask(s).")


if __name__ == "__main__":
    main()
