"""Lightweight interactive body-mask editor with SAM2 point-click assistance and brush/eraser."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Prevent OpenCV thread pool deadlocks when PyTorch/Ultralytics initializes.
cv2.setNumThreads(0)

try:
    from _reid_utils import REPO_ROOT, natural_sort_key
except ImportError:
    from python.data._reid_utils import REPO_ROOT, natural_sort_key


@dataclass
class FrameRecord:
    identity: str
    filename: str
    img_path: Path
    old_mask_path: Path
    auto_mask_path: Path
    out_mask_path: Path

    @property
    def key(self) -> str:
        return f"{self.identity}/{Path(self.filename).stem}.png"


def _resolve_model_ref(model_arg: str) -> str:
    candidate = Path(model_arg)
    if candidate.is_file():
        return str(candidate)
    repo_candidate = REPO_ROOT / model_arg
    if repo_candidate.is_file():
        return str(repo_candidate)
    return model_arg


def _save_png_atomic(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError(f"Failed to encode PNG: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".png.tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(buf.tobytes())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _save_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_mask_or_thresh(mask_path: Path, img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if mask_path.is_file():
        loaded = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if loaded is not None:
            if loaded.shape[:2] != (h, w):
                loaded = cv2.resize(loaded, (w, h), interpolation=cv2.INTER_NEAREST)
            return (loaded > 0).astype(np.uint8) * 255
    return (np.max(img_bgr, axis=2) > 15).astype(np.uint8) * 255


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes of all mask components without deleting disconnected parts (e.g. head/legs)."""
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(mask)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def _keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component and fill its interior holes."""
    binary = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(mask)
    largest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    clean = np.where(labels == largest, np.uint8(255), np.uint8(0))
    return _fill_holes(clean)


def _postprocess_sam_mask(
    mask: np.ndarray,
    pos_points: list[tuple[int, int]],
    old_mask: np.ndarray | None,
) -> np.ndarray:
    """Intersect with old foreground, keep largest + any component hit by positive points, and fill holes."""
    work = mask.copy()
    if old_mask is not None and old_mask.shape == work.shape and np.any(old_mask > 0):
        work = cv2.bitwise_and(work, old_mask)

    binary = (work > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(mask)

    h, w = mask.shape[:2]
    min_keep_area = max(32, int(0.002 * h * w))
    keep_labels: set[int] = {int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1}

    for px, py in pos_points:
        if 0 <= px < w and 0 <= py < h:
            lbl = int(labels[py, px])
            if lbl > 0:
                keep_labels.add(lbl)

    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_keep_area:
            keep_labels.add(lbl)

    clean = np.where(np.isin(labels, list(keep_labels)), np.uint8(255), np.uint8(0))
    return _fill_holes(clean)


def _erase_component_at(mask: np.ndarray, x: int, y: int) -> bool:
    h, w = mask.shape[:2]
    if not (0 <= x < w and 0 <= y < h) or mask[y, x] == 0:
        return False
    _, labels = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)
    lbl = int(labels[y, x])
    if lbl <= 0:
        return False
    mask[labels == lbl] = 0
    return True


class InteractiveSAM2Helper:
    """Thin wrapper around Ultralytics SAM2Predictor with per-image embedding caching."""

    def __init__(self, model_ref: str, max_side: int = 768) -> None:
        self.max_side = max_side
        self.scale = 1.0
        self.orig_hw = (1, 1)
        self.use_predictor = False
        self.sam_img: np.ndarray | None = None

        try:
            from ultralytics.models.sam import SAM2Predictor

            self.predictor = SAM2Predictor(
                overrides={
                    "model": model_ref,
                    "task": "segment",
                    "mode": "predict",
                    "imgsz": max_side,
                    "verbose": False,
                }
            )
            self.use_predictor = True
        except Exception:
            from ultralytics import SAM

            self.predictor = SAM(model_ref)
            self.use_predictor = False

    def set_image(self, img_bgr: np.ndarray) -> None:
        h, w = img_bgr.shape[:2]
        self.orig_hw = (h, w)
        self.scale = min(1.0, self.max_side / float(max(h, w)))
        if self.scale < 1.0:
            sw, sh = max(1, int(round(w * self.scale))), max(1, int(round(h * self.scale)))
            self.sam_img = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            self.sam_img = img_bgr
        if self.use_predictor:
            self.predictor.reset_image()
            self.predictor.set_image(self.sam_img)

    def predict(
        self,
        points: list[tuple[int, int]],
        labels: list[int],
        old_mask: np.ndarray | None = None,
    ) -> np.ndarray | None:
        if not points or self.sam_img is None:
            return None
        h, w = self.orig_hw
        scaled_pts = [[int(round(x * self.scale)), int(round(y * self.scale))] for (x, y) in points]

        if self.use_predictor:
            results = self.predictor(points=scaled_pts, labels=labels)
        else:
            results = self.predictor.predict(self.sam_img, points=scaled_pts, labels=labels, verbose=False)

        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            return None

        arr = (results[0].masks.data[0].detach().cpu().numpy() > 0.5).astype(np.uint8) * 255
        if arr.shape[:2] != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST)
        pos_pts = [pt for pt, lbl in zip(points, labels) if lbl == 1]
        return _postprocess_sam_mask(arr, pos_points=pos_pts, old_mask=old_mask)


def _render_canvas(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    points: list[tuple[int, int]],
    labels: list[int],
    mode: str,
    brush_radius: int,
    bg_mode: int,
    header_text: str,
    dropped: bool,
    panel_w: int = 620,
    panel_h: int = 680,
) -> tuple[np.ndarray, float, int, int, int, int, int]:
    h, w = img_bgr.shape[:2]
    scale = min(panel_w / float(max(1, w)), panel_h / float(max(1, h)), 2.0)
    dw = max(1, int(round(w * scale)))
    dh = max(1, int(round(h * scale)))
    ox = (panel_w - dw) // 2
    oy = (panel_h - dh) // 2
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    img_small = cv2.resize(img_bgr, (dw, dh), interpolation=interp)
    mask_small = cv2.resize(mask, (dw, dh), interpolation=cv2.INTER_NEAREST)
    active = mask_small > 0

    # Left panel: fixed-size letterboxed canvas (prevents any aspect-ratio stretching!)
    left_crop = img_small.copy()
    if np.any(active):
        tint = np.array([0, 200, 0], dtype=np.float32)
        left_crop[active] = np.clip(left_crop[active].astype(np.float32) * 0.78 + tint * 0.22, 0, 255).astype(np.uint8)
        cnts, _ = cv2.findContours(active.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(left_crop, cnts, -1, (0, 255, 0), 2, cv2.LINE_AA)

    for (px, py), lbl in zip(points, labels):
        sx, sy = int(round(px * scale)), int(round(py * scale))
        color = (0, 255, 0) if lbl == 1 else (0, 0, 255)
        cv2.circle(left_crop, (sx, sy), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(left_crop, (sx, sy), 4, color, -1, cv2.LINE_AA)

    left = np.full((panel_h, panel_w, 3), 20, dtype=np.uint8)
    left[oy : oy + dh, ox : ox + dw] = left_crop

    # Right panel: cutout preview on selectable background inside fixed-size letterboxed canvas
    bg_colors = [(104, 116, 124), (255, 0, 255), (0, 0, 0)]  # neutral grey, magenta chroma, black
    bg_bgr = bg_colors[bg_mode % len(bg_colors)]
    right_crop = np.full_like(img_small, bg_bgr, dtype=np.uint8)
    right_crop[active] = img_small[active]
    right = np.full((panel_h, panel_w, 3), 20, dtype=np.uint8)
    right[oy : oy + dh, ox : ox + dw] = right_crop

    if dropped:
        cv2.putText(left, "DROPPED", (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.putText(right, "DROPPED", (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)

    sep = np.full((panel_h, 4, 3), 70, dtype=np.uint8)
    body = np.hstack((left, sep, right))

    bar_h = 56
    bar = np.full((bar_h, body.shape[1], 3), 28, dtype=np.uint8)
    bg_names = ["GREY", "MAGENTA", "BLACK"]
    mode_tag = f"MODE:{mode.upper()}" + (f" (r={brush_radius}px)" if mode == "brush" else f" (pts={len(points)})")
    line1 = f"{header_text}  |  {mode_tag}  |  BG:{bg_names[bg_mode % 3]}"
    line2 = (
        "[m] SAM2/Brush  [LMB/RMB] +/-(SAM2)  [Shift+LMB/RMB] Add/Sub  [u] Undo  "
        "[f] Fill  [o] Old  [b] BG  [Space] Save+Next  [a/d] Prev/Next  [x] Drop  [q] Quit"
    )
    cv2.putText(bar, line1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(bar, line2, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (185, 210, 185), 1, cv2.LINE_AA)
    return np.vstack((bar, body)), scale, panel_w, ox, oy, dw, dh


def _load_records(
    manifest_path: Path,
    cropped_dir: Path,
    old_masks_dir: Path,
    auto_masks_dir: Path,
    out_masks_dir: Path,
    identity_filter: str | None,
) -> list[FrameRecord]:
    rows: list[tuple[str, str]] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ident = row["identity"]
            if identity_filter and ident != identity_filter:
                continue
            rows.append((ident, row["filename"]))
    rows.sort(key=lambda pair: (natural_sort_key(pair[0]), natural_sort_key(pair[1])))

    records: list[FrameRecord] = []
    for ident, filename in rows:
        stem = Path(filename).stem
        records.append(
            FrameRecord(
                identity=ident,
                filename=filename,
                img_path=cropped_dir / ident / filename,
                old_mask_path=old_masks_dir / ident / f"{stem}.png",
                auto_mask_path=auto_masks_dir / ident / f"{stem}.png",
                out_mask_path=out_masks_dir / ident / f"{stem}.png",
            )
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lightweight interactive body-mask editor (SAM2 clicks + brush/eraser)."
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
        "--auto-masks-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "05_clean_masks" / "body_masks",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "05_clean_masks" / "edited_masks",
    )
    parser.add_argument(
        "--start-mode",
        choices=["old", "auto"],
        default="old",
        help="Initial mask for unedited frames: 'old' (never clipped, default) or 'auto' (SAM2 batch output).",
    )
    parser.add_argument("--identity", type=str, default=None, help="Edit only one identity (e.g. 10230413).")
    parser.add_argument("--sam", action=argparse.BooleanOptionalAction, default=True, help="Enable SAM2 click assistance.")
    parser.add_argument("--sam-model", type=str, default="sam2.1_t.pt")
    parser.add_argument("--sam-max-side", type=int, default=768, help="Max image side for fast interactive SAM2.")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="Jump to first unreviewed frame.")
    args = parser.parse_args()

    records = _load_records(
        manifest_path=args.manifest,
        cropped_dir=args.cropped_dir,
        old_masks_dir=args.old_masks_dir,
        auto_masks_dir=args.auto_masks_dir,
        out_masks_dir=args.out_dir,
        identity_filter=args.identity,
    )
    if not records:
        raise RuntimeError("No frames matched the given manifest/identity filter.")

    progress_path = args.out_dir / ".edit_progress.json"
    dropped_path = args.out_dir / "dropped.txt"
    reviewed: set[str] = set()
    dropped: set[str] = set()

    if progress_path.is_file():
        try:
            data = json.loads(progress_path.read_text(encoding="utf-8"))
            reviewed = set(data.get("reviewed", []))
            dropped = set(data.get("dropped", []))
        except Exception:
            pass

    sam_helper: InteractiveSAM2Helper | None = None
    if args.sam:
        print(f"Loading SAM2 helper ({args.sam_model})...")
        sam_helper = InteractiveSAM2Helper(_resolve_model_ref(args.sam_model), max_side=args.sam_max_side)
        print("SAM2 ready.")

    idx = 0
    if args.resume:
        for i, rec in enumerate(records):
            if rec.key not in reviewed and rec.key not in dropped:
                idx = i
                break

    def _persist_progress() -> None:
        _save_json_atomic(
            progress_path,
            {"reviewed": sorted(reviewed), "dropped": sorted(dropped)},
        )
        dropped_path.parent.mkdir(parents=True, exist_ok=True)
        dropped_path.write_text("\n".join(sorted(dropped)) + ("\n" if dropped else ""), encoding="utf-8")

    window_name = "Body Mask Editor (SAM2 + Brush)"
    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0) | getattr(cv2, "WINDOW_GUI_NORMAL", 0),
    )

    mode = "sam2" if sam_helper is not None else "brush"
    brush_radius = 28
    bg_mode = 1  # Start on MAGENTA chroma-key so grey shadows pop immediately

    # Per-frame mutable state
    state: dict[str, object] = {
        "img": None,
        "old_mask": None,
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
        "drawing": 0,  # 0=none, 1=paint, 2=erase
        "last_pt": None,
        "dirty": False,
        "needs_redraw": True,
    }

    def _load_frame(frame_idx: int) -> None:
        rec = records[frame_idx]
        img = cv2.imread(str(rec.img_path))
        if img is None:
            raise RuntimeError(f"Could not read image: {rec.img_path}")
        old_mask = _load_mask_or_thresh(rec.old_mask_path, img)
        if rec.out_mask_path.is_file():
            mask = _load_mask_or_thresh(rec.out_mask_path, img)
        elif args.start_mode == "auto" and rec.auto_mask_path.is_file():
            mask = _load_mask_or_thresh(rec.auto_mask_path, img)
        else:
            mask = old_mask.copy()

        state["img"] = img
        state["old_mask"] = old_mask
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
        # Allow clicking/painting on EITHER left or right panel!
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
            if event == cv2.EVENT_LBUTTONDOWN or event == cv2.EVENT_RBUTTONDOWN:
                is_left = event == cv2.EVENT_LBUTTONDOWN
                shift_held = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
                _push_undo()
                if shift_held:
                    # Single-part additive (Shift+LMB) or subtractive (Shift+RMB) SAM2 snap!
                    part = sam_helper.predict(
                        [(ix, iy)],
                        [1],
                        old_mask=state["old_mask"],  # type: ignore[arg-type]
                    )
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
                        old_mask=state["old_mask"],  # type: ignore[arg-type]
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
        rec = records[idx]
        if state["needs_redraw"]:
            header = f"[{idx + 1}/{len(records)}] {rec.identity}/{rec.filename}  (done={len(reviewed)}, drop={len(dropped)})"
            canvas, scale, panel_w, ox, oy, dw, dh = _render_canvas(
                img_bgr=state["img"],  # type: ignore[arg-type]
                mask=state["mask"],  # type: ignore[arg-type]
                points=state["points"],  # type: ignore[arg-type]
                labels=state["labels"],  # type: ignore[arg-type]
                mode=mode,
                brush_radius=brush_radius,
                bg_mode=bg_mode,
                header_text=header,
                dropped=(rec.key in dropped),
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
        is_delete = raw_key in (127, 65535, 3014656)

        if key in (ord("q"), 27):  # q / Esc
            if state["dirty"]:
                _save_png_atomic(rec.out_mask_path, state["mask"])  # type: ignore[arg-type]
                reviewed.add(rec.key)
            _persist_progress()
            break
        elif key in (32, 13, ord("s")):  # Space / Enter = save+next; s = save only
            _save_png_atomic(rec.out_mask_path, state["mask"])  # type: ignore[arg-type]
            reviewed.add(rec.key)
            dropped.discard(rec.key)
            state["dirty"] = False
            _persist_progress()
            if key in (32, 13):
                if idx + 1 < len(records):
                    idx += 1
                    _load_frame(idx)
                else:
                    print("Reached the last frame!")
                    state["needs_redraw"] = True
            else:
                state["needs_redraw"] = True
        elif key in (ord("d"), ord(".")) or is_right_arrow:  # Next
            if state["dirty"]:
                _save_png_atomic(rec.out_mask_path, state["mask"])  # type: ignore[arg-type]
                reviewed.add(rec.key)
                _persist_progress()
            if idx + 1 < len(records):
                idx += 1
                _load_frame(idx)
        elif key in (ord("a"), ord(",")) or is_left_arrow:  # Previous
            if state["dirty"]:
                _save_png_atomic(rec.out_mask_path, state["mask"])  # type: ignore[arg-type]
                reviewed.add(rec.key)
                _persist_progress()
            if idx > 0:
                idx -= 1
                _load_frame(idx)
        elif key == ord("m"):  # Toggle SAM2 / Brush
            if sam_helper is not None:
                mode = "brush" if mode == "sam2" else "sam2"
                state["needs_redraw"] = True
        elif key == ord("b"):  # Cycle preview background
            bg_mode = (bg_mode + 1) % 3
            state["needs_redraw"] = True
        elif key in (ord("["), ord("-")):
            brush_radius = max(4, brush_radius - 6)
            state["needs_redraw"] = True
        elif key in (ord("]"), ord("="), ord("+")):
            brush_radius = min(200, brush_radius + 6)
            state["needs_redraw"] = True
        elif key in (ord("u"), ord("z")):  # Undo
            stack: list[np.ndarray] = state["undo"]  # type: ignore[assignment]
            if stack:
                state["mask"] = stack.pop()
                if mode == "sam2" and state["points"]:
                    state["points"].pop()  # type: ignore[union-attr]
                    state["labels"].pop()  # type: ignore[union-attr]
                state["dirty"] = True
                state["needs_redraw"] = True
        elif key == ord("c"):  # Clear SAM2 points
            state["points"] = []
            state["labels"] = []
            state["needs_redraw"] = True
        elif key == ord("o"):  # Reset to original old_body_mask
            _push_undo()
            state["mask"] = state["old_mask"].copy()  # type: ignore[union-attr]
            state["points"] = []
            state["labels"] = []
            state["dirty"] = True
            state["needs_redraw"] = True
        elif key == ord("f"):  # Fill interior holes (keeps all components)
            _push_undo()
            state["mask"] = _fill_holes(state["mask"])  # type: ignore[arg-type]
            state["dirty"] = True
            state["needs_redraw"] = True
        elif key == ord("k"):  # Keep only largest component
            _push_undo()
            state["mask"] = _keep_largest_component(state["mask"])  # type: ignore[arg-type]
            state["dirty"] = True
            state["needs_redraw"] = True
        elif key == ord("x") or is_delete:  # Toggle drop flag in-place (no auto-advance!)
            if rec.key in dropped:
                dropped.remove(rec.key)
            else:
                dropped.add(rec.key)
                reviewed.discard(rec.key)
            _persist_progress()
            state["needs_redraw"] = True

    cv2.destroyAllWindows()
    print(f"Saved progress: reviewed={len(reviewed)}, dropped={len(dropped)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
