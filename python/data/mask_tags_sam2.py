"""Interactive SAM2 sequence-tracking mask annotator for tortoise tags and paint marks."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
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
        rasterize_ultralytics_result_mask,
        render_contact_sheet,
        select_evenly_spaced,
    )
except ImportError:
    from python.data._reid_utils import (
        REPO_ROOT,
        discover_identities,
        overlay_mask_bgr,
        rasterize_ultralytics_result_mask,
        render_contact_sheet,
        select_evenly_spaced,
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


TAG_GROUP_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 255, 0),
    (255, 255, 0),
    (0, 220, 255),
    (255, 100, 255),
    (0, 165, 255),
    (180, 255, 100),
)


@dataclass
class TagPrompt:
    """Prompt for a single tag object (optional XYXY box and/or positive/negative points)."""

    pts: list[list[int]] = field(default_factory=list)
    lbls: list[int] = field(default_factory=list)
    bbox: list[int] | None = None

    def to_predict_kwargs(self) -> dict[str, object]:
        """Build Ultralytics SAM/SAM2 prompt keyword arguments."""
        kwargs: dict[str, object] = {}
        if self.bbox is not None:
            kwargs["bboxes"] = [self.bbox]
        if self.pts:
            kwargs["points"] = [self.pts]
            kwargs["labels"] = [self.lbls]
        return kwargs


def _load_body_masks(
    body_masks_dir: Path | None,
    identity: str,
    frame_paths: list[Path],
    shapes: list[tuple[int, int]],
) -> list[np.ndarray | None]:
    """Load per-frame binary body masks if available, resized to each frame's shape."""
    if body_masks_dir is None or not body_masks_dir.is_dir():
        return [None] * len(frame_paths)

    id_dir = body_masks_dir / identity
    if not id_dir.is_dir():
        return [None] * len(frame_paths)

    masks: list[np.ndarray | None] = []
    for p, (h, w) in zip(frame_paths, shapes):
        loaded: np.ndarray | None = None
        for candidate in (id_dir / f"{p.stem}.png", id_dir / p.name):
            if candidate.is_file():
                raw = cv2.imread(str(candidate), cv2.IMREAD_GRAYSCALE)
                if raw is not None:
                    if raw.shape[:2] != (h, w):
                        raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST)
                    loaded = (raw > 0).astype(np.uint8) * 255
                    break
        masks.append(loaded)
    return masks


def _clip_and_filter_spill(
    mask: np.ndarray,
    body_mask: np.ndarray | None,
    max_tag_area_ratio: float,
) -> np.ndarray:
    """Clip mask to body_mask and drop oversized connected components caused by tracking spill."""
    out = mask
    if body_mask is not None:
        out = cv2.bitwise_and(out, body_mask)

    if max_tag_area_ratio <= 0.0 or not np.any(out):
        return out

    ref_area = int(np.count_nonzero(body_mask)) if body_mask is not None else int(out.shape[0] * out.shape[1])
    max_area = max(1.0, max_tag_area_ratio * float(max(1, ref_area)))

    binary = (out > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    filtered = np.zeros_like(out, dtype=np.uint8)
    for label_idx in range(1, num_labels):
        area = float(stats[label_idx, cv2.CC_STAT_AREA])
        if area <= max_area:
            filtered[labels == label_idx] = 255
    return filtered


def _fit_display_scale(height: int, width: int, max_w: int = 1000, max_h: int = 800) -> float:
    """Compute display scale keeping image within max_w x max_h while preserving clicks."""
    scale = min(max_w / max(1, width), max_h / max(1, height))
    return min(scale, 2.0)


def _draw_sam2_hud(
    img_bgr: np.ndarray,
    existing_mask: np.ndarray,
    preview_mask: np.ndarray | None,
    tag_groups: list[TagPrompt],
    drag_box: tuple[int, int, int, int] | None,
    multi_tag_mode: bool,
    erase_mode: bool,
    brush_radius: int,
    identity: str,
    frame_idx: int,
    num_frames: int,
    status_note: str,
) -> tuple[np.ndarray, float]:
    """Render current frame, existing/preview masks, per-tag prompt boxes/points, and key hints."""
    vis = overlay_mask_bgr(img_bgr, existing_mask, color_bgr=(0, 0, 255), alpha=0.40)
    if preview_mask is not None and np.any(preview_mask):
        vis = overlay_mask_bgr(vis, preview_mask, color_bgr=(255, 180, 0), alpha=0.45)

    h, w = vis.shape[:2]
    scale = _fit_display_scale(h, w)
    disp_w = max(1, int(round(w * scale)))
    disp_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    disp = cv2.resize(vis, (disp_w, disp_h), interpolation=interp)

    total_pts = 0
    for group_idx, tag in enumerate(tag_groups):
        group_color = TAG_GROUP_COLORS[group_idx % len(TAG_GROUP_COLORS)]
        label_drawn = False
        if tag.bbox is not None:
            bx1, by1, bx2, by2 = tag.bbox
            dx1 = int(round(bx1 * scale))
            dy1 = int(round(by1 * scale))
            dx2 = int(round(bx2 * scale))
            dy2 = int(round(by2 * scale))
            cv2.rectangle(disp, (dx1, dy1), (dx2, dy2), group_color, 2, cv2.LINE_AA)
            cv2.putText(
                disp,
                str(group_idx + 1),
                (dx1 + 3, max(14, dy1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                group_color,
                1,
                cv2.LINE_AA,
            )
            label_drawn = True

        for pt_idx, ((px, py), lbl) in enumerate(zip(tag.pts, tag.lbls)):
            total_pts += 1
            dx = int(round(px * scale))
            dy = int(round(py * scale))
            fill_color = group_color if lbl == 1 else (0, 0, 255)
            ring_color = (255, 255, 255) if lbl == 1 else group_color
            cv2.circle(disp, (dx, dy), 6, fill_color, -1, cv2.LINE_AA)
            cv2.circle(disp, (dx, dy), 6, ring_color, 1, cv2.LINE_AA)
            if pt_idx == 0 and not label_drawn:
                cv2.putText(
                    disp,
                    str(group_idx + 1),
                    (dx + 8, dy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    group_color,
                    1,
                    cv2.LINE_AA,
                )

    if drag_box is not None:
        sx1, sy1, sx2, sy2 = drag_box
        cv2.rectangle(
            disp,
            (int(round(sx1 * scale)), int(round(sy1 * scale))),
            (int(round(sx2 * scale)), int(round(sy2 * scale))),
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    bar_h = 54
    canvas = np.zeros((disp_h + bar_h, disp_w, 3), dtype=np.uint8)
    canvas[:disp_h] = disp
    canvas[disp_h:] = (28, 28, 28)

    mode_label = "ERASE (RMB)" if erase_mode else ("MULTI (LMB=new)" if multi_tag_mode else "SAME (LMB=+pt)")
    line1 = (
        f"ID: {identity} | Frame {frame_idx + 1}/{num_frames} | "
        f"Tags: {len(tag_groups)} ({total_pts} pts) | {mode_label} | Brush:{brush_radius}px | {status_note}"
    )
    line2 = "LMB:pt/box Shift:same RMB:-pt/erase e:erase [/]:brush | m:mode n:new a/d:step u:undo c:pts x:rst>=cur p:prev Enter:go s:skip q:quit"
    cv2.putText(canvas, line1, (8, disp_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (8, disp_h + 43), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 210, 240), 1, cv2.LINE_AA)
    return canvas, scale


def _write_mask_atomic(path: Path, mask: np.ndarray) -> None:
    """Write a binary mask PNG atomically via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.png")
    ok = cv2.imwrite(str(tmp_path), mask)
    if not ok:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to write mask: {path}")
    os.replace(tmp_path, path)


def _load_progress(progress_path: Path) -> dict[str, dict[str, int]]:
    """Load per-identity in-progress state from JSON."""
    if not progress_path.is_file():
        return {}
    try:
        data = json.loads(progress_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    raw = data.get("in_progress")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, int]] = {}
    for k, v in raw.items():
        if isinstance(k, str) and isinstance(v, dict):
            frame_val = v.get("frame_idx", 0)
            out[k] = {"frame_idx": int(frame_val) if isinstance(frame_val, (int, float)) else 0}
    return out


def _save_progress(progress_path: Path, in_progress: dict[str, dict[str, int]]) -> None:
    """Persist per-identity in-progress state atomically."""
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = progress_path.with_name(f".{progress_path.name}.tmp")
    payload = json.dumps({"in_progress": in_progress}, indent=2, sort_keys=True)
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, progress_path)


def propagate_from_frame(
    frame_paths: list[Path],
    start_idx: int,
    tag_groups: list[TagPrompt],
    model_ref: str,
    imgsz: int,
    masks_by_idx: list[np.ndarray],
    body_masks_by_idx: list[np.ndarray | None],
    max_tag_area_ratio: float,
    on_frame_mask: Callable[[int, np.ndarray], None] | None = None,
) -> None:
    """Propagate SAM2 masks for all tag prompt groups from start_idx forward."""
    from ultralytics.models.sam import SAM2VideoPredictor

    sub_paths = frame_paths[start_idx:]
    if not sub_paths or not tag_groups:
        return

    orig_shapes: list[tuple[int, int]] = []
    max_h = 0
    max_w = 0
    for p in sub_paths:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Could not read frame: {p}")
        ih, iw = img.shape[:2]
        orig_shapes.append((ih, iw))
        max_h = max(max_h, ih)
        max_w = max(max_w, iw)

    # Ensure even dimensions >= 2 for mp4v VideoWriter compatibility.
    max_w = max(2, max_w + (max_w % 2))
    max_h = max(2, max_h + (max_h % 2))

    with tempfile.TemporaryDirectory(prefix="sam2_burst_") as tmp_dir:
        tmp_mp4 = Path(tmp_dir) / "sequence.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_mp4), fourcc, 10.0, (max_w, max_h))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open temporary VideoWriter at {tmp_mp4}")
        try:
            for p, (ih, iw) in zip(sub_paths, orig_shapes):
                img = cv2.imread(str(p))
                if img is None:
                    raise RuntimeError(f"Could not read frame: {p}")
                canvas = np.zeros((max_h, max_w, 3), dtype=np.uint8)
                canvas[:ih, :iw] = img
                writer.write(canvas)
        finally:
            writer.release()

        overrides = dict(
            conf=0.25,
            task="segment",
            mode="predict",
            imgsz=imgsz,
            model=model_ref,
            half=False,
            save=False,
            verbose=False,
        )
        # Track each tag group independently to avoid cross-object suppression
        # (non_overlap_masks) and prompt-padding interference.
        for tag in tag_groups:
            prompt_kwargs = tag.to_predict_kwargs()
            if not prompt_kwargs:
                continue
            predictor = SAM2VideoPredictor(overrides=overrides)
            results = predictor(source=str(tmp_mp4), **prompt_kwargs)

            for offset, res in enumerate(results):
                target_idx = start_idx + offset
                if target_idx >= len(masks_by_idx):
                    break
                ih, iw = orig_shapes[offset]
                full_mask = rasterize_ultralytics_result_mask(res, height=max_h, width=max_w)
                cropped_mask = full_mask[:ih, :iw]
                cropped_mask = _clip_and_filter_spill(
                    cropped_mask,
                    body_mask=body_masks_by_idx[target_idx],
                    max_tag_area_ratio=max_tag_area_ratio,
                )
                masks_by_idx[target_idx] = cv2.bitwise_or(masks_by_idx[target_idx], cropped_mask)
                if on_frame_mask is not None:
                    on_frame_mask(target_idx, masks_by_idx[target_idx])


def _preview_grid_window(
    window_name: str,
    identity: str,
    frame_paths: list[Path],
    masks_by_idx: list[np.ndarray],
    preview_out_path: Path,
) -> str:
    """Save and display SAM2 overlay grid; return 'save', 'refine', 'reset', or 'quit'."""
    indices = select_evenly_spaced(list(range(len(frame_paths))), 25)
    tiles: list[tuple[np.ndarray, str]] = []
    for idx in indices:
        img = cv2.imread(str(frame_paths[idx]))
        if img is None:
            continue
        vis = overlay_mask_bgr(img, masks_by_idx[idx], draw_bboxes=True)
        cov = 100.0 * float(np.count_nonzero(masks_by_idx[idx])) / float(max(1, img.shape[0] * img.shape[1]))
        tiles.append((vis, f"#{idx} ({cov:.1f}%)"))

    grid = render_contact_sheet(tiles, cols=5, tile_size=(224, 224))
    preview_out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(preview_out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])

    gh, gw = grid.shape[:2]
    scale = _fit_display_scale(gh, gw, max_w=1280, max_h=820)
    disp = cv2.resize(
        grid,
        (max(1, int(round(gw * scale))), max(1, int(round(gh * scale)))),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
    )
    bar_h = 34
    canvas = np.zeros((disp.shape[0] + bar_h, disp.shape[1], 3), dtype=np.uint8)
    canvas[: disp.shape[0]] = disp
    canvas[disp.shape[0] :] = (28, 28, 28)
    cv2.putText(
        canvas,
        f"{identity} preview | Enter/Space:save & next | r:add/correct pass | x:reset masks | q:quit",
        (10, disp.shape[0] + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )

    cv2.imshow(window_name, canvas)
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key in (13, 10, 32):
            return "save"
        if key == ord("r"):
            return "refine"
        if key == ord("x"):
            return "reset"
        if key in (ord("q"), 27):
            return "quit"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactively prompt and track tortoise tags across bursts with SAM2."
    )
    parser.add_argument(
        "--cropped-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "01_cropped" / "cropped",
        help="Directory with per-identity cropped burst sequences.",
    )
    parser.add_argument(
        "--body-masks-dir",
        type=Path,
        default=None,
        help="Optional body_masks directory (defaults to <cropped-dir>/../body_masks if present).",
    )
    parser.add_argument(
        "--max-tag-area-ratio",
        type=float,
        default=0.04,
        help="Drop SAM2 components larger than this fraction of body_mask area (0 disables).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "03_masks_sam2",
        help="Output root for tag_masks_sam2/ and previews/.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="sam2.1_t.pt",
        help="SAM2 checkpoint name or path (e.g. sam2.1_t.pt or sam2.1_s.pt).",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size for SAM2.")
    parser.add_argument(
        "--ids",
        nargs="*",
        default=None,
        help="Optional subset of identity names to process.",
    )
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=None,
        help="Skip completed identities and resume in-progress ones (default unless --ids is set).",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Do not skip completed identities; open all matching identities.",
    )
    args = parser.parse_args()

    if not args.cropped_dir.is_dir():
        raise FileNotFoundError(f"Cropped directory not found: {args.cropped_dir}")

    identities = discover_identities(args.cropped_dir)
    if args.ids:
        selected = set(args.ids)
        identities = {k: v for k, v in identities.items() if k in selected}
    if not identities:
        raise RuntimeError(f"No matching identities found under {args.cropped_dir}")

    resume_enabled = (not args.ids) if args.resume is None else bool(args.resume)

    model_ref = _resolve_model_ref(args.model)
    body_masks_dir = args.body_masks_dir
    if body_masks_dir is None:
        candidate_body_dir = args.cropped_dir.parent / "body_masks"
        if candidate_body_dir.is_dir():
            body_masks_dir = candidate_body_dir
    masks_root = args.out_dir / "tag_masks_sam2"
    previews_dir = args.out_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / ".sam2_progress.json"
    in_progress = _load_progress(progress_path)

    sam_single_model = None
    window_name = "SAM2 Tag Masker"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE | getattr(cv2, "WINDOW_GUI_NORMAL", 0))

    try:
        for identity, frame_paths in identities.items():
            id_mask_dir = masks_root / identity
            expected_mask_paths = [id_mask_dir / f"{p.stem}.png" for p in frame_paths]
            is_in_progress = identity in in_progress
            all_masks_exist = all(mp.is_file() for mp in expected_mask_paths)
            if resume_enabled and not is_in_progress and all_masks_exist:
                print(f"Skipping {identity} (already completed: {len(frame_paths)} masks exist).")
                continue

            masks_by_idx: list[np.ndarray] = []
            frame_shapes: list[tuple[int, int]] = []
            loaded_count = 0
            first_missing_idx: int | None = None
            for idx, (p, mp) in enumerate(zip(frame_paths, expected_mask_paths)):
                img = cv2.imread(str(p))
                if img is None:
                    raise RuntimeError(f"Could not read frame: {p}")
                h, w = img.shape[:2]
                frame_shapes.append((h, w))
                if mp.is_file():
                    loaded = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                    if loaded is not None and loaded.shape[:2] == (h, w):
                        masks_by_idx.append((loaded > 0).astype(np.uint8) * 255)
                        loaded_count += 1
                        continue
                if first_missing_idx is None:
                    first_missing_idx = idx
                masks_by_idx.append(np.zeros((h, w), dtype=np.uint8))

            body_masks_by_idx = _load_body_masks(body_masks_dir, identity, frame_paths, frame_shapes)

            if is_in_progress:
                if first_missing_idx is not None and loaded_count > 0:
                    frame_idx = max(0, first_missing_idx - 1)
                else:
                    saved_idx = in_progress[identity].get("frame_idx", 0)
                    frame_idx = max(0, min(len(frame_paths) - 1, saved_idx))
                status_note = f"Resumed ({loaded_count}/{len(frame_paths)} masks saved)"
                print(f"Resuming {identity} at frame {frame_idx + 1}/{len(frame_paths)} ({loaded_count} masks loaded).")
            elif loaded_count > 0:
                frame_idx = 0
                status_note = f"Loaded {loaded_count}/{len(frame_paths)} existing masks"
            else:
                frame_idx = 0
                status_note = "Click/drag box on tags or 's' to skip"

            def _mark_in_progress(cur_frame_idx: int) -> None:
                in_progress[identity] = {"frame_idx": cur_frame_idx}
                _save_progress(progress_path, in_progress)

            def _mark_done() -> None:
                if identity in in_progress:
                    del in_progress[identity]
                    _save_progress(progress_path, in_progress)

            def _save_frame_mask(idx: int, mask_arr: np.ndarray) -> None:
                _write_mask_atomic(expected_mask_paths[idx], mask_arr)

            tag_groups: list[TagPrompt] = []
            multi_tag_mode = True
            erase_mode = False
            brush_radius = 16
            force_new_group = False
            preview_mask: np.ndarray | None = None
            drag_start: tuple[int, int] | None = None
            drag_current: tuple[int, int] | None = None
            erasing_rmb = False
            last_erase_pt: tuple[int, int] | None = None

            state: dict[str, object] = {
                "scale": 1.0,
                "img_w": 1,
                "img_h": 1,
            }

            def _to_orig(mx: int, my: int, clamp: bool = False) -> tuple[int, int] | None:
                scale = float(state["scale"])
                img_w = int(state["img_w"])
                img_h = int(state["img_h"])
                ox = int(round(mx / scale))
                oy = int(round(my / scale))
                if clamp:
                    return max(0, min(ox, img_w - 1)), max(0, min(oy, img_h - 1))
                if ox < 0 or oy < 0 or ox >= img_w or oy >= img_h:
                    return None
                return ox, oy

            def on_mouse(event: int, mx: int, my: int, flags: int, _param: object) -> None:
                nonlocal preview_mask, status_note, force_new_group
                nonlocal drag_start, drag_current, erasing_rmb, last_erase_pt

                if event == cv2.EVENT_LBUTTONDOWN:
                    pt = _to_orig(mx, my)
                    if pt is not None:
                        drag_start = pt
                        drag_current = pt
                    return

                if event == cv2.EVENT_MOUSEMOVE:
                    if drag_start is not None:
                        pt = _to_orig(mx, my, clamp=True)
                        if pt is not None:
                            drag_current = pt
                        return
                    if erasing_rmb:
                        pt = _to_orig(mx, my)
                        if pt is not None:
                            cur_mask = masks_by_idx[frame_idx]
                            if last_erase_pt is not None:
                                cv2.line(cur_mask, last_erase_pt, pt, 0, thickness=max(1, brush_radius * 2))
                            cv2.circle(cur_mask, pt, brush_radius, 0, -1)
                            last_erase_pt = pt
                        return
                    return

                if event == cv2.EVENT_LBUTTONUP:
                    if drag_start is None:
                        return
                    pt = _to_orig(mx, my, clamp=True)
                    sx, sy = drag_start
                    drag_start = None
                    drag_current = None
                    if pt is None:
                        return
                    ox, oy = pt
                    same_tag = bool(flags & cv2.EVENT_FLAG_SHIFTKEY) or not multi_tag_mode
                    if max(abs(ox - sx), abs(oy - sy)) >= 6:
                        box = [min(sx, ox), min(sy, oy), max(sx, ox), max(sy, oy)]
                        if not tag_groups or force_new_group or not same_tag:
                            tag_groups.append(TagPrompt(bbox=box))
                            force_new_group = False
                            status_note = f"Added box tag #{len(tag_groups)}"
                        else:
                            tag_groups[-1].bbox = box
                            status_note = f"Updated box on tag #{len(tag_groups)}"
                    else:
                        if not tag_groups or force_new_group or not same_tag:
                            tag_groups.append(TagPrompt(pts=[[ox, oy]], lbls=[1]))
                            force_new_group = False
                            status_note = f"Added tag #{len(tag_groups)}"
                        else:
                            tag_groups[-1].pts.append([ox, oy])
                            tag_groups[-1].lbls.append(1)
                            status_note = f"Added +pt to tag #{len(tag_groups)}"
                    preview_mask = None
                    return

                if event == cv2.EVENT_RBUTTONDOWN:
                    pt = _to_orig(mx, my)
                    if pt is None:
                        return
                    ox, oy = pt
                    if erase_mode or not tag_groups:
                        erasing_rmb = True
                        cv2.circle(masks_by_idx[frame_idx], (ox, oy), brush_radius, 0, -1)
                        last_erase_pt = (ox, oy)
                        status_note = f"Erased mask (brush {brush_radius}px)"
                        return
                    tag_groups[-1].pts.append([ox, oy])
                    tag_groups[-1].lbls.append(0)
                    preview_mask = None
                    status_note = f"Added -pt to tag #{len(tag_groups)}"
                    return

                if event == cv2.EVENT_RBUTTONUP:
                    if erasing_rmb:
                        _mark_in_progress(frame_idx)
                        _save_frame_mask(frame_idx, masks_by_idx[frame_idx])
                    erasing_rmb = False
                    last_erase_pt = None

            cv2.setMouseCallback(window_name, on_mouse)

            quit_all = False
            while True:
                cur_img = cv2.imread(str(frame_paths[frame_idx]))
                if cur_img is None:
                    raise RuntimeError(f"Could not read frame: {frame_paths[frame_idx]}")
                state["img_h"], state["img_w"] = cur_img.shape[:2]

                drag_box: tuple[int, int, int, int] | None = None
                if drag_start is not None and drag_current is not None:
                    drag_box = (
                        min(drag_start[0], drag_current[0]),
                        min(drag_start[1], drag_current[1]),
                        max(drag_start[0], drag_current[0]),
                        max(drag_start[1], drag_current[1]),
                    )

                canvas, disp_scale = _draw_sam2_hud(
                    img_bgr=cur_img,
                    existing_mask=masks_by_idx[frame_idx],
                    preview_mask=preview_mask,
                    tag_groups=tag_groups,
                    drag_box=drag_box,
                    multi_tag_mode=multi_tag_mode,
                    erase_mode=erase_mode,
                    brush_radius=brush_radius,
                    identity=identity,
                    frame_idx=frame_idx,
                    num_frames=len(frame_paths),
                    status_note=status_note,
                )
                state["scale"] = disp_scale
                cv2.imshow(window_name, canvas)

                key = cv2.waitKey(30) & 0xFF
                if key == 255:
                    continue
                if key in (ord("q"), 27):
                    if identity in in_progress:
                        _mark_in_progress(frame_idx)
                    quit_all = True
                    break
                if key in (ord("a"), ord(",")):
                    if frame_idx > 0:
                        frame_idx -= 1
                        tag_groups.clear()
                        force_new_group = False
                        preview_mask = None
                        drag_start = None
                        drag_current = None
                        erasing_rmb = False
                        last_erase_pt = None
                        status_note = "Stepped back"
                elif key in (ord("d"), ord(".")):
                    if frame_idx < len(frame_paths) - 1:
                        frame_idx += 1
                        tag_groups.clear()
                        force_new_group = False
                        preview_mask = None
                        drag_start = None
                        drag_current = None
                        erasing_rmb = False
                        last_erase_pt = None
                        status_note = "Stepped forward"
                elif key == ord("e"):
                    erase_mode = not erase_mode
                    status_note = "Erase mode ON (RMB erases mask)" if erase_mode else "Erase mode OFF (RMB=-pt if tags active)"
                elif key in (ord("+"), ord("="), ord("]")):
                    brush_radius = min(80, brush_radius + 2)
                    status_note = f"Brush radius: {brush_radius}px"
                elif key in (ord("-"), ord("_"), ord("[")):
                    brush_radius = max(2, brush_radius - 2)
                    status_note = f"Brush radius: {brush_radius}px"
                elif key == ord("m"):
                    multi_tag_mode = not multi_tag_mode
                    force_new_group = False
                    status_note = "Mode: MULTI (LMB=new tag)" if multi_tag_mode else "Mode: SAME (LMB=+pt)"
                elif key == ord("n"):
                    force_new_group = True
                    status_note = f"Next LMB starts tag #{len(tag_groups) + 1}"
                elif key == ord("u"):
                    if tag_groups:
                        last_tag = tag_groups[-1]
                        if last_tag.pts:
                            last_tag.pts.pop()
                            last_tag.lbls.pop()
                        elif last_tag.bbox is not None:
                            last_tag.bbox = None
                        if not last_tag.pts and last_tag.bbox is None:
                            tag_groups.pop()
                        preview_mask = None
                        status_note = "Undid prompt"
                elif key == ord("c"):
                    tag_groups.clear()
                    force_new_group = False
                    preview_mask = None
                    status_note = "Cleared all tags"
                elif key == ord("x"):
                    _mark_in_progress(frame_idx)
                    for idx in range(frame_idx, len(masks_by_idx)):
                        masks_by_idx[idx].fill(0)
                        if expected_mask_paths[idx].is_file():
                            _save_frame_mask(idx, masks_by_idx[idx])
                    preview_mask = None
                    status_note = f"Cleared masks from frame {frame_idx + 1}..{len(frame_paths)}"
                elif key == ord("p"):
                    if not tag_groups:
                        status_note = "Add at least 1 point/box before preview"
                        continue
                    if sam_single_model is None:
                        from ultralytics import SAM

                        sam_single_model = SAM(model_ref)
                    ih, iw = cur_img.shape[:2]
                    combined_preview = np.zeros((ih, iw), dtype=np.uint8)
                    for tag in tag_groups:
                        prompt_kwargs = tag.to_predict_kwargs()
                        if not prompt_kwargs:
                            continue
                        res = sam_single_model.predict(
                            cur_img,
                            **prompt_kwargs,
                            imgsz=args.imgsz,
                            half=False,
                            verbose=False,
                        )
                        if res:
                            tag_mask = rasterize_ultralytics_result_mask(res[0], height=ih, width=iw)
                            tag_mask = _clip_and_filter_spill(
                                tag_mask,
                                body_mask=body_masks_by_idx[frame_idx],
                                max_tag_area_ratio=args.max_tag_area_ratio,
                            )
                            combined_preview = cv2.bitwise_or(combined_preview, tag_mask)
                    preview_mask = combined_preview
                    status_note = f"Preview ready ({len(tag_groups)} tags)"
                elif key == ord("s"):
                    id_mask_dir.mkdir(parents=True, exist_ok=True)
                    for mp, m_arr in zip(expected_mask_paths, masks_by_idx):
                        _write_mask_atomic(mp, m_arr)
                    _mark_done()
                    print(f"  {identity}: saved/skipped ({len(frame_paths)} masks).")
                    break
                elif key in (13, 10, 32):
                    if not tag_groups:
                        status_note = "Click/drag at least 1 tag (or 's' to skip)"
                        continue
                    print(
                        f"  {identity}: tracking {len(tag_groups)} tag(s) with SAM2 "
                        f"from frame {frame_idx + 1}/{len(frame_paths)}..."
                    )
                    _mark_in_progress(frame_idx)
                    propagate_from_frame(
                        frame_paths=frame_paths,
                        start_idx=frame_idx,
                        tag_groups=tag_groups,
                        model_ref=model_ref,
                        imgsz=args.imgsz,
                        masks_by_idx=masks_by_idx,
                        body_masks_by_idx=body_masks_by_idx,
                        max_tag_area_ratio=args.max_tag_area_ratio,
                        on_frame_mask=_save_frame_mask,
                    )
                    cv2.setMouseCallback(window_name, lambda *_: None)
                    action = _preview_grid_window(
                        window_name=window_name,
                        identity=identity,
                        frame_paths=frame_paths,
                        masks_by_idx=masks_by_idx,
                        preview_out_path=previews_dir / f"{identity}_sam2_grid.jpg",
                    )
                    cv2.setMouseCallback(window_name, on_mouse)

                    if action == "save":
                        id_mask_dir.mkdir(parents=True, exist_ok=True)
                        for mp, m_arr in zip(expected_mask_paths, masks_by_idx):
                            _write_mask_atomic(mp, m_arr)
                        _mark_done()
                        print(f"  {identity}: saved {len(frame_paths)} SAM2 masks.")
                        break
                    if action == "refine":
                        tag_groups.clear()
                        force_new_group = False
                        preview_mask = None
                        status_note = "Select frame & click new/correction tags"
                    elif action == "reset":
                        masks_by_idx = [np.zeros_like(m) for m in masks_by_idx]
                        _mark_in_progress(0)
                        for mp, m_arr in zip(expected_mask_paths, masks_by_idx):
                            if mp.is_file():
                                _write_mask_atomic(mp, m_arr)
                        tag_groups.clear()
                        force_new_group = False
                        preview_mask = None
                        frame_idx = 0
                        status_note = "Masks cleared; click tags to re-track"
                    elif action == "quit":
                        _mark_in_progress(frame_idx)
                        quit_all = True
                        break

            if quit_all:
                print("Exited SAM2 masking early.")
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
