"""Interactive SAM2 sequence-tracking mask annotator for tortoise tags and paint marks."""

from __future__ import annotations

import argparse
import tempfile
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


def _fit_display_scale(height: int, width: int, max_w: int = 1000, max_h: int = 800) -> float:
    """Compute display scale keeping image within max_w x max_h while preserving clicks."""
    scale = min(max_w / max(1, width), max_h / max(1, height))
    return min(scale, 2.0)


def _draw_sam2_hud(
    img_bgr: np.ndarray,
    existing_mask: np.ndarray,
    preview_mask: np.ndarray | None,
    tag_groups: list[tuple[list[list[int]], list[int]]],
    multi_tag_mode: bool,
    identity: str,
    frame_idx: int,
    num_frames: int,
    status_note: str,
) -> tuple[np.ndarray, float]:
    """Render current frame, existing/preview masks, per-tag prompt points, and key hints."""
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
    for group_idx, (pts, lbls) in enumerate(tag_groups):
        group_color = TAG_GROUP_COLORS[group_idx % len(TAG_GROUP_COLORS)]
        for pt_idx, ((px, py), lbl) in enumerate(zip(pts, lbls)):
            total_pts += 1
            dx = int(round(px * scale))
            dy = int(round(py * scale))
            fill_color = group_color if lbl == 1 else (0, 0, 255)
            ring_color = (255, 255, 255) if lbl == 1 else group_color
            cv2.circle(disp, (dx, dy), 6, fill_color, -1, cv2.LINE_AA)
            cv2.circle(disp, (dx, dy), 6, ring_color, 1, cv2.LINE_AA)
            if pt_idx == 0:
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

    bar_h = 54
    canvas = np.zeros((disp_h + bar_h, disp_w, 3), dtype=np.uint8)
    canvas[:disp_h] = disp
    canvas[disp_h:] = (28, 28, 28)

    mode_label = "MULTI (LMB=new)" if multi_tag_mode else "SAME (LMB=+pt)"
    line1 = (
        f"ID: {identity} | Frame {frame_idx + 1}/{num_frames} | "
        f"Tags: {len(tag_groups)} ({total_pts} pts) | {mode_label} | {status_note}"
    )
    line2 = "LMB:+pt Shift+LMB:same RMB:-pt | m:mode n:new a/d:step u:undo c:pts x:rst>=cur p:prev Enter:go s:skip q:quit"
    cv2.putText(canvas, line1, (8, disp_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (8, disp_h + 43), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 210, 240), 1, cv2.LINE_AA)
    return canvas, scale


def propagate_from_frame(
    frame_paths: list[Path],
    start_idx: int,
    tag_groups: list[tuple[list[list[int]], list[int]]],
    model_ref: str,
    imgsz: int,
    masks_by_idx: list[np.ndarray],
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
        for pts, lbls in tag_groups:
            predictor = SAM2VideoPredictor(overrides=overrides)
            results = predictor(source=str(tmp_mp4), points=[pts], labels=[lbls])

            for offset, res in enumerate(results):
                target_idx = start_idx + offset
                if target_idx >= len(masks_by_idx):
                    break
                ih, iw = orig_shapes[offset]
                full_mask = rasterize_ultralytics_result_mask(res, height=max_h, width=max_w)
                cropped_mask = full_mask[:ih, :iw]
                masks_by_idx[target_idx] = cv2.bitwise_or(masks_by_idx[target_idx], cropped_mask)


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
        action="store_true",
        help="Skip identities whose masks already exist in out-dir/tag_masks_sam2.",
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

    model_ref = _resolve_model_ref(args.model)
    masks_root = args.out_dir / "tag_masks_sam2"
    previews_dir = args.out_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    sam_single_model = None
    window_name = "SAM2 Tag Masker"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE | getattr(cv2, "WINDOW_GUI_NORMAL", 0))

    try:
        for identity, frame_paths in identities.items():
            id_mask_dir = masks_root / identity
            expected_mask_paths = [id_mask_dir / f"{p.stem}.png" for p in frame_paths]
            if args.resume and all(mp.is_file() for mp in expected_mask_paths):
                print(f"Skipping {identity} (--resume: all {len(frame_paths)} masks exist).")
                continue

            masks_by_idx: list[np.ndarray] = []
            for p, mp in zip(frame_paths, expected_mask_paths):
                img = cv2.imread(str(p))
                if img is None:
                    raise RuntimeError(f"Could not read frame: {p}")
                h, w = img.shape[:2]
                if mp.is_file():
                    loaded = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                    if loaded is not None and loaded.shape[:2] == (h, w):
                        masks_by_idx.append((loaded > 0).astype(np.uint8) * 255)
                        continue
                masks_by_idx.append(np.zeros((h, w), dtype=np.uint8))

            frame_idx = 0
            tag_groups: list[tuple[list[list[int]], list[int]]] = []
            multi_tag_mode = True
            force_new_group = False
            preview_mask: np.ndarray | None = None
            status_note = "Click tags (each LMB=new tag) or 's' to skip"

            state: dict[str, object] = {
                "scale": 1.0,
                "img_w": 1,
                "img_h": 1,
            }

            def on_mouse(event: int, mx: int, my: int, flags: int, _param: object) -> None:
                nonlocal preview_mask, status_note, force_new_group
                if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
                    return
                scale = float(state["scale"])
                img_w = int(state["img_w"])
                img_h = int(state["img_h"])
                ox = int(round(mx / scale))
                oy = int(round(my / scale))
                if ox < 0 or oy < 0 or ox >= img_w or oy >= img_h:
                    return

                if event == cv2.EVENT_RBUTTONDOWN:
                    if not tag_groups:
                        status_note = "Click +pt on a tag first"
                        return
                    tag_groups[-1][0].append([ox, oy])
                    tag_groups[-1][1].append(0)
                    preview_mask = None
                    status_note = f"Added -pt to tag #{len(tag_groups)}"
                    return

                same_tag = bool(flags & cv2.EVENT_FLAG_SHIFTKEY) or not multi_tag_mode
                if not tag_groups or force_new_group or not same_tag:
                    tag_groups.append(([[ox, oy]], [1]))
                    force_new_group = False
                    status_note = f"Added tag #{len(tag_groups)}"
                else:
                    tag_groups[-1][0].append([ox, oy])
                    tag_groups[-1][1].append(1)
                    status_note = f"Added +pt to tag #{len(tag_groups)}"
                preview_mask = None

            cv2.setMouseCallback(window_name, on_mouse)

            quit_all = False
            while True:
                cur_img = cv2.imread(str(frame_paths[frame_idx]))
                if cur_img is None:
                    raise RuntimeError(f"Could not read frame: {frame_paths[frame_idx]}")
                state["img_h"], state["img_w"] = cur_img.shape[:2]

                canvas, disp_scale = _draw_sam2_hud(
                    img_bgr=cur_img,
                    existing_mask=masks_by_idx[frame_idx],
                    preview_mask=preview_mask,
                    tag_groups=tag_groups,
                    multi_tag_mode=multi_tag_mode,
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
                    quit_all = True
                    break
                if key in (ord("a"), ord(",")):
                    if frame_idx > 0:
                        frame_idx -= 1
                        tag_groups.clear()
                        force_new_group = False
                        preview_mask = None
                        status_note = "Stepped back"
                elif key in (ord("d"), ord(".")):
                    if frame_idx < len(frame_paths) - 1:
                        frame_idx += 1
                        tag_groups.clear()
                        force_new_group = False
                        preview_mask = None
                        status_note = "Stepped forward"
                elif key == ord("m"):
                    multi_tag_mode = not multi_tag_mode
                    force_new_group = False
                    status_note = "Mode: MULTI (LMB=new tag)" if multi_tag_mode else "Mode: SAME (LMB=+pt)"
                elif key == ord("n"):
                    force_new_group = True
                    status_note = f"Next LMB starts tag #{len(tag_groups) + 1}"
                elif key == ord("u"):
                    if tag_groups:
                        pts, lbls = tag_groups[-1]
                        pts.pop()
                        lbls.pop()
                        if not pts:
                            tag_groups.pop()
                        preview_mask = None
                        status_note = "Undid point"
                elif key == ord("c"):
                    tag_groups.clear()
                    force_new_group = False
                    preview_mask = None
                    status_note = "Cleared all tags"
                elif key == ord("x"):
                    for idx in range(frame_idx, len(masks_by_idx)):
                        masks_by_idx[idx].fill(0)
                    preview_mask = None
                    status_note = f"Cleared masks from frame {frame_idx + 1}..{len(frame_paths)}"
                elif key == ord("p"):
                    if not tag_groups:
                        status_note = "Add at least 1 point before preview"
                        continue
                    if sam_single_model is None:
                        from ultralytics import SAM

                        sam_single_model = SAM(model_ref)
                    ih, iw = cur_img.shape[:2]
                    combined_preview = np.zeros((ih, iw), dtype=np.uint8)
                    for pts, lbls in tag_groups:
                        res = sam_single_model.predict(
                            cur_img,
                            points=[pts],
                            labels=[lbls],
                            imgsz=args.imgsz,
                            half=False,
                            verbose=False,
                        )
                        if res:
                            tag_mask = rasterize_ultralytics_result_mask(res[0], height=ih, width=iw)
                            combined_preview = cv2.bitwise_or(combined_preview, tag_mask)
                    preview_mask = combined_preview
                    status_note = f"Preview ready ({len(tag_groups)} tags)"
                elif key == ord("s"):
                    id_mask_dir.mkdir(parents=True, exist_ok=True)
                    for mp, m_arr in zip(expected_mask_paths, masks_by_idx):
                        cv2.imwrite(str(mp), m_arr)
                    print(f"  {identity}: saved/skipped ({len(frame_paths)} masks).")
                    break
                elif key in (13, 10, 32):
                    if not tag_groups:
                        status_note = "Click at least 1 tag (or 's' to skip)"
                        continue
                    print(
                        f"  {identity}: tracking {len(tag_groups)} tag(s) with SAM2 "
                        f"from frame {frame_idx + 1}/{len(frame_paths)}..."
                    )
                    propagate_from_frame(
                        frame_paths=frame_paths,
                        start_idx=frame_idx,
                        tag_groups=tag_groups,
                        model_ref=model_ref,
                        imgsz=args.imgsz,
                        masks_by_idx=masks_by_idx,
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
                            cv2.imwrite(str(mp), m_arr)
                        print(f"  {identity}: saved {len(frame_paths)} SAM2 masks.")
                        break
                    if action == "refine":
                        tag_groups.clear()
                        force_new_group = False
                        preview_mask = None
                        status_note = "Select frame & click new/correction tags"
                    elif action == "reset":
                        masks_by_idx = [np.zeros_like(m) for m in masks_by_idx]
                        tag_groups.clear()
                        force_new_group = False
                        preview_mask = None
                        frame_idx = 0
                        status_note = "Masks cleared; click tags to re-track"
                    elif action == "quit":
                        quit_all = True
                        break

            if quit_all:
                print("Exited SAM2 masking early.")
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
