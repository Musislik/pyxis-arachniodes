"""Render annotated enclosure ROI videos for Stage-1 (YOLOv8n) + Stage-2 (Re-ID).

Runs YOLOv8n ROI detection once per input video, then renders one annotated MP4
per Stage-2 fold_0 model showing each detected tortoise's predicted top-1 identity
(among tortoise_A + fold_0 unseen SOPTOM gallery prototypes), softmax probability
(temperature-scaled cosine similarity), raw cosine similarity, and track ID.

Outputs: artifacts/runs/reid_video_smoke_test/annotated_videos/<video>_<run>_fold0.mp4
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

from python.eval.video_smoke_test import (
    ROI_H,
    ROI_W,
    ROI_X,
    ROI_Y,
    _box_iou,
    _center_dist,
    _crop_with_pad,
    _l2_mean,
)
from python.reid.dataset import NEUTRAL_FILL_RGB, downscale_upscale_rgb, letterbox_rgb, rgb_to_tensor
from python.reid.eval import _resolve_device, extract_embeddings
from python.reid.model import TortoiseReIDNet
from python.reid.splits import REPO_ROOT, load_flat_identity_records, load_soptom_records

SHORT_RUN_NAME = {
    "reid_resnet18_supcon_baseline": "resnet18_supcon",
    "reid_resnet18_triplet_baseline": "resnet18_triplet",
    "reid_mobilenetv2_supcon_baseline": "mobilenetv2_supcon",
    "reid_mobilenetv2_triplet_baseline": "mobilenetv2_triplet",
}

# BGR colors for clear readability
COL_TORTOISE_A = (46, 204, 113)   # green
COL_TORTOISE_B = (255, 191, 0)    # cyan-blue
COL_OTHER = (0, 140, 255)         # orange


def _softmax_np(x: np.ndarray, temp: float = 0.1) -> np.ndarray:
    z = (x - float(x.max())) / max(temp, 1e-6)
    e = np.exp(z)
    return e / max(float(e.sum()), 1e-12)


def _detect_video_frames(
    detector: YOLO,
    video_path: Path,
    imgsz: tuple[int, int] = (544, 960),
    conf: float = 0.25,
    iou: float = 0.60,
    pad_frac: float = 0.05,
    max_missed: int = 25,
    max_dist_px: float = 90.0,
) -> tuple[float, list[list[tuple[int, tuple[float, float, float, float], float, np.ndarray]]]]:
    """Return (fps, per_frame_dets) where each det is (track_id, box_xyxy, conf, crop_rgb)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0.0:
        fps = 4.0

    active: list[dict] = []
    next_id = 0
    per_frame: list[list[tuple[int, tuple[float, float, float, float], float, np.ndarray]]] = []

    try:
        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            roi_bgr = bgr[ROI_Y : ROI_Y + ROI_H, ROI_X : ROI_X + ROI_W]
            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
            res = detector.predict(roi_bgr, imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0]

            dets: list[tuple[tuple[float, float, float, float], float]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes:
                    x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
                    dets.append(((x1, y1, x2, y2), float(b.conf[0].item())))

            unmatched_tr = set(range(len(active)))
            unmatched_d = set(range(len(dets)))
            cands: list[tuple[float, int, int]] = []
            for ti, tr in enumerate(active):
                for di, (dbox, _dc) in enumerate(dets):
                    biou = _box_iou(tr["box"], dbox)
                    cdist = _center_dist(tr["box"], dbox)
                    if biou >= 0.15 or cdist <= max_dist_px:
                        cands.append((biou - 0.001 * cdist, ti, di))
            cands.sort(key=lambda x: -x[0])

            frame_out: list[tuple[int, tuple[float, float, float, float], float, np.ndarray]] = []
            for _s, ti, di in cands:
                if ti not in unmatched_tr or di not in unmatched_d:
                    continue
                unmatched_tr.remove(ti)
                unmatched_d.remove(di)
                dbox, dconf = dets[di]
                active[ti]["box"] = dbox
                active[ti]["missed"] = 0
                crop = _crop_with_pad(roi_rgb, dbox, pad_frac=pad_frac)
                frame_out.append((active[ti]["id"], dbox, dconf, crop))

            new_active = []
            for ti, tr in enumerate(active):
                if ti in unmatched_tr:
                    tr["missed"] += 1
                if tr["missed"] <= max_missed:
                    new_active.append(tr)
            active = new_active

            for di in sorted(unmatched_d):
                dbox, dconf = dets[di]
                tid = next_id
                next_id += 1
                active.append({"id": tid, "box": dbox, "missed": 0})
                crop = _crop_with_pad(roi_rgb, dbox, pad_frac=pad_frac)
                frame_out.append((tid, dbox, dconf, crop))

            per_frame.append(frame_out)
    finally:
        cap.release()
    return fps, per_frame


@torch.no_grad()
def _embed_model_all_dets(
    model: TortoiseReIDNet,
    per_frame: list[list[tuple[int, tuple[float, float, float, float], float, np.ndarray]]],
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 64,
    downscale_px: int | None = None,
) -> dict[tuple[int, int], np.ndarray]:
    """Return {(frame_idx, det_idx): L2-normalized embedding} for every detection."""
    keys: list[tuple[int, int]] = []
    tensors: list[torch.Tensor] = []
    for fidx, dets in enumerate(per_frame):
        for didx, (_tid, _box, _cf, crop) in enumerate(dets):
            keys.append((fidx, didx))
            sq = letterbox_rgb(crop, size=img_size, fill_rgb=NEUTRAL_FILL_RGB)
            sq = downscale_upscale_rgb(sq, downscale_px)
            tensors.append(rgb_to_tensor(sq))

    out: dict[tuple[int, int], np.ndarray] = {}
    for i in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[i : i + batch_size], dim=0).to(device)
        feats = F.normalize(model(batch), p=2, dim=1).cpu().numpy()
        for k, f in zip(keys[i : i + batch_size], feats):
            out[k] = f
    return out


def _draw_box_label(
    frame: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    line1: str,
    line2: str,
    color: tuple[int, int, int],
) -> None:
    h, w = frame.shape[:2]
    x1 = max(0, min(int(round(box_xyxy[0])), w - 1))
    y1 = max(0, min(int(round(box_xyxy[1])), h - 1))
    x2 = max(0, min(int(round(box_xyxy[2])), w - 1))
    y2 = max(0, min(int(round(box_xyxy[3])), h - 1))

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.48
    th = 1
    (tw1, th1), _ = cv2.getTextSize(line1, font, fs, th)
    (tw2, th2), _ = cv2.getTextSize(line2, font, fs, th)
    bw = max(tw1, tw2) + 8
    bh = th1 + th2 + 12

    by1 = y1 - bh - 2
    if by1 < 34:
        by1 = y2 + 2
    if by1 + bh > h:
        by1 = max(34, h - bh)
    bx1 = max(0, min(x1, w - bw))

    cv2.rectangle(frame, (bx1, by1), (bx1 + bw, by1 + bh), (20, 20, 20), cv2.FILLED)
    cv2.rectangle(frame, (bx1, by1), (bx1 + bw, by1 + bh), color, 1)
    cv2.putText(frame, line1, (bx1 + 4, by1 + th1 + 3), font, fs, color, th, cv2.LINE_AA)
    cv2.putText(frame, line2, (bx1 + 4, by1 + th1 + th2 + 8), font, fs, (235, 235, 235), th, cv2.LINE_AA)


def render_model_video(
    video_path: Path,
    out_path: Path,
    fps: float,
    per_frame: list[list[tuple[int, tuple[float, float, float, float], float, np.ndarray]]],
    embs: dict[tuple[int, int], np.ndarray],
    cand_names: list[str],
    cand_mat: np.ndarray,
    model_title: str,
    smooth_window: int = 10,
    softmax_temp: float = 0.1,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (ROI_W, ROI_H))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open VideoWriter: {out_path}")

    track_hist: dict[int, list[np.ndarray]] = {}
    total_frames = len(per_frame)

    try:
        for fidx in range(total_frames):
            ret, bgr = cap.read()
            if not ret:
                break
            frame = bgr[ROI_Y : ROI_Y + ROI_H, ROI_X : ROI_X + ROI_W].copy()

            # Header bar
            cv2.rectangle(frame, (0, 0), (ROI_W, 30), (18, 18, 18), cv2.FILLED)
            legend = "green=tortoise_A cyan=tortoise_B" if "tortoise_B" in cand_names else "green=tortoise_A orange=SOPTOM"
            header = (
                f"{model_title} | {video_path.stem} | f={fidx+1}/{total_frames} | "
                f"smooth W={smooth_window} | {legend}"
            )
            cv2.putText(frame, header, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1, cv2.LINE_AA)

            for didx, (tid, box_xyxy, dconf, _crop) in enumerate(per_frame[fidx]):
                emb = embs[(fidx, didx)]
                hist = track_hist.setdefault(tid, [])
                hist.append(emb)
                if len(hist) > smooth_window:
                    hist.pop(0)
                sm_emb = _l2_mean(np.stack(hist, axis=0))

                sims = sm_emb @ cand_mat.T
                probs = _softmax_np(sims, temp=softmax_temp)
                top_idx = int(np.argmax(sims))
                top_name = cand_names[top_idx]
                top_prob = float(probs[top_idx]) * 100.0
                top_sim = float(sims[top_idx])

                if top_name == "tortoise_A":
                    color = COL_TORTOISE_A
                elif top_name == "tortoise_B":
                    color = COL_TORTOISE_B
                else:
                    color = COL_OTHER
                line1 = f"T{tid}: {top_name} ({top_prob:.0f}%)"
                if cand_names == ["tortoise_A", "tortoise_B"]:
                    line2 = f"A={float(sims[0]):+.2f} B={float(sims[1]):+.2f} det={dconf:.2f}"
                else:
                    line2 = f"cos={top_sim:+.2f} det={dconf:.2f}"
                _draw_box_label(frame, box_xyxy, line1, line2, color)

            writer.write(frame)
    finally:
        cap.release()
        writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render annotated Re-ID videos per model.")
    parser.add_argument(
        "--detector",
        type=Path,
        default=REPO_ROOT / "artifacts/runs/yolov8n_tortoise_roi960/weights/best.pt",
    )
    parser.add_argument(
        "--videos",
        nargs="+",
        type=Path,
        default=[
            REPO_ROOT / "photo/videos/hiv00057_opraveno.mp4",
            REPO_ROOT / "photo/videos/hiv00059_opraveno.mp4",
        ],
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        default=[
            "reid_mobilenetv2_supcon_baseline",
            "reid_mobilenetv2_triplet_baseline",
            "reid_resnet18_supcon_baseline",
            "reid_resnet18_triplet_baseline",
        ],
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--smooth-window", type=int, default=10)
    parser.add_argument("--softmax-temp", type=float, default=0.1)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "artifacts/runs/reid_video_ab_test/annotated_videos",
    )
    parser.add_argument(
        "--gallery-mode",
        choices=["ab", "a_vs_soptom"],
        default="ab",
        help="'ab' compares tortoise_A vs tortoise_B only (using artifacts/gallery/*.npz if present).",
    )
    parser.add_argument("--gallery-dir", type=Path, default=REPO_ROOT / "artifacts/gallery")
    parser.add_argument(
        "--use-body-masks",
        action="store_true",
        help="Use Phase-1 SAM2 body_masks with pure black background and black letterbox (bypasses cached .npz).",
    )
    parser.add_argument(
        "--downscale-px",
        type=int,
        default=150,
        help="Downscale-upscale target square size matching largest video tortoise (0 disables).",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    downscale_px = args.downscale_px if args.downscale_px > 0 else None

    device = _resolve_device(args.device)
    detector = YOLO(str(args.detector))
    tortoise_a_recs = load_flat_identity_records(REPO_ROOT / "photo/gallery/tortoise_A/selected", "tortoise_A")
    tortoise_b_recs = load_flat_identity_records(REPO_ROOT / "photo/gallery/tortoise_B/selected", "tortoise_B")
    soptom_recs = load_soptom_records(REPO_ROOT / "photo/re-id_work/06_final")

    if args.use_body_masks:
        from python.eval.verify_phase1_gallery import (
            BLACK_FILL_RGB,
            _embed_rgb_list,
            _load_gallery_images,
        )

        ta_masked = _load_gallery_images(
            REPO_ROOT / "photo/gallery/tortoise_A/selected",
            REPO_ROOT / "photo/gallery/tortoise_A/body_masks",
            apply_mask=True,
        )
        tb_masked = _load_gallery_images(
            REPO_ROOT / "photo/gallery/tortoise_B/selected",
            REPO_ROOT / "photo/gallery/tortoise_B/body_masks",
            apply_mask=True,
        )
        print(
            f"[Gallery] Using body_masks (black bg): tortoise_A={len(ta_masked)}, tortoise_B={len(tb_masked)}"
        )

    # Detect once per video
    video_cache: list[tuple[Path, float, list]] = []
    for vp in args.videos:
        print(f"[Stage-1] Detecting & tracking {vp.name} ...")
        fps, per_frame = _detect_video_frames(detector, vp)
        n_dets = sum(len(x) for x in per_frame)
        print(f"  {len(per_frame)} frames, {fps:.2f} FPS, {n_dets} detections")
        video_cache.append((vp, fps, per_frame))

    # Render one video per (model, video)
    for run_name in args.runs:
        ckpt_path = REPO_ROOT / "artifacts/runs" / run_name / f"fold_{args.fold}" / "best.pt"
        if not ckpt_path.is_file():
            print(f"[WARN] Missing {ckpt_path}")
            continue
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        img_size = int(ckpt.get("img_size", 224))
        model = TortoiseReIDNet(
            backbone_name=ckpt["backbone"],
            embedding_dim=int(ckpt.get("embedding_dim", 128)),
            pretrained=False,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()

        if args.gallery_mode == "ab":
            if args.use_body_masks:
                ea = _embed_rgb_list(
                    model, [x[1] for x in ta_masked], device, img_size=img_size,
                    fill_rgb=BLACK_FILL_RGB, downscale_px=downscale_px,
                )
                eb = _embed_rgb_list(
                    model, [x[1] for x in tb_masked], device, img_size=img_size,
                    fill_rgb=BLACK_FILL_RGB, downscale_px=downscale_px,
                )
                cand_names = ["tortoise_A", "tortoise_B"]
                cand_mat = np.stack([_l2_mean(ea), _l2_mean(eb)], axis=0)
            else:
                npz_path = args.gallery_dir / f"tortoise_ab_{run_name}_fold{args.fold}.npz"
                if npz_path.is_file() and downscale_px is None:
                    data = np.load(npz_path, allow_pickle=False)
                    cand_names = [str(x) for x in data["identities"].tolist()]
                    cand_mat = data["centroids"].astype(np.float32)
                else:
                    ea, _ = extract_embeddings(
                        model, tortoise_a_recs, {"tortoise_A": 0}, device,
                        img_size=img_size, batch_size=32, downscale_px=downscale_px,
                    )
                    eb, _ = extract_embeddings(
                        model, tortoise_b_recs, {"tortoise_B": 1}, device,
                        img_size=img_size, batch_size=32, downscale_px=downscale_px,
                    )
                    cand_names = ["tortoise_A", "tortoise_B"]
                    cand_mat = np.stack([_l2_mean(ea), _l2_mean(eb)], axis=0)
        else:
            cand_names = ["tortoise_A"]
            ta_e, _ = extract_embeddings(
                model, tortoise_a_recs, {"tortoise_A": 0}, device,
                img_size=img_size, batch_size=32, downscale_px=downscale_px,
            )
            cand_vecs = [_l2_mean(ta_e)]
            for tid in sorted(ckpt.get("test_ids", [])):
                if tid in soptom_recs:
                    em, _ = extract_embeddings(
                        model, soptom_recs[tid], {tid: 0}, device,
                        img_size=img_size, batch_size=32, downscale_px=downscale_px,
                    )
                    cand_names.append(tid)
                    cand_vecs.append(_l2_mean(em))
            cand_mat = np.stack(cand_vecs, axis=0)

        short = SHORT_RUN_NAME.get(run_name, run_name)
        for vp, fps, per_frame in video_cache:
            vstem = vp.stem.replace("_opraveno", "")
            out_path = args.out_dir / f"{vstem}_{short}_fold{args.fold}.mp4"
            print(f"[Render] {out_path.name} ...")
            embs = _embed_model_all_dets(model, per_frame, device, img_size=img_size, downscale_px=downscale_px)
            render_model_video(
                video_path=vp,
                out_path=out_path,
                fps=fps,
                per_frame=per_frame,
                embs=embs,
                cand_names=cand_names,
                cand_mat=cand_mat,
                model_title=f"{short} (fold_{args.fold})",
                smooth_window=args.smooth_window,
                softmax_temp=args.softmax_temp,
            )

    print(f"\nDone! Saved annotated videos to: {args.out_dir}")


if __name__ == "__main__":
    main()
