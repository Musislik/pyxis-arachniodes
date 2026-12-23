"""Stage-1 (YOLOv8n) + Stage-2 (Re-ID) enclosure video smoke test.

Runs YOLOv8n ROI detection + lightweight IoU/centroid tracking once per video,
then evaluates Stage-2 fold_0 Re-ID checkpoints on the exact same tracks:
  - Per-track & per-frame cosine similarity to tortoise_A gallery centroid
  - Separation margin vs. fold_0 unseen SOPTOM studio distractors
  - Cross-track cosine similarity matrix (within-video & across-video)
  - Intra-track embedding consistency & temporal Top-1 flip rate (raw vs W=10 smoothed)
  - Single-crop FP32 GPU latency (batch=1) and model size

Saves JSON summary, track crop contact sheet PNG, and optional annotated video
(for visual verification) under artifacts/runs/reid_video_smoke_test/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO

from python.reid.dataset import NEUTRAL_FILL_RGB, downscale_upscale_rgb, letterbox_rgb, rgb_to_tensor
from python.reid.eval import _resolve_device, extract_embeddings
from python.reid.model import TortoiseReIDNet
from python.reid.splits import REPO_ROOT, load_flat_identity_records, load_soptom_records

ROI_X, ROI_Y, ROI_W, ROI_H = 270, 320, 960, 540


@dataclass
class DetectionObs:
    frame_idx: int
    box_xyxy: tuple[float, float, float, float]
    conf: float
    crop_rgb: np.ndarray


@dataclass
class Track:
    track_id: int
    video_name: str
    obs: list[DetectionObs] = field(default_factory=list)
    missed: int = 0

    @property
    def last_box(self) -> tuple[float, float, float, float]:
        return self.obs[-1].box_xyxy

    @property
    def last_frame(self) -> int:
        return self.obs[-1].frame_idx

    @property
    def label(self) -> str:
        stem = Path(self.video_name).stem.replace("_opraveno", "")
        return f"{stem}_T{self.track_id}"


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-6)


def _center_dist(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    acx, acy = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
    bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
    return float(np.hypot(acx - bcx, acy - bcy))


def _crop_with_pad(
    roi_rgb: np.ndarray, box_xyxy: tuple[float, float, float, float], pad_frac: float
) -> np.ndarray:
    h, w = roi_rgb.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    bw, bh = x2 - x1, y2 - y1
    px, py = bw * pad_frac, bh * pad_frac
    cx1 = max(0, int(round(x1 - px)))
    cy1 = max(0, int(round(y1 - py)))
    cx2 = min(w, int(round(x2 + px)))
    cy2 = min(h, int(round(y2 + py)))
    if cx2 <= cx1 or cy2 <= cy1:
        return roi_rgb[max(0, int(y1)) : max(1, int(y2)), max(0, int(x1)) : max(1, int(x2))].copy()
    return roi_rgb[cy1:cy2, cx1:cx2].copy()


def detect_and_track_video(
    detector: YOLO,
    video_path: Path,
    imgsz: tuple[int, int] = (544, 960),
    conf: float = 0.25,
    iou: float = 0.60,
    pad_frac: float = 0.05,
    max_missed: int = 25,
    min_hits: int = 20,
    max_dist_px: float = 90.0,
) -> tuple[list[Track], dict]:
    """Run Stage-1 YOLOv8n on static 960x540 ROI and build stable tracks."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    active: list[Track] = []
    finished: list[Track] = []
    next_id = 0
    frame_idx = 0
    total_dets = 0
    det_frames = 0
    det_times: list[float] = []

    try:
        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            roi_bgr = bgr[ROI_Y : ROI_Y + ROI_H, ROI_X : ROI_X + ROI_W]
            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)

            t0 = time.perf_counter()
            res = detector.predict(
                roi_bgr,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                verbose=False,
            )[0]
            det_times.append((time.perf_counter() - t0) * 1000.0)

            boxes = res.boxes
            dets: list[tuple[tuple[float, float, float, float], float]] = []
            if boxes is not None and len(boxes) > 0:
                det_frames += 1
                for b in boxes:
                    x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
                    c = float(b.conf[0].item())
                    dets.append(((x1, y1, x2, y2), c))
                total_dets += len(dets)

            # Match detections to active tracks greedily by IoU then center distance.
            unmatched_tracks = set(range(len(active)))
            unmatched_dets = set(range(len(dets)))
            candidates: list[tuple[float, int, int]] = []
            for ti, tr in enumerate(active):
                for di, (dbox, _dc) in enumerate(dets):
                    biou = _box_iou(tr.last_box, dbox)
                    cdist = _center_dist(tr.last_box, dbox)
                    if biou >= 0.15 or cdist <= max_dist_px:
                        # Prefer high IoU, break ties by closeness.
                        score = biou - 0.001 * cdist
                        candidates.append((score, ti, di))
            candidates.sort(key=lambda x: -x[0])

            for _score, ti, di in candidates:
                if ti not in unmatched_tracks or di not in unmatched_dets:
                    continue
                unmatched_tracks.remove(ti)
                unmatched_dets.remove(di)
                dbox, dconf = dets[di]
                crop = _crop_with_pad(roi_rgb, dbox, pad_frac=pad_frac)
                active[ti].obs.append(DetectionObs(frame_idx, dbox, dconf, crop))
                active[ti].missed = 0

            still_active: list[Track] = []
            for ti, tr in enumerate(active):
                if ti in unmatched_tracks:
                    tr.missed += 1
                if tr.missed > max_missed:
                    finished.append(tr)
                else:
                    still_active.append(tr)
            active = still_active

            for di in sorted(unmatched_dets):
                dbox, dconf = dets[di]
                crop = _crop_with_pad(roi_rgb, dbox, pad_frac=pad_frac)
                tr = Track(track_id=next_id, video_name=video_path.name)
                next_id += 1
                tr.obs.append(DetectionObs(frame_idx, dbox, dconf, crop))
                active.append(tr)

            frame_idx += 1
    finally:
        cap.release()

    all_tracks = finished + active
    kept = [t for t in all_tracks if len(t.obs) >= min_hits]
    kept.sort(key=lambda t: (-len(t.obs), t.obs[0].frame_idx))

    meta = {
        "video": video_path.name,
        "frames": frame_idx,
        "det_frames": det_frames,
        "det_rate": float(det_frames / max(frame_idx, 1)),
        "total_dets": total_dets,
        "all_tracks_count": len(all_tracks),
        "kept_tracks_count": len(kept),
        "kept_tracks": [],
        "det_ms_mean": float(np.mean(det_times[5:])) if len(det_times) > 5 else float(np.mean(det_times)),
        "det_ms_p95": float(np.percentile(det_times[5:], 95)) if len(det_times) > 5 else float(np.max(det_times)),
    }
    for tr in kept:
        xs = np.array([0.5 * (o.box_xyxy[0] + o.box_xyxy[2]) for o in tr.obs], dtype=np.float32)
        ys = np.array([0.5 * (o.box_xyxy[1] + o.box_xyxy[3]) for o in tr.obs], dtype=np.float32)
        ws = np.array([o.box_xyxy[2] - o.box_xyxy[0] for o in tr.obs], dtype=np.float32)
        hs = np.array([o.box_xyxy[3] - o.box_xyxy[1] for o in tr.obs], dtype=np.float32)
        confs = np.array([o.conf for o in tr.obs], dtype=np.float32)
        step_disp = np.hypot(np.diff(xs), np.diff(ys)) if len(xs) > 1 else np.array([0.0])
        meta["kept_tracks"].append(
            {
                "label": tr.label,
                "hits": len(tr.obs),
                "frame_start": tr.obs[0].frame_idx,
                "frame_end": tr.obs[-1].frame_idx,
                "mean_conf": float(confs.mean()),
                "median_w_px": float(np.median(ws)),
                "median_h_px": float(np.median(hs)),
                "mean_cx": float(xs.mean()),
                "mean_cy": float(ys.mean()),
                "pos_std_px": float(np.hypot(xs.std(), ys.std())),
                "path_len_px": float(step_disp.sum()),
                "bbox_span_px": float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min())),
            }
        )
    return kept, meta


def _save_track_contact_sheet(tracks: list[Track], out_path: Path, samples_per_track: int = 8) -> None:
    """Save visual contact sheet showing evenly spaced crops from each detected track."""
    if not tracks:
        return
    cell = 112
    label_w = 230
    pad = 4
    rows = len(tracks)
    cols = samples_per_track
    canvas = np.full(
        (rows * (cell + pad) + pad, label_w + cols * (cell + pad) + pad, 3), 24, dtype=np.uint8
    )
    for r, tr in enumerate(tracks):
        y0 = pad + r * (cell + pad)
        xs = np.array([0.5 * (o.box_xyxy[0] + o.box_xyxy[2]) for o in tr.obs])
        ys = np.array([0.5 * (o.box_xyxy[1] + o.box_xyxy[3]) for o in tr.obs])
        ws = np.array([o.box_xyxy[2] - o.box_xyxy[0] for o in tr.obs])
        hs = np.array([o.box_xyxy[3] - o.box_xyxy[1] for o in tr.obs])
        span = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
        cv2.putText(
            canvas, tr.label, (8, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA
        )
        cv2.putText(
            canvas,
            f"n={len(tr.obs)} f={tr.obs[0].frame_idx}-{tr.obs[-1].frame_idx}",
            (8, y0 + 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (190, 215, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"med={np.median(ws):.0f}x{np.median(hs):.0f}px span={span:.0f}px",
            (8, y0 + 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (190, 235, 190),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"pos=({xs.mean():.0f},{ys.mean():.0f})",
            (8, y0 + 94),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (220, 200, 170),
            1,
            cv2.LINE_AA,
        )
        idxs = np.linspace(0, len(tr.obs) - 1, cols, dtype=int)
        for c, idx in enumerate(idxs):
            o = tr.obs[int(idx)]
            x0 = label_w + pad + c * (cell + pad)
            lb = letterbox_rgb(o.crop_rgb, size=cell, fill_rgb=NEUTRAL_FILL_RGB)
            cv2.putText(
                lb,
                f"f{o.frame_idx} {o.conf:.2f}",
                (3, 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )
            canvas[y0 : y0 + cell, x0 : x0 + cell] = lb
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


@torch.no_grad()
def _embed_crops(
    model: nn.Module,
    crops_rgb: list[np.ndarray],
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 64,
    downscale_px: int | None = None,
) -> np.ndarray:
    model.eval()
    tensors = [
        rgb_to_tensor(downscale_upscale_rgb(letterbox_rgb(c, size=img_size, fill_rgb=NEUTRAL_FILL_RGB), downscale_px))
        for c in crops_rgb
    ]
    out: list[np.ndarray] = []
    for i in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[i : i + batch_size], dim=0).to(device)
        feats = F.normalize(model(batch), p=2, dim=1)
        out.append(feats.cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def _benchmark_latency(
    model: nn.Module, device: torch.device, img_size: int = 224, warmup: int = 30, iters: int = 200
) -> dict:
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times_ms))
    return {
        "batch1_ms_mean": mean_ms,
        "batch1_ms_p95": float(np.percentile(times_ms, 95)),
        "batch1_fps": float(1000.0 / max(mean_ms, 1e-6)),
    }


def _l2_mean(mat: np.ndarray) -> np.ndarray:
    v = mat.mean(axis=0)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _rolling_smooth_emb(embs: np.ndarray, window: int = 10) -> np.ndarray:
    out = np.empty_like(embs)
    for i in range(len(embs)):
        lo = max(0, i - window + 1)
        out[i] = _l2_mean(embs[lo : i + 1])
    return out


def _flip_rate(preds: np.ndarray) -> float:
    if len(preds) <= 1:
        return 0.0
    return float(np.mean(preds[1:] != preds[:-1]))


def evaluate_reid_on_tracks(
    ckpt_path: Path,
    run_name: str,
    tracks: list[Track],
    tortoise_a_records: list,
    soptom_records: dict[str, list],
    device: torch.device,
    downscale_px: int | None = None,
) -> dict:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    img_size = int(ckpt.get("img_size", 224))
    model = TortoiseReIDNet(
        backbone_name=ckpt["backbone"],
        embedding_dim=int(ckpt.get("embedding_dim", 128)),
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    params = sum(p.numel() for p in model.parameters())
    size_mib = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    latency = _benchmark_latency(model, device, img_size=img_size)

    # Extract tortoise_A gallery centroid
    ta_emb, _ = extract_embeddings(
        model,
        tortoise_a_records,
        {"tortoise_A": 0},
        device,
        img_size=img_size,
        batch_size=32,
        downscale_px=downscale_px,
    )
    ta_centroid = _l2_mean(ta_emb)

    # Extract fold_0 unseen SOPTOM centroids (studio distractors for open-set margin)
    test_ids = list(ckpt.get("test_ids", []))
    distractor_centroids: dict[str, np.ndarray] = {}
    for tid in test_ids:
        if tid not in soptom_records:
            continue
        em, _ = extract_embeddings(
            model,
            soptom_records[tid],
            {tid: 0},
            device,
            img_size=img_size,
            batch_size=32,
            downscale_px=downscale_px,
        )
        distractor_centroids[tid] = _l2_mean(em)

    # Embed all tracks
    track_embs: dict[str, np.ndarray] = {}
    track_centroids: dict[str, np.ndarray] = {}
    track_stats: dict[str, dict] = {}
    for tr in tracks:
        em = _embed_crops(model, [o.crop_rgb for o in tr.obs], device, img_size=img_size, downscale_px=downscale_px)
        cent = _l2_mean(em)
        track_embs[tr.label] = em
        track_centroids[tr.label] = cent

        sim_ta = em @ ta_centroid
        intra_sim = em @ cent
        cent_sim_ta = float(cent @ ta_centroid)
        dist_sims = {k: float(cent @ v) for k, v in distractor_centroids.items()}
        best_dist_id = max(dist_sims, key=dist_sims.get) if dist_sims else None
        best_dist_sim = dist_sims[best_dist_id] if best_dist_id else float("nan")

        # Also smooth embeddings over W=10 frames and check nearest among {tortoise_A} + distractors
        em_sm = _rolling_smooth_emb(em, window=10)
        sim_ta_sm = em_sm @ ta_centroid

        all_cand_names = ["tortoise_A"] + sorted(distractor_centroids.keys())
        all_cand_mat = np.stack(
            [ta_centroid] + [distractor_centroids[k] for k in sorted(distractor_centroids.keys())],
            axis=0,
        )
        preds_raw = np.argmax(em @ all_cand_mat.T, axis=1)
        preds_sm = np.argmax(em_sm @ all_cand_mat.T, axis=1)
        ta_frac_raw = float(np.mean(preds_raw == 0))
        ta_frac_sm = float(np.mean(preds_sm == 0))

        # Build distribution of top-1 votes (raw)
        vote_counts: dict[str, int] = {}
        for p in preds_raw.tolist():
            nm = all_cand_names[p]
            vote_counts[nm] = vote_counts.get(nm, 0) + 1

        track_stats[tr.label] = {
            "hits": int(len(em)),
            "centroid_sim_tortoise_A": cent_sim_ta,
            "frame_sim_tortoise_A_mean": float(sim_ta.mean()),
            "frame_sim_tortoise_A_std": float(sim_ta.std()),
            "frame_sim_tortoise_A_p10": float(np.percentile(sim_ta, 10)),
            "frame_sim_tortoise_A_p90": float(np.percentile(sim_ta, 90)),
            "frame_sim_tortoise_A_smooth10_mean": float(sim_ta_sm.mean()),
            "intra_track_cos_mean": float(intra_sim.mean()),
            "intra_track_cos_p10": float(np.percentile(intra_sim, 10)),
            "best_distractor_id": best_dist_id,
            "best_distractor_sim": float(best_dist_sim),
            "margin_tortoise_A_vs_soptom": float(cent_sim_ta - best_dist_sim),
            "raw_vote_tortoise_A_pct": ta_frac_raw,
            "smooth10_vote_tortoise_A_pct": ta_frac_sm,
            "raw_top1_flip_rate": _flip_rate(preds_raw),
            "smooth10_top1_flip_rate": _flip_rate(preds_sm),
            "raw_votes": dict(sorted(vote_counts.items(), key=lambda x: -x[1])),
        }

    # Cross-track cosine similarity matrix (track centroids)
    labels = [t.label for t in tracks]
    cross_sim: dict[str, dict[str, float]] = {}
    for la in labels:
        cross_sim[la] = {}
        for lb in labels:
            cross_sim[la][lb] = float(track_centroids[la] @ track_centroids[lb])

    # Frame-level separability between tracks from the same video (pair AUC proxy: intra vs inter)
    same_video_pairs: dict[str, dict] = {}
    by_video: dict[str, list[str]] = {}
    for t in tracks:
        by_video.setdefault(t.video_name, []).append(t.label)
    for vname, tlabels in by_video.items():
        if len(tlabels) >= 2:
            a, b = tlabels[0], tlabels[1]
            ea, eb = track_embs[a], track_embs[b]
            inter_mat = ea @ eb.T
            intra_a = float((ea @ track_centroids[a]).mean())
            intra_b = float((eb @ track_centroids[b]).mean())
            # Also binary discrimination accuracy between Track A centroid vs Track B centroid
            ca, cb = track_centroids[a], track_centroids[b]
            cmat = np.stack([ca, cb], axis=0)
            pa_raw = np.argmax(ea @ cmat.T, axis=1)
            pb_raw = np.argmax(eb @ cmat.T, axis=1)
            pa_sm = np.argmax(_rolling_smooth_emb(ea, 10) @ cmat.T, axis=1)
            pb_sm = np.argmax(_rolling_smooth_emb(eb, 10) @ cmat.T, axis=1)
            same_video_pairs[vname] = {
                "tracks": [a, b],
                "centroid_cos_sim": float(ca @ cb),
                "centroid_cos_dist": float(1.0 - ca @ cb),
                "frame_inter_sim_mean": float(inter_mat.mean()),
                "frame_inter_sim_max": float(inter_mat.max()),
                "intra_cos_mean": float(0.5 * (intra_a + intra_b)),
                "ab_sep_raw_acc": float(0.5 * (np.mean(pa_raw == 0) + np.mean(pb_raw == 1))),
                "ab_sep_smooth10_acc": float(0.5 * (np.mean(pa_sm == 0) + np.mean(pb_sm == 1))),
                "ab_flip_raw": float(0.5 * (_flip_rate(pa_raw) + _flip_rate(pb_raw))),
                "ab_flip_smooth10": float(0.5 * (_flip_rate(pa_sm) + _flip_rate(pb_sm))),
            }

    return {
        "run": run_name,
        "checkpoint": str(ckpt_path),
        "backbone": ckpt["backbone"],
        "best_epoch": int(ckpt.get("epoch", -1)),
        "params": int(params),
        "ckpt_size_mib": float(size_mib),
        "latency": latency,
        "tortoise_A_internal_consistency": float((ta_emb @ ta_centroid).mean()),
        "tracks": track_stats,
        "cross_track_centroid_cos_sim": cross_sim,
        "within_video_pair_sep": same_video_pairs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 + Stage-2 enclosure video smoke test.")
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
            "reid_resnet18_supcon_baseline",
            "reid_mobilenetv2_triplet_baseline",
            "reid_resnet18_triplet_baseline",
            "reid_mobilenetv2_supcon_baseline",
        ],
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--min-hits", type=int, default=20)
    parser.add_argument("--pad-frac", type=float, default=0.05)
    parser.add_argument(
        "--downscale-px",
        type=int,
        default=150,
        help="Downscale-upscale target square size matching largest video tortoise (0 disables).",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/runs/reid_video_smoke_test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    downscale_px = args.downscale_px if args.downscale_px > 0 else None

    device = _resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Stage-1] Loading YOLOv8n detector: {args.detector}")
    detector = YOLO(str(args.detector))
    all_tracks: list[Track] = []
    video_meta: list[dict] = []
    for vp in args.videos:
        print(f"[Stage-1] Detecting & tracking {vp.name} (ROI {ROI_W}x{ROI_H} @ {ROI_X},{ROI_Y}) ...")
        tracks, meta = detect_and_track_video(
            detector, vp, conf=args.conf, pad_frac=args.pad_frac, min_hits=args.min_hits
        )
        all_tracks.extend(tracks)
        video_meta.append(meta)
        print(
            f"  frames={meta['frames']} det_rate={meta['det_rate']*100:.1f}% "
            f"det_ms={meta['det_ms_mean']:.2f}ms kept_tracks={[t['label'] + ':' + str(t['hits']) for t in meta['kept_tracks']]}"
        )

    sheet_path = args.out_dir / "track_crops_contact_sheet.png"
    _save_track_contact_sheet(all_tracks, sheet_path, samples_per_track=8)
    print(f"[Stage-1] Saved track contact sheet: {sheet_path}")

    tortoise_a_records = load_flat_identity_records(REPO_ROOT / "photo/gallery/tortoise_A/selected", "tortoise_A")
    soptom_records = load_soptom_records(REPO_ROOT / "photo/re-id_work/06_final")

    results: list[dict] = []
    for run_name in args.runs:
        ckpt_path = REPO_ROOT / "artifacts/runs" / run_name / f"fold_{args.fold}" / "best.pt"
        if not ckpt_path.is_file():
            print(f"[WARN] Missing {ckpt_path}")
            continue
        print(f"[Stage-2] Evaluating {run_name} (fold_{args.fold}) ...")
        res = evaluate_reid_on_tracks(
            ckpt_path=ckpt_path,
            run_name=run_name,
            tracks=all_tracks,
            tortoise_a_records=tortoise_a_records,
            soptom_records=soptom_records,
            device=device,
            downscale_px=downscale_px,
        )
        results.append(res)

    report = {
        "fold": args.fold,
        "detector": str(args.detector),
        "roi": {"x": ROI_X, "y": ROI_Y, "w": ROI_W, "h": ROI_H},
        "pad_frac": args.pad_frac,
        "stage1": video_meta,
        "stage2": results,
    }
    json_path = args.out_dir / "video_smoke_test_summary.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Pretty console summary
    print("\n=== Stage-2 Enclosure Video Smoke Test (fold_0) ===")
    for res in results:
        lat = res["latency"]
        print(
            f"\n[{res['run']}] {res['backbone']} | {res['ckpt_size_mib']:.1f} MiB | "
            f"{lat['batch1_ms_mean']:.2f} ms/crop ({lat['batch1_fps']:.0f} FPS) | "
            f"tortoise_A intra_cos={res['tortoise_A_internal_consistency']:.3f}"
        )
        for lbl, ts in res["tracks"].items():
            print(
                f"  {lbl:14s} (n={ts['hits']:4d}) | cent_sim(tA)={ts['centroid_sim_tortoise_A']:+.3f} "
                f"(frame {ts['frame_sim_tortoise_A_mean']:+.3f}±{ts['frame_sim_tortoise_A_std']:.3f}) | "
                f"margin_vs_SOPTOM={ts['margin_tortoise_A_vs_soptom']:+.3f} (best_neg={ts['best_distractor_id']}:{ts['best_distractor_sim']:+.3f}) | "
                f"intra_cos={ts['intra_track_cos_mean']:.3f} | "
                f"vote_tA raw={ts['raw_vote_tortoise_A_pct']*100:4.1f}% sm10={ts['smooth10_vote_tortoise_A_pct']*100:4.1f}% | "
                f"flip raw={ts['raw_top1_flip_rate']*100:4.1f}% sm10={ts['smooth10_top1_flip_rate']*100:4.1f}%"
            )
        for vname, pair in res["within_video_pair_sep"].items():
            print(
                f"  Within {vname}: {pair['tracks'][0]} vs {pair['tracks'][1]} | "
                f"cos_sim={pair['centroid_cos_sim']:+.3f} (dist={pair['centroid_cos_dist']:.3f}) | "
                f"sep_acc raw={pair['ab_sep_raw_acc']*100:5.1f}% sm10={pair['ab_sep_smooth10_acc']*100:5.1f}% | "
                f"flip raw={pair['ab_flip_raw']*100:4.1f}% sm10={pair['ab_flip_smooth10']*100:4.1f}%"
            )
    print(f"\nSaved summary: {json_path}")
    print(f"Saved contact sheet: {sheet_path}")


if __name__ == "__main__":
    main()
