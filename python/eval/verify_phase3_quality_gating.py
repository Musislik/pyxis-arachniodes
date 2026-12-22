"""Phase 3 Verification: Quality Gating + Top-3 + CSLS + Open-Set Unknown Threshold + Video Rendering.

Evaluates raw per-frame (NO temporal smoothing) Re-ID on hiv00057 & hiv00059
against the full open-set gallery (tortoise_A + tortoise_B + 18 SOPTOM 06_final identities),
using the Phase 1 SAM2-masked + Gray-World WB black-background gallery (no downscale, no bg_pool on gallery).

Pipeline per detection:
  1. Quality Gate (before Re-ID):
       - det_conf >= min_conf (default 0.50)
       - min(bw, bh) >= min_side_px (default 30 px)
       - overexp_ratio (V >= 246 & S <= 24) <= max_overexp (default 0.15)
       - mean_v >= min_v (default 28.0)
       - laplacian_var >= min_lap_var (default 20.0)
     Rejected crops are still tracked/drawn in grey (SKIP:<reason>), but abstain from Re-ID.
  2. Open-Set Matching (Top-3 + CSLS):
       - Top-3 mean cosine similarity against every gallery identity (A, B, 18 SOPTOM)
       - CSLS hubness subtraction using impostor + 05_bg_pool cohort (no S-Norm)
  3. Open-Set Unknown Threshold:
       - top1_raw_cos >= tau_cos (default 0.38)
       - top1_csls >= tau_csls (default 0.05)
       - (top1_csls - top2_csls) >= tau_margin (default 0.04)
     Failing frames are marked UNKNOWN (yellow).

Outputs:
  - artifacts/runs/phase3_quality_gating/phase3_summary.json
  - artifacts/runs/phase3_quality_gating/annotated_videos/<video>_<model>_fold0.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from python.eval.render_reid_videos import (
    COL_OTHER,
    COL_TORTOISE_A,
    COL_TORTOISE_B,
    SHORT_RUN_NAME,
    _detect_video_frames,
    _draw_box_label,
    _embed_model_all_dets,
)
from python.eval.verify_phase1_gallery import (
    BLACK_FILL_RGB,
    RUNS,
    _embed_rgb_list,
    _load_gallery_images,
)
from python.eval.verify_phase2_matching import (
    _apply_csls,
    _fit_cohort_stats,
    _load_bg_pool_images,
    _score_matrix_topk,
)
from python.eval.video_smoke_test import ROI_H, ROI_W, ROI_X, ROI_Y
from python.reid.dataset import NEUTRAL_FILL_RGB
from python.reid.eval import _resolve_device, extract_embeddings
from python.reid.model import TortoiseReIDNet
from python.reid.splits import REPO_ROOT, load_soptom_records

COL_SKIP = (150, 150, 150)     # grey (quality-gated)
COL_UNKNOWN = (0, 220, 255)    # yellow (open-set unknown)


def assess_crop_quality(
    crop_rgb: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    det_conf: float,
    min_conf: float = 0.50,
    min_side_px: float = 30.0,
    max_overexp: float = 0.15,
    min_v: float = 28.0,
    min_lap_var: float = 20.0,
) -> tuple[bool, str, dict[str, float]]:
    """Return (passed, reason, metrics) for a single detection crop."""
    bw = float(box_xyxy[2] - box_xyxy[0])
    bh = float(box_xyxy[3] - box_xyxy[1])
    min_side = min(bw, bh)

    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    overexp = float(np.mean((v >= 246) & (s <= 24)))
    mean_v = float(v.mean())
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    metrics = {
        "det_conf": float(det_conf),
        "min_side": min_side,
        "overexp": overexp,
        "mean_v": mean_v,
        "lap_var": lap_var,
    }

    if det_conf < min_conf:
        return False, "low_conf", metrics
    if min_side < min_side_px:
        return False, "small", metrics
    if overexp > max_overexp:
        return False, "overexp", metrics
    if mean_v < min_v:
        return False, "dark", metrics
    if lap_var < min_lap_var:
        return False, "blur", metrics
    return True, "ok", metrics


def _offline_csls_stats(
    id_names: list[str],
    id_embs: dict[str, np.ndarray],
    bg_embs: np.ndarray,
    cohort_stats: dict[str, np.ndarray],
    k: int = 3,
) -> dict[str, float]:
    """Compute offline LOO positive & bg_pool negative stats in Top-k + CSLS space (zero video leakage)."""
    bg_raw = _score_matrix_topk(bg_embs, id_names, id_embs, k=k)
    bg_csls = _apply_csls(bg_raw, cohort_stats)
    bg_ord = np.argsort(-bg_csls, axis=1)
    rows = np.arange(len(bg_embs))
    bg_top1_csls = bg_csls[rows, bg_ord[:, 0]]
    bg_top1_raw = bg_raw[rows, bg_ord[:, 0]]
    bg_margin = bg_top1_csls - bg_csls[rows, bg_ord[:, 1]]

    pos_ok, pos_raw, pos_csls, pos_margin = [], [], [], []
    for tidx, tnm in enumerate(["tortoise_A", "tortoise_B"]):
        embs = id_embs[tnm]
        for i in range(len(embs)):
            q = embs[i : i + 1]
            tmp = dict(id_embs)
            tmp[tnm] = np.delete(embs, i, axis=0)
            r = _score_matrix_topk(q, id_names, tmp, k=k)
            c = _apply_csls(r, cohort_stats)[0]
            ord_i = np.argsort(-c)
            pos_ok.append(int(ord_i[0]) == tidx)
            pos_raw.append(float(r[0, ord_i[0]]))
            pos_csls.append(float(c[ord_i[0]]))
            pos_margin.append(float(c[ord_i[0]] - c[ord_i[1]]))

    return {
        "loo_ab_acc": float(np.mean(pos_ok)),
        "pos_raw_p10": float(np.percentile(pos_raw, 10)),
        "pos_csls_p10": float(np.percentile(pos_csls, 10)),
        "pos_csls_med": float(np.median(pos_csls)),
        "pos_margin_p10": float(np.percentile(pos_margin, 10)),
        "bg_raw_p95": float(np.percentile(bg_top1_raw, 95)),
        "bg_csls_p95": float(np.percentile(bg_top1_csls, 95)),
        "bg_margin_p95": float(np.percentile(bg_margin, 95)),
    }


def _classify_det(
    emb: np.ndarray,
    id_names: list[str],
    id_embs: dict[str, np.ndarray],
    cohort_stats: dict[str, np.ndarray],
    topk: int,
    tau_cos: float,
    tau_csls: float,
    tau_margin: float,
) -> dict:
    """Classify a single frame embedding with Top-k + CSLS + open-set Unknown gate."""
    q = emb[None, :]
    raw = _score_matrix_topk(q, id_names, id_embs, k=topk)
    csls = _apply_csls(raw, cohort_stats)[0]
    raw0 = raw[0]

    order = np.argsort(-csls)
    i1, i2 = int(order[0]), int(order[1])
    top1_name = id_names[i1]
    top1_raw = float(raw0[i1])
    top1_csls = float(csls[i1])
    margin = float(csls[i1] - csls[i2])

    accepted = (top1_raw >= tau_cos) and (top1_csls >= tau_csls) and (margin >= tau_margin)
    return {
        "pred": top1_name if accepted else "UNKNOWN",
        "raw_top1_name": top1_name,
        "accepted": accepted,
        "top1_raw": top1_raw,
        "top1_csls": top1_csls,
        "margin_csls": margin,
        "csls_A": float(csls[0]),
        "csls_B": float(csls[1]),
    }


def render_phase3_video(
    video_path: Path,
    out_path: Path,
    fps: float,
    per_frame: list[list[tuple[int, tuple[float, float, float, float], float, np.ndarray]]],
    det_results: dict[tuple[int, int], dict],
    model_title: str,
) -> None:
    """Render annotated MP4 showing quality gating + raw Top-3 + CSLS + Unknown predictions."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (ROI_W, ROI_H))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open VideoWriter: {out_path}")

    total_frames = len(per_frame)
    try:
        for fidx in range(total_frames):
            ret, bgr = cap.read()
            if not ret:
                break
            frame = bgr[ROI_Y : ROI_Y + ROI_H, ROI_X : ROI_X + ROI_W].copy()

            # Header bar
            cv2.rectangle(frame, (0, 0), (ROI_W, 30), (18, 18, 18), cv2.FILLED)
            header = (
                f"Phase3 QGate+Top3+CSLS (raw) | {model_title} | {video_path.stem} | "
                f"f={fidx+1}/{total_frames} | grn=A cyn=B org=SOP yel=UNK gry=SKIP"
            )
            cv2.putText(frame, header, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 240, 240), 1, cv2.LINE_AA)

            for didx, (tid, box_xyxy, dconf, _crop) in enumerate(per_frame[fidx]):
                info = det_results[(fidx, didx)]
                qm = info["q_metrics"]
                if not info["q_pass"]:
                    color = COL_SKIP
                    line1 = f"T{tid}: SKIP ({info['q_reason']})"
                    line2 = f"ov={qm['overexp']*100:.0f}% v={qm['mean_v']:.0f} c={dconf:.2f}"
                else:
                    pred = info["pred"]
                    if pred == "tortoise_A":
                        color = COL_TORTOISE_A
                    elif pred == "tortoise_B":
                        color = COL_TORTOISE_B
                    elif pred == "UNKNOWN":
                        color = COL_UNKNOWN
                    else:
                        color = COL_OTHER
                    line1 = f"T{tid}: {pred}"
                    line2 = (
                        f"cos={info['top1_raw']:.2f} csls={info['top1_csls']:+.2f} "
                        f"m={info['margin_csls']:+.2f} ov={qm['overexp']*100:.0f}%"
                    )
                _draw_box_label(frame, box_xyxy, line1, line2, color)

            writer.write(frame)
    finally:
        cap.release()
        writer.release()


def _zone_key(vstem: str, tid: int, fidx: int) -> list[str]:
    """Map (video, track_id, frame_idx) to track + clean zone names."""
    keys = [f"{vstem}_T{tid}"]
    if vstem == "hiv00057" and tid == 0:
        if fidx <= 280:
            keys.append("hiv00057_T0_shelter")
        elif fidx >= 350:
            keys.append("hiv00057_T0_grass")
    elif vstem == "hiv00059" and tid == 0:
        if fidx <= 750:
            keys.append("hiv00059_T0_shelter")
        elif fidx >= 830:
            keys.append("hiv00059_T0_dark")
    return keys


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: Quality Gating + Top-3 + CSLS + Unknown + Video.")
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
    parser.add_argument("--runs", nargs="+", default=RUNS)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--topk", type=int, default=3)
    # Quality gate thresholds
    parser.add_argument("--min-conf", type=float, default=0.50)
    parser.add_argument("--min-side-px", type=float, default=30.0)
    parser.add_argument("--max-overexp", type=float, default=0.15)
    parser.add_argument("--min-v", type=float, default=28.0)
    parser.add_argument("--min-lap-var", type=float, default=20.0)
    # Open-set Top-3 + CSLS thresholds
    parser.add_argument("--tau-cos", type=float, default=0.38)
    parser.add_argument("--tau-csls", type=float, default=0.05)
    parser.add_argument("--tau-margin", type=float, default=0.04)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/runs/phase3_quality_gating")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = _resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vid_out_dir = args.out_dir / "annotated_videos"

    # 1. Load Phase-1 masked + Gray-World WB galleries (black bg, no downscale)
    ta_dir = REPO_ROOT / "photo/gallery/tortoise_A"
    tb_dir = REPO_ROOT / "photo/gallery/tortoise_B"
    ta_imgs = _load_gallery_images(ta_dir / "selected", ta_dir / "body_masks", apply_mask=True, white_balance=True)
    tb_imgs = _load_gallery_images(tb_dir / "selected", tb_dir / "body_masks", apply_mask=True, white_balance=True)
    bg_imgs = _load_bg_pool_images(REPO_ROOT / "photo/re-id_work/05_bg_pool")

    soptom_all = load_soptom_records(REPO_ROOT / "photo/re-id_work/06_final")
    exclude_ids = {"10030413_paint", "10130413_paint", "12430413"}
    soptom_recs = {k: v for k, v in sorted(soptom_all.items()) if k not in exclude_ids}

    print(
        f"[Gallery] tortoise_A={len(ta_imgs)} (MSK+WB), tortoise_B={len(tb_imgs)} (MSK+WB), "
        f"SOPTOM={len(soptom_recs)} IDs, bg_pool={len(bg_imgs)} patches"
    )
    print(
        f"[QGate] min_conf={args.min_conf}, min_side={args.min_side_px}px, "
        f"max_overexp={args.max_overexp}, min_v={args.min_v}, min_lap={args.min_lap_var}"
    )
    print(f"[OpenSet] Top-{args.topk} + CSLS | tau_cos={args.tau_cos}, tau_csls={args.tau_csls}, tau_margin={args.tau_margin}")

    # 2. Detect & quality-gate once per video
    detector = YOLO(str(args.detector))
    video_cache: list[tuple[Path, str, float, list, dict[tuple[int, int], tuple[bool, str, dict]]]] = []
    q_zone_stats: dict[str, dict[str, int]] = {}

    for vp in args.videos:
        vstem = vp.stem.replace("_opraveno", "")
        print(f"[Stage-1] Detecting {vp.name} ...")
        fps, per_frame = _detect_video_frames(detector, vp)
        q_map: dict[tuple[int, int], tuple[bool, str, dict]] = {}
        for fidx, dets in enumerate(per_frame):
            for didx, (tid, box_xyxy, dconf, crop) in enumerate(dets):
                passed, reason, qm = assess_crop_quality(
                    crop,
                    box_xyxy,
                    dconf,
                    min_conf=args.min_conf,
                    min_side_px=args.min_side_px,
                    max_overexp=args.max_overexp,
                    min_v=args.min_v,
                    min_lap_var=args.min_lap_var,
                )
                q_map[(fidx, didx)] = (passed, reason, qm)
                for zk in _zone_key(vstem, tid, fidx):
                    st = q_zone_stats.setdefault(zk, {"total": 0, "ok": 0, "overexp": 0, "small": 0, "low_conf": 0, "dark": 0, "blur": 0})
                    st["total"] += 1
                    st[reason] = st.get(reason, 0) + 1
        video_cache.append((vp, vstem, fps, per_frame, q_map))

    # Print Quality Gate summary for main zones (n >= 20)
    main_zones = [
        "hiv00057_T3",
        "hiv00057_T0",
        "hiv00057_T0_shelter",
        "hiv00057_T0_grass",
        "hiv00057_T1",
        "hiv00059_T0",
        "hiv00059_T0_shelter",
        "hiv00059_T0_dark",
        "hiv00059_T8",
    ]
    print("\n=== Stage-1 Quality Gate Breakdown ===")
    print(f"{'Zone':20s} | {'n':>4s} | {'PASS%':>6s} | {'overexp':>7s} | {'small':>6s} | {'low_c':>6s} | {'dark':>6s} | {'blur':>6s}")
    print("-" * 82)
    for zk in main_zones:
        st = q_zone_stats.get(zk)
        if not st or st["total"] == 0:
            continue
        t = st["total"]
        print(
            f"{zk:20s} | {t:4d} | {st['ok']/t*100:5.1f}% | "
            f"{st['overexp']/t*100:6.1f}% | {st['small']/t*100:5.1f}% | "
            f"{st['low_conf']/t*100:5.1f}% | {st['dark']/t*100:5.1f}% | {st['blur']/t*100:5.1f}%"
        )

    # 3. Evaluate each fold_0 model + render videos
    report: dict = {
        "fold": args.fold,
        "topk": args.topk,
        "qgate": {
            "min_conf": args.min_conf,
            "min_side_px": args.min_side_px,
            "max_overexp": args.max_overexp,
            "min_v": args.min_v,
            "min_lap_var": args.min_lap_var,
        },
        "openset_gate": {
            "tau_cos": args.tau_cos,
            "tau_csls": args.tau_csls,
            "tau_margin": args.tau_margin,
        },
        "qgate_zones": {k: q_zone_stats[k] for k in main_zones if k in q_zone_stats},
        "models": {},
    }

    for run_name in args.runs:
        ckpt_path = REPO_ROOT / "artifacts/runs" / run_name / f"fold_{args.fold}" / "best.pt"
        if not ckpt_path.is_file():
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

        id_names = ["tortoise_A", "tortoise_B"] + sorted(soptom_recs.keys())
        id_embs: dict[str, np.ndarray] = {
            "tortoise_A": _embed_rgb_list(model, [x[1] for x in ta_imgs], device, img_size, fill_rgb=BLACK_FILL_RGB),
            "tortoise_B": _embed_rgb_list(model, [x[1] for x in tb_imgs], device, img_size, fill_rgb=BLACK_FILL_RGB),
        }
        for sid in sorted(soptom_recs.keys()):
            em, _ = extract_embeddings(
                model, soptom_recs[sid], {sid: 0}, device, img_size=img_size, batch_size=32, letterbox_fill_rgb=BLACK_FILL_RGB
            )
            id_embs[sid] = em

        bg_embs = _embed_rgb_list(model, bg_imgs, device, img_size, fill_rgb=NEUTRAL_FILL_RGB)
        cohort_stats = _fit_cohort_stats(id_names, id_embs, bg_embs, k=args.topk)
        offline_cal = _offline_csls_stats(id_names, id_embs, bg_embs, cohort_stats, k=args.topk)

        zone_agg: dict[str, dict] = {}
        short = SHORT_RUN_NAME.get(run_name, run_name)

        for vp, vstem, fps, per_frame, q_map in video_cache:
            embs = _embed_model_all_dets(model, per_frame, device, img_size=img_size)
            det_results: dict[tuple[int, int], dict] = {}

            for fidx, dets in enumerate(per_frame):
                for didx, (tid, _box, _dconf, _crop) in enumerate(dets):
                    q_pass, q_reason, qm = q_map[(fidx, didx)]
                    if not q_pass:
                        info = {"q_pass": False, "q_reason": q_reason, "q_metrics": qm, "pred": "SKIP"}
                    else:
                        cls = _classify_det(
                            embs[(fidx, didx)],
                            id_names,
                            id_embs,
                            cohort_stats,
                            topk=args.topk,
                            tau_cos=args.tau_cos,
                            tau_csls=args.tau_csls,
                            tau_margin=args.tau_margin,
                        )
                        info = {"q_pass": True, "q_reason": "ok", "q_metrics": qm, **cls}
                    det_results[(fidx, didx)] = info

                    for zk in _zone_key(vstem, tid, fidx):
                        za = zone_agg.setdefault(
                            zk,
                            {
                                "total": 0,
                                "q_pass": 0,
                                "accepted": 0,
                                "unk": 0,
                                "pred_A": 0,
                                "pred_B": 0,
                                "pred_SOP": 0,
                                "raw_A": 0,
                                "raw_B": 0,
                                "raw_SOP": 0,
                                "ab_A": 0,
                                "ab_B": 0,
                                "votes": {},
                            },
                        )
                        za["total"] += 1
                        if q_pass:
                            za["q_pass"] += 1
                            if info["csls_A"] >= info["csls_B"]:
                                za["ab_A"] += 1
                            else:
                                za["ab_B"] += 1
                            rt = info["raw_top1_name"]
                            if rt == "tortoise_A":
                                za["raw_A"] += 1
                            elif rt == "tortoise_B":
                                za["raw_B"] += 1
                            else:
                                za["raw_SOP"] += 1
                            if info["accepted"]:
                                za["accepted"] += 1
                                p = info["pred"]
                                za["votes"][p] = za["votes"].get(p, 0) + 1
                                if p == "tortoise_A":
                                    za["pred_A"] += 1
                                elif p == "tortoise_B":
                                    za["pred_B"] += 1
                                else:
                                    za["pred_SOP"] += 1
                            else:
                                za["unk"] += 1

            if not args.no_video:
                out_mp4 = vid_out_dir / f"{vstem}_{short}_fold{args.fold}.mp4"
                print(f"[Render] {out_mp4.name} ...")
                render_phase3_video(vp, out_mp4, fps, per_frame, det_results, f"{short} (fold_{args.fold})")

        # Store & print summary for this model
        model_zones = {}
        print(f"\n==================== {run_name} (fold_{args.fold}) ====================")
        print(
            f"Offline CSLS cal: LOO_AB={offline_cal['loo_ab_acc']*100:.1f}% | "
            f"pos_cos_p10={offline_cal['pos_raw_p10']:.2f} pos_csls_p10={offline_cal['pos_csls_p10']:+.2f} "
            f"pos_m_p10={offline_cal['pos_margin_p10']:+.2f} | "
            f"bg_cos_p95={offline_cal['bg_raw_p95']:.2f} bg_csls_p95={offline_cal['bg_csls_p95']:+.2f} "
            f"bg_m_p95={offline_cal['bg_margin_p95']:+.2f}"
        )
        print(
            f"{'Zone':20s} | {'QPass/Tot':>9s} | {'[QPass A/B]':>11s} | {'[QPass OS A/B/S]':>17s} | "
            f"{'[Gated Acc/QPass] A/B/S (top vote)':>38s}"
        )
        print("-" * 108)
        for zk in main_zones:
            za = zone_agg.get(zk)
            if not za:
                continue
            qp = za["q_pass"]
            acc = za["accepted"]
            top_v = sorted(za["votes"].items(), key=lambda x: -x[1])[:2]
            top_str = ",".join(f"{k}:{v}" for k, v in top_v) if top_v else "NONE"
            ab_a = za["ab_A"] / qp * 100 if qp else 0.0
            ab_b = za["ab_B"] / qp * 100 if qp else 0.0
            ra = za["raw_A"] / qp * 100 if qp else 0.0
            rb = za["raw_B"] / qp * 100 if qp else 0.0
            rs = za["raw_SOP"] / qp * 100 if qp else 0.0
            pa = za["pred_A"] / acc * 100 if acc else 0.0
            pb = za["pred_B"] / acc * 100 if acc else 0.0
            ps = za["pred_SOP"] / acc * 100 if acc else 0.0
            print(
                f"{zk:20s} | {qp:4d}/{za['total']:<4d} | {ab_a:4.0f}%/{ab_b:4.0f}% | "
                f"{ra:5.1f}/{rb:5.1f}/{rs:5.1f} | "
                f"{acc:4d}/{qp:<4d} {pa:4.0f}/{pb:4.0f}/{ps:4.0f}% ({top_str})"
            )
            model_zones[zk] = {
                **za,
                "votes": dict(sorted(za["votes"].items(), key=lambda x: -x[1])[:5]),
            }

        report["models"][run_name] = {
            "offline_calibration": offline_cal,
            "zones": model_zones,
        }

    json_path = args.out_dir / "phase3_summary.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 3 summary: {json_path}")
    if not args.no_video:
        print(f"Saved annotated videos: {vid_out_dir}")


if __name__ == "__main__":
    main()
