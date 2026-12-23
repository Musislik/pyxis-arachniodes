"""Phase 2 Verification: Open-Set Top-k Multi-Prototype + Anti-Hubness (CSLS / S-Norm) + Unknown Threshold.

Evaluates raw per-frame (NO temporal smoothing) Re-ID on hiv00057 & hiv00059
against the full open-set gallery (tortoise_A + tortoise_B + 18 SOPTOM 06_final identities),
using the Phase 1 SAM2-masked + Gray-World WB black-background gallery.

Strategies compared side-by-side on identical embeddings:
  - M0: Single-centroid cosine similarity (Phase 1 MSK+WB baseline)
  - M1: Top-k (k=3) multi-prototype cosine similarity
  - M2: Top-k (k=3) + CSLS hubness subtraction (gallery impostor + 05_bg_pool cohort)
  - M3: Top-k (k=3) + Symmetric S-Norm (gallery cohort Z-norm + query Z-norm)
  - M4: M3 (Top-k + S-Norm) + calibrated Open-Set Unknown rejection threshold (tau_score, tau_margin)

Outputs:
  - artifacts/runs/phase2_matching_verify/phase2_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from python.eval.verify_phase1_gallery import (
    BLACK_FILL_RGB,
    RUNS,
    _embed_rgb_list,
    _load_gallery_images,
    _split_clean_zones,
)
from python.eval.video_smoke_test import (
    Track,
    _embed_crops,
    _l2_mean,
    detect_and_track_video,
)
from python.reid.dataset import NEUTRAL_FILL_RGB
from python.reid.eval import _resolve_device, extract_embeddings
from python.reid.model import TortoiseReIDNet
from python.reid.splits import IMAGE_EXTS, REPO_ROOT, load_soptom_records


def _load_bg_pool_images(bg_dir: Path, max_images: int = 95) -> list[np.ndarray]:
    """Load enclosure background patches from 05_bg_pool for impostor cohort stats."""
    files = sorted(
        [p for p in bg_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: p.name.lower(),
    )[:max_images]
    imgs: list[np.ndarray] = []
    for f in files:
        bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if bgr is not None:
            imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return imgs


def _topk_mean_scores(query_embs: np.ndarray, gallery_embs: np.ndarray, k: int = 3) -> np.ndarray:
    """For each query (Nq, D), return mean of top-k cosine similarities to gallery_embs (Ng, D)."""
    sims = query_embs @ gallery_embs.T  # (Nq, Ng)
    k_eff = min(k, sims.shape[1])
    if k_eff == sims.shape[1]:
        return sims.mean(axis=1)
    # Partition top-k largest per row
    part = np.partition(sims, sims.shape[1] - k_eff, axis=1)[:, -k_eff:]
    return part.mean(axis=1)


def _score_matrix_centroid(query_embs: np.ndarray, id_names: list[str], id_embs: dict[str, np.ndarray]) -> np.ndarray:
    cents = np.stack([_l2_mean(id_embs[nm]) for nm in id_names], axis=0)
    return query_embs @ cents.T


def _score_matrix_topk(
    query_embs: np.ndarray,
    id_names: list[str],
    id_embs: dict[str, np.ndarray],
    k: int = 3,
) -> np.ndarray:
    cols = [_topk_mean_scores(query_embs, id_embs[nm], k=k) for nm in id_names]
    return np.stack(cols, axis=1)  # (Nq, N_ids)


def _fit_cohort_stats(
    id_names: list[str],
    id_embs: dict[str, np.ndarray],
    bg_embs: np.ndarray,
    k: int = 3,
    csls_k: int = 10,
) -> dict[str, np.ndarray]:
    """Precompute per-identity gallery impostor/background stats (zero video leakage).

    For each identity i, its impostor cohort consists of:
      - all gallery embeddings from identities j != i, plus
      - all enclosure background patches (05_bg_pool).
    """
    n_ids = len(id_names)
    mu_gal = np.zeros(n_ids, dtype=np.float32)
    sd_gal = np.ones(n_ids, dtype=np.float32)
    csls_r = np.zeros(n_ids, dtype=np.float32)

    for idx, nm in enumerate(id_names):
        other_list = [id_embs[o] for o in id_names if o != nm]
        if len(bg_embs) > 0:
            other_list.append(bg_embs)
        cohort = np.concatenate(other_list, axis=0)
        imp_scores = _topk_mean_scores(cohort, id_embs[nm], k=k)
        mu_gal[idx] = float(imp_scores.mean())
        sd_gal[idx] = max(float(imp_scores.std()), 1e-4)
        ck = min(csls_k, len(imp_scores))
        top_imp = np.partition(imp_scores, len(imp_scores) - ck)[-ck:]
        csls_r[idx] = float(top_imp.mean())

    return {"mu_gal": mu_gal, "sd_gal": sd_gal, "csls_r": csls_r}


def _apply_csls(raw_scores: np.ndarray, cohort_stats: dict[str, np.ndarray]) -> np.ndarray:
    """CSLS-like hubness subtraction: 2*s(q, id) - r_gal(id) - mean_top3(q)."""
    # Query-side neighborhood mean (top-3 identities for each query)
    k_q = min(3, raw_scores.shape[1])
    r_q = np.partition(raw_scores, raw_scores.shape[1] - k_q, axis=1)[:, -k_q:].mean(axis=1, keepdims=True)
    return 2.0 * raw_scores - cohort_stats["csls_r"][None, :] - r_q


def _apply_snorm(raw_scores: np.ndarray, cohort_stats: dict[str, np.ndarray]) -> np.ndarray:
    """Symmetric S-Norm: 0.5 * (Z_gallery + Z_query)."""
    z_gal = (raw_scores - cohort_stats["mu_gal"][None, :]) / cohort_stats["sd_gal"][None, :]
    q_mu = raw_scores.mean(axis=1, keepdims=True)
    q_sd = np.maximum(raw_scores.std(axis=1, keepdims=True), 1e-4)
    z_qry = (raw_scores - q_mu) / q_sd
    return 0.5 * (z_gal + z_qry)


def _calibrate_thresholds_offline(
    id_names: list[str],
    id_embs: dict[str, np.ndarray],
    bg_embs: np.ndarray,
    cohort_stats: dict[str, np.ndarray],
    k: int = 3,
) -> dict[str, float]:
    """Inspect leave-one-out gallery positives vs bg_pool negatives in S-Norm space (no video data)."""
    bg_raw = _score_matrix_topk(bg_embs, id_names, id_embs, k=k)
    bg_sn = _apply_snorm(bg_raw, cohort_stats)
    bg_sorted = np.sort(bg_sn, axis=1)
    bg_top1 = bg_sorted[:, -1]
    bg_margin = bg_sorted[:, -1] - bg_sorted[:, -2]

    # Leave-one-out on tortoise_A and tortoise_B gallery photos
    pos_top1: list[float] = []
    pos_margin: list[float] = []
    pos_correct: list[bool] = []
    for target_idx, target_nm in enumerate(["tortoise_A", "tortoise_B"]):
        embs = id_embs[target_nm]
        for i in range(len(embs)):
            q = embs[i : i + 1]
            rem = np.delete(embs, i, axis=0)
            tmp_dict = dict(id_embs)
            tmp_dict[target_nm] = rem
            raw = _score_matrix_topk(q, id_names, tmp_dict, k=k)
            sn = _apply_snorm(raw, cohort_stats)[0]
            order = np.argsort(-sn)
            pos_correct.append(int(order[0]) == target_idx)
            pos_top1.append(float(sn[order[0]]))
            pos_margin.append(float(sn[order[0]] - sn[order[1]]))

    return {
        "gallery_loo_ab_acc": float(np.mean(pos_correct)),
        "pos_top1_p10": float(np.percentile(pos_top1, 10)),
        "pos_top1_median": float(np.median(pos_top1)),
        "pos_margin_p10": float(np.percentile(pos_margin, 10)),
        "bg_top1_p95": float(np.percentile(bg_top1, 95)),
        "bg_top1_max": float(bg_top1.max()),
        "bg_margin_p95": float(np.percentile(bg_margin, 95)),
    }


def _summarize_scores(
    scores: np.ndarray,
    id_names: list[str],
    tau_score: float | None = None,
    tau_margin: float | None = None,
) -> dict:
    """Summarize raw per-frame predictions (2-way A vs B, full open-set, and optional Unknown gating)."""
    sa = scores[:, 0]
    sb = scores[:, 1]
    ab_pct_a = float(np.mean(sa >= sb))
    ab_margin = float(np.mean(sa - sb))

    order = np.argsort(-scores, axis=1)
    top1_idx = order[:, 0]
    top2_idx = order[:, 1]
    n = len(scores)
    rows = np.arange(n)
    top1_val = scores[rows, top1_idx]
    top2_val = scores[rows, top2_idx]
    margin = top1_val - top2_val

    if tau_score is not None or tau_margin is not None:
        keep = np.ones(n, dtype=bool)
        if tau_score is not None:
            keep &= top1_val >= tau_score
        if tau_margin is not None:
            keep &= margin >= tau_margin
    else:
        keep = np.ones(n, dtype=bool)

    unk_pct = float(np.mean(~keep))
    kept_idx = top1_idx[keep]
    n_kept = int(keep.sum())

    os_pct_a = float(np.mean((top1_idx == 0) & keep))
    os_pct_b = float(np.mean((top1_idx == 1) & keep))
    os_pct_sop = float(np.mean((top1_idx >= 2) & keep))

    # Among accepted (non-UNKNOWN) frames only
    acc_pct_a = float(np.mean(kept_idx == 0)) if n_kept > 0 else 0.0
    acc_pct_b = float(np.mean(kept_idx == 1)) if n_kept > 0 else 0.0
    acc_pct_sop = float(np.mean(kept_idx >= 2)) if n_kept > 0 else 0.0

    counts: dict[str, int] = {}
    for idx in kept_idx.tolist():
        nm = id_names[idx]
        counts[nm] = counts.get(nm, 0) + 1
    top3_votes = dict(sorted(counts.items(), key=lambda x: -x[1])[:3])

    return {
        "n_frames": n,
        "n_accepted": n_kept,
        "unk_pct": unk_pct,
        "ab_pct_A": ab_pct_a,
        "ab_pct_B": 1.0 - ab_pct_a,
        "ab_margin_mean": ab_margin,
        "os_pct_A": os_pct_a,
        "os_pct_B": os_pct_b,
        "os_pct_SOP": os_pct_sop,
        "acc_pct_A": acc_pct_a,
        "acc_pct_B": acc_pct_b,
        "acc_pct_SOP": acc_pct_sop,
        "top1_mean": float(top1_val.mean()),
        "margin_mean": float(margin.mean()),
        "top3_votes": top3_votes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Open-Set Matching Verification.")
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
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--tau-score", type=float, default=1.75, help="S-Norm minimum top-1 z-score.")
    parser.add_argument("--tau-margin", type=float, default=0.30, help="S-Norm minimum (top1 - top2) margin.")
    parser.add_argument(
        "--downscale-px",
        type=int,
        default=150,
        help="Downscale-upscale target square size matching largest video tortoise (0 disables).",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/runs/phase2_matching_verify")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    downscale_px = args.downscale_px if args.downscale_px > 0 else None

    device = _resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Phase-1 cleaned + masked + Gray-World WB galleries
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
    print(f"[Config] topk={args.topk}, S-Norm open-set gate: tau_score={args.tau_score}, tau_margin={args.tau_margin}")

    # 2. Detect & track once per video
    detector = YOLO(str(args.detector))
    all_tracks: list[Track] = []
    for vp in args.videos:
        print(f"[Stage-1] Detecting {vp.name} ...")
        tracks, _meta = detect_and_track_video(detector, vp, conf=0.25, pad_frac=0.05, min_hits=20)
        all_tracks.extend(tracks)
    zones = _split_clean_zones(all_tracks)

    # 3. Evaluate all 4 fold_0 models
    report: dict = {
        "fold": args.fold,
        "topk": args.topk,
        "tau_score": args.tau_score,
        "tau_margin": args.tau_margin,
        "downscale_px": downscale_px,
        "models": {},
    }

    for run_name in RUNS:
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

        # Extract per-image embeddings for every gallery identity (A, B, 18 SOPTOM)
        id_names = ["tortoise_A", "tortoise_B"] + sorted(soptom_recs.keys())
        id_embs: dict[str, np.ndarray] = {
            "tortoise_A": _embed_rgb_list(model, [x[1] for x in ta_imgs], device, img_size, fill_rgb=BLACK_FILL_RGB, downscale_px=downscale_px),
            "tortoise_B": _embed_rgb_list(model, [x[1] for x in tb_imgs], device, img_size, fill_rgb=BLACK_FILL_RGB, downscale_px=downscale_px),
        }
        for sid in sorted(soptom_recs.keys()):
            em, _ = extract_embeddings(
                model,
                soptom_recs[sid],
                {sid: 0},
                device,
                img_size=img_size,
                batch_size=32,
                letterbox_fill_rgb=BLACK_FILL_RGB,
                downscale_px=downscale_px,
            )
            id_embs[sid] = em

        bg_embs = _embed_rgb_list(model, bg_imgs, device, img_size, fill_rgb=NEUTRAL_FILL_RGB, downscale_px=downscale_px)
        cohort_stats = _fit_cohort_stats(id_names, id_embs, bg_embs, k=args.topk)
        offline_cal = _calibrate_thresholds_offline(id_names, id_embs, bg_embs, cohort_stats, k=args.topk)

        zone_embs = {
            z: _embed_crops(model, crops, device, img_size=img_size, downscale_px=downscale_px)
            for z, crops in zones.items()
        }

        m0_res, m1_res, m2_res, m3_res, m4_res = {}, {}, {}, {}, {}
        for z, q_embs in zone_embs.items():
            s_cent = _score_matrix_centroid(q_embs, id_names, id_embs)
            s_topk = _score_matrix_topk(q_embs, id_names, id_embs, k=args.topk)
            s_csls = _apply_csls(s_topk, cohort_stats)
            s_snorm = _apply_snorm(s_topk, cohort_stats)

            m0_res[z] = _summarize_scores(s_cent, id_names)
            m1_res[z] = _summarize_scores(s_topk, id_names)
            m2_res[z] = _summarize_scores(s_csls, id_names)
            m3_res[z] = _summarize_scores(s_snorm, id_names)
            m4_res[z] = _summarize_scores(s_snorm, id_names, tau_score=args.tau_score, tau_margin=args.tau_margin)

        report["models"][run_name] = {
            "offline_calibration": offline_cal,
            "M0_centroid": m0_res,
            "M1_top3": m1_res,
            "M2_top3_csls": m2_res,
            "M3_top3_snorm": m3_res,
            "M4_top3_snorm_gated": m4_res,
        }

        print(f"\n==================== {run_name} (fold_{args.fold}) ====================")
        print(
            f"Offline cal (no video): LOO_AB_acc={offline_cal['gallery_loo_ab_acc']*100:.1f}% | "
            f"pos_top1_p10={offline_cal['pos_top1_p10']:.2f} (med={offline_cal['pos_top1_median']:.2f}) | "
            f"bg_top1_p95={offline_cal['bg_top1_p95']:.2f} (max={offline_cal['bg_top1_max']:.2f})"
        )
        print(
            f"{'Zone':20s} | {'[M0 Cent] OS A/B/S':>19s} | {'[M1 Top3] OS A/B/S':>19s} | "
            f"{'[M2 CSLS] OS A/B/S':>19s} | {'[M3 SNrm] OS A/B/S':>19s} | "
            f"{'[M4 Gated] A/B/S/UNK (top vote)':>34s}"
        )
        print("-" * 145)
        for z in zones:
            r0, r1, r2, r3, r4 = m0_res[z], m1_res[z], m2_res[z], m3_res[z], m4_res[z]
            top_v = next(iter(r4["top3_votes"].items())) if r4["top3_votes"] else ("NONE", 0)
            print(
                f"{z:20s} | "
                f"{r0['os_pct_A']*100:5.1f}/{r0['os_pct_B']*100:5.1f}/{r0['os_pct_SOP']*100:5.1f} | "
                f"{r1['os_pct_A']*100:5.1f}/{r1['os_pct_B']*100:5.1f}/{r1['os_pct_SOP']*100:5.1f} | "
                f"{r2['os_pct_A']*100:5.1f}/{r2['os_pct_B']*100:5.1f}/{r2['os_pct_SOP']*100:5.1f} | "
                f"{r3['os_pct_A']*100:5.1f}/{r3['os_pct_B']*100:5.1f}/{r3['os_pct_SOP']*100:5.1f} | "
                f"{r4['os_pct_A']*100:4.1f}/{r4['os_pct_B']*100:4.1f}/{r4['os_pct_SOP']*100:4.1f}/"
                f"{r4['unk_pct']*100:4.1f}% ({top_v[0]}:{top_v[1]})"
            )

    json_path = args.out_dir / "phase2_summary.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 summary: {json_path}")


if __name__ == "__main__":
    main()
