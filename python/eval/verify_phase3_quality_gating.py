"""Phase 3 Verification: Unified BG-Composited Gallery + Quality Gating + Top-3 (with & without CSLS) + Video.

Builds gallery embeddings IDENTICALLY for tortoise_A, tortoise_B, and all 18 SOPTOM 06_final
identities:
  1. Load (RGB, body_mask), apply masked Gray-World WB on foreground, tight-crop to mask (+2% pad).
  2. When --n-bg-per-img > 0 (default 6): composite each masked carapace onto M deterministic
     enclosure background patches from photo/re-id_work/05_bg_pool/ at 224x224 (no black borders),
     extract L2-normalized embeddings, and L2-average across the M backgrounds into 1
     background-marginalized embedding per gallery photo.
     (When --n-bg-per-img 0: pure black background + black letterbox.)

Evaluates raw per-frame (NO temporal smoothing) Re-ID on hiv00057 & hiv00059:
  - Reports BOTH Top-3 (no CSLS) and Top-3 + CSLS on Quality-Gated (QPass) frames.
  - Open-set Unknown gate uses raw cosine >= tau_cos AND margin >= tau_margin (no broken tau_csls).

Outputs:
  - <out-dir>/gallery_bg_contact_sheet.png
  - <out-dir>/phase3_summary.json
  - <out-dir>/annotated_videos/<video>_<model>_fold0.mp4 (unless --no-video)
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
import torch.nn.functional as F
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
    _gray_world_masked_rgb,
)
from python.eval.verify_phase2_matching import (
    _apply_csls,
    _fit_cohort_stats,
    _load_bg_pool_images,
    _score_matrix_topk,
)
from python.eval.video_smoke_test import ROI_H, ROI_W, ROI_X, ROI_Y, _l2_mean
from python.reid.dataset import NEUTRAL_FILL_RGB, downscale_upscale_rgb, letterbox_mask, letterbox_rgb, rgb_to_tensor
from python.reid.eval import _resolve_device
from python.reid.model import TortoiseReIDNet
from python.reid.splits import IMAGE_EXTS, REPO_ROOT, load_soptom_records

COL_SKIP = (150, 150, 150)     # grey (quality-gated)
COL_UNKNOWN = (0, 220, 255)    # yellow (open-set unknown)


def _load_masked_pair(
    img_path: Path,
    mask_path: Path,
    white_balance: bool = True,
    pad_frac: float = 0.02,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Unified loader for any identity (A, B, or SOPTOM): masked foreground RGB + binary mask, tight-cropped."""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"[WARN] Could not read image: {img_path}")
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"[WARN] Could not read mask: {mask_path}")
        return None

    h, w = rgb.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    bin_m = mask > 127
    if not np.any(bin_m):
        return None

    if white_balance:
        fg_rgb = _gray_world_masked_rgb(rgb, bin_m)
    else:
        fg_rgb = np.zeros_like(rgb)
        fg_rgb[bin_m] = rgb[bin_m]

    ys, xs = np.where(bin_m)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    pad = max(1, int(round(pad_frac * max(x2 - x1, y2 - y1))))
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)

    crop_rgb = fg_rgb[y1:y2, x1:x2].copy()
    crop_mask = (bin_m[y1:y2, x1:x2].astype(np.uint8)) * 255
    return crop_rgb, crop_mask


def _load_flat_masked_pairs(
    selected_dir: Path,
    masks_dir: Path,
    white_balance: bool = True,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    files = sorted(
        [p for p in selected_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: p.name.lower(),
    )
    out: list[tuple[str, np.ndarray, np.ndarray]] = []
    for f in files:
        mpath = masks_dir / f"{f.stem}.png"
        if not mpath.is_file():
            raise FileNotFoundError(f"Missing mask for {f.name}: {mpath}")
        pair = _load_masked_pair(f, mpath, white_balance=white_balance)
        if pair is not None:
            out.append((f.name, pair[0], pair[1]))
    return out


def _load_soptom_masked_pairs(
    soptom_recs: dict[str, list],
    white_balance: bool = True,
) -> dict[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    out: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
    for sid, recs in sorted(soptom_recs.items()):
        items: list[tuple[str, np.ndarray, np.ndarray]] = []
        for rec in recs:
            if rec.body_mask_path is None or not rec.body_mask_path.is_file():
                continue
            pair = _load_masked_pair(rec.image_path, rec.body_mask_path, white_balance=white_balance)
            if pair is not None:
                items.append((rec.filename, pair[0], pair[1]))
        if items:
            out[sid] = items
    return out


def _composite_on_bg_square(
    fg_rgb: np.ndarray,
    fg_mask: np.ndarray,
    bg_rgb: np.ndarray | None,
    size: int = 224,
) -> np.ndarray:
    """Aspect-preserving square resize of carapace composited onto bg_rgb (or black if bg_rgb is None)."""
    fg_sq = letterbox_rgb(fg_rgb, size=size, fill_rgb=BLACK_FILL_RGB)
    if bg_rgb is None:
        return fg_sq
    mask_sq = letterbox_mask(fg_mask, size=size, fill_val=0) > 127
    bg_sq = cv2.resize(bg_rgb, (size, size), interpolation=cv2.INTER_AREA)
    out = bg_sq.copy()
    out[mask_sq] = fg_sq[mask_sq]
    return out


def _build_composited_gallery_views(
    all_pairs: dict[str, list[tuple[str, np.ndarray, np.ndarray]]],
    bg_pool: list[np.ndarray],
    img_size: int = 224,
    n_bg_per_img: int = 6,
    seed: int = 42,
) -> dict[str, list[list[np.ndarray]]]:
    """For EVERY identity (A, B, SOPTOM) and EVERY photo, generate M deterministic BG-composited 224x224 views."""
    rng = np.random.default_rng(seed)
    n_pool = len(bg_pool)
    bg_sq_pool = [cv2.resize(bg, (img_size, img_size), interpolation=cv2.INTER_AREA) for bg in bg_pool]
    views: dict[str, list[list[np.ndarray]]] = {}

    for id_name, items in all_pairs.items():
        id_views: list[list[np.ndarray]] = []
        for _fname, fg_rgb, fg_mask in items:
            fg_sq = letterbox_rgb(fg_rgb, size=img_size, fill_rgb=BLACK_FILL_RGB)
            if n_bg_per_img <= 0 or n_pool == 0:
                id_views.append([fg_sq])
            else:
                mask_sq = letterbox_mask(fg_mask, size=img_size, fill_val=0) > 127
                k = min(n_bg_per_img, n_pool)
                idxs = rng.choice(n_pool, size=k, replace=False)
                comp_list: list[np.ndarray] = []
                for bi in idxs:
                    out = bg_sq_pool[int(bi)].copy()
                    out[mask_sq] = fg_sq[mask_sq]
                    comp_list.append(out)
                id_views.append(comp_list)
        views[id_name] = id_views
    return views


def _save_bg_gallery_contact_sheet(
    gallery_views: dict[str, list[list[np.ndarray]]],
    out_path: Path,
) -> None:
    """Save visual contact sheet showing tortoise_A, tortoise_B, and sample SOPTOM composited on 05_bg_pool."""
    cell = 112
    pad = 4
    cols = 8
    header_h = 26

    sections: list[tuple[str, list[np.ndarray]]] = [
        ("tortoise_A (view 0)", [v[0] for v in gallery_views["tortoise_A"][:16]]),
        ("tortoise_B (view 0)", [v[0] for v in gallery_views["tortoise_B"][:16]]),
    ]
    soptom_samples: list[np.ndarray] = []
    for k in sorted(gallery_views.keys()):
        if k in ("tortoise_A", "tortoise_B"):
            continue
        soptom_samples.append(gallery_views[k][0][0])
        if len(soptom_samples) >= 16:
            break
    sections.append(("SOPTOM sample (1 per ID, view 0)", soptom_samples))

    total_h = pad
    for _title, imgs in sections:
        rows = max(1, (len(imgs) + cols - 1) // cols)
        total_h += header_h + rows * (cell + pad)
    total_w = cols * (cell + pad) + pad
    canvas = np.full((total_h, total_w, 3), 24, dtype=np.uint8)

    y_cur = 0
    for title, imgs in sections:
        cv2.putText(canvas, title, (8, y_cur + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
        y_cur += header_h
        for idx, im in enumerate(imgs):
            r, c = divmod(idx, cols)
            yy = y_cur + r * (cell + pad)
            xx = pad + c * (cell + pad)
            canvas[yy : yy + cell, xx : xx + cell] = cv2.resize(im, (cell, cell), interpolation=cv2.INTER_AREA)
        rows = max(1, (len(imgs) + cols - 1) // cols)
        y_cur += rows * (cell + pad)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


@torch.no_grad()
def _embed_gallery_views_marginalized(
    model: TortoiseReIDNet,
    photo_views: list[list[np.ndarray]],
    device: torch.device,
    batch_size: int = 64,
    downscale_px: int | None = None,
) -> np.ndarray:
    """Embed all M background views per photo and L2-average across M -> (N_photos, D)."""
    model.eval()
    flat_tensors: list[torch.Tensor] = []
    counts: list[int] = []
    for views in photo_views:
        counts.append(len(views))
        for im in views:
            flat_tensors.append(rgb_to_tensor(downscale_upscale_rgb(im, downscale_px)))

    chunks: list[np.ndarray] = []
    for i in range(0, len(flat_tensors), batch_size):
        batch = torch.stack(flat_tensors[i : i + batch_size], dim=0).to(device)
        feats = F.normalize(model(batch), p=2, dim=1)
        chunks.append(feats.cpu().numpy())
    all_embs = np.concatenate(chunks, axis=0)

    out = np.empty((len(photo_views), all_embs.shape[1]), dtype=np.float32)
    pos = 0
    for idx, cnt in enumerate(counts):
        out[idx] = _l2_mean(all_embs[pos : pos + cnt])
        pos += cnt
    return out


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


def _classify_det_both(
    emb: np.ndarray,
    id_names: list[str],
    id_embs: dict[str, np.ndarray],
    cohort_stats: dict[str, np.ndarray],
    topk: int,
    tau_cos: float,
    tau_margin: float,
    use_csls_for_video: bool = True,
) -> dict:
    """Classify a single frame embedding BOTH without CSLS (raw Top-k) and with CSLS."""
    q = emb[None, :]
    raw = _score_matrix_topk(q, id_names, id_embs, k=topk)
    csls = _apply_csls(raw, cohort_stats)[0]
    raw0 = raw[0]

    # Without CSLS (pure Top-k cosine)
    r_ord = np.argsort(-raw0)
    ri1, ri2 = int(r_ord[0]), int(r_ord[1])
    raw_name = id_names[ri1]
    raw_top1 = float(raw0[ri1])
    raw_margin = float(raw0[ri1] - raw0[ri2])
    raw_accepted = (raw_top1 >= tau_cos) and (raw_margin >= tau_margin)

    # With CSLS (gate on raw cosine of CSLS winner + CSLS margin, NO broken tau_csls)
    c_ord = np.argsort(-csls)
    ci1, ci2 = int(c_ord[0]), int(c_ord[1])
    csls_name = id_names[ci1]
    csls_winner_cos = float(raw0[ci1])
    csls_top1 = float(csls[ci1])
    csls_margin = float(csls[ci1] - csls[ci2])
    csls_accepted = (csls_winner_cos >= tau_cos) and (csls_margin >= tau_margin)

    if use_csls_for_video:
        pred = csls_name if csls_accepted else "UNKNOWN"
        disp_cos, disp_margin = csls_winner_cos, csls_margin
    else:
        pred = raw_name if raw_accepted else "UNKNOWN"
        disp_cos, disp_margin = raw_top1, raw_margin

    return {
        "pred": pred,
        "disp_cos": disp_cos,
        "disp_margin": disp_margin,
        "raw_name": raw_name,
        "raw_top1": raw_top1,
        "raw_margin": raw_margin,
        "raw_accepted": raw_accepted,
        "raw_ab_A": bool(raw0[0] >= raw0[1]),
        "csls_name": csls_name,
        "csls_winner_cos": csls_winner_cos,
        "csls_top1": csls_top1,
        "csls_margin": csls_margin,
        "csls_accepted": csls_accepted,
        "csls_ab_A": bool(csls[0] >= csls[1]),
    }


def render_phase3_video(
    video_path: Path,
    out_path: Path,
    fps: float,
    per_frame: list[list[tuple[int, tuple[float, float, float, float], float, np.ndarray]]],
    det_results: dict[tuple[int, int], dict],
    model_title: str,
    mode_tag: str,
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

    total_frames = len(per_frame)
    try:
        for fidx in range(total_frames):
            ret, bgr = cap.read()
            if not ret:
                break
            frame = bgr[ROI_Y : ROI_Y + ROI_H, ROI_X : ROI_X + ROI_W].copy()

            cv2.rectangle(frame, (0, 0), (ROI_W, 30), (18, 18, 18), cv2.FILLED)
            header = (
                f"{mode_tag} | {model_title} | {video_path.stem} | "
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
                    line2 = f"cos={info['disp_cos']:.2f} m={info['disp_margin']:+.2f} ov={qm['overexp']*100:.0f}%"
                _draw_box_label(frame, box_xyxy, line1, line2, color)

            writer.write(frame)
    finally:
        cap.release()
        writer.release()


def _zone_key(vstem: str, tid: int, fidx: int) -> list[str]:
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
    parser = argparse.ArgumentParser(description="Phase 3: Unified BG-Composited Gallery + QGate + Top-3 (raw & CSLS).")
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
    parser.add_argument("--n-bg-per-img", type=int, default=6, help="BG patches composited per gallery photo (0=black).")
    # Quality gate thresholds
    parser.add_argument("--min-conf", type=float, default=0.50)
    parser.add_argument("--min-side-px", type=float, default=30.0)
    parser.add_argument("--max-overexp", type=float, default=0.15)
    parser.add_argument("--min-v", type=float, default=28.0)
    parser.add_argument("--min-lap-var", type=float, default=20.0)
    # Open-set gate (raw cosine + margin, no broken tau_csls)
    parser.add_argument("--tau-cos", type=float, default=0.45)
    parser.add_argument("--tau-margin", type=float, default=0.03)
    parser.add_argument(
        "--downscale-px",
        type=int,
        default=150,
        help="Downscale-upscale target square size matching largest video tortoise (0 disables).",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/runs/phase3_bg_gallery")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    downscale_px = args.downscale_px if args.downscale_px > 0 else None

    device = _resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vid_out_dir = args.out_dir / "annotated_videos"

    # 1. Unified gallery loading (masked + Gray-World WB for A, B, AND all 18 SOPTOM identically)
    ta_dir = REPO_ROOT / "photo/gallery/tortoise_A"
    tb_dir = REPO_ROOT / "photo/gallery/tortoise_B"
    bg_pool = _load_bg_pool_images(REPO_ROOT / "photo/re-id_work/05_bg_pool")

    soptom_all = load_soptom_records(REPO_ROOT / "photo/re-id_work/06_final")
    exclude_ids = {"10030413_paint", "10130413_paint", "12430413"}
    soptom_recs = {k: v for k, v in sorted(soptom_all.items()) if k not in exclude_ids}

    all_pairs: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {
        "tortoise_A": _load_flat_masked_pairs(ta_dir / "selected", ta_dir / "body_masks", white_balance=True),
        "tortoise_B": _load_flat_masked_pairs(tb_dir / "selected", tb_dir / "body_masks", white_balance=True),
    }
    all_pairs.update(_load_soptom_masked_pairs(soptom_recs, white_balance=True))
    id_names = ["tortoise_A", "tortoise_B"] + sorted(soptom_recs.keys())

    print(
        f"[Gallery] Unified MSK+WB: tortoise_A={len(all_pairs['tortoise_A'])}, "
        f"tortoise_B={len(all_pairs['tortoise_B'])}, SOPTOM={len(soptom_recs)} IDs | "
        f"bg_pool={len(bg_pool)} patches, n_bg_per_img={args.n_bg_per_img}"
    )
    gallery_views = _build_composited_gallery_views(
        all_pairs, bg_pool, img_size=224, n_bg_per_img=args.n_bg_per_img, seed=42
    )
    sheet_path = args.out_dir / "gallery_bg_contact_sheet.png"
    _save_bg_gallery_contact_sheet(gallery_views, sheet_path)
    print(f"[Gallery] Saved unified BG-composited contact sheet: {sheet_path}")

    # 2. Detect & quality-gate once per video
    detector = YOLO(str(args.detector))
    video_cache = []
    for vp in args.videos:
        vstem = vp.stem.replace("_opraveno", "")
        print(f"[Stage-1] Detecting {vp.name} ...")
        fps, per_frame = _detect_video_frames(detector, vp)
        q_map = {}
        for fidx, dets in enumerate(per_frame):
            for didx, (_tid, box_xyxy, dconf, crop) in enumerate(dets):
                q_map[(fidx, didx)] = assess_crop_quality(
                    crop,
                    box_xyxy,
                    dconf,
                    min_conf=args.min_conf,
                    min_side_px=args.min_side_px,
                    max_overexp=args.max_overexp,
                    min_v=args.min_v,
                    min_lap_var=args.min_lap_var,
                )
        video_cache.append((vp, vstem, fps, per_frame, q_map))

    main_zones = [
        "hiv00057_T3",
        "hiv00057_T0",
        "hiv00057_T0_grass",
        "hiv00059_T0",
        "hiv00059_T0_dark",
        "hiv00059_T8",
    ]

    report: dict = {
        "fold": args.fold,
        "topk": args.topk,
        "n_bg_per_img": args.n_bg_per_img,
        "tau_cos": args.tau_cos,
        "tau_margin": args.tau_margin,
        "downscale_px": downscale_px,
        "models": {},
    }

    # 3. Evaluate all 4 fold_0 models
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

        # Unified embedding extraction for ALL 20 identities (A, B, 18 SOPTOM)
        id_embs: dict[str, np.ndarray] = {}
        for nm in id_names:
            id_embs[nm] = _embed_gallery_views_marginalized(
                model, gallery_views[nm], device, batch_size=64, downscale_px=downscale_px
            )

        bg_embs = _embed_rgb_list(model, bg_pool, device, img_size, fill_rgb=NEUTRAL_FILL_RGB, downscale_px=downscale_px)
        cohort_stats = _fit_cohort_stats(id_names, id_embs, bg_embs, k=args.topk)

        zone_agg: dict[str, dict] = {}
        short = SHORT_RUN_NAME.get(run_name, run_name)

        for vp, vstem, fps, per_frame, q_map in video_cache:
            embs = _embed_model_all_dets(model, per_frame, device, img_size=img_size, downscale_px=downscale_px)
            det_results = {}

            for fidx, dets in enumerate(per_frame):
                for didx, (tid, _box, _dconf, _crop) in enumerate(dets):
                    q_pass, q_reason, qm = q_map[(fidx, didx)]
                    if not q_pass:
                        info = {"q_pass": False, "q_reason": q_reason, "q_metrics": qm, "pred": "SKIP"}
                    else:
                        cls = _classify_det_both(
                            embs[(fidx, didx)],
                            id_names,
                            id_embs,
                            cohort_stats,
                            topk=args.topk,
                            tau_cos=args.tau_cos,
                            tau_margin=args.tau_margin,
                            use_csls_for_video=True,
                        )
                        info = {"q_pass": True, "q_reason": "ok", "q_metrics": qm, **cls}
                    det_results[(fidx, didx)] = info

                    for zk in _zone_key(vstem, tid, fidx):
                        za = zone_agg.setdefault(
                            zk,
                            {
                                "total": 0,
                                "q_pass": 0,
                                # Without CSLS (raw Top-3)
                                "raw_A": 0,
                                "raw_B": 0,
                                "raw_SOP": 0,
                                "raw_acc": 0,
                                "raw_acc_A": 0,
                                "raw_acc_B": 0,
                                "raw_acc_SOP": 0,
                                # With CSLS (Top-3 + CSLS)
                                "csls_A": 0,
                                "csls_B": 0,
                                "csls_SOP": 0,
                                "csls_acc": 0,
                                "csls_acc_A": 0,
                                "csls_acc_B": 0,
                                "csls_acc_SOP": 0,
                                "csls_votes": {},
                                "raw_votes": {},
                            },
                        )
                        za["total"] += 1
                        if q_pass:
                            za["q_pass"] += 1
                            # Raw Top-3 (no CSLS)
                            rn = info["raw_name"]
                            if rn == "tortoise_A":
                                za["raw_A"] += 1
                            elif rn == "tortoise_B":
                                za["raw_B"] += 1
                            else:
                                za["raw_SOP"] += 1
                            if info["raw_accepted"]:
                                za["raw_acc"] += 1
                                za["raw_votes"][rn] = za["raw_votes"].get(rn, 0) + 1
                                if rn == "tortoise_A":
                                    za["raw_acc_A"] += 1
                                elif rn == "tortoise_B":
                                    za["raw_acc_B"] += 1
                                else:
                                    za["raw_acc_SOP"] += 1
                            # Top-3 + CSLS
                            cn = info["csls_name"]
                            if cn == "tortoise_A":
                                za["csls_A"] += 1
                            elif cn == "tortoise_B":
                                za["csls_B"] += 1
                            else:
                                za["csls_SOP"] += 1
                            if info["csls_accepted"]:
                                za["csls_acc"] += 1
                                za["csls_votes"][cn] = za["csls_votes"].get(cn, 0) + 1
                                if cn == "tortoise_A":
                                    za["csls_acc_A"] += 1
                                elif cn == "tortoise_B":
                                    za["csls_acc_B"] += 1
                                else:
                                    za["csls_acc_SOP"] += 1

            if not args.no_video:
                ds_tag = f"_ds{downscale_px}" if downscale_px is not None else ""
                mode_tag = f"BGx{args.n_bg_per_img}" + (f" DS{downscale_px}" if downscale_px is not None else "") + " QGate+Top3+CSLS"
                out_mp4 = vid_out_dir / f"{vstem}_{short}_bg{args.n_bg_per_img}{ds_tag}_fold{args.fold}.mp4"
                print(f"[Render] {out_mp4.name} ...")
                render_phase3_video(
                    vp, out_mp4, fps, per_frame, det_results, f"{short} (fold_{args.fold})", mode_tag
                )

        ds_hdr = f", DS{downscale_px}" if downscale_px is not None else ""
        print(f"\n==================== {run_name} (BGx{args.n_bg_per_img}{ds_hdr}, fold_{args.fold}) ====================")
        print(
            f"{'Zone':18s} | {'QPass':>5s} | {'[No-CSLS OS] A/B/S':>18s} | {'[CSLS OS] A/B/S':>17s} | "
            f"{'[No-CSLS Gated] Acc A/B/S':>26s} | {'[CSLS Gated] Acc A/B/S (top)':>34s}"
        )
        print("-" * 134)
        model_zones = {}
        for zk in main_zones:
            za = zone_agg.get(zk)
            if not za or za["q_pass"] == 0:
                continue
            qp = za["q_pass"]
            ra, rb, rs = za["raw_A"] / qp * 100, za["raw_B"] / qp * 100, za["raw_SOP"] / qp * 100
            ca, cb, cs = za["csls_A"] / qp * 100, za["csls_B"] / qp * 100, za["csls_SOP"] / qp * 100
            r_acc = za["raw_acc"]
            r_pa = za["raw_acc_A"] / r_acc * 100 if r_acc else 0.0
            r_pb = za["raw_acc_B"] / r_acc * 100 if r_acc else 0.0
            r_ps = za["raw_acc_SOP"] / r_acc * 100 if r_acc else 0.0
            c_acc = za["csls_acc"]
            c_pa = za["csls_acc_A"] / c_acc * 100 if c_acc else 0.0
            c_pb = za["csls_acc_B"] / c_acc * 100 if c_acc else 0.0
            c_ps = za["csls_acc_SOP"] / c_acc * 100 if c_acc else 0.0
            top_c = sorted(za["csls_votes"].items(), key=lambda x: -x[1])[:2]
            top_str = ",".join(f"{k}:{v}" for k, v in top_c) if top_c else "NONE"
            print(
                f"{zk:18s} | {qp:5d} | {ra:5.1f}/{rb:5.1f}/{rs:5.1f} | {ca:5.1f}/{cb:5.1f}/{cs:5.1f} | "
                f"{r_acc:3d}/{qp:<3d} {r_pa:4.0f}/{r_pb:4.0f}/{r_ps:4.0f}% | "
                f"{c_acc:3d}/{qp:<3d} {c_pa:4.0f}/{c_pb:4.0f}/{c_ps:4.0f}% ({top_str})"
            )
            model_zones[zk] = {
                **za,
                "raw_votes": dict(sorted(za["raw_votes"].items(), key=lambda x: -x[1])[:5]),
                "csls_votes": dict(sorted(za["csls_votes"].items(), key=lambda x: -x[1])[:5]),
            }
        report["models"][run_name] = {"zones": model_zones}

    json_path = args.out_dir / "phase3_summary.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 3 BG-gallery summary: {json_path}")


if __name__ == "__main__":
    main()
