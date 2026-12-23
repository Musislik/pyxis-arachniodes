"""Phase 1 Verification: Raw (unsmoothed) frame-by-frame Re-ID bias check.

Compares unmasked vs. SAM2-masked (pure black background, black letterbox,
no bg_pool, no downscale) reference galleries for tortoise_A and tortoise_B,
both in 2-way (A vs B) and full open-set (A + B + SOPTOM 06_final) modes.

Outputs:
  - artifacts/runs/phase1_gallery_verify/gallery_masked_contact_sheet.png
  - artifacts/runs/phase1_gallery_verify/phase1_summary.json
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

from python.eval.video_smoke_test import (
    Track,
    _embed_crops,
    _l2_mean,
    detect_and_track_video,
)
from python.reid.dataset import NEUTRAL_FILL_RGB, downscale_upscale_rgb, letterbox_rgb, rgb_to_tensor
from python.reid.eval import _resolve_device, extract_embeddings
from python.reid.model import TortoiseReIDNet
from python.reid.splits import REPO_ROOT, IMAGE_EXTS, load_soptom_records, natural_sort_key

BLACK_FILL_RGB = (0, 0, 0)

RUNS = [
    "reid_mobilenetv2_triplet_baseline",
    "reid_mobilenetv2_supcon_baseline",
    "reid_resnet18_triplet_baseline",
    "reid_resnet18_supcon_baseline",
]


def _gray_world_masked_rgb(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply Gray-World white balance strictly on foreground pixels (mask > 0)."""
    bin_m = mask > 0
    if not np.any(bin_m):
        return rgb.copy()
    fg = rgb[bin_m].astype(np.float32)
    means = fg.mean(axis=0)
    gray = float(means.mean())
    if gray < 1e-3:
        return rgb.copy()
    gains = np.where(means > 1e-3, gray / np.maximum(means, 1e-3), 1.0)
    out = np.zeros_like(rgb)
    out[bin_m] = np.clip(fg * gains[None, :], 0.0, 255.0).astype(np.uint8)
    return out


def _load_gallery_images(
    selected_dir: Path,
    masks_dir: Path | None,
    apply_mask: bool,
    white_balance: bool = False,
    pad_frac: float = 0.02,
) -> list[tuple[str, np.ndarray]]:
    """Load RGB images from selected_dir; optionally apply body mask -> black bg + tight crop (+ Gray-World WB)."""
    files = sorted(
        [p for p in selected_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: p.name.lower(),
    )
    out: list[tuple[str, np.ndarray]] = []
    for f in files:
        bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"[WARN] Could not read {f}")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if apply_mask:
            if masks_dir is None:
                raise ValueError("masks_dir is required when apply_mask=True")
            mpath = masks_dir / f"{f.stem}.png"
            if not mpath.is_file():
                raise FileNotFoundError(f"Missing mask for {f.name}: {mpath}")
            mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise RuntimeError(f"Could not read mask: {mpath}")
            h, w = rgb.shape[:2]
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            bin_m = mask > 127
            if not np.any(bin_m):
                print(f"[WARN] Empty mask for {f.name}, skipping")
                continue
            masked = _gray_world_masked_rgb(rgb, bin_m) if white_balance else np.zeros_like(rgb)
            if not white_balance:
                masked[bin_m] = rgb[bin_m]
            ys, xs = np.where(bin_m)
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            pad = max(1, int(round(pad_frac * max(x2 - x1, y2 - y1))))
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)
            rgb = masked[y1:y2, x1:x2].copy()
        out.append((f.name, rgb))
    return out


def _save_wb_previews(
    items_a: list[tuple[str, np.ndarray]],
    items_b: list[tuple[str, np.ndarray]],
    preview_root: Path,
) -> None:
    """Save individual WB-corrected masked gallery images under preview_root/{tortoise_A,tortoise_B}."""
    for sub, items in [("tortoise_A", items_a), ("tortoise_B", items_b)]:
        out_dir = preview_root / sub
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, rgb in items:
            out_file = out_dir / f"{Path(name).stem}.png"
            cv2.imwrite(str(out_file), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _save_gallery_contact_sheet(
    items_a: list[tuple[str, np.ndarray]],
    items_b: list[tuple[str, np.ndarray]],
    out_path: Path,
) -> None:
    cell = 128
    pad = 4
    cols = 8
    rows_a = (len(items_a) + cols - 1) // cols
    rows_b = (len(items_b) + cols - 1) // cols
    header_h = 28
    total_h = header_h + rows_a * (cell + pad) + header_h + rows_b * (cell + pad) + pad
    total_w = cols * (cell + pad) + pad
    canvas = np.full((total_h, total_w, 3), 24, dtype=np.uint8)

    def _draw_section(title: str, items: list[tuple[str, np.ndarray]], y_start: int) -> int:
        cv2.putText(
            canvas, title, (8, y_start + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA
        )
        y0 = y_start + header_h
        for idx, (name, rgb) in enumerate(items):
            r, c = divmod(idx, cols)
            yy = y0 + r * (cell + pad)
            xx = pad + c * (cell + pad)
            tile = letterbox_rgb(rgb, size=cell, fill_rgb=BLACK_FILL_RGB)
            cv2.putText(
                tile, name[:16], (3, cell - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 0), 1, cv2.LINE_AA
            )
            canvas[yy : yy + cell, xx : xx + cell] = tile
        rows = (len(items) + cols - 1) // cols
        return y0 + rows * (cell + pad)

    next_y = _draw_section(f"tortoise_A masked (n={len(items_a)})", items_a, 0)
    _draw_section(f"tortoise_B masked (n={len(items_b)})", items_b, next_y)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


@torch.no_grad()
def _embed_rgb_list(
    model: TortoiseReIDNet,
    imgs: list[np.ndarray],
    device: torch.device,
    img_size: int = 224,
    fill_rgb: tuple[int, int, int] = BLACK_FILL_RGB,
    batch_size: int = 32,
    downscale_px: int | None = None,
) -> np.ndarray:
    model.eval()
    tensors = [
        rgb_to_tensor(downscale_upscale_rgb(letterbox_rgb(im, size=img_size, fill_rgb=fill_rgb), downscale_px))
        for im in imgs
    ]
    chunks: list[np.ndarray] = []
    for i in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[i : i + batch_size], dim=0).to(device)
        feats = F.normalize(model(batch), p=2, dim=1)
        chunks.append(feats.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _gallery_stats(ea: np.ndarray, eb: np.ndarray) -> dict:
    ca = _l2_mean(ea)
    cb = _l2_mean(eb)
    cmat = np.stack([ca, cb], axis=0)
    pa = np.argmax(ea @ cmat.T, axis=1)
    pb = np.argmax(eb @ cmat.T, axis=1)
    return {
        "n_A": int(len(ea)),
        "n_B": int(len(eb)),
        "centroid_cos_AB": float(ca @ cb),
        "intra_A": float((ea @ ca).mean()),
        "intra_B": float((eb @ cb).mean()),
        "cross_mean": float((ea @ eb.T).mean()),
        "proto_acc_A": float(np.mean(pa == 0)),
        "proto_acc_B": float(np.mean(pb == 1)),
    }


def _eval_raw_frames(
    frame_embs: np.ndarray,
    ca: np.ndarray,
    cb: np.ndarray,
    soptom_names: list[str],
    soptom_mat: np.ndarray,
) -> dict:
    """Evaluate raw per-frame embeddings WITHOUT any temporal smoothing."""
    sim_a = frame_embs @ ca
    sim_b = frame_embs @ cb
    margin_ab = sim_a - sim_b
    ab_pred_a = float(np.mean(sim_a >= sim_b))
    ab_pred_b = 1.0 - ab_pred_a

    # Open-set: [tortoise_A, tortoise_B] + all SOPTOM identities
    all_names = ["tortoise_A", "tortoise_B"] + soptom_names
    all_mat = np.vstack([ca[None, :], cb[None, :], soptom_mat])
    all_sims = frame_embs @ all_mat.T
    top1 = np.argmax(all_sims, axis=1)
    soptom_max = all_sims[:, 2:].max(axis=1)

    os_pct_a = float(np.mean(top1 == 0))
    os_pct_b = float(np.mean(top1 == 1))
    os_pct_soptom = float(np.mean(top1 >= 2))

    counts: dict[str, int] = {}
    for idx in top1.tolist():
        nm = all_names[idx]
        counts[nm] = counts.get(nm, 0) + 1
    top3_votes = dict(sorted(counts.items(), key=lambda x: -x[1])[:3])

    return {
        "n_frames": int(len(frame_embs)),
        "sim_A_mean": float(sim_a.mean()),
        "sim_B_mean": float(sim_b.mean()),
        "margin_A_minus_B_mean": float(margin_ab.mean()),
        "ab_pct_A": ab_pred_a,
        "ab_pct_B": ab_pred_b,
        "soptom_max_mean": float(soptom_max.mean()),
        "openset_pct_A": os_pct_a,
        "openset_pct_B": os_pct_b,
        "openset_pct_SOPTOM": os_pct_soptom,
        "openset_top3_votes": top3_votes,
    }


def _split_clean_zones(tracks: list[Track]) -> dict[str, list[np.ndarray]]:
    """Build both full-track and lighting-separated zone crop lists."""
    zones: dict[str, list[np.ndarray]] = {}
    for tr in tracks:
        zones[tr.label] = [o.crop_rgb for o in tr.obs]
        # Split mixed shelter/grass tracks (T0) by frame range so overexposure doesn't hide grass signal
        if tr.label == "hiv00057_T0":
            shelter = [o.crop_rgb for o in tr.obs if o.frame_idx <= 280]
            grass = [o.crop_rgb for o in tr.obs if o.frame_idx >= 350]
            if shelter:
                zones["hiv00057_T0_shelter"] = shelter
            if grass:
                zones["hiv00057_T0_grass"] = grass
        elif tr.label == "hiv00059_T0":
            shelter = [o.crop_rgb for o in tr.obs if o.frame_idx <= 750]
            dark = [o.crop_rgb for o in tr.obs if o.frame_idx >= 830]
            if shelter:
                zones["hiv00059_T0_shelter"] = shelter
            if dark:
                zones["hiv00059_T0_dark"] = dark
    return zones


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 raw per-frame Re-ID verification.")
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
    parser.add_argument(
        "--downscale-px",
        type=int,
        default=150,
        help="Downscale-upscale target square size matching largest video tortoise (0 disables).",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/runs/phase1_gallery_verify")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    downscale_px = args.downscale_px if args.downscale_px > 0 else None

    device = _resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load galleries (unmasked baseline, masked black-bg, and masked + Gray-World WB)
    ta_dir = REPO_ROOT / "photo/gallery/tortoise_A"
    tb_dir = REPO_ROOT / "photo/gallery/tortoise_B"

    ta_unmasked = _load_gallery_images(ta_dir / "selected", None, apply_mask=False)
    tb_unmasked = _load_gallery_images(tb_dir / "selected", None, apply_mask=False)
    ta_masked = _load_gallery_images(ta_dir / "selected", ta_dir / "body_masks", apply_mask=True, white_balance=False)
    tb_masked = _load_gallery_images(tb_dir / "selected", tb_dir / "body_masks", apply_mask=True, white_balance=False)
    ta_masked_wb = _load_gallery_images(ta_dir / "selected", ta_dir / "body_masks", apply_mask=True, white_balance=True)
    tb_masked_wb = _load_gallery_images(tb_dir / "selected", tb_dir / "body_masks", apply_mask=True, white_balance=True)

    print(f"[Gallery] tortoise_A: {len(ta_masked)} masked images | tortoise_B: {len(tb_masked)} masked images")
    sheet_path = args.out_dir / "gallery_masked_contact_sheet.png"
    _save_gallery_contact_sheet(ta_masked, tb_masked, sheet_path)
    wb_sheet_path = args.out_dir / "gallery_masked_wb_contact_sheet.png"
    _save_gallery_contact_sheet(ta_masked_wb, tb_masked_wb, wb_sheet_path)
    wb_preview_dir = args.out_dir / "wb_preview"
    _save_wb_previews(ta_masked_wb, tb_masked_wb, wb_preview_dir)
    print(f"[Gallery] Saved masked contact sheet: {sheet_path}")
    print(f"[Gallery] Saved WB contact sheet: {wb_sheet_path}")
    print(f"[Gallery] Saved individual WB previews: {wb_preview_dir}")

    # Load all SOPTOM identities from 06_final (excluding heavy-occlusion stress IDs to match main benchmark)
    soptom_all = load_soptom_records(REPO_ROOT / "photo/re-id_work/06_final")
    exclude_ids = {"10030413_paint", "10130413_paint", "12430413"}
    soptom_recs = {k: v for k, v in sorted(soptom_all.items()) if k not in exclude_ids}
    print(f"[Gallery] SOPTOM open-set distractors: {len(soptom_recs)} identities (06_final, black bg)")

    # 2. Detect & track once per video
    detector = YOLO(str(args.detector))
    all_tracks: list[Track] = []
    for vp in args.videos:
        print(f"[Stage-1] Detecting {vp.name} ...")
        tracks, meta = detect_and_track_video(detector, vp, conf=0.25, pad_frac=0.05, min_hits=20)
        all_tracks.extend(tracks)
        print(f"  kept tracks: {[t.label + ':' + str(len(t.obs)) for t in tracks]}")

    zones = _split_clean_zones(all_tracks)

    # 3. Evaluate each fold_0 model
    report: dict = {"fold": args.fold, "downscale_px": downscale_px, "models": {}}

    for run_name in RUNS:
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

        # SOPTOM centroids (black letterbox to match 06_final)
        soptom_names = sorted(soptom_recs.keys())
        soptom_cents = []
        for sid in soptom_names:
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
            soptom_cents.append(_l2_mean(em))
        soptom_mat = np.stack(soptom_cents, axis=0)

        # Gallery embeddings: unmasked (neutral pad) vs masked (black pad) vs masked+WB (black pad)
        ea_unm = _embed_rgb_list(model, [x[1] for x in ta_unmasked], device, img_size, fill_rgb=NEUTRAL_FILL_RGB, downscale_px=downscale_px)
        eb_unm = _embed_rgb_list(model, [x[1] for x in tb_unmasked], device, img_size, fill_rgb=NEUTRAL_FILL_RGB, downscale_px=downscale_px)
        ea_msk = _embed_rgb_list(model, [x[1] for x in ta_masked], device, img_size, fill_rgb=BLACK_FILL_RGB, downscale_px=downscale_px)
        eb_msk = _embed_rgb_list(model, [x[1] for x in tb_masked], device, img_size, fill_rgb=BLACK_FILL_RGB, downscale_px=downscale_px)
        ea_wb = _embed_rgb_list(model, [x[1] for x in ta_masked_wb], device, img_size, fill_rgb=BLACK_FILL_RGB, downscale_px=downscale_px)
        eb_wb = _embed_rgb_list(model, [x[1] for x in tb_masked_wb], device, img_size, fill_rgb=BLACK_FILL_RGB, downscale_px=downscale_px)

        ca_unm, cb_unm = _l2_mean(ea_unm), _l2_mean(eb_unm)
        ca_msk, cb_msk = _l2_mean(ea_msk), _l2_mean(eb_msk)
        ca_wb, cb_wb = _l2_mean(ea_wb), _l2_mean(eb_wb)

        # Embed video zones once per model
        zone_embs = {
            zname: _embed_crops(model, crops, device, img_size=img_size, downscale_px=downscale_px)
            for zname, crops in zones.items()
        }

        res_unm = {z: _eval_raw_frames(em, ca_unm, cb_unm, soptom_names, soptom_mat) for z, em in zone_embs.items()}
        res_msk = {z: _eval_raw_frames(em, ca_msk, cb_msk, soptom_names, soptom_mat) for z, em in zone_embs.items()}
        res_wb = {z: _eval_raw_frames(em, ca_wb, cb_wb, soptom_names, soptom_mat) for z, em in zone_embs.items()}

        report["models"][run_name] = {
            "gallery_unmasked": _gallery_stats(ea_unm, eb_unm),
            "gallery_masked_black": _gallery_stats(ea_msk, eb_msk),
            "gallery_masked_wb_black": _gallery_stats(ea_wb, eb_wb),
            "video_raw_unmasked": res_unm,
            "video_raw_masked_black": res_msk,
            "video_raw_masked_wb_black": res_wb,
        }

        g_u = report["models"][run_name]["gallery_unmasked"]
        g_m = report["models"][run_name]["gallery_masked_black"]
        g_w = report["models"][run_name]["gallery_masked_wb_black"]
        print(f"\n==================== {run_name} (fold_{args.fold}) ====================")
        print(
            f"Gallery Unmasked : cos(A,B)={g_u['centroid_cos_AB']:.3f} | "
            f"protoA={g_u['proto_acc_A']*100:.1f}% protoB={g_u['proto_acc_B']*100:.1f}%"
        )
        print(
            f"Gallery Masked   : cos(A,B)={g_m['centroid_cos_AB']:.3f} | "
            f"protoA={g_m['proto_acc_A']*100:.1f}% protoB={g_m['proto_acc_B']*100:.1f}%"
        )
        print(
            f"Gallery Msk+WB   : cos(A,B)={g_w['centroid_cos_AB']:.3f} | "
            f"protoA={g_w['proto_acc_A']*100:.1f}% protoB={g_w['proto_acc_B']*100:.1f}%"
        )
        print(
            f"{'Zone':22s} | {'n':>4s} | {'[MSK] A% / B% (A-B)':>21s} | {'[MSK+WB] A% / B% (A-B)':>22s} | "
            f"{'[WB OpenSet] A% / B% / SOP%':>27s}"
        )
        print("-" * 110)
        for zname in zones:
            m = res_msk[zname]
            w = res_wb[zname]
            print(
                f"{zname:22s} | {m['n_frames']:4d} | "
                f"{m['ab_pct_A']*100:5.1f}%/{m['ab_pct_B']*100:5.1f}% ({m['margin_A_minus_B_mean']:+.3f}) | "
                f"{w['ab_pct_A']*100:5.1f}%/{w['ab_pct_B']*100:5.1f}% ({w['margin_A_minus_B_mean']:+.3f}) | "
                f"{w['openset_pct_A']*100:5.1f}% / {w['openset_pct_B']*100:5.1f}% / {w['openset_pct_SOPTOM']*100:5.1f}%"
            )

    json_path = args.out_dir / "phase1_summary.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved summary: {json_path}")


if __name__ == "__main__":
    main()
