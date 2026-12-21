"""Mask-statistics shortcut audit for Stage-2 tortoise Re-ID.

Measures how accurately tortoise identity can be predicted *solely* from
neutral-fill occlusion statistics:
  - total_boxes (connected neutral-fill components inside body_mask)
  - occluded_area_ratio (occluded area / body_mask area)
  - max_box_area_ratio (largest connected component / body_mask area)

Compares three modes on the main identity set (excluding any
`data.exclude_identities` stress-test ids from configs/reid.yaml) using
image-level stratified 5-fold CV so augmented passes of the same source image
never leak across folds:
  1. raw_static         : exact 06_final tag_masks (no jitter, no erasing)
  2. jitter_only        : outward-only tag box expansion (no synthetic boxes)
  3. adaptive_occlusion : area-driven occlusion filling from configs/reid.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml

from python.reid.dataset import (
    _scale_bboxes,
    apply_adaptive_occlusion,
    compute_mask_bboxes,
)
from python.reid.splits import REPO_ROOT, SampleRecord, load_soptom_records

cv2.setNumThreads(0)


def _extract_stats_from_occ(
    occ_mask: np.ndarray,
    body_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Return (total_boxes, occluded_area_ratio, max_box_area_ratio) inside body_mask."""
    body = body_mask > 0
    s_body = max(1, int(body.sum()))
    occ_in_body = ((occ_mask > 0) & body).astype(np.uint8)

    occ_area = int(occ_in_body.sum())
    if occ_area == 0:
        return 0.0, 0.0, 0.0

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(occ_in_body, connectivity=8)
    total_boxes = 0
    max_area = 0
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        total_boxes += 1
        if area > max_area:
            max_area = area

    return float(total_boxes), occ_area / float(s_body), max_area / float(s_body)


def _load_cached_masks(
    records: list[SampleRecord],
    base_pad_px: int,
    cache_max_side: int,
) -> list[tuple[int, np.ndarray, list[tuple[int, int, int, int]], np.ndarray]]:
    """Preload (label_idx, body_mask, scaled_real_boxes, raw_occ_mask) matching dataset.py."""
    identities = sorted({r.identity for r in records})
    label_to_idx = {ident: i for i, ident in enumerate(identities)}

    items = []
    for rec in records:
        if rec.body_mask_path is None or not rec.body_mask_path.is_file():
            continue
        body_mask = cv2.imread(str(rec.body_mask_path), cv2.IMREAD_GRAYSCALE)
        if body_mask is None:
            continue
        h, w = body_mask.shape[:2]

        real_boxes: list[tuple[int, int, int, int]] = []
        raw_occ = np.zeros((h, w), dtype=np.uint8)
        if rec.tag_mask_path is not None and rec.tag_mask_path.is_file():
            tag_mask = cv2.imread(str(rec.tag_mask_path), cv2.IMREAD_GRAYSCALE)
            if tag_mask is not None:
                if tag_mask.shape[:2] != (h, w):
                    tag_mask = cv2.resize(tag_mask, (w, h), interpolation=cv2.INTER_NEAREST)
                real_boxes = compute_mask_bboxes(tag_mask, pad_px=base_pad_px, min_area=16)
                for x1, y1, x2, y2 in real_boxes:
                    raw_occ[y1:y2, x1:x2] = 255

        if cache_max_side > 0 and max(h, w) > cache_max_side:
            scale = cache_max_side / float(max(h, w))
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            body_mask = cv2.resize(body_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
            raw_occ = cv2.resize(raw_occ, (nw, nh), interpolation=cv2.INTER_NEAREST)
            real_boxes = _scale_bboxes(real_boxes, nw / float(w), nh / float(h), nw, nh)

        items.append((label_to_idx[rec.identity], body_mask, real_boxes, raw_occ))
    return items


def _sample_mode_dataset(
    items: list[tuple[int, np.ndarray, list[tuple[int, int, int, int]], np.ndarray]],
    mode: str,
    passes: int,
    aug_cfg: dict,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X [N, 3], y [N], image_ids [N]) for the requested occlusion mode."""
    rng = np.random.default_rng(seed)
    n_passes = 1 if mode == "raw_static" else passes

    max_expand_ratio = float(aug_cfg.get("max_expand_ratio", 0.01))
    max_occ_cap = float(aug_cfg.get("max_occ_cap", 0.12))
    n_target_min = int(aug_cfg.get("n_target_min", 4))
    n_target_max = int(aug_cfg.get("n_target_max", 12))
    a_target_min = float(aug_cfg.get("a_target_min", 0.04))
    a_target_max = float(aug_cfg.get("a_target_max", 0.12))
    box_area_min = float(aug_cfg.get("box_area_min", 0.005))
    box_area_max = float(aug_cfg.get("box_area_max", 0.030))

    feats: list[tuple[float, float, float]] = []
    labels: list[int] = []
    img_ids: list[int] = []

    for img_idx, (lbl, body_mask, real_boxes, raw_occ) in enumerate(items):
        h, w = body_mask.shape[:2]
        if mode == "raw_static":
            feats.append(_extract_stats_from_occ(raw_occ, body_mask))
            labels.append(lbl)
            img_ids.append(img_idx)
            continue

        blank = np.zeros((h, w, 3), dtype=np.uint8)
        max_extra = int(round(max_expand_ratio * max(h, w)))

        for _ in range(n_passes):
            if mode == "jitter_only":
                occ = np.zeros((h, w), dtype=np.uint8)
                for x1, y1, x2, y2 in real_boxes:
                    nx1 = max(0, x1 - int(rng.integers(0, max_extra + 1)))
                    ny1 = max(0, y1 - int(rng.integers(0, max_extra + 1)))
                    nx2 = min(w, x2 + int(rng.integers(0, max_extra + 1)))
                    ny2 = min(h, y2 + int(rng.integers(0, max_extra + 1)))
                    occ[ny1:ny2, nx1:nx2] = 255
            elif mode == "adaptive_occlusion":
                out = apply_adaptive_occlusion(
                    img_rgb=blank,
                    body_mask=body_mask,
                    real_boxes=real_boxes,
                    rng=rng,
                    max_expand_ratio=max_expand_ratio,
                    max_occ_cap=max_occ_cap,
                    n_target_min=n_target_min,
                    n_target_max=n_target_max,
                    a_target_min=a_target_min,
                    a_target_max=a_target_max,
                    box_area_min=box_area_min,
                    box_area_max=box_area_max,
                    fill_rgb=(255, 255, 255),
                )
                occ = out[:, :, 0]
            else:
                raise ValueError(f"Unknown mode: {mode}")

            feats.append(_extract_stats_from_occ(occ, body_mask))
            labels.append(lbl)
            img_ids.append(img_idx)

    return (
        np.asarray(feats, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(img_ids, dtype=np.int64),
    )


def _make_stratified_image_folds(
    img_labels: list[int],
    num_folds: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Assign each source image index to a fold stratified by identity."""
    rng = np.random.default_rng(seed)
    by_cls: dict[int, list[int]] = {}
    for idx, lbl in enumerate(img_labels):
        by_cls.setdefault(lbl, []).append(idx)

    img_fold = np.zeros(len(img_labels), dtype=np.int64)
    for cls in sorted(by_cls.keys()):
        idxs = np.array(by_cls[cls], dtype=np.int64)
        rng.shuffle(idxs)
        for pos, i in enumerate(idxs):
            img_fold[i] = pos % num_folds
    return img_fold


def _fit_eval_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    kind: str,
    seed: int,
) -> float:
    """Train a standardized PyTorch probe (linear or small MLP) and return val accuracy."""
    torch.manual_seed(seed)
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0

    xt = torch.from_numpy((x_train - mean) / std)
    yt = torch.from_numpy(y_train)
    xv = torch.from_numpy((x_val - mean) / std)
    yv = torch.from_numpy(y_val)

    in_dim = x_train.shape[1]
    if kind == "linear":
        model: nn.Module = nn.Linear(in_dim, num_classes)
        opt = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=1e-2)
    elif kind == "mlp":
        model = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=1e-3)
    else:
        raise ValueError(f"Unknown probe kind: {kind}")

    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(250):
        opt.zero_grad(set_to_none=True)
        loss = criterion(model(xt), yt)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(xv).argmax(dim=1)
        return float((preds == yv).float().mean().item())


def _summarize_per_identity(
    x: np.ndarray,
    y: np.ndarray,
    identities: list[str],
) -> list[dict[str, float | str]]:
    rows = []
    for cls_idx, ident in enumerate(identities):
        m = y == cls_idx
        sub = x[m]
        rows.append(
            {
                "identity": ident,
                "n_samples": int(m.sum()),
                "boxes_mean": round(float(sub[:, 0].mean()), 2),
                "boxes_min": int(sub[:, 0].min()),
                "boxes_max": int(sub[:, 0].max()),
                "area_mean_pct": round(float(sub[:, 1].mean() * 100.0), 2),
                "area_max_pct": round(float(sub[:, 1].max() * 100.0), 2),
                "maxbox_mean_pct": round(float(sub[:, 2].mean() * 100.0), 2),
                "zero_box_pct": round(float((sub[:, 0] == 0).mean() * 100.0), 1),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mask-statistics shortcut audit.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/reid.yaml")
    parser.add_argument("--passes", type=int, default=10, help="Augmented passes per image.")
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-excluded",
        action="store_true",
        help="Include data.exclude_identities (audit all 21 SOPTOM ids).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "artifacts/runs/reid_shortcut_audit",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    aug_cfg = cfg["augmentation"]

    soptom = load_soptom_records(REPO_ROOT / data_cfg["final_dir"])
    exclude_ids = set() if args.include_excluded else {str(i) for i in (data_cfg.get("exclude_identities", []) or [])}
    excluded_found = sorted(i for i in exclude_ids if i in soptom)
    if excluded_found:
        soptom = {k: v for k, v in soptom.items() if k not in exclude_ids}

    identities = sorted(soptom.keys())
    num_classes = len(identities)
    chance = 1.0 / num_classes

    records: list[SampleRecord] = []
    for ident in identities:
        records.extend(soptom[ident])

    items = _load_cached_masks(
        records=records,
        base_pad_px=int(aug_cfg.get("base_pad_px", 4)),
        cache_max_side=int(data_cfg.get("cache_max_side", 512)),
    )
    img_fold = _make_stratified_image_folds(
        [it[0] for it in items],
        num_folds=args.num_folds,
        seed=args.seed,
    )

    modes = ["raw_static", "jitter_only", "adaptive_occlusion"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "num_identities": num_classes,
        "excluded_identities": excluded_found,
        "num_images": len(items),
        "passes": args.passes,
        "num_folds": args.num_folds,
        "chance_acc": chance,
        "params": {
            k: aug_cfg.get(k)
            for k in (
                "base_pad_px",
                "max_expand_ratio",
                "max_occ_cap",
                "n_target_min",
                "n_target_max",
                "a_target_min",
                "a_target_max",
                "box_area_min",
                "box_area_max",
            )
        },
        "modes": {},
    }

    print(
        f"Shortcut audit on {len(items)} images / {num_classes} identities "
        f"(excluded: {excluded_found}, chance = {chance*100:.1f}%, passes={args.passes})"
    )
    print(
        f"{'Mode':<20} | {'N':>5} | {'Linear Acc':>14} | {'MLP Acc':>14} | "
        f"{'Boxes':>5} | {'Area (p95)':>14} | {'MaxBox':>6} | {'Zero %':>6}"
    )
    print("-" * 106)

    for m_idx, mode in enumerate(modes):
        x, y, img_ids = _sample_mode_dataset(
            items=items,
            mode=mode,
            passes=args.passes,
            aug_cfg=aug_cfg,
            seed=args.seed + m_idx * 1009,
        )
        sample_folds = img_fold[img_ids]

        lin_accs: list[float] = []
        mlp_accs: list[float] = []
        for f in range(args.num_folds):
            val_m = sample_folds == f
            trn_m = ~val_m
            lin_accs.append(
                _fit_eval_probe(x[trn_m], y[trn_m], x[val_m], y[val_m], num_classes, "linear", args.seed + f)
            )
            mlp_accs.append(
                _fit_eval_probe(x[trn_m], y[trn_m], x[val_m], y[val_m], num_classes, "mlp", args.seed + f)
            )

        per_id = _summarize_per_identity(x, y, identities)
        csv_path = args.out_dir / f"{mode}_per_identity.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_id[0].keys()))
            writer.writeheader()
            writer.writerows(per_id)

        lin_mean, lin_std = float(np.mean(lin_accs)), float(np.std(lin_accs))
        mlp_mean, mlp_std = float(np.mean(mlp_accs)), float(np.std(mlp_accs))
        area_mean = float(x[:, 1].mean() * 100.0)
        area_p95 = float(np.percentile(x[:, 1] * 100.0, 95))
        maxbox_mean = float(x[:, 2].mean() * 100.0)
        zero_pct = float((x[:, 0] == 0).mean() * 100.0)

        print(
            f"{mode:<20} | {len(y):>5} | "
            f"{lin_mean*100:5.1f}% ± {lin_std*100:4.1f}% | "
            f"{mlp_mean*100:5.1f}% ± {mlp_std*100:4.1f}% | "
            f"{float(x[:, 0].mean()):>5.2f} | "
            f"{area_mean:5.2f}% ({area_p95:5.2f}%) | "
            f"{maxbox_mean:5.2f}% | "
            f"{zero_pct:>5.1f}%"
        )

        report["modes"][mode] = {
            "num_samples": int(len(y)),
            "linear_acc_mean": lin_mean,
            "linear_acc_std": lin_std,
            "mlp_acc_mean": mlp_mean,
            "mlp_acc_std": mlp_std,
            "boxes_mean": float(x[:, 0].mean()),
            "area_mean_pct": area_mean,
            "area_p95_pct": area_p95,
            "maxbox_mean_pct": maxbox_mean,
            "zero_box_pct": zero_pct,
            "per_identity": per_id,
        }

    out_json = args.out_dir / "shortcut_audit.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved audit report to: {out_json}")


if __name__ == "__main__":
    main()
