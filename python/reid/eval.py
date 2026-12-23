"""Symmetric bidirectional (1->2 & 2->1) Re-ID evaluation (zero-shot or trained)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from python.reid.dataset import NEUTRAL_FILL_RGB, TortoiseEvalDataset
from python.reid.model import TortoiseReIDNet, ZeroShotBackbone
from python.reid.splits import (
    REPO_ROOT,
    SampleRecord,
    SessionSplitRule,
    load_flat_identity_records,
    load_soptom_records,
    parse_session_splits_md,
    split_identity_sections,
)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def _roc_auc_numpy(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (Mann-Whitney U) in pure NumPy."""
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)

    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = ranks[pos].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


@torch.no_grad()
def extract_embeddings(
    model: nn.Module,
    records: list[SampleRecord],
    label_to_idx: dict[str, int],
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 32,
    letterbox_fill_rgb: tuple[int, int, int] = NEUTRAL_FILL_RGB,
    downscale_px: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract L2-normalized embeddings (N, D) and integer labels (N,) deterministically."""
    was_training = model.training
    model.eval()

    ds = TortoiseEvalDataset(
        records=records,
        label_to_idx=label_to_idx,
        img_size=img_size,
        letterbox_fill_rgb=letterbox_fill_rgb,
        downscale_px=downscale_px,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    embs: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=False)
        feats = model(imgs)
        feats = torch.nn.functional.normalize(feats, p=2, dim=1)
        embs.append(feats.cpu().numpy())
        labels.append(lbls.numpy())

    if was_training:
        model.train()
    return np.concatenate(embs, axis=0), np.concatenate(labels, axis=0)


def _evaluate_direction(
    g_emb: np.ndarray,
    g_lbl: np.ndarray,
    q_emb: np.ndarray,
    q_lbl: np.ndarray,
    idx_to_label: dict[int, str],
) -> dict:
    """Compute Rank-1/5, mAP, prototype Rank-1, and cosine-distance separation for one direction."""
    sim = q_emb @ g_emb.T  # (Nq, Ng), higher = closer
    dist = 1.0 - sim

    # All-gallery Rank-1 / Rank-5 / mAP.
    num_q = q_emb.shape[0]
    rank1_hits = np.zeros(num_q, dtype=np.float64)
    rank5_hits = np.zeros(num_q, dtype=np.float64)
    aps = np.zeros(num_q, dtype=np.float64)

    for i in range(num_q):
        order = np.argsort(-sim[i], kind="mergesort")
        matches = (g_lbl[order] == q_lbl[i]).astype(np.float64)
        rank1_hits[i] = matches[0]
        rank5_hits[i] = 1.0 if matches[:5].sum() > 0 else 0.0
        n_pos = matches.sum()
        if n_pos > 0:
            cumsum = np.cumsum(matches)
            ranks = np.arange(1, len(matches) + 1, dtype=np.float64)
            prec = cumsum / ranks
            aps[i] = float((prec * matches).sum() / n_pos)

    # Prototype / centroid Rank-1 (1 L2-normalized mean embedding per identity).
    unique_g = np.unique(g_lbl)
    centroids = []
    for lbl in unique_g:
        mean_vec = g_emb[g_lbl == lbl].mean(axis=0)
        norm = float(np.linalg.norm(mean_vec))
        centroids.append(mean_vec / max(norm, 1e-12))
    c_mat = np.stack(centroids, axis=0)
    c_sim = q_emb @ c_mat.T
    pred_c = unique_g[np.argmax(c_sim, axis=1)]
    proto_hits = (pred_c == q_lbl).astype(np.float64)

    # Intra- vs inter-identity cosine distance across query-gallery pairs.
    same_mask = q_lbl[:, None] == g_lbl[None, :]
    intra_dists = dist[same_mask]
    inter_dists = dist[~same_mask]
    intra_mean = float(intra_dists.mean()) if intra_dists.size else float("nan")
    inter_mean = float(inter_dists.mean()) if inter_dists.size else float("nan")
    sep = inter_mean - intra_mean
    pair_auc = _roc_auc_numpy(sim.ravel(), same_mask.astype(np.int32).ravel())

    # Per-identity stats.
    per_id: dict[str, dict] = {}
    for lbl in sorted(np.unique(q_lbl).tolist()):
        mask = q_lbl == lbl
        id_same = same_mask[mask]
        id_dist = dist[mask]
        id_intra = id_dist[id_same]
        id_inter = id_dist[~id_same]
        per_id[idx_to_label[lbl]] = {
            "num_queries": int(mask.sum()),
            "rank1": float(rank1_hits[mask].mean()),
            "rank5": float(rank5_hits[mask].mean()),
            "map": float(aps[mask].mean()),
            "proto_rank1": float(proto_hits[mask].mean()),
            "intra_dist_mean": float(id_intra.mean()) if id_intra.size else float("nan"),
            "inter_dist_mean": float(id_inter.mean()) if id_inter.size else float("nan"),
        }

    return {
        "num_gallery": int(g_emb.shape[0]),
        "num_queries": int(num_q),
        "rank1": float(rank1_hits.mean()),
        "rank5": float(rank5_hits.mean()),
        "map": float(aps.mean()),
        "proto_rank1": float(proto_hits.mean()),
        "intra_dist_mean": intra_mean,
        "inter_dist_mean": inter_mean,
        "dist_separation": float(sep),
        "pair_roc_auc": pair_auc,
        "per_identity": per_id,
    }


def evaluate_bidirectional(
    model: nn.Module,
    eval_records: dict[str, list[SampleRecord]],
    split_rules: dict[str, SessionSplitRule],
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 32,
    letterbox_fill_rgb: tuple[int, int, int] = NEUTRAL_FILL_RGB,
) -> dict:
    """Run symmetric bidirectional evaluation (Section 1->2 and 2->1) and average metrics."""
    identities = sorted(eval_records.keys())
    label_to_idx = {ident: i for i, ident in enumerate(identities)}
    idx_to_label = {i: ident for ident, i in label_to_idx.items()}

    sec1_records: list[SampleRecord] = []
    sec2_records: list[SampleRecord] = []
    for ident in identities:
        s1, s2 = split_identity_sections(eval_records[ident], split_rules.get(ident))
        sec1_records.extend(s1)
        sec2_records.extend(s2)

    emb1, lbl1 = extract_embeddings(
        model, sec1_records, label_to_idx, device, img_size, batch_size, letterbox_fill_rgb
    )
    emb2, lbl2 = extract_embeddings(
        model, sec2_records, label_to_idx, device, img_size, batch_size, letterbox_fill_rgb
    )

    dir_a = _evaluate_direction(emb1, lbl1, emb2, lbl2, idx_to_label)  # 1 -> 2
    dir_b = _evaluate_direction(emb2, lbl2, emb1, lbl1, idx_to_label)  # 2 -> 1

    keys = [
        "rank1",
        "rank5",
        "map",
        "proto_rank1",
        "intra_dist_mean",
        "inter_dist_mean",
        "dist_separation",
        "pair_roc_auc",
    ]
    avg = {k: float(0.5 * (dir_a[k] + dir_b[k])) for k in keys}

    per_id_avg: dict[str, dict] = {}
    for ident in identities:
        a_id = dir_a["per_identity"][ident]
        b_id = dir_b["per_identity"][ident]
        total_q = a_id["num_queries"] + b_id["num_queries"]
        per_id_avg[ident] = {
            "num_queries": int(total_q),
            "s1_count": int(b_id["num_queries"]),
            "s2_count": int(a_id["num_queries"]),
            "rank1": float(0.5 * (a_id["rank1"] + b_id["rank1"])),
            "rank5": float(0.5 * (a_id["rank5"] + b_id["rank5"])),
            "map": float(0.5 * (a_id["map"] + b_id["map"])),
            "proto_rank1": float(0.5 * (a_id["proto_rank1"] + b_id["proto_rank1"])),
            "intra_dist_mean": float(0.5 * (a_id["intra_dist_mean"] + b_id["intra_dist_mean"])),
            "inter_dist_mean": float(0.5 * (a_id["inter_dist_mean"] + b_id["inter_dist_mean"])),
        }

    return {
        "num_identities": len(identities),
        "identities": identities,
        "average": avg,
        "dir_1_to_2": dir_a,
        "dir_2_to_1": dir_b,
        "per_identity": per_id_avg,
    }


def _load_eval_records(
    final_dir: Path,
    gallery_dir: Path | None,
    gallery_identity: str,
    include_gallery: bool,
    only_ids: set[str] | None = None,
) -> dict[str, list[SampleRecord]]:
    soptom = load_soptom_records(final_dir)
    if only_ids is not None:
        soptom = {k: v for k, v in soptom.items() if k in only_ids}
    if include_gallery and gallery_dir is not None and gallery_dir.is_dir():
        g_recs = load_flat_identity_records(gallery_dir, gallery_identity)
        if g_recs:
            soptom[gallery_identity] = g_recs
    return soptom


def _save_report(result: dict, out_dir: Path, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{tag}_eval.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    csv_path = out_dir / f"{tag}_per_identity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "identity",
                "num_queries",
                "s1_count",
                "s2_count",
                "rank1",
                "rank5",
                "map",
                "proto_rank1",
                "intra_dist_mean",
                "inter_dist_mean",
            ],
        )
        writer.writeheader()
        for ident, stats in result["per_identity"].items():
            writer.writerow({"identity": ident, **stats})


def _print_summary(tag: str, result: dict) -> None:
    avg = result["average"]
    print(f"\n=== Bidirectional Re-ID Evaluation: {tag} ({result['num_identities']} identities) ===")
    print(
        f"  Avg   | Rank-1: {avg['rank1']*100:5.1f}% | Rank-5: {avg['rank5']*100:5.1f}% "
        f"| mAP: {avg['map']*100:5.1f}% | Proto R1: {avg['proto_rank1']*100:5.1f}% "
        f"| Intra: {avg['intra_dist_mean']:.3f} | Inter: {avg['inter_dist_mean']:.3f} "
        f"| Sep: {avg['dist_separation']:.3f} | AUC: {avg['pair_roc_auc']:.3f}"
    )
    for name, dkey in [("1->2 ", "dir_1_to_2"), ("2->1 ", "dir_2_to_1")]:
        d = result[dkey]
        print(
            f"  {name} | Rank-1: {d['rank1']*100:5.1f}% | Rank-5: {d['rank5']*100:5.1f}% "
            f"| mAP: {d['map']*100:5.1f}% | Proto R1: {d['proto_rank1']*100:5.1f}% "
            f"| G={d['num_gallery']} Q={d['num_queries']}"
        )
    if "tortoise_A" in result["per_identity"]:
        ta = result["per_identity"]["tortoise_A"]
        print(
            f"  tortoise_A | Rank-1: {ta['rank1']*100:5.1f}% | mAP: {ta['map']*100:5.1f}% "
            f"| Proto R1: {ta['proto_rank1']*100:5.1f}% | Intra: {ta['intra_dist_mean']:.3f} "
            f"| Inter: {ta['inter_dist_mean']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage-2 Re-ID model (bidirectional).")
    parser.add_argument("--backbone", default="mobilenet_v2", choices=["mobilenet_v2", "resnet18"])
    parser.add_argument("--zeroshot", action="store_true", help="Evaluate frozen ImageNet backbone.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to trained .pt checkpoint.")
    parser.add_argument("--final-dir", type=Path, default=REPO_ROOT / "photo/re-id_work/06_final")
    parser.add_argument("--gallery-dir", type=Path, default=REPO_ROOT / "photo/gallery/tortoise_A/selected")
    parser.add_argument("--gallery-identity", default="tortoise_A")
    parser.add_argument("--no-gallery", action="store_true", help="Exclude enclosure gallery identity.")
    parser.add_argument("--splits-doc", type=Path, default=REPO_ROOT / "docs/reid-gallery-query-splits.md")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/runs/reid_zeroshot")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    if not args.zeroshot and args.checkpoint is None:
        parser.error("Specify either --zeroshot or --checkpoint <path>.")

    device = _resolve_device(args.device)
    split_rules = parse_session_splits_md(args.splits_doc)
    only_ids: set[str] | None = None

    if args.zeroshot:
        model: nn.Module = ZeroShotBackbone(backbone_name=args.backbone, pretrained=True).to(device)
        tag = args.tag or f"zeroshot_{args.backbone}"
    else:
        ckpt = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
        backbone = ckpt.get("backbone", args.backbone)
        emb_dim = int(ckpt.get("embedding_dim", 128))
        model = TortoiseReIDNet(backbone_name=backbone, embedding_dim=emb_dim, pretrained=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()
        if "test_ids" in ckpt and ckpt["test_ids"]:
            only_ids = set(ckpt["test_ids"])
        tag = args.tag or args.checkpoint.stem

    eval_records = _load_eval_records(
        final_dir=args.final_dir,
        gallery_dir=args.gallery_dir,
        gallery_identity=args.gallery_identity,
        include_gallery=not args.no_gallery,
        only_ids=only_ids,
    )

    result = evaluate_bidirectional(
        model=model,
        eval_records=eval_records,
        split_rules=split_rules,
        device=device,
        img_size=args.img_size,
        batch_size=args.batch_size,
    )
    _print_summary(tag, result)
    _save_report(result, args.out_dir, tag)
    print(f"  Saved report to: {args.out_dir / f'{tag}_eval.json'}")


if __name__ == "__main__":
    main()
