"""Train Stage-2 tortoise carapace Re-ID baseline (5-fold open-set CV, FP32)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from python.reid.dataset import (
    NEUTRAL_FILL_RGB,
    PKSampler,
    TortoiseTrainDataset,
    load_background_pool,
)
from python.reid.eval import evaluate_bidirectional
from python.reid.losses import build_loss
from python.reid.model import TortoiseReIDNet
from python.reid.splits import (
    REPO_ROOT,
    SampleRecord,
    SessionSplitRule,
    load_soptom_records,
    make_open_set_folds,
    parse_session_splits_md,
)

# Prevent OpenCV thread pool deadlocks when PyTorch runs.
cv2.setNumThreads(0)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_arg)


def _train_one_fold(
    fold_idx: int,
    train_ids: list[str],
    test_ids: list[str],
    soptom: dict[str, list[SampleRecord]],
    split_rules: dict[str, SessionSplitRule],
    bg_pool: list[np.ndarray],
    cfg: dict,
    run_dir: Path,
    device: torch.device,
) -> dict:
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    train_cfg = cfg["train"]
    aug_cfg = cfg.get("augmentation", {})

    fold_seed = int(train_cfg.get("seed", 42)) + fold_idx * 101
    _set_seed(fold_seed)

    img_size = int(data_cfg.get("img_size", 224))
    fill_rgb = tuple(int(v) for v in data_cfg.get("letterbox_fill_rgb", NEUTRAL_FILL_RGB))
    cache_max_side = int(data_cfg.get("cache_max_side", 512))

    train_records: list[SampleRecord] = []
    for ident in train_ids:
        train_records.extend(soptom[ident])
    label_to_idx = {ident: i for i, ident in enumerate(train_ids)}

    eval_records: dict[str, list[SampleRecord]] = {ident: soptom[ident] for ident in test_ids}

    fold_dir = run_dir / f"fold_{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n--- Fold {fold_idx}: train={len(train_ids)} ids ({len(train_records)} imgs), "
        f"val={len(test_ids)} unseen SOPTOM ids ---"
    )
    print(f"  Test IDs: {test_ids}")

    train_ds = TortoiseTrainDataset(
        records=train_records,
        label_to_idx=label_to_idx,
        img_size=img_size,
        letterbox_fill_rgb=fill_rgb,
        bg_pool=bg_pool,
        aug_cfg=aug_cfg,
        cache_max_side=cache_max_side,
        seed=fold_seed,
    )

    p = min(int(train_cfg.get("p", 8)), len(train_ids))
    k = int(train_cfg.get("k", 4))
    steps_per_epoch = int(train_cfg.get("steps_per_epoch", 30))
    sampler = PKSampler(train_ds.labels, p=p, k=k, steps_per_epoch=steps_per_epoch, seed=fold_seed)
    num_workers = int(train_cfg.get("num_workers", 0))
    loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    backbone_name = str(model_cfg.get("backbone", "mobilenet_v2"))
    emb_dim = int(model_cfg.get("embedding_dim", 128))
    model = TortoiseReIDNet(
        backbone_name=backbone_name,
        embedding_dim=emb_dim,
        pretrained=bool(model_cfg.get("pretrained", True)),
        dropout=float(model_cfg.get("dropout", 0.0)),
    ).to(device)

    criterion = build_loss(loss_cfg)
    lr_backbone = float(train_cfg.get("lr_backbone", 1e-4))
    lr_head = float(train_cfg.get("lr_head", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-2))

    head_params = list(model.head.parameters()) + [
        param for param in model.bnneck.parameters() if param.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.backbone.parameters()), "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )

    epochs = int(train_cfg.get("epochs", 80))
    freeze_epochs = int(train_cfg.get("freeze_backbone_epochs", 5))
    eval_every = int(train_cfg.get("eval_every", 5))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    metrics_path = fold_dir / "metrics.csv"
    fieldnames = [
        "epoch",
        "train_loss",
        "elapsed_s",
        "rank1",
        "rank5",
        "map",
        "proto_rank1",
        "intra_dist_mean",
        "inter_dist_mean",
        "dist_separation",
        "pair_roc_auc",
    ]
    best_score = -1.0
    best_epoch = -1
    best_eval: dict | None = None

    with metrics_path.open("w", newline="", encoding="utf-8") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            backbone_frozen = epoch <= freeze_epochs
            model.train()
            model.set_backbone_frozen(backbone_frozen)

            running_loss = 0.0
            n_batches = 0
            for imgs, labels in loader:
                imgs = imgs.to(device, non_blocking=False)
                labels = labels.to(device, non_blocking=False)

                optimizer.zero_grad(set_to_none=True)
                emb = model(imgs)
                loss = criterion(emb, labels)
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item())
                n_batches += 1

            scheduler.step()
            avg_loss = running_loss / max(1, n_batches)
            elapsed = time.time() - t0

            row: dict[str, object] = {
                "epoch": epoch,
                "train_loss": round(avg_loss, 5),
                "elapsed_s": round(elapsed, 2),
            }

            if epoch == 1 or epoch % eval_every == 0 or epoch == epochs:
                ev = evaluate_bidirectional(
                    model=model,
                    eval_records=eval_records,
                    split_rules=split_rules,
                    device=device,
                    img_size=img_size,
                    batch_size=32,
                    letterbox_fill_rgb=fill_rgb,
                )
                avg_m = ev["average"]
                row.update(
                    {
                        "rank1": round(avg_m["rank1"], 5),
                        "rank5": round(avg_m["rank5"], 5),
                        "map": round(avg_m["map"], 5),
                        "proto_rank1": round(avg_m["proto_rank1"], 5),
                        "intra_dist_mean": round(avg_m["intra_dist_mean"], 5),
                        "inter_dist_mean": round(avg_m["inter_dist_mean"], 5),
                        "dist_separation": round(avg_m["dist_separation"], 5),
                        "pair_roc_auc": round(avg_m["pair_roc_auc"], 5),
                    }
                )
                # Model selection on mAP (smoother than Rank-1 on 4-5 unseen identities).
                score = float(avg_m["map"])
                marker = ""
                if score > best_score:
                    best_score = score
                    best_epoch = epoch
                    best_eval = ev
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "backbone": backbone_name,
                            "embedding_dim": emb_dim,
                            "img_size": img_size,
                            "fold": fold_idx,
                            "epoch": epoch,
                            "train_ids": train_ids,
                            "test_ids": test_ids,
                            "eval_average": avg_m,
                            "config": cfg,
                        },
                        fold_dir / "best.pt",
                    )
                    marker = " *BEST*"
                print(
                    f"  Ep {epoch:3d}/{epochs} | loss={avg_loss:.4f} | "
                    f"R1={avg_m['rank1']*100:5.1f}% mAP={avg_m['map']*100:5.1f}% "
                    f"ProtoR1={avg_m['proto_rank1']*100:5.1f}% Sep={avg_m['dist_separation']:.3f} "
                    f"AUC={avg_m['pair_roc_auc']:.3f} ({elapsed:.1f}s){marker}"
                )
            elif epoch % 10 == 0:
                print(f"  Ep {epoch:3d}/{epochs} | loss={avg_loss:.4f} ({elapsed:.1f}s)")

            writer.writerow(row)
            csv_f.flush()

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "backbone": backbone_name,
            "embedding_dim": emb_dim,
            "img_size": img_size,
            "fold": fold_idx,
            "epoch": epochs,
            "train_ids": train_ids,
            "test_ids": test_ids,
            "config": cfg,
        },
        fold_dir / "last.pt",
    )

    summary = {
        "fold": fold_idx,
        "best_epoch": best_epoch,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "best_eval": best_eval,
    }
    (fold_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-2 Re-ID baseline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/reid.yaml",
        help="Path to Re-ID YAML configuration.",
    )
    parser.add_argument("--fold", type=int, default=0, help="Fold index to train (ignored if --all-folds).")
    parser.add_argument("--all-folds", action="store_true", help="Train all 5 open-set folds.")
    parser.add_argument("--epochs", type=int, default=None, help="Override train.epochs.")
    parser.add_argument("--backbone", default=None, choices=["mobilenet_v2", "resnet18"])
    parser.add_argument("--loss", default=None, choices=["triplet", "supcon"])
    parser.add_argument("--run-name", default=None, help="Override train.run_name.")
    parser.add_argument("--device", default=None, help="Override train.device (cuda/cpu).")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.backbone is not None:
        cfg["model"]["backbone"] = args.backbone
    if args.loss is not None:
        cfg["loss"]["type"] = args.loss
    if args.run_name is not None:
        cfg["train"]["run_name"] = args.run_name
    if args.device is not None:
        cfg["train"]["device"] = args.device

    device = _resolve_device(str(cfg["train"].get("device", "cuda")))
    data_cfg = cfg["data"]
    final_dir = REPO_ROOT / data_cfg["final_dir"]
    bg_pool_dir = REPO_ROOT / data_cfg["bg_pool_dir"]
    splits_doc = REPO_ROOT / data_cfg["splits_doc"]

    soptom = load_soptom_records(final_dir)
    exclude_ids = {str(i) for i in (data_cfg.get("exclude_identities", []) or [])}
    excluded_found = sorted(i for i in exclude_ids if i in soptom)
    if excluded_found:
        soptom = {k: v for k, v in soptom.items() if k not in exclude_ids}
    split_rules = parse_session_splits_md(splits_doc)
    bg_pool = (
        load_background_pool(bg_pool_dir)
        if bool(cfg.get("augmentation", {}).get("bg_randomization", True))
        else []
    )
    print(
        f"Loaded {len(soptom)} main SOPTOM identities "
        f"(excluded stress-test ids: {excluded_found}), "
        f"{len(bg_pool)} bg patches (enclosure gallery held out for final eval.py)."
    )

    folds = make_open_set_folds(
        identities=list(soptom.keys()),
        num_folds=int(data_cfg.get("num_folds", 5)),
        seed=int(data_cfg.get("split_seed", 42)),
    )
    fold_indices = list(range(len(folds))) if args.all_folds else [int(args.fold)]

    run_dir = REPO_ROOT / str(cfg["train"].get("save_dir", "artifacts/runs")) / str(cfg["train"]["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    fold_summaries: list[dict] = []
    for f_idx in fold_indices:
        train_ids, test_ids = folds[f_idx]
        summary = _train_one_fold(
            fold_idx=f_idx,
            train_ids=train_ids,
            test_ids=test_ids,
            soptom=soptom,
            split_rules=split_rules,
            bg_pool=bg_pool,
            cfg=cfg,
            run_dir=run_dir,
            device=device,
        )
        fold_summaries.append(summary)

    if len(fold_summaries) > 1:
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
        agg = {
            k: {
                "mean": float(np.mean([s["best_eval"]["average"][k] for s in fold_summaries])),
                "std": float(np.std([s["best_eval"]["average"][k] for s in fold_summaries])),
            }
            for k in keys
        }
        cv_summary = {"num_folds": len(fold_summaries), "metrics": agg, "folds": fold_summaries}
        (run_dir / "cv_summary.json").write_text(json.dumps(cv_summary, indent=2), encoding="utf-8")
        print(f"\n=== {len(fold_summaries)}-Fold Open-Set CV Summary ({run_dir.name}) ===")
        print(
            f"  Rank-1: {agg['rank1']['mean']*100:5.1f}% ± {agg['rank1']['std']*100:4.1f}% | "
            f"mAP: {agg['map']['mean']*100:5.1f}% ± {agg['map']['std']*100:4.1f}% | "
            f"Proto R1: {agg['proto_rank1']['mean']*100:5.1f}% ± {agg['proto_rank1']['std']*100:4.1f}% | "
            f"Sep: {agg['dist_separation']['mean']:.3f} ± {agg['dist_separation']['std']:.3f} | "
            f"AUC: {agg['pair_roc_auc']['mean']:.3f}"
        )


if __name__ == "__main__":
    main()
