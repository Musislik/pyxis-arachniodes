# Stage-2 Carapace Re-Identification: Baseline Implementation & Evaluation

**Related Docs:** [`reid-training-plan.md`](reid-training-plan.md) | [`reid-gallery-query-splits.md`](reid-gallery-query-splits.md) | [`reid-data-prep.md`](reid-data-prep.md) | [`detector-baseline-eval.md`](detector-baseline-eval.md)  
**Config & Scripts:** [`configs/reid.yaml`](../configs/reid.yaml), [`python/reid/splits.py`](../python/reid/splits.py), [`python/reid/dataset.py`](../python/reid/dataset.py), [`python/reid/model.py`](../python/reid/model.py), [`python/reid/losses.py`](../python/reid/losses.py), [`python/reid/eval.py`](../python/reid/eval.py), [`python/reid/train.py`](../python/reid/train.py)

---

## 1. Benchmark & Evaluation Setup

* **Dataset:**
  * **SOPTOM (`photo/re-id_work/06_final/`):** `21` usable *Testudo hermanni* identities (`977` deduplicated, tag-masked, background-cleaned images paired with `unmasked/`, `body_masks/`, and `tag_masks/`). Based on the mask-statistics shortcut audit, they are partitioned into:
    * **Main 5-fold train/val set:** `18` identities (`906` images, mean masked carapace area `0.0–3.7%`).
    * **Heavy-occlusion stress test (held out, `eval.py` only):** `3` identities (`71` images) — `10030413_paint` (`14.2%`), `10130413_paint` (`18.1%`), and `12430413` (`16.6%`). Excluded from both training and `best.pt` validation selection so they cannot create an extreme-area shortcut or force aggressive occlusion on the main `18` identities.
  * **Enclosure Gallery (`photo/gallery/turtle_A/selected/`):** `25` crops of target tortoise `turtle_A` (strictly held out for final cross-domain check only — **excluded from training, validation, and `best.pt` checkpoint selection**).
  * **Background Pool (`photo/re-id_work/05_bg_pool/`):** `432` tortoise-free `256×256` enclosure background patches (`133` from `from_encloser` + `299` from `from_enclosure_video`).
* **Evaluation Protocol ([`reid-gallery-query-splits.md`](reid-gallery-query-splits.md)):**
  * Parses all `22` identity session boundaries directly from the Markdown table (`10030413_paint` and `turtle_A` fall back to midpoint; all other `20` identities use manual `First Query Frame` boundaries).
  * Section totals: SOPTOM `Section 1 = 521`, `Section 2 = 456`; `turtle_A` `Section 1 = 12`, `Section 2 = 13`.
  * **Symmetric bidirectional evaluation:** averages `1 → 2` (`G=533, Q=469` on all `22` ids) and `2 → 1` (`G=469, Q=533`).
  * **Preprocessing:** Square letterbox with neutral fill `RGB(124, 116, 104)` (≈ `0.0` after ImageNet normalization), resized to `224×224`, ImageNet normalized. No synthetic erasing or augmentation during evaluation.
  * **Metrics:** All-gallery `Rank-1`, `Rank-5`, `mAP`, `Prototype Rank-1` (one `L2`-normalized centroid per gallery identity), mean `intra` / `inter` cosine distance, separation (`inter - intra`), and exact pure-NumPy pair `ROC-AUC`.
* **5-Fold Open-Set Identity-Disjoint Splits (`seed=42`, `18` main SOPTOM identities; `10030413_paint`, `10130413_paint`, `12430413` held out for heavy-occlusion stress test):**

| Fold | Train IDs | Val/Test IDs (Unseen SOPTOM) |
| :---: | :---: | :--- |
| `0` | `14` | TBD after regenerating `make_open_set_folds` on 18 ids |
| `1` | `14` | TBD |
| `2` | `14` | TBD |
| `3` | `15` | TBD |
| `4` | `15` | TBD |

* **Hardware & Environment:** NVIDIA GTX 1060 6GB (`sm_61`, PyTorch `2.6.0+cu124`, `amp=False` FP32). All Re-ID scripts depend only on packages already in `.venv` (`torch`, `torchvision`, `opencv-python`, `numpy`, `pyyaml`).

---

## 2. Zero-Shot Baseline Results (Completed)

Evaluated frozen ImageNet-pretrained backbones directly on all `22` identities (`21` SOPTOM + `turtle_A`). Raw reports are saved in `artifacts/runs/reid_zeroshot/` (`*_eval.json` and `*_per_identity.csv`).

### 2.1 Overall Bidirectional Summary (`22` identities)

| Model | Direction | Rank-1 | Rank-5 | mAP | Proto R1 | Intra Dist | Inter Dist | Sep | Pair AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` (frozen) | `1 → 2` | `21.1%` | `48.2%` | `14.5%` | `22.4%` | `0.239` | `0.266` | `0.027` | `0.617` |
| `MobileNetV2` (frozen) | `2 → 1` | `18.2%` | `43.9%` | `14.1%` | `21.8%` | `0.239` | `0.266` | `0.027` | `0.617` |
| **`MobileNetV2` (frozen)** | **Avg** | **`19.7%`** | **`46.0%`** | **`14.3%`** | **`22.1%`** | **`0.239`** | **`0.266`** | **`0.027`** | **`0.617`** |
| `ResNet18` (frozen) | `1 → 2` | `20.0%` | `47.8%` | `14.5%` | `20.9%` | `0.133` | `0.154` | `0.021` | `0.632` |
| `ResNet18` (frozen) | `2 → 1` | `24.0%` | `49.3%` | `15.2%` | `24.4%` | `0.133` | `0.154` | `0.021` | `0.632` |
| **`ResNet18` (frozen)** | **Avg** | **`22.0%`** | **`48.6%`** | **`14.8%`** | **`22.6%`** | **`0.133`** | **`0.154`** | **`0.021`** | **`0.632`** |

*(Random-chance baseline across `22` identities: `Rank-1 ≈ 4.5%`.)*

### 2.2 Per-Identity Highlights (Shortcut & Domain-Gap Diagnostics)

| Identity | `MobileNetV2` R1 | `MobileNetV2` Proto R1 | `ResNet18` R1 | `ResNet18` Proto R1 | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `turtle_A` | `95.8%` | `100.0%` | `92.0%` | `100.0%` | Outdoor grass background (strong domain gap vs. studio black) |
| `10030413_paint` | `100.0%` | `83.3%` | `100.0%` | `100.0%` | Heavily masked/painted (mask-pattern shortcut) |
| `10130413_paint` | `69.4%` | `84.4%` | `52.8%` | `62.2%` | Heavily masked/painted (mask-pattern shortcut) |
| `11330413` | `36.0%` | `45.4%` | `47.4%` | `68.0%` | Distinct carapace contrast |
| `11830413` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | Clean shell, hardest zero-shot case |
| `10530413` | `2.3%` | `4.5%` | `4.5%` | `19.7%` | Lightly marked |
| `10830413` | `4.4%` | `2.9%` | `0.0%` | `0.0%` | Negative/near-zero separation (`intra ≈ inter`) |
| `12430413` | `4.2%` | `6.3%` | `6.6%` | `23.7%` | Large contiguous neutral mask (`intra ≥ inter`) |

### 2.3 Key Findings from Zero-Shot Baseline

1. **Frozen ImageNet features are weak on clean SOPTOM shells:** Mean cosine-distance separation is only `0.027` (`MobileNetV2`) and `0.021` (`ResNet18`), with several unmarked/lightly marked identities at `0–5%` Rank-1.
2. **Clear shortcut & domain-gap signature:** Nearly all top scores come from `turtle_A` (grass vs. black studio background) and heavily masked `*_paint` individuals (`10030413_paint`, `10130413_paint`). This confirms the necessity of both **budget-aware adaptive occlusion** and **online enclosure background randomization** during fine-tuning.
3. **ResNet18 vs. MobileNetV2:** Zero-shot `ResNet18` edges out `MobileNetV2` slightly on `Rank-1` (`+2.3 pp`), `mAP` (`+0.5 pp`), and `Pair AUC` (`+0.015`), though its embedding space is more anisotropic (smaller absolute cosine distances).

---

## 3. Metric-Learning Baseline Setup (Implemented, Pending Training)

Implemented in [`configs/reid.yaml`](../configs/reid.yaml) and [`python/reid/`](../python/reid/):

* **Architecture (`TortoiseReIDNet`):** `MobileNetV2` or `ResNet18` backbone → Global Average Pool → `Linear(feat_dim, 128, bias=False)` → `BNNeck` (`BatchNorm1d`, frozen shift bias) → `L2` normalization.
* **Loss (`losses.py`):** Cosine Batch-Hard Triplet Margin Loss (`margin=0.3`; default) and optional Supervised Contrastive Loss (`supcon`, `temperature=0.07`).
* **Sampling & Optimization (`train.py`):** Balanced `P × K` batch sampler (`P=8, K=4`, batch `32`, `30` steps/epoch), `AdamW` (`lr_backbone=1e-4`, `lr_head=1e-3`, `weight_decay=1e-2`), cosine LR schedule, `5`-epoch backbone freeze warmup, `80` epochs, FP32 (`amp=False`), `num_workers=0` with aspect-preserving in-memory cache (`cache_max_side=512`; tag boxes extracted at full resolution and scaled conservatively via `floor`/`ceil`).
* **Online Augmentations (`dataset.py`):**
  * Outward-only jitter of real tag boxes (`base_pad_px=4`, `max_expand_ratio=0.02`, `NEUTRAL_FILL_RGB`).
  * Budget-aware adaptive `RandomErasing` across regimes A/B/C/D (`max_occ_cap=0.22`, `clean_regime_prob=0.05`).
  * Background randomization (`50%` enclosure patch from `05_bg_pool/`, `25%` noisy earth/neutral fill, `25%` original black).
  * Geometry: full `0–360°` rotation, mild scale/translate jitter, optional perspective (`p=0.30`). **Horizontal/vertical flips are strictly disabled.**
  * Domain bridge: downscale to `48–128 px` (`p=0.50`), Gaussian blur (`p=0.30`), JPEG quality `40–90` (`p=0.40`).
  * Photometry: `ColorJitter` (`hue=0.04`) and directional linear shadow gradient (`p=0.40`).
* **Model Selection:** Best checkpoint per fold (`best.pt`) selected on bidirectional unseen **SOPTOM** `mAP` only (`turtle_A` is strictly excluded during training and model selection to prevent domain leakage and score inflation).

---

## 4. Trained Baseline Results (To Be Filled In)

### 4.1 5-Fold Open-Set CV — `MobileNetV2` + Triplet (`margin=0.3`)

Fold metrics below are measured on the unseen SOPTOM test IDs only; `turtle_A` is evaluated separately on the final selected `best.pt` checkpoints via `eval.py`.

| Fold | Best Epoch | Rank-1 | Rank-5 | mAP | Proto R1 | Intra Dist | Inter Dist | Sep | Pair AUC | `turtle_A` R1 (final check) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `1` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `2` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `3` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `4` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **Mean ± Std** | — | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |

### 4.2 Method & Ablation Comparison

| Experiment | Backbone | Loss | Aug / Masking | Rank-1 (mean ± std) | mAP (mean ± std) | Proto R1 (mean ± std) | Sep | Pair AUC | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Zero-shot baseline | `MobileNetV2` | — | Eval only | `19.7%` (22 ids) | `14.3%` | `22.1%` | `0.027` | `0.617` | Completed |
| Zero-shot baseline | `ResNet18` | — | Eval only | `22.0%` (22 ids) | `14.8%` | `22.6%` | `0.021` | `0.632` | Completed |
| Fine-tuned baseline | `MobileNetV2` | `Triplet` | Full online | TBD | TBD | TBD | TBD | TBD | `configs/reid.yaml` |
| Backbone comparison | `ResNet18` | `Triplet` | Full online | TBD | TBD | TBD | TBD | TBD | `--backbone resnet18` |
| Loss comparison | `MobileNetV2` | `SupCon` | Full online | TBD | TBD | TBD | TBD | TBD | `--loss supcon` |
| Loss comparison | `ResNet18` | `SupCon` | Full online | TBD | TBD | TBD | TBD | TBD | `--backbone resnet18 --loss supcon` |
| Shortcut ablation | `TBD` | `TBD` | Unmasked (`02_dedup`) | TBD | TBD | TBD | TBD | TBD | Quantify *Clever Hans* gap |

### 4.3 Shortcut & Sanity Checks (To Be Filled In)

| Check | Result | Notes |
| :--- | :---: | :--- |
| Mask-statistics probe (raw `06_final` vs. adaptive erasing) | TBD | Target: drop toward chance (`1/21 ≈ 4.8%`) |
| Grad-CAM inspection on unseen identities | TBD | Verify attention on scute patterns, not fill boxes |
| Enclosure video smoke test (with Stage-1 `YOLOv8n`) | TBD | Temporal track-level embedding aggregation |

---

## 5. Reproducible Commands

Run from the repository root (`pyxis-arachniodes/`) with `.venv` active (or `.venv/bin/python`):

```bash
# Zero-shot baselines (all 22 identities: 21 SOPTOM + turtle_A)
python -m python.reid.eval --zeroshot --backbone mobilenet_v2 --out-dir artifacts/runs/reid_zeroshot
python -m python.reid.eval --zeroshot --backbone resnet18 --out-dir artifacts/runs/reid_zeroshot

# Train 5-fold open-set baseline (default: MobileNetV2 + Triplet)
python -m python.reid.train --config configs/reid.yaml --all-folds

# Variants
python -m python.reid.train --config configs/reid.yaml --all-folds --backbone resnet18 --run-name reid_resnet18_triplet_baseline
python -m python.reid.train --config configs/reid.yaml --all-folds --loss supcon --run-name reid_mobilenetv2_supcon_baseline

# Final check of a trained fold checkpoint (unseen SOPTOM test IDs + held-out turtle_A)
python -m python.reid.eval --checkpoint artifacts/runs/reid_mobilenetv2_triplet_baseline/fold_0/best.pt --out-dir artifacts/runs/reid_eval_check
```

---

## 6. Next Steps

1. Run the 5-fold `MobileNetV2` + `Triplet` baseline and fill in Section 4.1–4.2 (plus `ResNet18` and `SupCon` comparisons).
2. Run the mask-statistics shortcut audit and Grad-CAM check (Section 4.3) to verify scute-pattern reliance.
3. Optional upper-bound reference: add `DINOv2-Small` zero-shot evaluation in `eval.py`.
4. Select the best model, implement `python/reid/export.py` (static ONNX `[1, 3, 224, 224]`), build `artifacts/gallery/`, and integrate with Stage-1 `YOLOv8n` + temporal track aggregation.
