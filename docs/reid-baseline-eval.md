# Stage-2 Carapace Re-Identification: Baseline Implementation & Evaluation

**Related Docs:** [`reid-baseline-protocol.md`](reid-baseline-protocol.md) | [`reid-training-plan.md`](reid-training-plan.md) | [`reid-gallery-query-splits.md`](reid-gallery-query-splits.md) | [`reid-data-prep.md`](reid-data-prep.md) | [`detector-baseline-eval.md`](detector-baseline-eval.md)  
**Config & Scripts:** [`configs/reid.yaml`](../configs/reid.yaml), [`python/reid/splits.py`](../python/reid/splits.py), [`python/reid/dataset.py`](../python/reid/dataset.py), [`python/reid/model.py`](../python/reid/model.py), [`python/reid/losses.py`](../python/reid/losses.py), [`python/reid/eval.py`](../python/reid/eval.py), [`python/reid/train.py`](../python/reid/train.py)

---

## 1. Benchmark & Evaluation Setup

* **Dataset:**
  * **SOPTOM (`photo/re-id_work/06_final/`):** `21` usable *Testudo hermanni* identities (`977` deduplicated, tag-masked, background-cleaned images paired with `unmasked/`, `body_masks/`, and `tag_masks/`). Based on the mask-statistics shortcut audit, they are partitioned into:
    * **Main 5-fold train/val set:** `18` identities (`906` images, mean masked carapace area `0.0–3.7%`).
    * **Heavy-occlusion stress test (held out, `eval.py` only):** `3` identities (`71` images) — `10030413_paint` (`14.2%`), `10130413_paint` (`18.1%`), and `12430413` (`16.6%`). Excluded from both training and `best.pt` validation selection so they cannot create an extreme-area shortcut or force aggressive occlusion on the main `18` identities.
  * **Enclosure Gallery (`photo/gallery/tortoise_A/selected/`):** `25` crops of target tortoise `tortoise_A` (strictly held out for final cross-domain check only — **excluded from training, validation, and `best.pt` checkpoint selection**).
  * **Background Pool (`photo/re-id_work/05_bg_pool/`):** `95` deduplicated tortoise-free `256×256` enclosure background patches (`83` from `from_encloser` + `12` from `from_enclosure_video`; `335` duplicates archived in `05_bg_pool_dups/` via `python/data/dedup_bg_pool.py`).
* **Evaluation Protocol ([`reid-gallery-query-splits.md`](reid-gallery-query-splits.md)):**
  * Parses all `22` identity session boundaries directly from the Markdown table (`10030413_paint` and `tortoise_A` fall back to midpoint; all other `20` identities use manual `First Query Frame` boundaries).
  * Section totals: SOPTOM `Section 1 = 521`, `Section 2 = 456`; `tortoise_A` `Section 1 = 12`, `Section 2 = 13`.
  * **Symmetric bidirectional evaluation:** averages `1 → 2` (`G=533, Q=469` on all `22` ids) and `2 → 1` (`G=469, Q=533`).
  * **Preprocessing:** Square letterbox resized to `224×224`, ImageNet normalized — **`RGB(0, 0, 0)` black padding** for studio-segmented SOPTOM crops (removes `>2σ` grey-vs-black edges and aspect-ratio cues) and **neutral `RGB(124, 116, 104)`** (≈ `0.0` after normalization) for unsegmented enclosure crops (`tortoise_A`). No synthetic erasing or augmentation during evaluation.
  * **Metrics:** All-gallery `Rank-1`, `Rank-5`, `mAP`, `Prototype Rank-1` (one `L2`-normalized centroid per gallery identity), mean `intra` / `inter` cosine distance, separation (`inter - intra`), and exact pure-NumPy pair `ROC-AUC`.
* **5-Fold Open-Set Identity-Disjoint Splits (`seed=42`, `18` main SOPTOM identities; `10030413_paint`, `10130413_paint`, `12430413` held out for heavy-occlusion stress test):**

| Fold | Train IDs | Val/Test IDs (Unseen SOPTOM) |
| :---: | :---: | :--- |
| `0` | `14` | `10330413`, `10930413`, `11030413`, `11830413` |
| `1` | `14` | `10230413`, `11530413`, `11730413`, `12230413` |
| `2` | `14` | `10430413`, `10530413`, `10630413`, `10830413` |
| `3` | `15` | `11130413`, `11330413`, `11930413` |
| `4` | `15` | `10730413`, `12130413`, `12330413` |

* **Hardware & Environment:** NVIDIA GTX 1060 6GB (`sm_61`, PyTorch `2.6.0+cu124`, `amp=False` FP32). All Re-ID scripts depend only on packages already in `.venv` (`torch`, `torchvision`, `opencv-python`, `numpy`, `pyyaml`).

---

## 2. Zero-Shot Baseline Results (Completed)

Evaluated frozen ImageNet-pretrained backbones directly on all `22` identities (`21` SOPTOM + `tortoise_A`) using the updated black studio eval padding (`RGB(0, 0, 0)` for SOPTOM, `RGB(124, 116, 104)` for `tortoise_A`). Raw reports are saved in `artifacts/runs/reid_zeroshot_blackpad/` (`*_eval.json` and `*_per_identity.csv`). Previous neutral-padded reports remain archived in `artifacts/runs/reid_zeroshot/`.

### 2.1 Overall Bidirectional Summary (`22` identities)

| Model | Direction | Rank-1 | Rank-5 | mAP | Proto R1 | Intra Dist | Inter Dist | Sep | Pair AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` (frozen) | `1 → 2` | `21.1%` | `50.7%` | `14.8%` | `21.7%` | `0.242` | `0.270` | `0.028` | `0.622` |
| `MobileNetV2` (frozen) | `2 → 1` | `16.7%` | `44.3%` | `14.3%` | `20.8%` | `0.242` | `0.270` | `0.028` | `0.622` |
| **`MobileNetV2` (frozen)** | **Avg** | **`18.9%`** | **`47.5%`** | **`14.6%`** | **`21.3%`** | **`0.242`** | **`0.270`** | **`0.028`** | **`0.622`** |
| `ResNet18` (frozen) | `1 → 2` | `19.6%` | `44.3%` | `14.6%` | `22.4%` | `0.130` | `0.152` | `0.022` | `0.634` |
| `ResNet18` (frozen) | `2 → 1` | `23.6%` | `49.2%` | `15.2%` | `24.0%` | `0.130` | `0.152` | `0.022` | `0.634` |
| **`ResNet18` (frozen)** | **Avg** | **`21.6%`** | **`46.8%`** | **`14.9%`** | **`23.2%`** | **`0.130`** | **`0.152`** | **`0.022`** | **`0.634`** |

*(Random-chance baseline across `22` identities: `Rank-1 ≈ 4.5%`. Compared to neutral grey padding, switching SOPTOM to seamless black padding trims Rank-1 slightly — `19.7% → 18.9%` on `MobileNetV2`, `22.0% → 21.6%` on `ResNet18` — while `mAP`, `Sep`, and `Pair AUC` all edge up slightly.)*

### 2.2 Per-Identity Highlights (Shortcut & Domain-Gap Diagnostics)

| Identity | `MobileNetV2` R1 | `MobileNetV2` Proto R1 | `ResNet18` R1 | `ResNet18` Proto R1 | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `tortoise_A` | `95.8%` | `100.0%` | `96.2%` | `100.0%` | Outdoor grass background (strong domain gap vs. studio black) |
| `10030413_paint` | `100.0%` | `77.1%` | `100.0%` | `100.0%` | Heavily masked/painted (reassigned to stress test) |
| `10130413_paint` | `69.4%` | `95.0%` | `62.8%` | `62.2%` | Heavily masked/painted (reassigned to stress test) |
| `11330413` | `34.0%` | `43.4%` | `43.6%` | `64.2%` | Distinct carapace contrast |
| `11830413` | `0.0%` | `0.0%` | `0.0%` | `5.0%` | Clean shell, hardest zero-shot case |
| `10530413` | `0.0%` | `6.8%` | `12.4%` | `22.0%` | Lightly marked |
| `10830413` | `1.5%` | `2.9%` | `0.0%` | `0.0%` | Negative/near-zero separation (`intra ≥ inter`) |
| `12430413` | `2.1%` | `4.2%` | `6.3%` | `21.6%` | Large contiguous neutral mask (reassigned to stress test) |

### 2.3 Key Findings from Zero-Shot Baseline

1. **Frozen ImageNet features are weak on clean SOPTOM shells:** Mean cosine-distance separation is only `0.028` (`MobileNetV2`) and `0.022` (`ResNet18`), with several unmarked/lightly marked identities at `0–5%` Rank-1.
2. **Clear shortcut & domain-gap signature:** Nearly all top scores come from `tortoise_A` (grass vs. black studio background) and heavily masked `*_paint` individuals (`10030413_paint`, `10130413_paint`). This confirms the necessity of both **area-driven adaptive occlusion** and **online enclosure background randomization** during fine-tuning.
3. **ResNet18 vs. MobileNetV2:** Zero-shot `ResNet18` edges out `MobileNetV2` on `Rank-1` (`+2.7 pp`), `Proto R1` (`+1.9 pp`), `mAP` (`+0.3 pp`), and `Pair AUC` (`+0.012`), though its embedding space is more anisotropic (smaller absolute cosine distances).

---

## 3. Mask-Statistics Shortcut Audit (Completed)

To verify that the network cannot exploit neutral-fill mask patterns (*Clever Hans* shortcut) instead of carapace pigmentation, [`python/reid/shortcut_audit.py`](../python/reid/shortcut_audit.py) trains standardized 5-fold image-level stratified probes (linear softmax and 2-layer MLP; all augmented passes of a source image stay in the same fold) using **only three mask statistics** inside `body_mask`: `[total_boxes, occluded_area_ratio, max_box_area_ratio]` — with zero carapace pixels.

### 3.1 Summary Across Iterations

| Experiment | IDs (chance) | Mode | Linear Acc | MLP Acc | Boxes | Area (`p95`) | MaxBox | `0`-box % |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Initial (`v1`, `artifacts/runs/reid_shortcut_audit/`) | `21` (`4.8%`) | `raw_static` | `56.4% ± 1.3%` | `61.3% ± 0.9%` | `2.22` | `2.06%` | — | `17.4%` |
| Initial (`v1`) | `21` (`4.8%`) | `jitter_only` (`0.02`) | `53.3% ± 1.3%` | `56.0% ± 1.1%` | `2.01` | `3.34%` | — | `17.4%` |
| Initial (`v1`) | `21` (`4.8%`) | `adaptive_occlusion` (`cap=0.22`, `p_clean=0.05`) | `21.1% ± 0.7%` | `29.0% ± 0.7%` | `4.42` | `8.07%` | — | `0.9%` |
| Initial (`v1`) | `21` (`4.8%`) | `adaptive_no_clean` (`cap=0.22`, `p_clean=0.0`) | `20.4% ± 0.6%` | `27.5% ± 0.4%` | `4.65` | `8.38%` | — | `0.0%` |
| Re-audit ablation (`cap=0.26`, `j=0.01`, matched) | `21` (`4.8%`) | `21_j0.01_matched21_cap0.26` | `18.8% ± 1.2%` | `24.2% ± 0.7%` | `5.21` | `11.79%` (`21.09%`) | — | `0.0%` |
| Re-audit ablation (count-only gentle) | `18` (`5.6%`) | `18_j0.01_gentle_cap0.12` | `16.6% ± 0.7%` | `19.8% ± 1.4%` | `5.54` | `5.87%` (`10.35%`) | — | `0.0%` |
| **Final (`v2`, `artifacts/runs/reid_shortcut_audit_v2/`)** | **`18` (`5.6%`)** | **`raw_static`** | **`56.2% ± 2.7%`** | **`58.5% ± 1.5%`** | **`1.92`** | **`0.93%` (`3.24%`)** | **`0.65%`** | **`18.8%`** |
| **Final (`v2`)** | **`18` (`5.6%`)** | **`jitter_only` (`0.01`)** | **`55.0% ± 2.4%`** | **`57.2% ± 1.7%`** | **`1.86`** | **`1.41%` (`5.10%`)** | **`0.92%`** | **`18.8%`** |
| **Final (`v2`, area-driven top-up)** | **`18` (`5.6%`)** | **`adaptive_occlusion` (`cap=0.12`, `n=4..12`, `a=0.04..0.12`)** | **`16.9% ± 0.9%`** | **`16.8% ± 0.5%`** | **`5.92`** | **`7.95%` (`11.50%`)** | **`2.69%`** | **`0.0%`** |

### 3.2 Key Findings & Design Decisions Driven by the Audit

1. **Outward jitter alone does not remove the shortcut:** Expanding real tag boxes without synthetic erasing barely changes probe accuracy (`58.5% → 57.2%` MLP on `18` ids; `61.3% → 56.0%` on `21` ids) because clean tortoises remain at `0` boxes and heavily masked ones grow even further apart.
2. **Three extreme outliers forced excessive occlusion on `21` identities:** In `v1`, `18` of `21` identities collapsed into `6.1–9.0%` mean area (max `19.8%`), while `10030413_paint` (`21.2%`), `10130413_paint` (`24.5%`), and `12430413` (`20.9%`, max `31.5%`) remained cleanly separable above `20%`. Reassigning these `3` identities (`71` images, `7.3%`) to a held-out heavy-occlusion stress test (`data.exclude_identities` in `configs/reid.yaml`) cuts residual predictability further while requiring **far less** synthetic erasing (`7.95%` mean / `11.50%` `p95` vs. `11.79%` / `21.09%`).
3. **Dropping `clean_regime_prob` (`0.05 → 0.0`)** eliminated the `0`-box signature on unmarked identities (`11030413`, `11830413`, `12130413`, `12230413`), reducing `v1` MLP accuracy from `29.0%` to `27.5%`.
4. **Area-driven residual top-up equalized area and max-box size across all `18` identities:** Under count-only gentle erasing, `10530413` (many tiny marks) remained separable by low area (`4.04%` vs. `~6%`) and small max box (`1.30%` vs. `~2%`). After adding area-driven top-up in `dataset.py`, **every single one of the `18` identities** sits inside:
   * mean occluded area: **`7.75% – 8.35%`** (max `11.86% – 12.01%`),
   * mean largest box: **`2.48% – 2.81%`**,
   * `zero_box_pct`: **`0.0%`**.
   * Linear and MLP accuracy converged (`16.9%` vs. `16.8%`, down from `58.5%`), confirming non-linear threshold shortcuts are removed.
5. **Source of the remaining `16.8%` (vs. `5.6%` chance):** Driven solely by `boxes_mean` on the `4` multi-dot identities (`10430413`: `7.93`, `10530413`: `8.77`, `11330413`: `7.27`, `12330413`: `7.06` vs. `5.07–6.05` on the other `14`) because synthetic top-up boxes add on top of their existing small real marks. Grad-CAM inspection after training will verify whether the CNN actually uses scute texture rather than box count.

---

## 4. Metric-Learning Baseline Setup (Implemented)

Implemented in [`configs/reid.yaml`](../configs/reid.yaml) and [`python/reid/`](../python/reid/):

* **Architecture (`TortoiseReIDNet`):** `MobileNetV2` or `ResNet18` backbone → Global Average Pool → `Linear(feat_dim, 128, bias=False)` → `BNNeck` (`BatchNorm1d`, frozen shift bias) → `L2` normalization.
* **Loss (`losses.py`):** Cosine Batch-Hard Triplet Margin Loss (`margin=0.3`; default) and optional Supervised Contrastive Loss (`supcon`, `temperature=0.07`).
* **Sampling & Optimization (`train.py`):** Balanced `P × K` batch sampler (`P=8, K=4`, batch `32`, `30` steps/epoch), `AdamW` (`lr_backbone=1e-4`, `lr_head=1e-3`, `weight_decay=1e-2`), cosine LR schedule, `5`-epoch backbone freeze warmup, `80` epochs, FP32 (`amp=False`), `num_workers=6` (`persistent_workers=True`) with aspect-preserving in-memory cache (`cache_max_side=512`; tag boxes extracted at full resolution and scaled conservatively via `floor`/`ceil`).
* **Online Augmentations (`dataset.py`):**
  * Outward-only jitter of real tag boxes (`base_pad_px=4`, `max_expand_ratio=0.01`, `NEUTRAL_FILL_RGB`).
  * Area-driven budget-aware adaptive `RandomErasing` (`n_target=4..12`, `a_target=0.04..0.12`, `box_area=0.005..0.030`, `max_occ_cap=0.12`, no clean regime `D`; tops up residual area even when `delta_n == 0`).
  * Background randomization (`50%` enclosure patch from `05_bg_pool/`, `25%` noisy earth/neutral fill, `25%` original black).
  * Geometry: full `0–360°` rotation, mild scale/translate jitter, optional perspective (`p=0.30`). **Horizontal/vertical flips are strictly disabled.**
  * Domain bridge: downscale to `48–128 px` (`p=0.50`), Gaussian blur (`p=0.30`), JPEG quality `40–90` (`p=0.40`).
  * Photometry: `ColorJitter` (`brightness=0.25`, `hue=0.04`) and directional **darken-only** shadow gradient (`p=0.40`, multiplier in `[1 - strength, 1.0]`).
* **Model Selection:** Best checkpoint per fold (`best.pt`) selected on bidirectional unseen **SOPTOM** `mAP` only (`tortoise_A` is strictly excluded during training and model selection to prevent domain leakage and score inflation).

---

## 5. Trained Baseline Results (Completed)

All four 5-fold runs completed cleanly on `18` main SOPTOM identities (`906` images), with `3` heavy-occlusion identities (`71` images) and `tortoise_A` (`25` images) strictly held out. Full commands, runtimes, per-fold tables for the comparison variants, and verbatim run logs are documented in [`reid-baseline-protocol.md`](reid-baseline-protocol.md).

### 5.1 5-Fold Open-Set CV — `MobileNetV2` + Triplet (`margin=0.3`)

Fold metrics below are measured on the unseen SOPTOM test IDs only; `tortoise_A` is evaluated separately on the final selected `best.pt` checkpoints via `eval.py`.

| Fold | Best Epoch | Rank-1 | Rank-5 | mAP | Proto R1 | Intra Dist | Inter Dist | Sep | Pair AUC | `tortoise_A` R1 (final check) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `65` | `80.0%` | `97.8%` | `80.9%` | `91.7%` | `0.499` | `0.909` | `0.410` | `0.910` | `96.2%` |
| `1` | `80` | `83.1%` | `96.3%` | `74.6%` | `88.9%` | `0.429` | `0.737` | `0.308` | `0.857` | `92.0%` |
| `2` | `65` | `71.7%` | `88.5%` | `68.9%` | `71.0%` | `0.533` | `0.935` | `0.401` | `0.889` | `92.0%` |
| `3` | `65` | `89.8%` | `98.7%` | `77.1%` | `88.8%` | `0.446` | `0.737` | `0.291` | `0.823` | `100.0%` |
| `4` | `60` | `86.5%` | `95.9%` | `81.7%` | `88.3%` | `0.416` | `0.853` | `0.437` | `0.909` | `92.3%` |
| **Mean ± Std** | — | **`82.2% ± 6.2%`** | **`95.4% ± 3.6%`** | **`76.6% ± 4.7%`** | **`85.7% ± 7.5%`** | **`0.465 ± 0.044`** | **`0.834 ± 0.084`** | **`0.369 ± 0.059`** | **`0.878 ± 0.034`** | **`94.5% ± 3.2%`** |

*(Held-out `tortoise_A` averages across the 5 folds: `Rank-1 = 94.5% ± 3.2%`, `mAP = 73.4% ± 13.2%`, `Proto R1 = 94.5% ± 3.1%`.)*

**Heavy-Occlusion Stress Test (`MobileNetV2` + `Triplet`, 5-fold `best.pt`):**

| Subset | Rank-1 | mAP | Proto R1 | Sep | Pair AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `stress_only` (`3` IDs: `10030413_paint`, `10130413_paint`, `12430413`) | `99.8% ± 0.5%` | `97.4% ± 1.3%` | `99.3% ± 0.8%` | `0.613 ± 0.034` | `0.985 ± 0.008` |
| `fold + stress` (`6–7` IDs diagnostic) | `81.1% ± 7.3%` | `71.8% ± 7.4%` | `82.2% ± 8.1%` | `0.435 ± 0.031` | `0.899 ± 0.022` |

### 5.2 Method & Ablation Comparison

| Experiment | Backbone | Loss | Aug / Masking | Rank-1 (mean ± std) | mAP (mean ± std) | Proto R1 (mean ± std) | Sep | Pair AUC | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Zero-shot baseline (`blackpad`) | `MobileNetV2` | — | Eval only | `18.9%` (22 ids) | `14.6%` | `21.3%` | `0.028` | `0.622` | Completed (`reid_zeroshot_blackpad/`) |
| Zero-shot baseline (`blackpad`) | `ResNet18` | — | Eval only | `21.6%` (22 ids) | `14.9%` | `23.2%` | `0.022` | `0.634` | Completed (`reid_zeroshot_blackpad/`) |
| Fine-tuned baseline | `MobileNetV2` | `Triplet` | Full online | `82.2% ± 6.2%` | `76.6% ± 4.7%` | `85.7% ± 7.5%` | `0.369 ± 0.059` | `0.878 ± 0.034` | `reid_mobilenetv2_triplet_baseline/`; `tA R1 94.5%`; stress-3 `99.8% / 97.4%` |
| Backbone comparison | `ResNet18` | `Triplet` | Full online | `88.8% ± 6.3%` | `83.5% ± 5.8%` | `89.6% ± 6.2%` | `0.482 ± 0.103` | `0.918 ± 0.028` | `reid_resnet18_triplet_baseline/`; `tA R1 81.0%`; stress-3 `98.0% / 96.6%` |
| Loss comparison | `MobileNetV2` | `SupCon` | Full online | `82.8% ± 6.7%` | `75.0% ± 3.6%` | `86.4% ± 9.5%` | `0.285 ± 0.050` | `0.871 ± 0.021` | `reid_mobilenetv2_supcon_baseline/`; `tA R1 96.7%`; stress-3 `100.0% / 97.9%` |
| Loss comparison | `ResNet18` | `SupCon` | Full online | `89.1% ± 4.5%` | `84.3% ± 4.6%` | `90.0% ± 3.6%` | `0.526 ± 0.166` | `0.913 ± 0.035` | `reid_resnet18_supcon_baseline/`; `tA R1 84.2%`; stress-3 `98.3% / 93.3%` |
| Shortcut ablation | `TBD` | `TBD` | Unmasked (`02_dedup`) | TBD | TBD | TBD | TBD | TBD | Quantify *Clever Hans* gap |

**Key Findings from Trained Baselines:**

1. **Large improvement over frozen ImageNet features:** Note that zero-shot evaluates all `22` identities simultaneously (chance `~4.5%`) whereas 5-fold open-set CV evaluates `3–4` unseen SOPTOM identities per fold (chance `25–33%`), so rank metrics are not directly comparable across `22` vs. `3–4` IDs. The gallery-size-invariant pair metrics jump dramatically across all four runs: `Sep` rises from `0.028 → 0.369` (`MobileNetV2+Triplet`) and `0.022 → 0.526` (`ResNet18+SupCon`), and `Pair AUC` jumps from `0.622 → 0.878` and `0.634 → 0.918 / 0.913`.
2. **`ResNet18` leads on unseen SOPTOM and trains faster:** Switching from `MobileNetV2` to `ResNet18` improves unseen SOPTOM `Rank-1` by `+6.3–6.6 pp`, `mAP` by `+6.9–9.3 pp`, `Sep` by `+0.113–0.241`, and `Pair AUC` by `+0.040–0.042`, while running ~`15%` faster (`~61 min` vs. `~72 min` per 5-fold run). `ResNet18` + `SupCon` delivers the highest SOPTOM `Rank-1` (`89.1% ± 4.5%`), `mAP` (`84.3% ± 4.6%`), and `Proto R1` (`90.0% ± 3.6%`) with the lowest cross-fold variance.
3. **Cross-domain `tortoise_A` requires careful interpretation:** When evaluated alongside each fold's unseen studio SOPTOM IDs, `MobileNetV2` retains higher `tortoise_A` `Rank-1` (`94.5%` Triplet, `96.7%` SupCon) than `ResNet18` (`81.0%` Triplet, `84.2%` SupCon). Because frozen zero-shot already scored `95.8–96.2%` on `tortoise_A` due to its outdoor grass-vs-studio-black domain gap (Section 2.2), lower `ResNet18` `tortoise_A` scores with tighter `inter` distances may reflect stronger background invariance (mixing outdoor and studio crops by shell features) or stronger domain shift under fine-tuning. Grad-CAM inspection and multi-frame outdoor video evaluation are required to distinguish the two.
4. **Heavy-occlusion stress test (`10030413_paint`, `10130413_paint`, `12430413`):** All four variants cleanly separate the `3` excluded heavy-occlusion identities (`98.0–100.0%` `Rank-1`, `93.3–97.9%` `mAP`, `AUC 0.956–0.985`) and remain strong when mixed with each fold's unseen SOPTOM test IDs (`80.0–86.4%` `Rank-1`, `70.2–77.8%` `mAP`, `AUC 0.887–0.919`).

### 5.3 Shortcut & Sanity Checks

| Check | Result | Notes |
| :--- | :---: | :--- |
| Mask-statistics probe (raw `06_final` vs. area-driven adaptive erasing, `18` main ids) | `58.5% → 16.8%` MLP (`56.2% → 16.9%` Lin) | Completed (`v2`, chance `5.6%`); area equalized to `7.75–8.35%` across all `18` ids (Section 3) |
| Grad-CAM inspection on unseen identities | Completed ([`gradcam.py`](../python/reid/gradcam.py), `artifacts/runs/reid_gradcam/`) | Scutes dominate (`clean=51.9–72.1%` vs `tag=0.6–0.9%` on unseen SOPTOM; `45.5–70.4%` vs `4.7–8.0%` on stress-3). See Section 5.3.1 below. |
| Enclosure video smoke test (with Stage-1 `YOLOv8n`) | Completed ([`video_smoke_test.py`](../python/eval/video_smoke_test.py), `artifacts/runs/reid_video_smoke_test/`) | `fold_0` check on `hiv00057`/`hiv00059`: exposure/IR-shift dominates across sun vs shade; `MobileNetV2` gives positive `tortoise_A` margin on clear grass crops (`+0.144..+0.281`), `ResNet18+SupCon` flips to overexposed shelter blob (`+0.235` vs `-0.203`). |

#### 5.3.1 Grad-CAM Attribution Summary (5-Fold `best.pt` + Zero-Shot `fold_0` Reference)

Generated via [`python/reid/gradcam.py`](../python/reid/gradcam.py) using opposite-session prototype cosine similarity (`pos`: `cos(e_q, c_pos)`) and hardest-negative margin (`margin`: `cos(e_q, c_pos) - cos(e_q, c_neg*)`). Outputs (JSON summary, per-image CSV, and `fold_0` PNG montages) are saved in `artifacts/runs/reid_gradcam/`.

| Run | Subset (`n` evals) | Proto Acc | Clean Energy | Tag Energy | BG Energy | `clean` Dens (tag imgs) | `tag` Dens (tag imgs) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2 + Triplet` | `unseen` (`906`) | `79.4%` | **`72.1%`** | `0.9%` | `27.1%` | **`1.78`** | `1.54` |
| `MobileNetV2 + SupCon` | `unseen` (`906`) | `80.2%` | **`65.4%`** | `0.8%` | `33.8%` | **`1.61`** | `1.42` |
| `ResNet18 + Triplet` | `unseen` (`906`) | `82.9%` | **`52.3%`** | `0.6%` | `46.7%` | **`1.27`** | `1.18` |
| `ResNet18 + SupCon` | `unseen` (`906`) | `85.1%` | **`51.9%`** | `0.6%` | `47.4%` | **`1.28`** | `1.15` |
| `MobileNetV2 + Triplet` | `stress` (`355`) | `84.5%` | **`70.4%`** | `8.0%` | `21.6%` | **`1.90`** | `1.74` |
| `MobileNetV2 + SupCon` | `stress` (`355`) | `85.1%` | **`66.1%`** | `7.3%` | `26.6%` | **`1.78`** | `1.60` |
| `ResNet18 + SupCon` | `stress` (`355`) | `83.9%` | **`50.0%`** | `5.6%` | `44.1%` | **`1.32`** | `1.22` |
| `ResNet18 + Triplet` | `stress` (`355`) | `80.3%` | **`45.5%`** | `4.7%` | `46.6%` | **`1.20`** | `1.03` |
| `MobileNetV2` (zero-shot) | `unseen` (`181`) | `26.0%` | `82.2%` | `0.3%` | `17.5%` | `2.17` | `1.22` |
| `ResNet18` (zero-shot) | `unseen` (`181`) | `29.3%` | `44.0%` | `0.3%` | `55.7%` | `1.17` | `1.30` |

* **Scute reliance confirmed on unseen SOPTOM & stress-3:** Across all four trained runs, **mean activation density on clean carapace pixels exceeds neutral tag-box density** on both unseen SOPTOM (`tag_only`) and the 3 heavy-occlusion stress-test identities. Visual inspection of `fold_0` montages shows peaks centered directly on pigmented scute junctions, with occasional `7×7` upsampling bleed across large contiguous patch edges on `12430413` and `10030413_paint`.
* **Residual multi-dot nuance (`10430413`, `10530413`, `11330413`, `12330413`):** Tag energy remains small (`1.4–2.4%` vs `55.4–74.7%` clean carapace energy), but on these 4 multi-dot IDs whose marks sit centrally on the carapace, `tag_density` slightly exceeds `clean_density` on `MobileNetV2+Triplet` (`1.92` vs `1.74`), `MobileNetV2+SupCon` (`1.90` vs `1.59`), and `ResNet18+SupCon` (`1.41` vs `1.32`), while staying lower on `ResNet18+Triplet` (`1.22` vs `1.27`). On the other `14` unseen IDs, `tag_density` is well below `clean_density` (`0.79–1.05` vs `1.27–1.81`).
* **Explanation of the `MobileNetV2` vs. `ResNet18` `tortoise_A` gap:**
  * In frozen zero-shot (`25/25` `tortoise_A` Proto R1 for both), **`ResNet18` already placed `82.7%` of its `tortoise_A` Grad-CAM energy outside the carapace core** (`border=57.1% + pad=25.6%`, `grass_density=1.18`, visually peaking on grass, fence, and corners) vs. `26.6%` (`border=24.8% + pad=1.8%`, `grass_density=0.81`) for `MobileNetV2`.
  * After fine-tuning with enclosure background randomization, `ResNet18` pulls attention onto the shell but retains stronger border/padding sensitivity (`bg=46.7–47.4%` on SOPTOM; `border+pad=67.4–70.6%` on `tortoise_A` vs `55.3–59.6%` for `MobileNetV2`).
  * Simultaneously, its `tortoise_A` prototype confusions (across `125` evals = `5 folds × 25`) scatter broadly across **`10` (`SupCon`: `105/125`) to `13` (`Triplet`: `86/125`) different studio SOPTOM identities** rather than collapsing onto one background class — unlike `MobileNetV2` (`SupCon`: `124/125`; `Triplet`: `114/125`). Thus the `tortoise_A` gap combines **reduced outdoor-vs-studio background shortcutting** (good) with **higher border/edge sensitivity in `ResNet18`'s `layer4` receptive field** (a caution for tight unsegmented crops). Multi-frame outdoor enclosure video evaluation will break the tie between `MobileNetV2` (tighter shell focus, `4.6×` smaller) and `ResNet18+SupCon` (strongest unseen SOPTOM metrics).

---

## 6. Reproducible Commands

Run from the repository root (`pyxis-arachniodes/`) with `.venv` active (or `.venv/bin/python`):

```bash
# Mask-statistics shortcut audit (18 main identities; add --include-excluded for all 21)
python -m python.reid.shortcut_audit --config configs/reid.yaml --passes 10 --out-dir artifacts/runs/reid_shortcut_audit_v2

# Zero-shot baselines (all 22 identities: 21 SOPTOM + tortoise_A)
python -m python.reid.eval --zeroshot --backbone mobilenet_v2 --out-dir artifacts/runs/reid_zeroshot
python -m python.reid.eval --zeroshot --backbone resnet18 --out-dir artifacts/runs/reid_zeroshot

# Train 5-fold open-set baseline (default: MobileNetV2 + Triplet)
python -m python.reid.train --config configs/reid.yaml --all-folds

# Variants
python -m python.reid.train --config configs/reid.yaml --all-folds --backbone resnet18 --run-name reid_resnet18_triplet_baseline
python -m python.reid.train --config configs/reid.yaml --all-folds --loss supcon --run-name reid_mobilenetv2_supcon_baseline
python -m python.reid.train --config configs/reid.yaml --all-folds --backbone resnet18 --loss supcon --run-name reid_resnet18_supcon_baseline

# Final check of a trained fold checkpoint (unseen SOPTOM test IDs + held-out tortoise_A)
python -m python.reid.eval --checkpoint artifacts/runs/reid_mobilenetv2_triplet_baseline/fold_0/best.pt --out-dir artifacts/runs/reid_eval_check
```

---

## 7. Next Steps

1. ~~Run the 5-fold `MobileNetV2` + `Triplet` baseline on the `18` main SOPTOM identities and fill in Sections 5.1–5.2 (plus `ResNet18` and `SupCon` comparisons).~~ *(Completed; see [`reid-baseline-protocol.md`](reid-baseline-protocol.md).)*
2. ~~Run the Grad-CAM check (Section 5.3) on unseen SOPTOM identities, `tortoise_A`, and the heavy-occlusion stress-test IDs to verify scute-pattern reliance rather than neutral-box count or background cues (and explain the `MobileNetV2` vs. `ResNet18` `tortoise_A` gap).~~ *(Completed; see Section 5.3.1 and `artifacts/runs/reid_gradcam/`.)*
3. Optional upper-bound reference: add `DINOv2-Small` zero-shot evaluation in `eval.py`.
4. Select the best model, implement `python/reid/export.py` (static ONNX `[1, 3, 224, 224]`), build `artifacts/gallery/`, and integrate with Stage-1 `YOLOv8n` + temporal track aggregation.
