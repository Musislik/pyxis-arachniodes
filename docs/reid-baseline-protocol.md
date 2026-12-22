# Stage-2 Carapace Re-ID: 5-Fold Baseline Run Protocol

**Related Docs:** [`reid-baseline-eval.md`](reid-baseline-eval.md) | [`reid-training-plan.md`](reid-training-plan.md) | [`reid-gallery-query-splits.md`](reid-gallery-query-splits.md)  
**Config & Scripts:** [`configs/reid.yaml`](../configs/reid.yaml), [`python/reid/train.py`](../python/reid/train.py), [`python/reid/eval.py`](../python/reid/eval.py)

---

## 1. Run Metadata

* **Date:** `2026-12-21`
* **Branch / Base Commit:** `master` @ `8421962a9a0a1cd68f8c650ced130f89cfc68ebf` (`perf(reid): enable 6 DataLoader workers with persistent_workers`)
* **Working Tree Before Runs:** Clean (no code, config, or `photo/` edits made during execution)
* **Config File:** `configs/reid.yaml` (saved verbatim into each run directory as `config.yaml`)
* **Verified Dataset Counts:**
  * `photo/re-id_work/06_final/images/`: `21` identities / `977` images total
    * Main 5-fold CV set: `18` identities / `906` images
    * Excluded heavy-occlusion stress test: `3` identities / `71` images (`10030413_paint`: `17`, `10130413_paint`: `19`, `12430413`: `35`)
  * `photo/gallery/tortoise_A/selected/`: `1` identity / `25` images (strictly held out for `eval.py`)
  * `photo/re-id_work/05_bg_pool/`: `95` deduplicated background patches (`photo/` untouched)
* **Execution Order:** Sequential on a single GPU (no concurrent training jobs).

---

## 2. Environment & Hardware

| Component | Value |
| :--- | :--- |
| **OS / Kernel** | Fedora Linux 45 (KDE Plasma Desktop Edition), kernel `7.3.4-300.fc45.x86_64` |
| **CPU** | Intel(R) Core(TM) i5-8400 CPU @ 2.80GHz |
| **RAM** | `15 GiB` (`27 GiB` swap) |
| **GPU / Driver** | NVIDIA GeForce GTX 1060 6GB (`6144 MiB`, `sm_61`), driver `580.196.07` |
| **Python / CUDA** | Python `3.12.16` (`.venv`), CUDA runtime `12.4` |
| **Packages** | `torch 2.6.0+cu124`, `torchvision 0.21.0+cu124`, `opencv 5.1.0`, `numpy 2.5.5`, `pyyaml 6.0.4` |
| **Precision / Workers** | FP32 (`amp: false`), `num_workers: 6` (`persistent_workers=True`), `cache_max_side: 512` |
| **Pretrained Weights** | Cached locally in `~/.cache/torch/hub/checkpoints/` (`mobilenet_v2-7ebf99e0.pth`, `resnet18-f37072fd.pth`) |

---

## 3. Exact Commands Executed

Run from `/home/musislik/Projekty/pyxis-arachniodes`:

### 3.1 Training (4 × 5-Fold Runs)

```bash
# 1. Main baseline: MobileNetV2 + Triplet (margin=0.3)
/usr/bin/time -p .venv/bin/python -m python.reid.train --config configs/reid.yaml --all-folds

# 2. Backbone comparison: ResNet18 + Triplet
/usr/bin/time -p .venv/bin/python -m python.reid.train --config configs/reid.yaml --all-folds --backbone resnet18 --run-name reid_resnet18_triplet_baseline

# 3. Loss comparison: MobileNetV2 + SupCon (temperature=0.07)
/usr/bin/time -p .venv/bin/python -m python.reid.train --config configs/reid.yaml --all-folds --loss supcon --run-name reid_mobilenetv2_supcon_baseline

# 4. Loss + backbone comparison: ResNet18 + SupCon
/usr/bin/time -p .venv/bin/python -m python.reid.train --config configs/reid.yaml --all-folds --backbone resnet18 --loss supcon --run-name reid_resnet18_supcon_baseline
```

### 3.2 Standard Evaluation (`eval.py`: Unseen SOPTOM Test IDs + Held-Out `tortoise_A`)

Executed for each `<run_name>` in `reid_mobilenetv2_triplet_baseline`, `reid_resnet18_triplet_baseline`, `reid_mobilenetv2_supcon_baseline`, `reid_resnet18_supcon_baseline`:

```bash
for f in 0 1 2 3 4; do
  .venv/bin/python -m python.reid.eval \
    --checkpoint artifacts/runs/<run_name>/fold_${f}/best.pt \
    --out-dir artifacts/runs/<run_name>/eval_with_turtle_a \
    --tag fold_${f}_best
done
```

### 3.3 Heavy-Occlusion Stress-Test Evaluation (`10030413_paint`, `10130413_paint`, `12430413`)

Because `python/reid/eval.py` does not yet expose an `--only-ids` flag, a standalone helper script (`eval_stress_test.py`) was run from the conversation scratch directory for each `<run_name>`, leaving the repository working tree clean. Core logic calling `evaluate_bidirectional`:

```python
import torch
from python.reid.eval import evaluate_bidirectional
from python.reid.model import TortoiseReIDNet
from python.reid.splits import load_soptom_records, parse_session_splits_md

STRESS_IDS = ["10030413_paint", "10130413_paint", "12430413"]
soptom = load_soptom_records(REPO_ROOT / "photo/re-id_work/06_final")
split_rules = parse_session_splits_md(REPO_ROOT / "docs/reid-gallery-query-splits.md")

ckpt = torch.load(str(fold_dir / "best.pt"), map_location="cpu", weights_only=False)
model = TortoiseReIDNet(
    backbone_name=ckpt["backbone"],
    embedding_dim=int(ckpt.get("embedding_dim", 128)),
    pretrained=False,
)
model.load_state_dict(ckpt["model_state_dict"])
model.to(device).eval()

# Primary stress test: 3 heavy-occlusion IDs only
res_stress = evaluate_bidirectional(
    model=model,
    eval_records={i: soptom[i] for i in STRESS_IDS},
    split_rules=split_rules,
    device=device,
    img_size=int(ckpt.get("img_size", 224)),
    batch_size=32,
)
# Diagnostic check: fold's unseen SOPTOM test IDs + 3 heavy-occlusion IDs (6-7 IDs)
combined_ids = sorted(set(ckpt["test_ids"]) | set(STRESS_IDS))
res_combined = evaluate_bidirectional(
    model=model,
    eval_records={i: soptom[i] for i in combined_ids},
    split_rules=split_rules,
    device=device,
    img_size=int(ckpt.get("img_size", 224)),
    batch_size=32,
)
```

Command executed per run:

```bash
.venv/bin/python /home/ivetka/.gemini/antigravity/brain/4385ac67-1387-4d72-912a-04b299663869/scratch/eval_stress_test.py --run-dir artifacts/runs/<run_name>
```

---

## 4. Runtimes & Output Paths

Each run directory contains `config.yaml`, `cv_summary.json`, `stress_test_eval.json`, `eval_with_turtle_a/fold_{0..4}_best_{eval.json,per_identity.csv}`, and `fold_{0..4}/{best.pt,last.pt,metrics.csv,eval_summary.json}`.

| Run Name | Train Wall Time | Avg Train Time / Ep | `eval.py` / Stress Time | Best Epochs (`fold 0..4`) | `best.pt` Size | Output Directory |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `reid_mobilenetv2_triplet_baseline` | `1h 11m 33s` (`4292.74 s`) | `6.79 s` | `1m 45s` / `2m 14s` | `[65, 80, 65, 65, 60]` | `9.4 MiB` | `artifacts/runs/reid_mobilenetv2_triplet_baseline/` |
| `reid_resnet18_triplet_baseline` | `1h 00m 40s` (`3640.01 s`) | `5.14 s` | `1m 37s` / `2m 12s` | `[35, 55, 30, 20, 25]` | `43 MiB` | `artifacts/runs/reid_resnet18_triplet_baseline/` |
| `reid_mobilenetv2_supcon_baseline` | `1h 11m 46s` (`4306.20 s`) | `6.80 s` | `1m 36s` / `2m 13s` | `[40, 30, 60, 80, 55]` | `9.4 MiB` | `artifacts/runs/reid_mobilenetv2_supcon_baseline/` |
| `reid_resnet18_supcon_baseline` | `1h 00m 48s` (`3648.36 s`) | `5.17 s` | `1m 36s` / `2m 12s` | `[55, 70, 60, 75, 80]` | `43 MiB` | `artifacts/runs/reid_resnet18_supcon_baseline/` |

*Note: Per-fold validation (`evaluate_bidirectional`, invoked `17` times per fold at epochs `1, 5, 10, ..., 80`) reads full-resolution images from disk with `num_workers=0`, adding ~`316 s` (~`5.3 min`) per fold on top of the training loop itself (total `~1,580 s` per 5-fold run across all four variants).*

Total GPU runtime across all 4 training runs: `4h 24m 47s` (`15,887.31 s`), plus `~15 min` for `eval.py` and stress-test evaluations.

---

## 5. Detailed Variant & Cross-Domain Breakdowns

*(The main baseline `MobileNetV2 + Triplet` per-fold table is recorded in [`reid-baseline-eval.md` Section 5.1](reid-baseline-eval.md#51-5-fold-open-set-cv--mobilenetv2--triplet-margin03).)*

### 5.1 `ResNet18` + `Triplet` (`reid_resnet18_triplet_baseline`)

| Fold | Best Epoch | Rank-1 | Rank-5 | mAP | Proto R1 | Intra | Inter | Sep | Pair AUC | `tortoise_A` R1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `35` | `97.2%` | `98.8%` | `93.7%` | `98.3%` | `0.384` | `1.007` | `0.623` | `0.971` | `84.0%` |
| `1` | `55` | `88.1%` | `97.9%` | `80.8%` | `91.9%` | `0.317` | `0.752` | `0.435` | `0.897` | `76.6%` |
| `2` | `30` | `84.2%` | `93.3%` | `78.5%` | `81.5%` | `0.428` | `0.966` | `0.538` | `0.925` | `72.4%` |
| `3` | `20` | `94.4%` | `97.5%` | `86.3%` | `92.7%` | `0.242` | `0.557` | `0.315` | `0.901` | `100.0%` |
| `4` | `25` | `80.2%` | `90.1%` | `78.2%` | `83.6%` | `0.370` | `0.868` | `0.498` | `0.896` | `72.1%` |
| **Mean ± Std** | — | **`88.8% ± 6.3%`** | **`95.5% ± 3.3%`** | **`83.5% ± 5.8%`** | **`89.6% ± 6.2%`** | **`0.348 ± 0.064`** | **`0.830 ± 0.162`** | **`0.482 ± 0.103`** | **`0.918 ± 0.028`** | **`81.0% ± 10.4%`** |

### 5.2 `MobileNetV2` + `SupCon` (`reid_mobilenetv2_supcon_baseline`)

| Fold | Best Epoch | Rank-1 | Rank-5 | mAP | Proto R1 | Intra | Inter | Sep | Pair AUC | `tortoise_A` R1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `40` | `80.3%` | `95.4%` | `76.2%` | `89.5%` | `0.512` | `0.803` | `0.290` | `0.874` | `100.0%` |
| `1` | `30` | `87.2%` | `98.1%` | `75.0%` | `93.3%` | `0.525` | `0.782` | `0.256` | `0.879` | `91.7%` |
| `2` | `60` | `72.9%` | `91.0%` | `68.3%` | `68.7%` | `0.569` | `0.929` | `0.360` | `0.891` | `95.8%` |
| `3` | `80` | `92.7%` | `98.7%` | `79.1%` | `95.2%` | `0.445` | `0.654` | `0.209` | `0.831` | `100.0%` |
| `4` | `55` | `80.7%` | `94.1%` | `76.2%` | `85.4%` | `0.505` | `0.812` | `0.307` | `0.880` | `96.2%` |
| **Mean ± Std** | — | **`82.8% ± 6.7%`** | **`95.5% ± 2.8%`** | **`75.0% ± 3.6%`** | **`86.4% ± 9.5%`** | **`0.511 ± 0.040`** | **`0.796 ± 0.088`** | **`0.285 ± 0.050`** | **`0.871 ± 0.021`** | **`96.7% ± 3.1%`** |

### 5.3 `ResNet18` + `SupCon` (`reid_resnet18_supcon_baseline`)

| Fold | Best Epoch | Rank-1 | Rank-5 | mAP | Proto R1 | Intra | Inter | Sep | Pair AUC | `tortoise_A` R1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `55` | `95.6%` | `97.7%` | `93.4%` | `96.5%` | `0.272` | `0.965` | `0.694` | `0.969` | `95.8%` |
| `1` | `70` | `91.6%` | `96.7%` | `83.7%` | `91.2%` | `0.255` | `0.692` | `0.437` | `0.879` | `76.0%` |
| `2` | `60` | `82.5%` | `90.8%` | `81.7%` | `87.9%` | `0.344` | `1.102` | `0.758` | `0.939` | `84.3%` |
| `3` | `75` | `90.0%` | `95.6%` | `82.4%` | `88.0%` | `0.220` | `0.584` | `0.364` | `0.882` | `100.0%` |
| `4` | `80` | `86.0%` | `94.1%` | `80.5%` | `86.6%` | `0.263` | `0.639` | `0.376` | `0.897` | `64.7%` |
| **Mean ± Std** | — | **`89.1% ± 4.5%`** | **`95.0% ± 2.4%`** | **`84.3% ± 4.6%`** | **`90.0% ± 3.6%`** | **`0.271 ± 0.041`** | **`0.796 ± 0.201`** | **`0.526 ± 0.166`** | **`0.913 ± 0.035`** | **`84.2% ± 12.9%`** |

### 5.4 Held-Out `tortoise_A` Cross-Domain Summary (5-Fold `best.pt`)

| Variant | `tortoise_A` Rank-1 | `tortoise_A` mAP | `tortoise_A` Proto R1 | Mean Intra | Mean Inter |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MobileNetV2 + Triplet (baseline) | `94.5% ± 3.2%` | `73.4% ± 13.2%` | `94.5% ± 3.1%` | `0.569` | `0.990` |
| ResNet18 + Triplet | `81.0% ± 10.4%` | `56.6% ± 19.3%` | `78.7% ± 12.8%` | `0.540` | `0.900` |
| MobileNetV2 + SupCon | `96.7% ± 3.1%` | `84.8% ± 10.3%` | `99.2% ± 1.5%` | `0.523` | `0.982` |
| ResNet18 + SupCon | `84.2% ± 12.9%` | `67.0% ± 19.9%` | `86.6% ± 11.1%` | `0.336` | `0.875` |

### 5.5 Heavy-Occlusion Stress Test (`10030413_paint`, `10130413_paint`, `12430413`)

| Variant | `stress_only` R1 | `stress_only` mAP | `stress_only` Proto R1 | `stress_only` Sep | `stress_only` AUC | `fold+stress` R1 | `fold+stress` mAP | `fold+stress` AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV2 + Triplet (baseline) | `99.8% ± 0.5%` | `97.4% ± 1.3%` | `99.3% ± 0.8%` | `0.613 ± 0.034` | `0.985 ± 0.008` | `81.1% ± 7.3%` | `71.8% ± 7.4%` | `0.899 ± 0.022` |
| ResNet18 + Triplet | `98.0% ± 1.6%` | `96.6% ± 2.0%` | `99.1% ± 1.3%` | `0.651 ± 0.033` | `0.982 ± 0.011` | `84.7% ± 7.5%` | `76.0% ± 8.4%` | `0.918 ± 0.023` |
| MobileNetV2 + SupCon | `100.0% ± 0.0%` | `97.9% ± 0.7%` | `100.0% ± 0.0%` | `0.475 ± 0.052` | `0.981 ± 0.008` | `80.0% ± 8.0%` | `70.2% ± 7.1%` | `0.887 ± 0.016` |
| ResNet18 + SupCon | `98.3% ± 1.2%` | `93.3% ± 1.3%` | `99.2% ± 1.1%` | `0.674 ± 0.096` | `0.956 ± 0.018` | `86.4% ± 5.5%` | `77.8% ± 6.0%` | `0.919 ± 0.029` |

**Per-ID `stress_only` Mean (Rank-1 / mAP across 5 folds):**

| Variant | `10030413_paint` (`17`) | `10130413_paint` (`19`) | `12430413` (`35`) |
| :--- | :---: | :---: | :---: |
| MobileNetV2 + Triplet (baseline) | `100.0%` / `96.6%` | `99.0%` / `97.3%` | `100.0%` / `98.3%` |
| ResNet18 + Triplet | `100.0%` / `99.6%` | `94.4%` / `92.6%` | `99.6%` / `97.7%` |
| MobileNetV2 + SupCon | `100.0%` / `99.9%` | `100.0%` / `97.1%` | `100.0%` / `97.6%` |
| ResNet18 + SupCon | `98.8%` / `96.7%` | `95.0%` / `85.6%` | `99.6%` / `96.3%` |

---

## 6. Issues & Observations

* **Execution stability:** All 4 training runs, all 20 `eval.py` evaluations, and all 4 stress-test evaluations exited with code `0`. No CUDA OOM, no `NaN`/`Inf` loss or metric values, and no DataLoader worker crashes or deadlocks occurred.
* **Convergence behavior:**
  * `ResNet18` + `Triplet` converged fastest and drove training loss very low (`0.0037–0.0100` by epoch `80`), peaking early at epochs `20–55` with mild validation fluctuation afterwards — `best.pt` selection cleanly captures the peak.
  * `ResNet18` + `SupCon` converged more smoothly (`loss 1.25–1.32` by epoch `80`), reaching best checkpoints at epochs `55–80` with the lowest fold-to-fold variance (`±4.5%` R1, `±4.6%` mAP, `±3.6%` Proto R1).
  * `MobileNetV2` + `Triplet` and `MobileNetV2` + `SupCon` showed steady convergence across epochs `30–80`.
* **Runtime bottleneck observation:** Approximately `37–44%` of total training wall time (`~5.3 min/fold`) was spent inside periodic `evaluate_bidirectional` reading uncached images from disk (`num_workers=0`). Caching eval images in RAM or reducing `eval_every` frequency would speed up future experiments without changing results.
* **Missing CLI flag:** `python/reid/eval.py` currently has no `--only-ids` option; stress-test evaluation therefore called `evaluate_bidirectional` directly from a scratch script.

---

## 7. Takeaways & Next Steps

* **Best unseen SOPTOM Re-ID:** `ResNet18` + `SupCon` (`89.1% ± 4.5%` R1, `84.3% ± 4.6%` mAP, `90.0% ± 3.6%` Proto R1, `Sep 0.526 ± 0.166`, `AUC 0.913 ± 0.035`), closely followed by `ResNet18` + `Triplet` (`88.8% ± 6.3%` R1, `83.5% ± 5.8%` mAP, `AUC 0.918 ± 0.028`).
* **Deployment & cross-domain trade-off:** `MobileNetV2` checkpoints are `~4.6×` smaller (`9.4 MiB` vs. `43 MiB` for `ResNet18`, relevant for Verdin NPU memory/latency budgets) and scored higher on `tortoise_A` (`94.5–96.7%` R1 vs. `81.0–84.2%`). However, high `tortoise_A` zero-shot accuracy (`95.8–96.2%`) was previously driven by the grass-vs-black background gap, so the drop on `ResNet18` must be diagnosed before picking the winner.
* **Immediate next step — Grad-CAM inspection:** Visualize attention maps for both `MobileNetV2` and `ResNet18` (`SupCon` and `Triplet`) on unseen SOPTOM identities, `tortoise_A`, and the 3 heavy-occlusion stress-test IDs to confirm reliance on carapace scute pigmentation rather than neutral-fill box counts or outdoor background cues.
* **Subsequent steps:** Optional `DINOv2-Small` zero-shot upper-bound reference, optional unmasked (`02_dedup`) shortcut ablation, final model selection, static ONNX export (`python/reid/export.py`), gallery build (`artifacts/gallery/`), and Stage-1 `YOLOv8n` + Stage-2 temporal track-level video smoke test.

---

## 8. Raw Run Outputs (Verbatim Console Logs)

### MobileNetV2 + Triplet (baseline) (`reid_mobilenetv2_triplet_baseline`)

<details><summary>Training log (<code>python.reid.train</code> + <code>/usr/bin/time -p</code>)</summary>

```text
Loaded 18 main SOPTOM identities (excluded stress-test ids: ['10030413_paint', '10130413_paint', '12430413']), 95 bg patches (enclosure gallery held out for final eval.py).

--- Fold 0: train=14 ids (725 imgs), val=4 unseen SOPTOM ids ---
  Test IDs: ['10330413', '10930413', '11030413', '11830413']
  Ep   1/80 | loss=0.6700 | R1= 53.2% mAP= 46.1% ProtoR1= 54.0% Sep=0.072 AUC=0.639 (5.4s) *BEST*
  Ep   5/80 | loss=0.5938 | R1= 55.8% mAP= 49.8% ProtoR1= 60.2% Sep=0.114 AUC=0.697 (4.0s) *BEST*
  Ep  10/80 | loss=0.5707 | R1= 64.6% mAP= 54.2% ProtoR1= 68.2% Sep=0.114 AUC=0.712 (6.9s) *BEST*
  Ep  15/80 | loss=0.4998 | R1= 70.8% mAP= 60.1% ProtoR1= 71.5% Sep=0.141 AUC=0.746 (6.9s) *BEST*
  Ep  20/80 | loss=0.4459 | R1= 86.3% mAP= 76.8% ProtoR1= 92.8% Sep=0.264 AUC=0.876 (6.7s) *BEST*
  Ep  25/80 | loss=0.3471 | R1= 77.5% mAP= 73.1% ProtoR1= 86.3% Sep=0.281 AUC=0.852 (7.1s)
  Ep  30/80 | loss=0.2389 | R1= 86.3% mAP= 79.7% ProtoR1= 88.8% Sep=0.342 AUC=0.902 (6.8s) *BEST*
  Ep  35/80 | loss=0.1978 | R1= 86.4% mAP= 80.8% ProtoR1= 92.2% Sep=0.372 AUC=0.902 (6.8s) *BEST*
  Ep  40/80 | loss=0.1082 | R1= 82.7% mAP= 77.8% ProtoR1= 89.6% Sep=0.345 AUC=0.884 (6.9s)
  Ep  45/80 | loss=0.0957 | R1= 75.9% mAP= 76.0% ProtoR1= 89.3% Sep=0.359 AUC=0.873 (6.9s)
  Ep  50/80 | loss=0.0654 | R1= 76.0% mAP= 76.6% ProtoR1= 90.0% Sep=0.379 AUC=0.884 (7.6s)
  Ep  55/80 | loss=0.0794 | R1= 74.5% mAP= 77.4% ProtoR1= 89.9% Sep=0.376 AUC=0.884 (7.0s)
  Ep  60/80 | loss=0.0609 | R1= 80.4% mAP= 80.8% ProtoR1= 91.7% Sep=0.404 AUC=0.910 (7.1s) *BEST*
  Ep  65/80 | loss=0.0626 | R1= 80.0% mAP= 80.9% ProtoR1= 91.7% Sep=0.410 AUC=0.910 (7.1s) *BEST*
  Ep  70/80 | loss=0.0607 | R1= 79.4% mAP= 79.2% ProtoR1= 92.2% Sep=0.390 AUC=0.901 (6.9s)
  Ep  75/80 | loss=0.0615 | R1= 80.4% mAP= 80.7% ProtoR1= 92.2% Sep=0.399 AUC=0.909 (6.8s)
  Ep  80/80 | loss=0.0510 | R1= 75.4% mAP= 79.4% ProtoR1= 91.1% Sep=0.400 AUC=0.906 (6.9s)

--- Fold 1: train=14 ids (704 imgs), val=4 unseen SOPTOM ids ---
  Test IDs: ['10230413', '11530413', '11730413', '12230413']
  Ep   1/80 | loss=0.6948 | R1= 50.4% mAP= 43.3% ProtoR1= 55.0% Sep=0.052 AUC=0.598 (4.4s) *BEST*
  Ep   5/80 | loss=0.6202 | R1= 55.9% mAP= 47.3% ProtoR1= 65.9% Sep=0.067 AUC=0.637 (4.1s) *BEST*
  Ep  10/80 | loss=0.5832 | R1= 63.3% mAP= 51.1% ProtoR1= 66.7% Sep=0.085 AUC=0.666 (6.8s) *BEST*
  Ep  15/80 | loss=0.5234 | R1= 73.3% mAP= 61.1% ProtoR1= 81.9% Sep=0.148 AUC=0.770 (6.8s) *BEST*
  Ep  20/80 | loss=0.4501 | R1= 72.1% mAP= 62.2% ProtoR1= 78.5% Sep=0.169 AUC=0.787 (6.6s) *BEST*
  Ep  25/80 | loss=0.3798 | R1= 81.5% mAP= 67.6% ProtoR1= 86.0% Sep=0.219 AUC=0.808 (6.7s) *BEST*
  Ep  30/80 | loss=0.3027 | R1= 81.1% mAP= 69.8% ProtoR1= 87.0% Sep=0.252 AUC=0.847 (7.1s) *BEST*
  Ep  35/80 | loss=0.2073 | R1= 81.7% mAP= 68.9% ProtoR1= 79.7% Sep=0.238 AUC=0.815 (6.9s)
  Ep  40/80 | loss=0.1745 | R1= 83.7% mAP= 73.4% ProtoR1= 89.9% Sep=0.286 AUC=0.854 (6.9s) *BEST*
  Ep  45/80 | loss=0.1106 | R1= 81.5% mAP= 70.8% ProtoR1= 86.4% Sep=0.315 AUC=0.827 (6.9s)
  Ep  50/80 | loss=0.0967 | R1= 87.2% mAP= 73.7% ProtoR1= 88.5% Sep=0.304 AUC=0.849 (6.9s) *BEST*
  Ep  55/80 | loss=0.0844 | R1= 83.9% mAP= 74.1% ProtoR1= 87.8% Sep=0.324 AUC=0.853 (6.8s) *BEST*
  Ep  60/80 | loss=0.0888 | R1= 83.3% mAP= 73.7% ProtoR1= 88.9% Sep=0.306 AUC=0.849 (6.7s)
  Ep  65/80 | loss=0.0739 | R1= 82.7% mAP= 73.2% ProtoR1= 88.9% Sep=0.300 AUC=0.842 (7.1s)
  Ep  70/80 | loss=0.0564 | R1= 83.1% mAP= 74.2% ProtoR1= 87.8% Sep=0.284 AUC=0.850 (7.3s) *BEST*
  Ep  75/80 | loss=0.0645 | R1= 86.0% mAP= 74.6% ProtoR1= 90.1% Sep=0.323 AUC=0.859 (7.2s) *BEST*
  Ep  80/80 | loss=0.0560 | R1= 83.1% mAP= 74.6% ProtoR1= 88.9% Sep=0.308 AUC=0.857 (7.1s) *BEST*

--- Fold 2: train=14 ids (693 imgs), val=4 unseen SOPTOM ids ---
  Test IDs: ['10430413', '10530413', '10630413', '10830413']
  Ep   1/80 | loss=0.6696 | R1= 30.8% mAP= 38.3% ProtoR1= 34.0% Sep=0.065 AUC=0.621 (4.8s) *BEST*
  Ep   5/80 | loss=0.6153 | R1= 37.3% mAP= 39.6% ProtoR1= 37.1% Sep=0.076 AUC=0.637 (4.2s) *BEST*
  Ep  10/80 | loss=0.5632 | R1= 41.3% mAP= 44.3% ProtoR1= 43.1% Sep=0.112 AUC=0.692 (6.9s) *BEST*
  Ep  15/80 | loss=0.4991 | R1= 60.4% mAP= 50.0% ProtoR1= 57.8% Sep=0.132 AUC=0.727 (7.0s) *BEST*
  Ep  20/80 | loss=0.4323 | R1= 63.3% mAP= 57.1% ProtoR1= 62.3% Sep=0.193 AUC=0.790 (7.0s) *BEST*
  Ep  25/80 | loss=0.3478 | R1= 56.2% mAP= 58.4% ProtoR1= 57.6% Sep=0.268 AUC=0.826 (7.1s) *BEST*
  Ep  30/80 | loss=0.2546 | R1= 63.2% mAP= 63.6% ProtoR1= 61.9% Sep=0.350 AUC=0.868 (6.9s) *BEST*
  Ep  35/80 | loss=0.1605 | R1= 67.6% mAP= 61.7% ProtoR1= 60.2% Sep=0.333 AUC=0.825 (7.0s)
  Ep  40/80 | loss=0.1187 | R1= 69.4% mAP= 66.0% ProtoR1= 67.0% Sep=0.417 AUC=0.882 (7.8s) *BEST*
  Ep  45/80 | loss=0.0932 | R1= 69.9% mAP= 65.8% ProtoR1= 64.2% Sep=0.371 AUC=0.859 (7.1s)
  Ep  50/80 | loss=0.0912 | R1= 70.6% mAP= 67.3% ProtoR1= 68.4% Sep=0.376 AUC=0.874 (7.1s) *BEST*
  Ep  55/80 | loss=0.0724 | R1= 75.3% mAP= 66.6% ProtoR1= 70.6% Sep=0.381 AUC=0.872 (7.1s)
  Ep  60/80 | loss=0.0717 | R1= 73.6% mAP= 68.8% ProtoR1= 69.4% Sep=0.410 AUC=0.888 (7.5s) *BEST*
  Ep  65/80 | loss=0.0716 | R1= 71.7% mAP= 68.9% ProtoR1= 71.0% Sep=0.401 AUC=0.889 (7.3s) *BEST*
  Ep  70/80 | loss=0.0583 | R1= 71.4% mAP= 67.1% ProtoR1= 65.7% Sep=0.385 AUC=0.875 (6.8s)
  Ep  75/80 | loss=0.0624 | R1= 67.5% mAP= 66.3% ProtoR1= 63.0% Sep=0.403 AUC=0.876 (7.4s)
  Ep  80/80 | loss=0.0674 | R1= 69.3% mAP= 66.5% ProtoR1= 65.2% Sep=0.386 AUC=0.875 (6.8s)

--- Fold 3: train=15 ids (766 imgs), val=3 unseen SOPTOM ids ---
  Test IDs: ['11130413', '11330413', '11930413']
  Ep   1/80 | loss=0.7001 | R1= 73.3% mAP= 60.5% ProtoR1= 77.7% Sep=0.100 AUC=0.696 (4.7s) *BEST*
  Ep   5/80 | loss=0.6216 | R1= 72.2% mAP= 59.1% ProtoR1= 72.6% Sep=0.099 AUC=0.693 (4.5s)
  Ep  10/80 | loss=0.5759 | R1= 78.1% mAP= 63.5% ProtoR1= 92.0% Sep=0.119 AUC=0.735 (7.3s) *BEST*
  Ep  15/80 | loss=0.5316 | R1= 89.5% mAP= 74.9% ProtoR1= 95.8% Sep=0.178 AUC=0.818 (6.9s) *BEST*
  Ep  20/80 | loss=0.4882 | R1= 91.0% mAP= 73.5% ProtoR1= 92.7% Sep=0.165 AUC=0.790 (7.0s)
  Ep  25/80 | loss=0.4183 | R1= 86.9% mAP= 75.5% ProtoR1= 92.5% Sep=0.186 AUC=0.800 (6.9s) *BEST*
  Ep  30/80 | loss=0.3249 | R1= 90.8% mAP= 76.7% ProtoR1= 92.7% Sep=0.223 AUC=0.801 (7.4s) *BEST*
  Ep  35/80 | loss=0.2756 | R1= 89.6% mAP= 75.0% ProtoR1= 90.4% Sep=0.217 AUC=0.798 (6.9s)
  Ep  40/80 | loss=0.2298 | R1= 89.6% mAP= 72.9% ProtoR1= 89.8% Sep=0.253 AUC=0.784 (7.1s)
  Ep  45/80 | loss=0.1670 | R1= 89.8% mAP= 72.8% ProtoR1= 88.1% Sep=0.253 AUC=0.787 (6.9s)
  Ep  50/80 | loss=0.1236 | R1= 90.8% mAP= 74.2% ProtoR1= 90.5% Sep=0.274 AUC=0.804 (6.7s)
  Ep  55/80 | loss=0.1236 | R1= 90.0% mAP= 75.0% ProtoR1= 88.1% Sep=0.263 AUC=0.806 (6.7s)
  Ep  60/80 | loss=0.0942 | R1= 90.7% mAP= 76.6% ProtoR1= 92.0% Sep=0.289 AUC=0.813 (6.7s)
  Ep  65/80 | loss=0.0901 | R1= 89.8% mAP= 77.1% ProtoR1= 88.8% Sep=0.291 AUC=0.823 (6.8s) *BEST*
  Ep  70/80 | loss=0.1063 | R1= 90.7% mAP= 76.1% ProtoR1= 88.9% Sep=0.282 AUC=0.813 (6.7s)
  Ep  75/80 | loss=0.0885 | R1= 89.6% mAP= 76.6% ProtoR1= 90.8% Sep=0.273 AUC=0.820 (7.0s)
  Ep  80/80 | loss=0.0963 | R1= 89.2% mAP= 76.3% ProtoR1= 89.6% Sep=0.279 AUC=0.817 (7.1s)

--- Fold 4: train=15 ids (736 imgs), val=3 unseen SOPTOM ids ---
  Test IDs: ['10730413', '12130413', '12330413']
  Ep   1/80 | loss=0.6798 | R1= 40.2% mAP= 41.6% ProtoR1= 33.6% Sep=0.017 AUC=0.536 (4.5s) *BEST*
  Ep   5/80 | loss=0.6122 | R1= 43.8% mAP= 44.4% ProtoR1= 41.9% Sep=0.035 AUC=0.570 (4.2s) *BEST*
  Ep  10/80 | loss=0.5527 | R1= 59.9% mAP= 51.5% ProtoR1= 58.9% Sep=0.063 AUC=0.627 (6.8s) *BEST*
  Ep  15/80 | loss=0.5028 | R1= 64.7% mAP= 56.3% ProtoR1= 63.0% Sep=0.091 AUC=0.684 (6.9s) *BEST*
  Ep  20/80 | loss=0.4222 | R1= 73.6% mAP= 66.3% ProtoR1= 71.8% Sep=0.182 AUC=0.785 (7.0s) *BEST*
  Ep  25/80 | loss=0.3390 | R1= 76.6% mAP= 70.6% ProtoR1= 78.4% Sep=0.242 AUC=0.814 (6.8s) *BEST*
  Ep  30/80 | loss=0.2656 | R1= 79.6% mAP= 76.1% ProtoR1= 83.6% Sep=0.329 AUC=0.868 (6.9s) *BEST*
  Ep  35/80 | loss=0.1749 | R1= 79.5% mAP= 77.5% ProtoR1= 84.9% Sep=0.372 AUC=0.873 (6.8s) *BEST*
  Ep  40/80 | loss=0.1669 | R1= 80.8% mAP= 78.3% ProtoR1= 84.7% Sep=0.382 AUC=0.884 (6.7s) *BEST*
  Ep  45/80 | loss=0.1102 | R1= 81.9% mAP= 79.0% ProtoR1= 85.9% Sep=0.376 AUC=0.892 (6.7s) *BEST*
  Ep  50/80 | loss=0.0959 | R1= 83.7% mAP= 81.1% ProtoR1= 87.1% Sep=0.418 AUC=0.891 (7.1s) *BEST*
  Ep  55/80 | loss=0.0689 | R1= 83.7% mAP= 81.6% ProtoR1= 87.2% Sep=0.433 AUC=0.904 (7.4s) *BEST*
  Ep  60/80 | loss=0.0845 | R1= 86.5% mAP= 81.7% ProtoR1= 88.3% Sep=0.437 AUC=0.909 (6.8s) *BEST*
  Ep  65/80 | loss=0.0742 | R1= 83.6% mAP= 79.9% ProtoR1= 86.6% Sep=0.438 AUC=0.897 (7.1s)
  Ep  70/80 | loss=0.0746 | R1= 84.3% mAP= 79.9% ProtoR1= 87.2% Sep=0.432 AUC=0.892 (6.8s)
  Ep  75/80 | loss=0.0697 | R1= 83.7% mAP= 78.9% ProtoR1= 86.6% Sep=0.415 AUC=0.874 (7.0s)
  Ep  80/80 | loss=0.0608 | R1= 82.5% mAP= 79.9% ProtoR1= 88.3% Sep=0.443 AUC=0.905 (7.2s)

=== 5-Fold Open-Set CV Summary (reid_mobilenetv2_triplet_baseline) ===
  Rank-1:  82.2% ±  6.2% | mAP:  76.6% ±  4.7% | Proto R1:  85.7% ±  7.5% | Sep: 0.369 ± 0.059 | AUC: 0.878
real 4292.74
user 10068.58
sys 250.37
```

</details>

<details><summary>Standard evaluation log (<code>python.reid.eval</code>, unseen SOPTOM + <code>tortoise_A</code>)</summary>

```text

=== Bidirectional Re-ID Evaluation: fold_0_best (5 identities) ===
  Avg   | Rank-1:  81.8% | Rank-5:  97.6% | mAP:  78.4% | Proto R1:  91.8% | Intra: 0.507 | Inter: 0.933 | Sep: 0.425 | AUC: 0.917
  1->2  | Rank-1:  88.9% | Rank-5:  98.0% | mAP:  77.7% | Proto R1:  91.9% | G=107 Q=99
  2->1  | Rank-1:  74.8% | Rank-5:  97.2% | mAP:  79.2% | Proto R1:  91.6% | G=99 Q=107
  tortoise_A | Rank-1:  96.2% | mAP:  67.7% | Proto R1:  95.8% | Intra: 0.644 | Inter: 0.991
  Saved report to: artifacts/runs/reid_mobilenetv2_triplet_baseline/eval_with_turtle_a/fold_0_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_1_best (5 identities) ===
  Avg   | Rank-1:  84.2% | Rank-5:  96.1% | mAP:  72.3% | Proto R1:  88.0% | Intra: 0.438 | Inter: 0.784 | Sep: 0.346 | AUC: 0.875
  1->2  | Rank-1:  84.2% | Rank-5:  96.8% | mAP:  71.1% | Proto R1:  87.4% | G=132 Q=95
  2->1  | Rank-1:  84.1% | Rank-5:  95.5% | mAP:  73.6% | Proto R1:  88.6% | G=95 Q=132
  tortoise_A | Rank-1:  92.0% | mAP:  61.4% | Proto R1:  92.3% | Intra: 0.592 | Inter: 0.909
  Saved report to: artifacts/runs/reid_mobilenetv2_triplet_baseline/eval_with_turtle_a/fold_1_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_2_best (5 identities) ===
  Avg   | Rank-1:  72.2% | Rank-5:  89.2% | mAP:  67.5% | Proto R1:  71.1% | Intra: 0.534 | Inter: 0.946 | Sep: 0.413 | AUC: 0.893
  1->2  | Rank-1:  68.2% | Rank-5:  87.6% | mAP:  68.5% | Proto R1:  70.5% | G=109 Q=129
  2->1  | Rank-1:  76.1% | Rank-5:  90.8% | mAP:  66.5% | Proto R1:  71.6% | G=129 Q=109
  tortoise_A | Rank-1:  92.0% | mAP:  69.6% | Proto R1:  92.0% | Intra: 0.536 | Inter: 0.982
  Saved report to: artifacts/runs/reid_mobilenetv2_triplet_baseline/eval_with_turtle_a/fold_2_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_3_best (4 identities) ===
  Avg   | Rank-1:  91.4% | Rank-5:  98.9% | mAP:  80.5% | Proto R1:  90.5% | Intra: 0.455 | Inter: 0.909 | Sep: 0.454 | AUC: 0.879
  1->2  | Rank-1:  90.5% | Rank-5: 100.0% | mAP:  77.9% | Proto R1:  91.9% | G=91 Q=74
  2->1  | Rank-1:  92.3% | Rank-5:  97.8% | mAP:  83.1% | Proto R1:  89.0% | G=74 Q=91
  tortoise_A | Rank-1: 100.0% | mAP:  99.1% | Proto R1: 100.0% | Intra: 0.544 | Inter: 1.219
  Saved report to: artifacts/runs/reid_mobilenetv2_triplet_baseline/eval_with_turtle_a/fold_3_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_4_best (4 identities) ===
  Avg   | Rank-1:  87.2% | Rank-5:  96.4% | mAP:  78.6% | Proto R1:  88.2% | Intra: 0.423 | Inter: 0.851 | Sep: 0.428 | AUC: 0.912
  1->2  | Rank-1:  87.4% | Rank-5:  96.8% | mAP:  80.2% | Proto R1:  89.5% | G=100 Q=95
  2->1  | Rank-1:  87.0% | Rank-5:  96.0% | mAP:  77.1% | Proto R1:  87.0% | G=95 Q=100
  tortoise_A | Rank-1:  92.3% | mAP:  69.1% | Proto R1:  92.3% | Intra: 0.529 | Inter: 0.848
  Saved report to: artifacts/runs/reid_mobilenetv2_triplet_baseline/eval_with_turtle_a/fold_4_best_eval.json
```

</details>

<details><summary>Heavy-occlusion stress-test log (<code>evaluate_bidirectional</code>)</summary>

```text
Loaded stress-test IDs: {'10030413_paint': 17, '10130413_paint': 19, '12430413': 35} (total=71)
  fold_0 (ep 65) | stress_only(3): R1= 98.8% mAP= 95.6% ProtoR1= 98.3% Sep=0.587 AUC=0.972 | fold+stress(7): R1= 84.6% mAP= 80.5% ProtoR1= 91.4% Sep=0.473 AUC=0.940
  fold_1 (ep 80) | stress_only(3): R1=100.0% mAP= 96.9% ProtoR1=100.0% Sep=0.561 AUC=0.981 | fold+stress(7): R1= 81.3% mAP= 67.6% ProtoR1= 81.2% Sep=0.388 AUC=0.880
  fold_2 (ep 65) | stress_only(3): R1=100.0% mAP= 97.6% ProtoR1=100.0% Sep=0.642 AUC=0.989 | fold+stress(7): R1= 70.1% mAP= 62.3% ProtoR1= 70.5% Sep=0.411 AUC=0.881
  fold_3 (ep 65) | stress_only(3): R1=100.0% mAP= 99.6% ProtoR1=100.0% Sep=0.654 AUC=0.997 | fold+stress(6): R1= 92.2% mAP= 80.4% ProtoR1= 91.0% Sep=0.452 AUC=0.902
  fold_4 (ep 60) | stress_only(3): R1=100.0% mAP= 97.3% ProtoR1= 98.3% Sep=0.621 AUC=0.986 | fold+stress(6): R1= 77.5% mAP= 68.2% ProtoR1= 76.9% Sep=0.450 AUC=0.894

=== Heavy-Occlusion Stress Test Summary (reid_mobilenetv2_triplet_baseline) ===
  stress_only (3 IDs)      | R1= 99.8% ±  0.5% | mAP= 97.4% ±  1.3% | ProtoR1= 99.3% ±  0.8% | Sep=0.613 ± 0.034 | AUC=0.985 ± 0.008
    10030413_paint   | R1=100.0% ±  0.0% | mAP= 96.6% ±  2.2% | ProtoR1= 97.8% ±  2.7% | Intra=0.334 | Inter=1.048
    10130413_paint   | R1= 99.0% ±  2.0% | mAP= 97.3% ±  2.0% | ProtoR1=100.0% ±  0.0% | Intra=0.480 | Inter=1.058
    12430413         | R1=100.0% ±  0.0% | mAP= 98.3% ±  1.0% | ProtoR1=100.0% ±  0.0% | Intra=0.455 | Inter=1.047
  fold+stress (6-7 IDs)    | R1= 81.1% ±  7.3% | mAP= 71.8% ±  7.4% | ProtoR1= 82.2% ±  8.1% | Sep=0.435 ± 0.031 | AUC=0.899 ± 0.022
  Saved report to: artifacts/runs/reid_mobilenetv2_triplet_baseline/stress_test_eval.json
```

</details>
### ResNet18 + Triplet (`reid_resnet18_triplet_baseline`)

<details><summary>Training log (<code>python.reid.train</code> + <code>/usr/bin/time -p</code>)</summary>

```text
Loaded 18 main SOPTOM identities (excluded stress-test ids: ['10030413_paint', '10130413_paint', '12430413']), 95 bg patches (enclosure gallery held out for final eval.py).

--- Fold 0: train=14 ids (725 imgs), val=4 unseen SOPTOM ids ---
  Test IDs: ['10330413', '10930413', '11030413', '11830413']
  Ep   1/80 | loss=0.6621 | R1= 53.1% mAP= 46.6% ProtoR1= 48.2% Sep=0.066 AUC=0.631 (5.0s) *BEST*
  Ep   5/80 | loss=0.5959 | R1= 59.7% mAP= 51.7% ProtoR1= 58.8% Sep=0.104 AUC=0.693 (3.9s) *BEST*
  Ep  10/80 | loss=0.4612 | R1= 76.6% mAP= 70.0% ProtoR1= 73.8% Sep=0.333 AUC=0.856 (5.8s) *BEST*
  Ep  15/80 | loss=0.2418 | R1= 94.4% mAP= 89.1% ProtoR1= 94.9% Sep=0.448 AUC=0.946 (5.1s) *BEST*
  Ep  20/80 | loss=0.1136 | R1= 94.4% mAP= 90.5% ProtoR1= 94.4% Sep=0.585 AUC=0.944 (5.0s) *BEST*
  Ep  25/80 | loss=0.0643 | R1= 92.8% mAP= 92.1% ProtoR1= 97.1% Sep=0.655 AUC=0.973 (5.1s) *BEST*
  Ep  30/80 | loss=0.0381 | R1= 97.1% mAP= 92.5% ProtoR1= 97.1% Sep=0.589 AUC=0.958 (5.3s) *BEST*
  Ep  35/80 | loss=0.0259 | R1= 97.2% mAP= 93.7% ProtoR1= 98.3% Sep=0.623 AUC=0.971 (5.2s) *BEST*
  Ep  40/80 | loss=0.0139 | R1= 91.7% mAP= 89.2% ProtoR1= 95.3% Sep=0.592 AUC=0.957 (5.1s)
  Ep  45/80 | loss=0.0114 | R1= 87.0% mAP= 87.4% ProtoR1= 92.7% Sep=0.562 AUC=0.935 (5.1s)
  Ep  50/80 | loss=0.0088 | R1= 90.7% mAP= 91.0% ProtoR1= 97.1% Sep=0.559 AUC=0.951 (5.2s)
  Ep  55/80 | loss=0.0194 | R1= 93.5% mAP= 90.3% ProtoR1= 95.0% Sep=0.550 AUC=0.933 (5.0s)
  Ep  60/80 | loss=0.0069 | R1= 91.9% mAP= 91.8% ProtoR1= 98.3% Sep=0.593 AUC=0.959 (5.1s)
  Ep  65/80 | loss=0.0155 | R1= 90.8% mAP= 91.4% ProtoR1= 96.0% Sep=0.581 AUC=0.955 (5.3s)
  Ep  70/80 | loss=0.0066 | R1= 90.2% mAP= 90.0% ProtoR1= 97.1% Sep=0.566 AUC=0.949 (5.2s)
  Ep  75/80 | loss=0.0052 | R1= 91.9% mAP= 92.4% ProtoR1= 97.1% Sep=0.604 AUC=0.960 (5.3s)
  Ep  80/80 | loss=0.0037 | R1= 90.2% mAP= 90.6% ProtoR1= 96.0% Sep=0.563 AUC=0.950 (5.5s)

--- Fold 1: train=14 ids (704 imgs), val=4 unseen SOPTOM ids ---
  Test IDs: ['10230413', '11530413', '11730413', '12230413']
  Ep   1/80 | loss=0.6791 | R1= 54.2% mAP= 45.1% ProtoR1= 51.5% Sep=0.072 AUC=0.633 (4.6s) *BEST*
  Ep   5/80 | loss=0.5959 | R1= 59.8% mAP= 48.7% ProtoR1= 64.1% Sep=0.089 AUC=0.664 (4.0s) *BEST*
  Ep  10/80 | loss=0.4739 | R1= 80.6% mAP= 62.8% ProtoR1= 81.4% Sep=0.195 AUC=0.755 (5.2s) *BEST*
  Ep  15/80 | loss=0.2295 | R1= 80.6% mAP= 66.8% ProtoR1= 81.0% Sep=0.291 AUC=0.784 (5.0s) *BEST*
  Ep  20/80 | loss=0.1076 | R1= 86.0% mAP= 72.9% ProtoR1= 89.1% Sep=0.264 AUC=0.821 (5.1s) *BEST*
  Ep  25/80 | loss=0.0716 | R1= 86.4% mAP= 76.0% ProtoR1= 89.7% Sep=0.345 AUC=0.857 (5.2s) *BEST*
  Ep  30/80 | loss=0.0631 | R1= 85.6% mAP= 70.8% ProtoR1= 86.2% Sep=0.315 AUC=0.821 (5.3s)
  Ep  35/80 | loss=0.0367 | R1= 83.4% mAP= 71.1% ProtoR1= 82.7% Sep=0.299 AUC=0.812 (5.1s)
  Ep  40/80 | loss=0.0267 | R1= 89.5% mAP= 80.0% ProtoR1= 89.8% Sep=0.429 AUC=0.865 (5.2s) *BEST*
  Ep  45/80 | loss=0.0147 | R1= 86.4% mAP= 73.8% ProtoR1= 91.5% Sep=0.387 AUC=0.861 (5.2s)
  Ep  50/80 | loss=0.0062 | R1= 88.1% mAP= 77.3% ProtoR1= 90.7% Sep=0.359 AUC=0.868 (5.3s)
  Ep  55/80 | loss=0.0156 | R1= 88.1% mAP= 80.8% ProtoR1= 91.9% Sep=0.435 AUC=0.897 (5.2s) *BEST*
  Ep  60/80 | loss=0.0176 | R1= 89.1% mAP= 80.2% ProtoR1= 91.3% Sep=0.434 AUC=0.896 (5.0s)
  Ep  65/80 | loss=0.0055 | R1= 86.2% mAP= 79.0% ProtoR1= 89.5% Sep=0.409 AUC=0.880 (5.3s)
  Ep  70/80 | loss=0.0079 | R1= 89.3% mAP= 80.0% ProtoR1= 91.3% Sep=0.398 AUC=0.891 (5.0s)
  Ep  75/80 | loss=0.0034 | R1= 87.5% mAP= 79.4% ProtoR1= 91.3% Sep=0.417 AUC=0.886 (4.9s)
  Ep  80/80 | loss=0.0077 | R1= 88.3% mAP= 79.6% ProtoR1= 90.1% Sep=0.420 AUC=0.885 (4.9s)

--- Fold 2: train=14 ids (693 imgs), val=4 unseen SOPTOM ids ---
  Test IDs: ['10430413', '10530413', '10630413', '10830413']
  Ep   1/80 | loss=0.6636 | R1= 51.6% mAP= 43.2% ProtoR1= 47.8% Sep=0.086 AUC=0.653 (4.4s) *BEST*
  Ep   5/80 | loss=0.6001 | R1= 52.0% mAP= 46.4% ProtoR1= 51.0% Sep=0.107 AUC=0.676 (4.0s) *BEST*
  Ep  10/80 | loss=0.4551 | R1= 66.2% mAP= 59.8% ProtoR1= 67.8% Sep=0.274 AUC=0.789 (5.1s) *BEST*
  Ep  15/80 | loss=0.2183 | R1= 78.5% mAP= 72.7% ProtoR1= 79.5% Sep=0.401 AUC=0.888 (5.1s) *BEST*
  Ep  20/80 | loss=0.1069 | R1= 85.4% mAP= 74.6% ProtoR1= 81.0% Sep=0.376 AUC=0.877 (5.3s) *BEST*
  Ep  25/80 | loss=0.0682 | R1= 79.2% mAP= 70.6% ProtoR1= 74.0% Sep=0.487 AUC=0.856 (5.3s)
  Ep  30/80 | loss=0.0316 | R1= 84.2% mAP= 78.5% ProtoR1= 81.5% Sep=0.538 AUC=0.925 (5.2s) *BEST*
  Ep  35/80 | loss=0.0252 | R1= 78.7% mAP= 74.2% ProtoR1= 79.2% Sep=0.500 AUC=0.894 (5.3s)
  Ep  40/80 | loss=0.0181 | R1= 81.1% mAP= 73.0% ProtoR1= 75.2% Sep=0.476 AUC=0.865 (5.2s)
  Ep  45/80 | loss=0.0099 | R1= 77.9% mAP= 75.1% ProtoR1= 79.4% Sep=0.483 AUC=0.898 (5.3s)
  Ep  50/80 | loss=0.0112 | R1= 77.3% mAP= 74.6% ProtoR1= 79.6% Sep=0.470 AUC=0.889 (5.3s)
  Ep  55/80 | loss=0.0105 | R1= 79.1% mAP= 73.1% ProtoR1= 79.0% Sep=0.438 AUC=0.890 (5.3s)
  Ep  60/80 | loss=0.0076 | R1= 78.1% mAP= 75.0% ProtoR1= 83.3% Sep=0.466 AUC=0.892 (5.2s)
  Ep  65/80 | loss=0.0070 | R1= 79.4% mAP= 74.7% ProtoR1= 82.8% Sep=0.443 AUC=0.892 (5.2s)
  Ep  70/80 | loss=0.0103 | R1= 79.1% mAP= 73.5% ProtoR1= 81.8% Sep=0.429 AUC=0.886 (5.0s)
  Ep  75/80 | loss=0.0128 | R1= 76.7% mAP= 71.2% ProtoR1= 79.0% Sep=0.416 AUC=0.866 (5.0s)
  Ep  80/80 | loss=0.0100 | R1= 76.3% mAP= 74.0% ProtoR1= 81.5% Sep=0.444 AUC=0.893 (5.3s)

--- Fold 3: train=15 ids (766 imgs), val=3 unseen SOPTOM ids ---
  Test IDs: ['11130413', '11330413', '11930413']
  Ep   1/80 | loss=0.6835 | R1= 89.2% mAP= 68.7% ProtoR1= 90.2% Sep=0.106 AUC=0.758 (4.3s) *BEST*
  Ep   5/80 | loss=0.6169 | R1= 91.1% mAP= 73.8% ProtoR1= 92.6% Sep=0.161 AUC=0.804 (4.2s) *BEST*
  Ep  10/80 | loss=0.4868 | R1= 92.9% mAP= 82.1% ProtoR1= 93.7% Sep=0.206 AUC=0.855 (5.1s) *BEST*
  Ep  15/80 | loss=0.2799 | R1= 87.0% mAP= 73.8% ProtoR1= 79.1% Sep=0.198 AUC=0.753 (5.5s)
  Ep  20/80 | loss=0.1737 | R1= 94.4% mAP= 86.3% ProtoR1= 92.7% Sep=0.315 AUC=0.901 (4.9s) *BEST*
  Ep  25/80 | loss=0.0932 | R1= 87.9% mAP= 82.5% ProtoR1= 91.3% Sep=0.405 AUC=0.881 (5.1s)
  Ep  30/80 | loss=0.0541 | R1= 86.2% mAP= 76.9% ProtoR1= 78.7% Sep=0.252 AUC=0.789 (4.9s)
  Ep  35/80 | loss=0.0260 | R1= 89.9% mAP= 77.1% ProtoR1= 75.8% Sep=0.333 AUC=0.811 (5.1s)
  Ep  40/80 | loss=0.0344 | R1= 93.7% mAP= 83.9% ProtoR1= 92.7% Sep=0.449 AUC=0.897 (5.0s)
  Ep  45/80 | loss=0.0254 | R1= 87.7% mAP= 81.6% ProtoR1= 90.3% Sep=0.455 AUC=0.886 (5.0s)
  Ep  50/80 | loss=0.0153 | R1= 93.7% mAP= 84.7% ProtoR1= 94.0% Sep=0.494 AUC=0.904 (5.5s)
  Ep  55/80 | loss=0.0161 | R1= 90.2% mAP= 81.4% ProtoR1= 90.9% Sep=0.431 AUC=0.862 (5.1s)
  Ep  60/80 | loss=0.0112 | R1= 90.0% mAP= 82.5% ProtoR1= 90.3% Sep=0.460 AUC=0.878 (5.0s)
  Ep  65/80 | loss=0.0108 | R1= 89.4% mAP= 82.1% ProtoR1= 92.6% Sep=0.453 AUC=0.876 (4.9s)
  Ep  70/80 | loss=0.0093 | R1= 88.6% mAP= 83.4% ProtoR1= 92.6% Sep=0.457 AUC=0.886 (5.2s)
  Ep  75/80 | loss=0.0048 | R1= 90.8% mAP= 82.8% ProtoR1= 94.0% Sep=0.439 AUC=0.880 (5.2s)
  Ep  80/80 | loss=0.0087 | R1= 90.8% mAP= 82.6% ProtoR1= 92.6% Sep=0.447 AUC=0.879 (5.0s)

--- Fold 4: train=15 ids (736 imgs), val=3 unseen SOPTOM ids ---
  Test IDs: ['10730413', '12130413', '12330413']
  Ep   1/80 | loss=0.6702 | R1= 59.3% mAP= 49.1% ProtoR1= 59.8% Sep=0.046 AUC=0.609 (4.9s) *BEST*
  Ep   5/80 | loss=0.6103 | R1= 57.6% mAP= 48.3% ProtoR1= 57.0% Sep=0.049 AUC=0.595 (4.0s)
  Ep  10/80 | loss=0.4825 | R1= 59.6% mAP= 50.5% ProtoR1= 64.7% Sep=0.086 AUC=0.631 (5.2s) *BEST*
  Ep  15/80 | loss=0.2294 | R1= 52.4% mAP= 54.1% ProtoR1= 61.6% Sep=0.123 AUC=0.656 (5.4s) *BEST*
  Ep  20/80 | loss=0.1190 | R1= 76.6% mAP= 73.6% ProtoR1= 80.1% Sep=0.351 AUC=0.846 (5.1s) *BEST*
  Ep  25/80 | loss=0.0728 | R1= 80.2% mAP= 78.2% ProtoR1= 83.6% Sep=0.498 AUC=0.896 (5.2s) *BEST*
  Ep  30/80 | loss=0.0554 | R1= 73.6% mAP= 66.2% ProtoR1= 75.3% Sep=0.280 AUC=0.781 (5.1s)
  Ep  35/80 | loss=0.0313 | R1= 79.0% mAP= 74.2% ProtoR1= 81.3% Sep=0.385 AUC=0.855 (4.8s)
  Ep  40/80 | loss=0.0266 | R1= 83.0% mAP= 75.1% ProtoR1= 86.0% Sep=0.346 AUC=0.846 (4.9s)
  Ep  45/80 | loss=0.0237 | R1= 84.8% mAP= 73.9% ProtoR1= 84.8% Sep=0.325 AUC=0.840 (5.7s)
  Ep  50/80 | loss=0.0169 | R1= 82.4% mAP= 75.1% ProtoR1= 83.6% Sep=0.348 AUC=0.864 (5.4s)
  Ep  55/80 | loss=0.0153 | R1= 80.1% mAP= 75.9% ProtoR1= 81.3% Sep=0.410 AUC=0.880 (5.4s)
  Ep  60/80 | loss=0.0093 | R1= 77.7% mAP= 73.0% ProtoR1= 83.6% Sep=0.344 AUC=0.852 (5.2s)
  Ep  65/80 | loss=0.0107 | R1= 79.0% mAP= 73.4% ProtoR1= 80.7% Sep=0.388 AUC=0.858 (5.3s)
  Ep  70/80 | loss=0.0067 | R1= 79.7% mAP= 73.3% ProtoR1= 81.3% Sep=0.356 AUC=0.852 (5.1s)
  Ep  75/80 | loss=0.0074 | R1= 77.2% mAP= 72.5% ProtoR1= 78.4% Sep=0.373 AUC=0.848 (5.0s)
  Ep  80/80 | loss=0.0062 | R1= 79.6% mAP= 74.0% ProtoR1= 81.3% Sep=0.383 AUC=0.862 (5.5s)

=== 5-Fold Open-Set CV Summary (reid_resnet18_triplet_baseline) ===
  Rank-1:  88.8% ±  6.3% | mAP:  83.5% ±  5.8% | Proto R1:  89.6% ±  6.2% | Sep: 0.482 ± 0.103 | AUC: 0.918
real 3640.01
user 9570.45
sys 255.39
```

</details>

<details><summary>Standard evaluation log (<code>python.reid.eval</code>, unseen SOPTOM + <code>tortoise_A</code>)</summary>

```text

=== Bidirectional Re-ID Evaluation: fold_0_best (5 identities) ===
  Avg   | Rank-1:  95.1% | Rank-5:  98.5% | mAP:  85.8% | Proto R1:  93.6% | Intra: 0.389 | Inter: 0.965 | Sep: 0.576 | AUC: 0.945
  1->2  | Rank-1:  93.9% | Rank-5:  97.0% | mAP:  85.2% | Proto R1:  90.9% | G=107 Q=99
  2->1  | Rank-1:  96.3% | Rank-5: 100.0% | mAP:  86.3% | Proto R1:  96.3% | G=99 Q=107
  tortoise_A | Rank-1:  84.0% | mAP:  50.8% | Proto R1:  64.1% | Intra: 0.474 | Inter: 0.854
  Saved report to: artifacts/runs/reid_resnet18_triplet_baseline/eval_with_turtle_a/fold_0_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_1_best (5 identities) ===
  Avg   | Rank-1:  85.7% | Rank-5:  97.6% | mAP:  74.8% | Proto R1:  87.5% | Intra: 0.333 | Inter: 0.758 | Sep: 0.424 | AUC: 0.890
  1->2  | Rank-1:  84.2% | Rank-5:  98.9% | mAP:  72.5% | Proto R1:  89.5% | G=132 Q=95
  2->1  | Rank-1:  87.1% | Rank-5:  96.2% | mAP:  77.2% | Proto R1:  85.6% | G=95 Q=132
  tortoise_A | Rank-1:  76.6% | mAP:  42.8% | Proto R1:  67.9% | Intra: 0.601 | Inter: 0.763
  Saved report to: artifacts/runs/reid_resnet18_triplet_baseline/eval_with_turtle_a/fold_1_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_2_best (5 identities) ===
  Avg   | Rank-1:  81.7% | Rank-5:  89.7% | mAP:  72.1% | Proto R1:  80.3% | Intra: 0.437 | Inter: 0.941 | Sep: 0.504 | AUC: 0.912
  1->2  | Rank-1:  84.5% | Rank-5:  92.2% | mAP:  74.8% | Proto R1:  79.8% | G=109 Q=129
  2->1  | Rank-1:  78.9% | Rank-5:  87.2% | mAP:  69.4% | Proto R1:  80.7% | G=129 Q=109
  tortoise_A | Rank-1:  72.4% | mAP:  40.6% | Proto R1:  76.9% | Intra: 0.586 | Inter: 0.858
  Saved report to: artifacts/runs/reid_resnet18_triplet_baseline/eval_with_turtle_a/fold_2_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_3_best (4 identities) ===
  Avg   | Rank-1:  95.2% | Rank-5:  97.4% | mAP:  87.3% | Proto R1:  93.9% | Intra: 0.271 | Inter: 0.782 | Sep: 0.511 | AUC: 0.909
  1->2  | Rank-1:  95.9% | Rank-5:  95.9% | mAP:  86.4% | Proto R1:  93.2% | G=91 Q=74
  2->1  | Rank-1:  94.5% | Rank-5:  98.9% | mAP:  88.2% | Proto R1:  94.5% | G=74 Q=91
  tortoise_A | Rank-1: 100.0% | mAP:  93.7% | Proto R1: 100.0% | Intra: 0.565 | Inter: 1.198
  Saved report to: artifacts/runs/reid_resnet18_triplet_baseline/eval_with_turtle_a/fold_3_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_4_best (4 identities) ===
  Avg   | Rank-1:  77.1% | Rank-5:  90.8% | mAP:  72.4% | Proto R1:  80.1% | Intra: 0.376 | Inter: 0.856 | Sep: 0.480 | AUC: 0.896
  1->2  | Rank-1:  83.2% | Rank-5:  93.7% | mAP:  75.3% | Proto R1:  83.2% | G=100 Q=95
  2->1  | Rank-1:  71.0% | Rank-5:  88.0% | mAP:  69.6% | Proto R1:  77.0% | G=95 Q=100
  tortoise_A | Rank-1:  72.1% | mAP:  55.3% | Proto R1:  84.3% | Intra: 0.473 | Inter: 0.826
  Saved report to: artifacts/runs/reid_resnet18_triplet_baseline/eval_with_turtle_a/fold_4_best_eval.json
```

</details>

<details><summary>Heavy-occlusion stress-test log (<code>evaluate_bidirectional</code>)</summary>

```text
Loaded stress-test IDs: {'10030413_paint': 17, '10130413_paint': 19, '12430413': 35} (total=71)
  fold_0 (ep 35) | stress_only(3): R1= 96.6% mAP= 95.8% ProtoR1=100.0% Sep=0.602 AUC=0.978 | fold+stress(7): R1= 90.4% mAP= 84.8% ProtoR1= 92.0% Sep=0.588 AUC=0.956
  fold_1 (ep 55) | stress_only(3): R1= 97.1% mAP= 96.9% ProtoR1= 98.8% Sep=0.656 AUC=0.987 | fold+stress(7): R1= 83.1% mAP= 71.7% ProtoR1= 84.4% Sep=0.451 AUC=0.901
  fold_2 (ep 30) | stress_only(3): R1=100.0% mAP= 97.6% ProtoR1=100.0% Sep=0.653 AUC=0.988 | fold+stress(7): R1= 82.0% mAP= 71.7% ProtoR1= 80.6% Sep=0.515 AUC=0.919
  fold_3 (ep 20) | stress_only(3): R1=100.0% mAP= 99.2% ProtoR1=100.0% Sep=0.705 AUC=0.994 | fold+stress(6): R1= 94.9% mAP= 86.7% ProtoR1= 92.8% Sep=0.545 AUC=0.927
  fold_4 (ep 25) | stress_only(3): R1= 96.6% mAP= 93.3% ProtoR1= 96.6% Sep=0.637 AUC=0.962 | fold+stress(6): R1= 73.0% mAP= 65.0% ProtoR1= 71.7% Sep=0.521 AUC=0.888

=== Heavy-Occlusion Stress Test Summary (reid_resnet18_triplet_baseline) ===
  stress_only (3 IDs)      | R1= 98.0% ±  1.6% | mAP= 96.6% ±  2.0% | ProtoR1= 99.1% ±  1.3% | Sep=0.651 ± 0.033 | AUC=0.982 ± 0.011
    10030413_paint   | R1=100.0% ±  0.0% | mAP= 99.6% ±  0.3% | ProtoR1=100.0% ±  0.0% | Intra=0.230 | Inter=1.087
    10130413_paint   | R1= 94.4% ±  5.0% | mAP= 92.6% ±  4.2% | ProtoR1= 98.9% ±  2.2% | Intra=0.489 | Inter=1.022
    12430413         | R1= 99.6% ±  0.8% | mAP= 97.7% ±  1.8% | ProtoR1= 98.7% ±  1.8% | Intra=0.413 | Inter=1.043
  fold+stress (6-7 IDs)    | R1= 84.7% ±  7.5% | mAP= 76.0% ±  8.4% | ProtoR1= 84.3% ±  7.8% | Sep=0.524 ± 0.045 | AUC=0.918 ± 0.023
  Saved report to: artifacts/runs/reid_resnet18_triplet_baseline/stress_test_eval.json
```

</details>
### MobileNetV2 + SupCon (`reid_mobilenetv2_supcon_baseline`)

<details><summary>Training log (<code>python.reid.train</code> + <code>/usr/bin/time -p</code>)</summary>

```text
Loaded 18 main SOPTOM identities (excluded stress-test ids: ['10030413_paint', '10130413_paint', '12430413']), 95 bg patches (enclosure gallery held out for final eval.py).

--- Fold 0: train=14 ids (725 imgs), val=4 unseen SOPTOM ids ---
  Test IDs: ['10330413', '10930413', '11030413', '11830413']
  Ep   1/80 | loss=4.7006 | R1= 54.9% mAP= 46.7% ProtoR1= 57.4% Sep=0.080 AUC=0.640 (5.4s) *BEST*
  Ep   5/80 | loss=3.8297 | R1= 57.0% mAP= 51.9% ProtoR1= 65.8% Sep=0.118 AUC=0.703 (4.5s) *BEST*
  Ep  10/80 | loss=3.5679 | R1= 71.8% mAP= 62.0% ProtoR1= 74.6% Sep=0.174 AUC=0.778 (7.0s) *BEST*
  Ep  15/80 | loss=2.8522 | R1= 76.9% mAP= 69.9% ProtoR1= 83.0% Sep=0.231 AUC=0.842 (6.9s) *BEST*
  Ep  20/80 | loss=2.6102 | R1= 82.6% mAP= 72.7% ProtoR1= 90.6% Sep=0.220 AUC=0.844 (6.9s) *BEST*
  Ep  25/80 | loss=2.4353 | R1= 77.7% mAP= 71.0% ProtoR1= 86.6% Sep=0.245 AUC=0.845 (6.9s)
  Ep  30/80 | loss=2.0721 | R1= 83.8% mAP= 73.2% ProtoR1= 88.9% Sep=0.248 AUC=0.861 (6.8s) *BEST*
  Ep  35/80 | loss=2.0591 | R1= 82.9% mAP= 73.1% ProtoR1= 86.1% Sep=0.268 AUC=0.855 (6.8s)
  Ep  40/80 | loss=1.8911 | R1= 80.3% mAP= 76.2% ProtoR1= 89.5% Sep=0.290 AUC=0.874 (6.9s) *BEST*
  Ep  45/80 | loss=1.9119 | R1= 78.6% mAP= 73.6% ProtoR1= 88.2% Sep=0.306 AUC=0.857 (6.9s)
  Ep  50/80 | loss=1.7576 | R1= 76.3% mAP= 73.5% ProtoR1= 88.3% Sep=0.310 AUC=0.859 (6.9s)
  Ep  55/80 | loss=1.7649 | R1= 79.7% mAP= 73.6% ProtoR1= 88.3% Sep=0.303 AUC=0.856 (6.9s)
  Ep  60/80 | loss=1.7646 | R1= 78.0% mAP= 73.4% ProtoR1= 89.5% Sep=0.287 AUC=0.860 (7.0s)
  Ep  65/80 | loss=1.7570 | R1= 79.8% mAP= 74.7% ProtoR1= 88.9% Sep=0.299 AUC=0.864 (6.9s)
  Ep  70/80 | loss=1.7536 | R1= 78.0% mAP= 74.3% ProtoR1= 88.9% Sep=0.299 AUC=0.865 (7.0s)
  Ep  75/80 | loss=1.7195 | R1= 79.8% mAP= 76.1% ProtoR1= 89.4% Sep=0.307 AUC=0.874 (7.0s)
  Ep  80/80 | loss=1.7420 | R1= 79.2% mAP= 75.0% ProtoR1= 90.0% Sep=0.305 AUC=0.869 (6.9s)

--- Fold 1: train=14 ids (704 imgs), val=4 unseen SOPTOM ids ---
  Test IDs: ['10230413', '11530413', '11730413', '12230413']
  Ep   1/80 | loss=4.8658 | R1= 48.8% mAP= 42.8% ProtoR1= 51.7% Sep=0.041 AUC=0.574 (4.5s) *BEST*
  Ep   5/80 | loss=4.1115 | R1= 59.6% mAP= 47.8% ProtoR1= 67.1% Sep=0.073 AUC=0.643 (4.0s) *BEST*
  Ep  10/80 | loss=3.5931 | R1= 70.2% mAP= 56.9% ProtoR1= 74.6% Sep=0.135 AUC=0.746 (6.9s) *BEST*
  Ep  15/80 | loss=2.8484 | R1= 73.7% mAP= 66.9% ProtoR1= 84.2% Sep=0.193 AUC=0.819 (6.8s) *BEST*
  Ep  20/80 | loss=2.5338 | R1= 80.7% mAP= 70.6% ProtoR1= 87.7% Sep=0.191 AUC=0.827 (6.8s) *BEST*
  Ep  25/80 | loss=2.4270 | R1= 89.8% mAP= 73.0% ProtoR1= 86.9% Sep=0.233 AUC=0.853 (6.9s) *BEST*
  Ep  30/80 | loss=2.2733 | R1= 87.2% mAP= 75.0% ProtoR1= 93.3% Sep=0.256 AUC=0.879 (6.7s) *BEST*
  Ep  35/80 | loss=2.0445 | R1= 78.0% mAP= 69.1% ProtoR1= 84.1% Sep=0.199 AUC=0.819 (6.8s)
  Ep  40/80 | loss=2.0171 | R1= 82.2% mAP= 72.9% ProtoR1= 85.5% Sep=0.208 AUC=0.840 (7.2s)
  Ep  45/80 | loss=1.9107 | R1= 78.3% mAP= 69.9% ProtoR1= 83.4% Sep=0.212 AUC=0.819 (7.2s)
  Ep  50/80 | loss=1.8322 | R1= 81.6% mAP= 72.2% ProtoR1= 84.8% Sep=0.219 AUC=0.832 (7.4s)
  Ep  55/80 | loss=1.8053 | R1= 84.2% mAP= 73.5% ProtoR1= 84.9% Sep=0.231 AUC=0.836 (6.9s)
  Ep  60/80 | loss=1.8069 | R1= 81.4% mAP= 71.8% ProtoR1= 81.2% Sep=0.221 AUC=0.824 (7.1s)
  Ep  65/80 | loss=1.8250 | R1= 79.6% mAP= 71.6% ProtoR1= 80.6% Sep=0.216 AUC=0.813 (7.0s)
  Ep  70/80 | loss=1.7499 | R1= 80.4% mAP= 70.8% ProtoR1= 80.1% Sep=0.205 AUC=0.814 (6.9s)
  Ep  75/80 | loss=1.7471 | R1= 83.4% mAP= 72.7% ProtoR1= 81.4% Sep=0.224 AUC=0.832 (7.0s)
  Ep  80/80 | loss=1.7046 | R1= 80.6% mAP= 72.2% ProtoR1= 81.4% Sep=0.219 AUC=0.824 (6.9s)

--- Fold 2: train=14 ids (693 imgs), val=4 unseen SOPTOM ids ---
  Test IDs: ['10430413', '10530413', '10630413', '10830413']
  Ep   1/80 | loss=4.6245 | R1= 30.0% mAP= 38.3% ProtoR1= 33.8% Sep=0.066 AUC=0.626 (4.8s) *BEST*
  Ep   5/80 | loss=4.0597 | R1= 35.9% mAP= 39.9% ProtoR1= 35.6% Sep=0.091 AUC=0.651 (4.6s) *BEST*
  Ep  10/80 | loss=3.5702 | R1= 49.1% mAP= 48.7% ProtoR1= 50.5% Sep=0.142 AUC=0.726 (6.9s) *BEST*
  Ep  15/80 | loss=2.8322 | R1= 56.3% mAP= 55.5% ProtoR1= 62.8% Sep=0.194 AUC=0.786 (7.0s) *BEST*
  Ep  20/80 | loss=2.6221 | R1= 69.2% mAP= 58.7% ProtoR1= 67.3% Sep=0.188 AUC=0.783 (7.2s) *BEST*
  Ep  25/80 | loss=2.3088 | R1= 64.0% mAP= 57.4% ProtoR1= 60.0% Sep=0.189 AUC=0.782 (6.9s)
  Ep  30/80 | loss=2.1454 | R1= 67.6% mAP= 64.3% ProtoR1= 67.5% Sep=0.281 AUC=0.851 (7.3s) *BEST*
  Ep  35/80 | loss=2.0416 | R1= 69.6% mAP= 61.1% ProtoR1= 64.8% Sep=0.259 AUC=0.821 (7.1s)
  Ep  40/80 | loss=1.8107 | R1= 71.4% mAP= 64.9% ProtoR1= 66.4% Sep=0.299 AUC=0.864 (6.9s) *BEST*
  Ep  45/80 | loss=1.7991 | R1= 69.5% mAP= 66.5% ProtoR1= 65.9% Sep=0.341 AUC=0.876 (7.0s) *BEST*
  Ep  50/80 | loss=1.8479 | R1= 72.8% mAP= 66.9% ProtoR1= 68.8% Sep=0.333 AUC=0.869 (7.0s) *BEST*
  Ep  55/80 | loss=1.8480 | R1= 71.9% mAP= 67.7% ProtoR1= 66.4% Sep=0.363 AUC=0.886 (6.9s) *BEST*
  Ep  60/80 | loss=1.8278 | R1= 72.9% mAP= 68.3% ProtoR1= 68.7% Sep=0.360 AUC=0.891 (7.0s) *BEST*
  Ep  65/80 | loss=1.7983 | R1= 72.0% mAP= 67.9% ProtoR1= 66.4% Sep=0.362 AUC=0.890 (7.1s)
  Ep  70/80 | loss=1.7850 | R1= 69.4% mAP= 68.3% ProtoR1= 66.9% Sep=0.366 AUC=0.891 (7.2s)
  Ep  75/80 | loss=1.7389 | R1= 70.0% mAP= 66.7% ProtoR1= 66.8% Sep=0.372 AUC=0.874 (7.1s)
  Ep  80/80 | loss=1.7208 | R1= 71.0% mAP= 66.9% ProtoR1= 65.9% Sep=0.362 AUC=0.886 (8.2s)

--- Fold 3: train=15 ids (766 imgs), val=3 unseen SOPTOM ids ---
  Test IDs: ['11130413', '11330413', '11930413']
  Ep   1/80 | loss=4.9681 | R1= 74.7% mAP= 62.0% ProtoR1= 78.7% Sep=0.113 AUC=0.714 (4.8s) *BEST*
  Ep   5/80 | loss=4.1383 | R1= 78.3% mAP= 61.4% ProtoR1= 78.1% Sep=0.107 AUC=0.707 (4.1s)
  Ep  10/80 | loss=3.7149 | R1= 83.9% mAP= 69.0% ProtoR1= 90.8% Sep=0.167 AUC=0.777 (7.0s) *BEST*
  Ep  15/80 | loss=3.1420 | R1= 89.2% mAP= 73.3% ProtoR1= 92.3% Sep=0.158 AUC=0.792 (6.9s) *BEST*
  Ep  20/80 | loss=2.8195 | R1= 88.6% mAP= 73.6% ProtoR1= 94.1% Sep=0.158 AUC=0.802 (6.8s) *BEST*
  Ep  25/80 | loss=2.5213 | R1= 87.6% mAP= 70.6% ProtoR1= 93.6% Sep=0.148 AUC=0.772 (6.9s)
  Ep  30/80 | loss=2.2408 | R1= 92.3% mAP= 77.7% ProtoR1= 97.1% Sep=0.176 AUC=0.822 (7.0s) *BEST*
  Ep  35/80 | loss=2.1696 | R1= 95.8% mAP= 78.0% ProtoR1= 96.3% Sep=0.192 AUC=0.826 (7.0s) *BEST*
  Ep  40/80 | loss=2.1473 | R1= 93.4% mAP= 76.0% ProtoR1= 95.4% Sep=0.196 AUC=0.805 (6.9s)
  Ep  45/80 | loss=2.0555 | R1= 92.6% mAP= 76.5% ProtoR1= 95.2% Sep=0.201 AUC=0.813 (6.9s)
  Ep  50/80 | loss=1.9241 | R1= 90.3% mAP= 76.5% ProtoR1= 97.1% Sep=0.198 AUC=0.821 (7.0s)
  Ep  55/80 | loss=1.8928 | R1= 92.7% mAP= 77.5% ProtoR1= 96.0% Sep=0.201 AUC=0.822 (6.8s)
  Ep  60/80 | loss=1.7752 | R1= 90.3% mAP= 76.5% ProtoR1= 95.2% Sep=0.212 AUC=0.813 (6.9s)
  Ep  65/80 | loss=1.8435 | R1= 92.9% mAP= 78.1% ProtoR1= 96.6% Sep=0.204 AUC=0.822 (6.8s) *BEST*
  Ep  70/80 | loss=1.8713 | R1= 91.5% mAP= 77.7% ProtoR1= 95.2% Sep=0.205 AUC=0.825 (6.9s)
  Ep  75/80 | loss=1.7977 | R1= 89.6% mAP= 77.3% ProtoR1= 95.8% Sep=0.196 AUC=0.825 (7.2s)
  Ep  80/80 | loss=1.8686 | R1= 92.7% mAP= 79.1% ProtoR1= 95.2% Sep=0.209 AUC=0.831 (6.7s) *BEST*

--- Fold 4: train=15 ids (736 imgs), val=3 unseen SOPTOM ids ---
  Test IDs: ['10730413', '12130413', '12330413']
  Ep   1/80 | loss=4.7843 | R1= 47.2% mAP= 43.9% ProtoR1= 48.7% Sep=0.033 AUC=0.564 (4.6s) *BEST*
  Ep   5/80 | loss=3.9617 | R1= 51.5% mAP= 47.7% ProtoR1= 51.1% Sep=0.064 AUC=0.611 (4.6s) *BEST*
  Ep  10/80 | loss=3.4361 | R1= 67.3% mAP= 60.5% ProtoR1= 69.5% Sep=0.125 AUC=0.719 (6.9s) *BEST*
  Ep  15/80 | loss=2.9416 | R1= 77.7% mAP= 66.2% ProtoR1= 77.2% Sep=0.169 AUC=0.775 (6.7s) *BEST*
  Ep  20/80 | loss=2.5971 | R1= 76.6% mAP= 68.7% ProtoR1= 77.8% Sep=0.208 AUC=0.810 (6.8s) *BEST*
  Ep  25/80 | loss=2.3477 | R1= 80.2% mAP= 71.6% ProtoR1= 84.2% Sep=0.225 AUC=0.827 (6.7s) *BEST*
  Ep  30/80 | loss=2.1570 | R1= 81.8% mAP= 71.5% ProtoR1= 81.8% Sep=0.225 AUC=0.828 (6.9s)
  Ep  35/80 | loss=2.0197 | R1= 77.1% mAP= 73.2% ProtoR1= 83.5% Sep=0.264 AUC=0.854 (6.8s) *BEST*
  Ep  40/80 | loss=2.0144 | R1= 81.8% mAP= 74.1% ProtoR1= 81.2% Sep=0.254 AUC=0.855 (7.2s) *BEST*
  Ep  45/80 | loss=1.9374 | R1= 82.5% mAP= 74.2% ProtoR1= 82.5% Sep=0.260 AUC=0.852 (6.8s) *BEST*
  Ep  50/80 | loss=1.8557 | R1= 81.9% mAP= 76.2% ProtoR1= 82.5% Sep=0.307 AUC=0.875 (6.9s) *BEST*
  Ep  55/80 | loss=1.8111 | R1= 80.7% mAP= 76.2% ProtoR1= 85.4% Sep=0.307 AUC=0.880 (6.9s) *BEST*
  Ep  60/80 | loss=1.8281 | R1= 84.2% mAP= 75.7% ProtoR1= 84.7% Sep=0.285 AUC=0.871 (6.8s)
  Ep  65/80 | loss=1.7287 | R1= 80.7% mAP= 74.8% ProtoR1= 81.3% Sep=0.287 AUC=0.864 (6.7s)
  Ep  70/80 | loss=1.7228 | R1= 83.7% mAP= 76.1% ProtoR1= 84.2% Sep=0.298 AUC=0.877 (6.8s)
  Ep  75/80 | loss=1.7755 | R1= 81.3% mAP= 74.6% ProtoR1= 81.3% Sep=0.279 AUC=0.862 (6.9s)
  Ep  80/80 | loss=1.7331 | R1= 81.3% mAP= 75.7% ProtoR1= 84.8% Sep=0.290 AUC=0.873 (6.9s)

=== 5-Fold Open-Set CV Summary (reid_mobilenetv2_supcon_baseline) ===
  Rank-1:  82.8% ±  6.7% | mAP:  75.0% ±  3.6% | Proto R1:  86.4% ±  9.5% | Sep: 0.285 ± 0.050 | AUC: 0.871
real 4306.20
user 10153.16
sys 259.44
```

</details>

<details><summary>Standard evaluation log (<code>python.reid.eval</code>, unseen SOPTOM + <code>tortoise_A</code>)</summary>

```text

=== Bidirectional Re-ID Evaluation: fold_0_best (5 identities) ===
  Avg   | Rank-1:  82.7% | Rank-5:  96.0% | mAP:  77.7% | Proto R1:  90.8% | Intra: 0.512 | Inter: 0.857 | Sep: 0.345 | AUC: 0.904
  1->2  | Rank-1:  86.9% | Rank-5:  92.9% | mAP:  76.7% | Proto R1:  90.9% | G=107 Q=99
  2->1  | Rank-1:  78.5% | Rank-5:  99.1% | mAP:  78.8% | Proto R1:  90.7% | G=99 Q=107
  tortoise_A | Rank-1: 100.0% | mAP:  92.0% | Proto R1: 100.0% | Intra: 0.499 | Inter: 0.989
  Saved report to: artifacts/runs/reid_mobilenetv2_supcon_baseline/eval_with_turtle_a/fold_0_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_1_best (5 identities) ===
  Avg   | Rank-1:  87.4% | Rank-5:  98.3% | mAP:  74.2% | Proto R1:  93.6% | Intra: 0.527 | Inter: 0.807 | Sep: 0.280 | AUC: 0.891
  1->2  | Rank-1:  88.4% | Rank-5:  98.9% | mAP:  74.4% | Proto R1:  89.5% | G=132 Q=95
  2->1  | Rank-1:  86.4% | Rank-5:  97.7% | mAP:  74.0% | Proto R1:  97.7% | G=95 Q=132
  tortoise_A | Rank-1:  91.7% | mAP:  72.9% | Proto R1:  96.2% | Intra: 0.552 | Inter: 0.868
  Saved report to: artifacts/runs/reid_mobilenetv2_supcon_baseline/eval_with_turtle_a/fold_1_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_2_best (5 identities) ===
  Avg   | Rank-1:  74.4% | Rank-5:  91.9% | mAP:  67.3% | Proto R1:  71.6% | Intra: 0.568 | Inter: 0.942 | Sep: 0.375 | AUC: 0.895
  1->2  | Rank-1:  73.6% | Rank-5:  88.4% | mAP:  68.0% | Proto R1:  74.4% | G=109 Q=129
  2->1  | Rank-1:  75.2% | Rank-5:  95.4% | mAP:  66.5% | Proto R1:  68.8% | G=129 Q=109
  tortoise_A | Rank-1:  95.8% | mAP:  74.0% | Proto R1: 100.0% | Intra: 0.540 | Inter: 0.984
  Saved report to: artifacts/runs/reid_mobilenetv2_supcon_baseline/eval_with_turtle_a/fold_2_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_3_best (4 identities) ===
  Avg   | Rank-1:  93.9% | Rank-5:  98.9% | mAP:  82.3% | Proto R1:  95.9% | Intra: 0.451 | Inter: 0.841 | Sep: 0.390 | AUC: 0.885
  1->2  | Rank-1:  93.2% | Rank-5: 100.0% | mAP:  80.9% | Proto R1:  97.3% | G=91 Q=74
  2->1  | Rank-1:  94.5% | Rank-5:  97.8% | mAP:  83.7% | Proto R1:  94.5% | G=74 Q=91
  tortoise_A | Rank-1: 100.0% | mAP:  99.8% | Proto R1: 100.0% | Intra: 0.514 | Inter: 1.182
  Saved report to: artifacts/runs/reid_mobilenetv2_supcon_baseline/eval_with_turtle_a/fold_3_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_4_best (4 identities) ===
  Avg   | Rank-1:  82.6% | Rank-5:  94.4% | mAP:  76.6% | Proto R1:  87.2% | Intra: 0.505 | Inter: 0.835 | Sep: 0.330 | AUC: 0.896
  1->2  | Rank-1:  85.3% | Rank-5:  94.7% | mAP:  79.8% | Proto R1:  89.5% | G=100 Q=95
  2->1  | Rank-1:  80.0% | Rank-5:  94.0% | mAP:  73.5% | Proto R1:  85.0% | G=95 Q=100
  tortoise_A | Rank-1:  96.2% | mAP:  85.3% | Proto R1: 100.0% | Intra: 0.507 | Inter: 0.890
  Saved report to: artifacts/runs/reid_mobilenetv2_supcon_baseline/eval_with_turtle_a/fold_4_best_eval.json
```

</details>

<details><summary>Heavy-occlusion stress-test log (<code>evaluate_bidirectional</code>)</summary>

```text
Loaded stress-test IDs: {'10030413_paint': 17, '10130413_paint': 19, '12430413': 35} (total=71)
  fold_0 (ep 40) | stress_only(3): R1=100.0% mAP= 98.2% ProtoR1=100.0% Sep=0.503 AUC=0.981 | fold+stress(7): R1= 84.4% mAP= 76.5% ProtoR1= 90.8% Sep=0.359 AUC=0.917
  fold_1 (ep 30) | stress_only(3): R1=100.0% mAP= 96.8% ProtoR1=100.0% Sep=0.430 AUC=0.969 | fold+stress(7): R1= 77.2% mAP= 66.3% ProtoR1= 82.7% Sep=0.292 AUC=0.880
  fold_2 (ep 60) | stress_only(3): R1=100.0% mAP= 98.2% ProtoR1=100.0% Sep=0.455 AUC=0.985 | fold+stress(7): R1= 74.3% mAP= 62.9% ProtoR1= 68.2% Sep=0.348 AUC=0.877
  fold_3 (ep 80) | stress_only(3): R1=100.0% mAP= 97.7% ProtoR1=100.0% Sep=0.422 AUC=0.978 | fold+stress(6): R1= 93.4% mAP= 80.7% ProtoR1= 93.6% Sep=0.342 AUC=0.888
  fold_4 (ep 55) | stress_only(3): R1=100.0% mAP= 98.9% ProtoR1=100.0% Sep=0.563 AUC=0.993 | fold+stress(6): R1= 70.8% mAP= 64.5% ProtoR1= 76.5% Sep=0.334 AUC=0.873

=== Heavy-Occlusion Stress Test Summary (reid_mobilenetv2_supcon_baseline) ===
  stress_only (3 IDs)      | R1=100.0% ±  0.0% | mAP= 97.9% ±  0.7% | ProtoR1=100.0% ±  0.0% | Sep=0.475 ± 0.052 | AUC=0.981 ± 0.008
    10030413_paint   | R1=100.0% ±  0.0% | mAP= 99.9% ±  0.1% | ProtoR1=100.0% ±  0.0% | Intra=0.296 | Inter=1.018
    10130413_paint   | R1=100.0% ±  0.0% | mAP= 97.1% ±  1.5% | ProtoR1=100.0% ±  0.0% | Intra=0.524 | Inter=0.925
    12430413         | R1=100.0% ±  0.0% | mAP= 97.6% ±  1.6% | ProtoR1=100.0% ±  0.0% | Intra=0.548 | Inter=0.979
  fold+stress (6-7 IDs)    | R1= 80.0% ±  8.0% | mAP= 70.2% ±  7.1% | ProtoR1= 82.4% ±  9.3% | Sep=0.335 ± 0.023 | AUC=0.887 ± 0.016
  Saved report to: artifacts/runs/reid_mobilenetv2_supcon_baseline/stress_test_eval.json
```

</details>
### ResNet18 + SupCon (`reid_resnet18_supcon_baseline`)

<details><summary>Training log (<code>python.reid.train</code> + <code>/usr/bin/time -p</code>)</summary>

```text
Loaded 18 main SOPTOM identities (excluded stress-test ids: ['10030413_paint', '10130413_paint', '12430413']), 95 bg patches (enclosure gallery held out for final eval.py).

--- Fold 0: train=14 ids (725 imgs), val=4 unseen SOPTOM ids ---
  Test IDs: ['10330413', '10930413', '11030413', '11830413']
  Ep   1/80 | loss=4.5807 | R1= 48.9% mAP= 45.9% ProtoR1= 47.5% Sep=0.068 AUC=0.627 (5.0s) *BEST*
  Ep   5/80 | loss=3.9205 | R1= 61.1% mAP= 53.2% ProtoR1= 62.7% Sep=0.104 AUC=0.689 (3.9s) *BEST*
  Ep  10/80 | loss=2.7236 | R1= 87.2% mAP= 78.0% ProtoR1= 86.7% Sep=0.371 AUC=0.890 (5.2s) *BEST*
  Ep  15/80 | loss=2.0271 | R1= 88.2% mAP= 80.7% ProtoR1= 88.2% Sep=0.473 AUC=0.908 (5.2s) *BEST*
  Ep  20/80 | loss=1.8350 | R1= 90.6% mAP= 84.3% ProtoR1= 92.1% Sep=0.504 AUC=0.909 (5.3s) *BEST*
  Ep  25/80 | loss=1.6753 | R1= 95.5% mAP= 88.6% ProtoR1= 93.2% Sep=0.588 AUC=0.940 (5.2s) *BEST*
  Ep  30/80 | loss=1.5143 | R1= 93.9% mAP= 88.8% ProtoR1= 96.5% Sep=0.575 AUC=0.936 (5.2s) *BEST*
  Ep  35/80 | loss=1.3750 | R1= 93.9% mAP= 90.2% ProtoR1= 96.0% Sep=0.628 AUC=0.952 (5.3s) *BEST*
  Ep  40/80 | loss=1.3462 | R1= 92.7% mAP= 89.0% ProtoR1= 93.7% Sep=0.655 AUC=0.941 (5.4s)
  Ep  45/80 | loss=1.4074 | R1= 92.2% mAP= 88.4% ProtoR1= 94.8% Sep=0.568 AUC=0.934 (5.1s)
  Ep  50/80 | loss=1.3238 | R1= 93.9% mAP= 89.7% ProtoR1= 94.8% Sep=0.622 AUC=0.949 (5.2s)
  Ep  55/80 | loss=1.3387 | R1= 95.6% mAP= 93.4% ProtoR1= 96.5% Sep=0.694 AUC=0.969 (5.3s) *BEST*
  Ep  60/80 | loss=1.2949 | R1= 93.9% mAP= 91.9% ProtoR1= 96.5% Sep=0.629 AUC=0.962 (5.3s)
  Ep  65/80 | loss=1.3331 | R1= 95.0% mAP= 92.1% ProtoR1= 95.9% Sep=0.715 AUC=0.965 (5.3s)
  Ep  70/80 | loss=1.2827 | R1= 95.0% mAP= 90.7% ProtoR1= 95.3% Sep=0.652 AUC=0.952 (5.0s)
  Ep  75/80 | loss=1.2795 | R1= 95.6% mAP= 92.8% ProtoR1= 96.5% Sep=0.694 AUC=0.970 (5.3s)
  Ep  80/80 | loss=1.2530 | R1= 95.0% mAP= 92.1% ProtoR1= 95.9% Sep=0.686 AUC=0.964 (5.3s)

--- Fold 1: train=14 ids (704 imgs), val=4 unseen SOPTOM ids ---
  Test IDs: ['10230413', '11530413', '11730413', '12230413']
  Ep   1/80 | loss=4.7977 | R1= 53.6% mAP= 44.6% ProtoR1= 54.0% Sep=0.069 AUC=0.630 (4.4s) *BEST*
  Ep   5/80 | loss=3.9738 | R1= 66.9% mAP= 48.8% ProtoR1= 64.9% Sep=0.091 AUC=0.665 (4.6s) *BEST*
  Ep  10/80 | loss=2.6794 | R1= 79.2% mAP= 64.5% ProtoR1= 77.4% Sep=0.185 AUC=0.764 (5.3s) *BEST*
  Ep  15/80 | loss=2.0548 | R1= 81.9% mAP= 67.5% ProtoR1= 77.8% Sep=0.284 AUC=0.781 (5.1s) *BEST*
  Ep  20/80 | loss=1.8473 | R1= 85.7% mAP= 71.0% ProtoR1= 77.0% Sep=0.320 AUC=0.805 (5.5s) *BEST*
  Ep  25/80 | loss=1.7611 | R1= 83.1% mAP= 70.2% ProtoR1= 85.6% Sep=0.272 AUC=0.791 (5.7s)
  Ep  30/80 | loss=1.6891 | R1= 92.1% mAP= 76.1% ProtoR1= 86.4% Sep=0.391 AUC=0.812 (5.3s) *BEST*
  Ep  35/80 | loss=1.4849 | R1= 90.9% mAP= 78.4% ProtoR1= 85.6% Sep=0.390 AUC=0.834 (5.9s) *BEST*
  Ep  40/80 | loss=1.4515 | R1= 91.4% mAP= 82.0% ProtoR1= 87.1% Sep=0.511 AUC=0.874 (5.1s) *BEST*
  Ep  45/80 | loss=1.3478 | R1= 89.7% mAP= 79.2% ProtoR1= 89.9% Sep=0.399 AUC=0.840 (5.1s)
  Ep  50/80 | loss=1.3087 | R1= 91.0% mAP= 81.7% ProtoR1= 90.2% Sep=0.447 AUC=0.874 (5.2s)
  Ep  55/80 | loss=1.3493 | R1= 92.0% mAP= 82.4% ProtoR1= 89.7% Sep=0.428 AUC=0.866 (5.1s) *BEST*
  Ep  60/80 | loss=1.3354 | R1= 91.6% mAP= 82.4% ProtoR1= 89.3% Sep=0.465 AUC=0.867 (5.2s)
  Ep  65/80 | loss=1.2964 | R1= 91.4% mAP= 83.4% ProtoR1= 89.1% Sep=0.444 AUC=0.865 (5.3s) *BEST*
  Ep  70/80 | loss=1.2888 | R1= 91.6% mAP= 83.7% ProtoR1= 91.2% Sep=0.437 AUC=0.879 (5.7s) *BEST*
  Ep  75/80 | loss=1.2784 | R1= 90.3% mAP= 82.4% ProtoR1= 87.9% Sep=0.476 AUC=0.875 (5.0s)
  Ep  80/80 | loss=1.2840 | R1= 89.9% mAP= 82.6% ProtoR1= 87.7% Sep=0.473 AUC=0.863 (5.1s)

--- Fold 2: train=14 ids (693 imgs), val=4 unseen SOPTOM ids ---
  Test IDs: ['10430413', '10530413', '10630413', '10830413']
  Ep   1/80 | loss=4.5459 | R1= 51.8% mAP= 42.9% ProtoR1= 47.2% Sep=0.081 AUC=0.643 (4.6s) *BEST*
  Ep   5/80 | loss=3.9874 | R1= 57.8% mAP= 49.5% ProtoR1= 56.5% Sep=0.127 AUC=0.702 (4.3s) *BEST*
  Ep  10/80 | loss=2.6926 | R1= 68.4% mAP= 63.9% ProtoR1= 72.1% Sep=0.278 AUC=0.828 (5.7s) *BEST*
  Ep  15/80 | loss=2.1016 | R1= 76.5% mAP= 70.8% ProtoR1= 70.2% Sep=0.429 AUC=0.873 (5.5s) *BEST*
  Ep  20/80 | loss=1.7492 | R1= 80.6% mAP= 74.1% ProtoR1= 84.1% Sep=0.448 AUC=0.878 (5.2s) *BEST*
  Ep  25/80 | loss=1.7106 | R1= 74.7% mAP= 69.2% ProtoR1= 74.6% Sep=0.454 AUC=0.880 (5.0s)
  Ep  30/80 | loss=1.5445 | R1= 83.3% mAP= 79.2% ProtoR1= 81.0% Sep=0.617 AUC=0.935 (5.3s) *BEST*
  Ep  35/80 | loss=1.4789 | R1= 81.1% mAP= 78.3% ProtoR1= 81.7% Sep=0.648 AUC=0.918 (5.4s)
  Ep  40/80 | loss=1.3806 | R1= 81.6% mAP= 77.4% ProtoR1= 85.4% Sep=0.632 AUC=0.906 (5.3s)
  Ep  45/80 | loss=1.3617 | R1= 82.6% mAP= 78.4% ProtoR1= 83.1% Sep=0.694 AUC=0.922 (5.1s)
  Ep  50/80 | loss=1.2768 | R1= 81.8% mAP= 79.5% ProtoR1= 82.4% Sep=0.722 AUC=0.927 (5.1s) *BEST*
  Ep  55/80 | loss=1.3160 | R1= 85.5% mAP= 81.2% ProtoR1= 84.3% Sep=0.647 AUC=0.934 (5.3s) *BEST*
  Ep  60/80 | loss=1.2959 | R1= 82.5% mAP= 81.7% ProtoR1= 87.9% Sep=0.758 AUC=0.939 (5.1s) *BEST*
  Ep  65/80 | loss=1.2813 | R1= 82.4% mAP= 81.4% ProtoR1= 85.4% Sep=0.748 AUC=0.939 (5.2s)
  Ep  70/80 | loss=1.2807 | R1= 85.2% mAP= 80.6% ProtoR1= 85.9% Sep=0.718 AUC=0.929 (5.0s)
  Ep  75/80 | loss=1.3009 | R1= 84.8% mAP= 79.3% ProtoR1= 85.4% Sep=0.726 AUC=0.911 (5.3s)
  Ep  80/80 | loss=1.3168 | R1= 84.9% mAP= 79.9% ProtoR1= 85.4% Sep=0.750 AUC=0.931 (5.2s)

--- Fold 3: train=15 ids (766 imgs), val=3 unseen SOPTOM ids ---
  Test IDs: ['11130413', '11330413', '11930413']
  Ep   1/80 | loss=4.8017 | R1= 85.2% mAP= 67.7% ProtoR1= 86.7% Sep=0.117 AUC=0.757 (4.4s) *BEST*
  Ep   5/80 | loss=4.0826 | R1= 93.7% mAP= 73.7% ProtoR1= 91.5% Sep=0.145 AUC=0.797 (4.2s) *BEST*
  Ep  10/80 | loss=2.9005 | R1= 89.6% mAP= 80.2% ProtoR1= 91.1% Sep=0.216 AUC=0.850 (5.1s) *BEST*
  Ep  15/80 | loss=2.2234 | R1= 93.3% mAP= 80.7% ProtoR1= 93.6% Sep=0.201 AUC=0.821 (5.0s) *BEST*
  Ep  20/80 | loss=2.0118 | R1= 89.8% mAP= 76.9% ProtoR1= 89.8% Sep=0.223 AUC=0.812 (5.1s)
  Ep  25/80 | loss=1.8007 | R1= 84.8% mAP= 78.1% ProtoR1= 84.8% Sep=0.258 AUC=0.821 (5.1s)
  Ep  30/80 | loss=1.7055 | R1= 91.5% mAP= 77.4% ProtoR1= 85.2% Sep=0.212 AUC=0.812 (5.2s)
  Ep  35/80 | loss=1.5242 | R1= 91.5% mAP= 81.8% ProtoR1= 92.1% Sep=0.218 AUC=0.860 (5.1s) *BEST*
  Ep  40/80 | loss=1.5446 | R1= 92.7% mAP= 80.2% ProtoR1= 88.8% Sep=0.219 AUC=0.855 (5.1s)
  Ep  45/80 | loss=1.4814 | R1= 87.7% mAP= 80.5% ProtoR1= 87.9% Sep=0.291 AUC=0.866 (5.2s)
  Ep  50/80 | loss=1.3841 | R1= 89.8% mAP= 80.9% ProtoR1= 86.3% Sep=0.334 AUC=0.869 (5.1s)
  Ep  55/80 | loss=1.3898 | R1= 89.4% mAP= 80.9% ProtoR1= 82.2% Sep=0.322 AUC=0.869 (5.0s)
  Ep  60/80 | loss=1.2930 | R1= 84.8% mAP= 80.4% ProtoR1= 79.5% Sep=0.326 AUC=0.860 (4.9s)
  Ep  65/80 | loss=1.3214 | R1= 87.3% mAP= 81.5% ProtoR1= 81.4% Sep=0.374 AUC=0.876 (5.1s)
  Ep  70/80 | loss=1.3717 | R1= 89.2% mAP= 81.7% ProtoR1= 85.1% Sep=0.367 AUC=0.873 (5.0s)
  Ep  75/80 | loss=1.2833 | R1= 90.0% mAP= 82.4% ProtoR1= 88.0% Sep=0.364 AUC=0.882 (5.3s) *BEST*
  Ep  80/80 | loss=1.2897 | R1= 89.4% mAP= 82.1% ProtoR1= 87.2% Sep=0.349 AUC=0.876 (5.2s)

--- Fold 4: train=15 ids (736 imgs), val=3 unseen SOPTOM ids ---
  Test IDs: ['10730413', '12130413', '12330413']
  Ep   1/80 | loss=4.5999 | R1= 56.4% mAP= 48.8% ProtoR1= 59.3% Sep=0.047 AUC=0.605 (4.6s) *BEST*
  Ep   5/80 | loss=3.9889 | R1= 54.8% mAP= 49.8% ProtoR1= 58.8% Sep=0.062 AUC=0.619 (4.1s) *BEST*
  Ep  10/80 | loss=2.8760 | R1= 67.7% mAP= 57.2% ProtoR1= 76.9% Sep=0.108 AUC=0.662 (5.2s) *BEST*
  Ep  15/80 | loss=2.2029 | R1= 68.8% mAP= 60.2% ProtoR1= 71.6% Sep=0.157 AUC=0.702 (5.0s) *BEST*
  Ep  20/80 | loss=1.8678 | R1= 76.0% mAP= 69.9% ProtoR1= 76.0% Sep=0.244 AUC=0.811 (5.3s) *BEST*
  Ep  25/80 | loss=1.7374 | R1= 80.0% mAP= 70.9% ProtoR1= 81.6% Sep=0.247 AUC=0.790 (5.3s) *BEST*
  Ep  30/80 | loss=1.6739 | R1= 83.7% mAP= 73.6% ProtoR1= 85.7% Sep=0.314 AUC=0.811 (5.1s) *BEST*
  Ep  35/80 | loss=1.5164 | R1= 89.4% mAP= 79.8% ProtoR1= 92.3% Sep=0.355 AUC=0.872 (5.2s) *BEST*
  Ep  40/80 | loss=1.5187 | R1= 84.3% mAP= 77.3% ProtoR1= 84.8% Sep=0.315 AUC=0.862 (5.2s)
  Ep  45/80 | loss=1.5153 | R1= 88.3% mAP= 76.8% ProtoR1= 90.1% Sep=0.223 AUC=0.839 (5.2s)
  Ep  50/80 | loss=1.3762 | R1= 83.1% mAP= 78.5% ProtoR1= 86.5% Sep=0.424 AUC=0.892 (5.1s)
  Ep  55/80 | loss=1.3374 | R1= 85.4% mAP= 79.2% ProtoR1= 83.1% Sep=0.401 AUC=0.891 (5.3s)
  Ep  60/80 | loss=1.3260 | R1= 84.3% mAP= 79.4% ProtoR1= 86.5% Sep=0.389 AUC=0.895 (5.3s)
  Ep  65/80 | loss=1.3044 | R1= 84.2% mAP= 79.2% ProtoR1= 84.3% Sep=0.378 AUC=0.884 (5.2s)
  Ep  70/80 | loss=1.3262 | R1= 85.4% mAP= 80.3% ProtoR1= 84.9% Sep=0.353 AUC=0.894 (5.1s) *BEST*
  Ep  75/80 | loss=1.3346 | R1= 84.8% mAP= 79.1% ProtoR1= 83.1% Sep=0.365 AUC=0.884 (5.1s)
  Ep  80/80 | loss=1.2503 | R1= 86.0% mAP= 80.5% ProtoR1= 86.6% Sep=0.376 AUC=0.897 (5.1s) *BEST*

=== 5-Fold Open-Set CV Summary (reid_resnet18_supcon_baseline) ===
  Rank-1:  89.1% ±  4.5% | mAP:  84.3% ±  4.6% | Proto R1:  90.0% ±  3.6% | Sep: 0.526 ± 0.166 | AUC: 0.913
real 3648.36
user 9619.59
sys 263.92
```

</details>

<details><summary>Standard evaluation log (<code>python.reid.eval</code>, unseen SOPTOM + <code>tortoise_A</code>)</summary>

```text

=== Bidirectional Re-ID Evaluation: fold_0_best (5 identities) ===
  Avg   | Rank-1:  95.2% | Rank-5:  98.0% | mAP:  89.8% | Proto R1:  95.5% | Intra: 0.271 | Inter: 0.919 | Sep: 0.648 | AUC: 0.960
  1->2  | Rank-1:  96.0% | Rank-5:  96.0% | mAP:  89.0% | Proto R1:  92.9% | G=107 Q=99
  2->1  | Rank-1:  94.4% | Rank-5: 100.0% | mAP:  90.6% | Proto R1:  98.1% | G=99 Q=107
  tortoise_A | Rank-1:  95.8% | mAP:  80.3% | Proto R1:  92.0% | Intra: 0.263 | Inter: 0.800
  Saved report to: artifacts/runs/reid_resnet18_supcon_baseline/eval_with_turtle_a/fold_0_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_1_best (5 identities) ===
  Avg   | Rank-1:  87.9% | Rank-5:  95.6% | mAP:  78.1% | Proto R1:  88.8% | Intra: 0.255 | Inter: 0.660 | Sep: 0.406 | AUC: 0.866
  1->2  | Rank-1:  86.3% | Rank-5:  95.8% | mAP:  74.3% | Proto R1:  85.3% | G=132 Q=95
  2->1  | Rank-1:  89.4% | Rank-5:  95.5% | mAP:  81.9% | Proto R1:  92.4% | G=95 Q=132
  tortoise_A | Rank-1:  76.0% | mAP:  51.9% | Proto R1:  92.3% | Intra: 0.254 | Inter: 0.548
  Saved report to: artifacts/runs/reid_resnet18_supcon_baseline/eval_with_turtle_a/fold_1_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_2_best (5 identities) ===
  Avg   | Rank-1:  82.0% | Rank-5:  90.1% | mAP:  76.3% | Proto R1:  83.1% | Intra: 0.351 | Inter: 1.082 | Sep: 0.730 | AUC: 0.926
  1->2  | Rank-1:  76.7% | Rank-5:  82.9% | mAP:  76.6% | Proto R1:  79.1% | G=109 Q=129
  2->1  | Rank-1:  87.2% | Rank-5:  97.2% | mAP:  76.0% | Proto R1:  87.2% | G=129 Q=109
  tortoise_A | Rank-1:  84.3% | mAP:  55.6% | Proto R1:  68.3% | Intra: 0.486 | Inter: 1.017
  Saved report to: artifacts/runs/reid_resnet18_supcon_baseline/eval_with_turtle_a/fold_2_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_3_best (4 identities) ===
  Avg   | Rank-1:  91.6% | Rank-5:  96.3% | mAP:  85.1% | Proto R1:  89.9% | Intra: 0.235 | Inter: 0.871 | Sep: 0.636 | AUC: 0.912
  1->2  | Rank-1:  91.9% | Rank-5:  95.9% | mAP:  81.9% | Proto R1:  86.5% | G=91 Q=74
  2->1  | Rank-1:  91.2% | Rank-5:  96.7% | mAP:  88.3% | Proto R1:  93.4% | G=74 Q=91
  tortoise_A | Rank-1: 100.0% | mAP:  99.6% | Proto R1: 100.0% | Intra: 0.387 | Inter: 1.400
  Saved report to: artifacts/runs/reid_resnet18_supcon_baseline/eval_with_turtle_a/fold_3_best_eval.json

=== Bidirectional Re-ID Evaluation: fold_4_best (4 identities) ===
  Avg   | Rank-1:  79.6% | Rank-5:  90.7% | mAP:  72.2% | Proto R1:  78.7% | Intra: 0.265 | Inter: 0.630 | Sep: 0.365 | AUC: 0.873
  1->2  | Rank-1:  83.2% | Rank-5:  88.4% | mAP:  75.6% | Proto R1:  87.4% | G=100 Q=95
  2->1  | Rank-1:  76.0% | Rank-5:  93.0% | mAP:  68.7% | Proto R1:  70.0% | G=95 Q=100
  tortoise_A | Rank-1:  64.7% | mAP:  47.4% | Proto R1:  80.4% | Intra: 0.293 | Inter: 0.609
  Saved report to: artifacts/runs/reid_resnet18_supcon_baseline/eval_with_turtle_a/fold_4_best_eval.json
```

</details>

<details><summary>Heavy-occlusion stress-test log (<code>evaluate_bidirectional</code>)</summary>

```text
Loaded stress-test IDs: {'10030413_paint': 17, '10130413_paint': 19, '12430413': 35} (total=71)
  fold_0 (ep 55) | stress_only(3): R1=100.0% mAP= 91.3% ProtoR1=100.0% Sep=0.654 AUC=0.925 | fold+stress(7): R1= 94.1% mAP= 86.8% ProtoR1= 95.0% Sep=0.665 AUC=0.960
  fold_1 (ep 70) | stress_only(3): R1= 97.6% mAP= 92.8% ProtoR1= 98.8% Sep=0.499 AUC=0.949 | fold+stress(7): R1= 82.1% mAP= 71.0% ProtoR1= 83.3% Sep=0.422 AUC=0.871
  fold_2 (ep 60) | stress_only(3): R1= 98.8% mAP= 93.1% ProtoR1= 97.1% Sep=0.776 AUC=0.958 | fold+stress(7): R1= 80.3% mAP= 74.2% ProtoR1= 84.6% Sep=0.708 AUC=0.934
  fold_3 (ep 75) | stress_only(3): R1= 96.4% mAP= 93.8% ProtoR1=100.0% Sep=0.733 AUC=0.969 | fold+stress(6): R1= 91.7% mAP= 82.8% ProtoR1= 91.1% Sep=0.674 AUC=0.921
  fold_4 (ep 80) | stress_only(3): R1= 98.8% mAP= 95.4% ProtoR1=100.0% Sep=0.706 AUC=0.979 | fold+stress(6): R1= 84.0% mAP= 74.2% ProtoR1= 83.7% Sep=0.526 AUC=0.909

=== Heavy-Occlusion Stress Test Summary (reid_resnet18_supcon_baseline) ===
  stress_only (3 IDs)      | R1= 98.3% ±  1.2% | mAP= 93.3% ±  1.3% | ProtoR1= 99.2% ±  1.1% | Sep=0.674 ± 0.096 | AUC=0.956 ± 0.018
    10030413_paint   | R1= 98.8% ±  2.5% | mAP= 96.7% ±  3.8% | ProtoR1= 98.8% ±  2.5% | Intra=0.345 | Inter=1.222
    10130413_paint   | R1= 95.0% ±  5.5% | mAP= 85.6% ±  4.5% | ProtoR1= 98.9% ±  2.2% | Intra=0.348 | Inter=0.836
    12430413         | R1= 99.6% ±  0.8% | mAP= 96.3% ±  2.1% | ProtoR1= 99.6% ±  0.8% | Intra=0.277 | Inter=0.933
  fold+stress (6-7 IDs)    | R1= 86.4% ±  5.5% | mAP= 77.8% ±  6.0% | ProtoR1= 87.5% ±  4.7% | Sep=0.599 ± 0.108 | AUC=0.919 ± 0.029
  Saved report to: artifacts/runs/reid_resnet18_supcon_baseline/stress_test_eval.json
```

</details>
