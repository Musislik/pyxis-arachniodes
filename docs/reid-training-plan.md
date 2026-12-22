# Stage-2 Carapace Re-Identification: Data Augmentation, Adaptive Occlusion, and Training Plan

**Related Docs:** [`proposal.md`](proposal.md) | [`reid-data-prep.md`](reid-data-prep.md) | [`reid-gallery-query-splits.md`](reid-gallery-query-splits.md) | [`detector-baseline-eval.md`](detector-baseline-eval.md) | [`detector-selection.md`](detector-selection.md)  
**Target Training Hardware:** NVIDIA GTX 1060 6GB (`sm_61`, PyTorch `cu124`, `amp=False` FP32)  
**Target Runtime:** C++ (OpenCV + ONNX Runtime), portable to Toradex Verdin i.MX95 / i.MX8M Plus NPU

---

## 1. Current Dataset Snapshot & Domain Gap

After manual/SAM2 tag masking, body-mask cleanup (`05_clean_masks_auto/`), and merging into `photo/re-id_work/06_final/` (excluding the three unrecoverable individuals `11230413`, `11430413`, `11630413` archived in `photo/re-id_excluded/`, plus 4 frames dropped without a valid body mask), the working SOPTOM benchmark comprises:

* **Usable Identities:** `21` individuals of *Testudo hermanni* in `06_final/images/` (`977` images), split into:
  * **Main Train/Val Benchmark:** `18` identities (`906` images, raw masked carapace area `0.0–3.7%` per identity).
  * **Heavy-Occlusion Stress Test (held out, `eval.py` only):** `3` identities (`71` images, `7.3%` of dataset) — `10030413_paint` (`17` imgs, `14.2%` mean area), `10130413_paint` (`19` imgs, `18.1%` mean area), and `12430413` (`35` imgs, `16.6%` mean area). Excluded from training and `best.pt` checkpoint selection based on the shortcut audit (so the remaining `18` identities only need gentle occlusion capping instead of heavy `~25%` synthetic masking).
* **Target Enclosure Gallery & Background Pool (ready):** `photo/gallery/tortoise_A/selected/` (`25` diverse crops of enclosure tortoise A) and `photo/re-id_work/05_bg_pool/` (`432` tortoise-free `256×256` enclosure background patches: `133` grass + `299` enclosure video).
* **Masking Distribution Asymmetry (from `04_sanitized/manifest.csv`, 2,502 total boxes):**
  * **Per-image box count:** `min=0`, `p50=1`, `p75=4`, `p90=7`, `p95=10`, `max=23`
  * **Per-image masked area ratio (of full image):** `p50=0.40%`, `p75=0.71%`, `p90=2.09%`, `p95=7.75%`, `max=15.71%`
  * **Per-image largest box ratio:** `p50=0.35%`, `p75=0.55%`, `p90=0.97%`, `p95=4.24%`, `max=13.35%`
  * **Single-box aspect ratio (`w/h`):** `p10=0.61`, `p50=1.02`, `p90=1.75`
  * **Identity regimes:** 3 identities have `0` masked boxes (`11030413`, `11830413`, `12130413`); most have `1–4` small boxes (`0.1–1.5%` area); heavily painted individuals (`10030413_paint`, `10130413_paint`, `10430413`) average `9–14` boxes (`2–10%` area); and `12430413` carries a large contiguous mask (`4.2` boxes, `10.4%` avg / `15.7%` max area).
* **Domain Gap to Target Enclosure (`hiv00057` / `hiv00059`):**
  * SOPTOM crops are high-resolution (`~1800 px`), sharp studio captures surrounded by pure black plus residual grey table-shadow blobs.
  * Stage-1 `YOLOv8n` crops from enclosure footage measure only **`48×31 px` to `~150×100 px`**, exhibit motion blur and compression artifacts, have oblique viewing angles, and are always framed by grass blades, soil, wood, and harsh outdoor shadows.

---

## 2. Masking & Occlusion Design Decisions

### 2.1 Why Neutral Rectangles — No Inpainting

Masked tag/paint regions remain filled with the uniform neutral color **`NEUTRAL_FILL_RGB = (124, 116, 104)`** (defined in `python/data/_reid_utils.py`, corresponding to `≈ 0.0` after ImageNet normalization). **Inpainting from surrounding pixels is explicitly rejected:**

1. **Classical inpainting (`cv2.inpaint` Telea/NS):** On medium-to-large regions (e.g., `12430413` or painted stripes on `10030413_paint`), diffusion creates smooth, blurry smudges. A CNN detects these unnatural texture transitions just as easily as a grey box, but unlike a uniform rectangle, an inpainting artifact cannot be symmetrically simulated on clean tortoises during training—reintroducing a *Clever Hans* shortcut.
2. **Generative inpainting (LaMa / diffusion):** Hallucinates non-existent scute pigmentation patterns that vary inconsistently across viewpoints of the same tortoise, injecting false intra-identity variance.
3. **Neutral fill + matched online `RandomErasing`:** Represents missing pixels as a neutral zero-signal after normalization and allows identical synthetic occlusions to be applied across all identities.

### 2.2 Online vs. Offline Augmentation

All synthetic occlusions, geometric transforms, photometric shifts, and background swaps must run **online inside the PyTorch `Dataset`** (never pre-generated as offline disk copies):

* Over `60–100` training epochs, every image is seen in `60–100` distinct occlusion and background combinations at zero storage cost and with zero risk of train/val leakage.
* Validation and test evaluations run deterministically on `06_final/images/` without synthetic erasing.

### 2.3 Outward-Only Jitter of Real Tag Masks (Monotonic Expansion)

Rather than feeding static pre-baked rectangles from `06_final/images/` during training, the training loader reads directly from the unified `photo/re-id_work/06_final/` directory:
* the clean unmasked crop (`06_final/unmasked/<id>/<file>`),
* the clean tortoise body mask (`06_final/body_masks/<id>/<file>`), and
* the reviewed binary tag mask (`06_final/tag_masks/<id>/<file>`).

Before applying synthetic `RandomErasing`, each connected component of the real tag mask is converted to its baseline bounding box using `base_pad_px = 4` (guaranteeing complete coverage of the tag edge) and then **expanded strictly outward** by independent non-negative random margins on all four sides:

$$\Delta_{\text{side}} \sim \text{Uniform}\!\left(0,\; \alpha \cdot \max(H, W)\right), \quad \text{side} \in \{\text{left}, \text{top}, \text{right}, \text{bottom}\}, \quad \Delta_{\text{side}} \ge 0$$

* **Why strictly outward ($\Delta_{\text{side}} \ge 0$):** Shrinking a box even by a few pixels could expose colored paint edges or metallic tag rims, re-enabling shortcut learning.
* **Scale-invariant parameterization:** Because native crops are `~1800–2000 px` and get resized to `224×224` (`~8×` downscale), fixed `4–12 px` jitter in native coordinates would shrink to `< 1.5 px` at network input. Initially $\alpha \in [0.015, 0.025]$ was considered; after the shortcut audit, `max_expand_ratio = 0.01` was selected (`0–1%` of `max(H, W)`) to break exact mask-geometry memorization without leaking mask-size variance or swallowing the carapace.
* **Safety clamp:** Expanded boxes are clipped to image bounds `[0, W] × [0, H]` and constrained so total expanded real-mask area inside `body_mask` does not exceed $A_{\max}$ (if an expansion sample exceeds a per-box growth budget, resample $\Delta$).

---

## 3. Exact Procedure: Budget-Aware, Distribution-Matching Online `RandomErasing`

### 3.1 Why Unconditional `RandomErasing` Fails

Adding a fixed number of random rectangles (e.g., `1–6` boxes) unconditionally to every image does **not** eliminate the masking shortcut:
* Clean tortoises (`11030413`) end up with `1–6` boxes (`~1–5%` area).
* Painted tortoises (`10030413_paint`) end up with `15–20` boxes (`~10–15%` area)—still linearly separable by box count or grey pixel fraction.
* Large-patch tortoises (`12430413`, already `10–15%` masked) risk losing `> 25–30%` of their carapace pattern.

### 3.2 Target-Budget Conditioning Algorithm (Area-Driven Top-Up)

Instead of adding a fixed increment on top of existing masks, every training sample draws an **identity-independent target count and target occluded carapace area**, and synthetic boxes are added to fill both the **count deficit** and any **residual area deficit** up to a hard occlusion cap.

#### State Measurement (Relative to `body_mask`)
Let $M_{\text{body}} \in \{0, 1\}^{H \times W}$ be the clean tortoise mask (area $S_{\text{body}} = \sum M_{\text{body}}$), and let $B_{\text{real}}$ be the list of outward-jittered real tag boxes from Section 2.3. Let $M_{\text{occ}} \in \{0, 1\}^{H \times W}$ be the union binary mask of all boxes in $B_{\text{real}}$ intersected with $M_{\text{body}}$. Measure:

* Current box count: $N_0 = |B_{\text{real}}|$
* Current carapace occlusion fraction: $A_0 = \dfrac{\sum (M_{\text{occ}} \land M_{\text{body}})}{S_{\text{body}}}$
* Hard occlusion ceiling: **$A_{\max} = 0.12$** (`12%` of visible tortoise area; gentle ceiling suited to the `18` main benchmark identities after holding out the `3` heavily occluded stress-test identities).

*(Note: Using $S_{\text{body}}$ instead of full $H \times W$ makes occlusion fractions invariant to letterbox padding and crop aspect ratio.)*

#### Step 1 — Sample Identity-Independent Targets
Because the `3` heavily occluded outliers (`10030413_paint`, `10130413_paint`, `12430413`) are held out for the stress-test evaluation and Regime D (clean/zero-mask) leaked identity on the `3` clean SOPTOM turtles, the active implementation in [`python/reid/dataset.py`](../python/reid/dataset.py) and [`configs/reid.yaml`](../configs/reid.yaml) uses a **single unified regime**:

| Parameter | Value (`configs/reid.yaml`) | Meaning |
| :--- | :---: | :--- |
| `max_expand_ratio` | `0.01` | Strictly outward random expansion per side (`0–1%` of `max(H, W)`) |
| `max_occ_cap` ($A_{\max}$) | `0.12` | Hard upper bound on total occluded fraction of `body_mask` |
| `n_target_min` / `n_target_max` | `4` / `12` | Target box count $N_{\text{target}} \sim \text{UniformInt}(4, 12)$ |
| `a_target_min` / `a_target_max` | `0.04` / `0.12` | Target area ratio $A_{\text{goal}} \sim \text{Uniform}(0.04, \min(0.12, A_{\max}))$ |
| `box_area_min` / `box_area_max` | `0.005` / `0.030` | Synthetic box area range (fraction of $S_{\text{body}}$) |

#### Step 2 — Count Deficit & Anti-Memorization Decoy
1. Residual count: $\Delta N = \max(0,\; N_{\text{target}} - N_0)$.
2. **Anti-memorization decoy:** If $\Delta N = 0$ (the tortoise already meets/exceeds `n_target`) and $A_0 \le A_{\max} - 0.015$, with probability $p_{\text{decoy}} = 0.25$ add `1` decoy box and ensure $A_{\text{goal}} \ge \min(A_{\max}, A_0 + 0.015)$.

#### Step 3 — Carapace-Aware Placement (Count Fill + Area-Driven Top-Up)
Each placed synthetic box samples its area from `[box_area_min, box_area_max]` clamped to the remaining headroom `rem = min(a_goal, max_occ_cap) - a_curr` (stopping if `rem < 0.002`), aspect ratio $r = w/h \sim \text{LogUniform}(0.55, 1.80)$ (matching the empirical `p10–p90` range `[0.61, 1.75]`), and center uniformly from unoccluded `body_mask` pixels (`body & ~occ`). Boxes are clipped to image bounds and filled with `NEUTRAL_FILL_RGB = (124, 116, 104)`.

1. **Count-deficit fill:** Place up to $\Delta N$ boxes while `rem >= 0.002`.
2. **Area-driven top-up:** Run up to `6` additional boxes while `rem >= 0.004`. This prevents low-area multi-dot tortoises (such as `10530413`) from meeting $N_{\text{target}}$ with tiny real marks while remaining separable by total occluded area or max box size.

#### Reference Pseudocode (synced with `python/reid/dataset.py`)

```python
def apply_adaptive_occlusion(
    img_rgb: np.ndarray,
    body_mask: np.ndarray,
    real_boxes: list[tuple[int, int, int, int]],
    rng: np.random.Generator,
    max_expand_ratio: float = 0.01,
    max_occ_cap: float = 0.12,
    n_target_min: int = 4,
    n_target_max: int = 12,
    a_target_min: float = 0.04,
    a_target_max: float = 0.12,
    box_area_min: float = 0.005,
    box_area_max: float = 0.030,
    fill_rgb: tuple[int, int, int] = NEUTRAL_FILL_RGB,
) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    body = body_mask > 0
    body_ys, body_xs = np.where(body)
    s_body = max(1, len(body_xs))

    max_extra = int(round(max_expand_ratio * max(h, w)))
    occ = np.zeros((h, w), dtype=bool)
    out = img_rgb.copy()

    # 1. Real tag boxes expanded strictly outward.
    for x1, y1, x2, y2 in real_boxes:
        nx1 = max(0, x1 - int(rng.integers(0, max_extra + 1)))
        ny1 = max(0, y1 - int(rng.integers(0, max_extra + 1)))
        nx2 = min(w, x2 + int(rng.integers(0, max_extra + 1)))
        ny2 = min(h, y2 + int(rng.integers(0, max_extra + 1)))
        out[ny1:ny2, nx1:nx2] = fill_rgb
        occ[ny1:ny2, nx1:nx2] = True

    n0 = len(real_boxes)
    a0 = float((occ & body).sum()) / s_body

    # 2. Sample identity-independent target box count and carapace area ratio.
    n_lo = max(1, int(n_target_min))
    n_hi = max(n_lo, int(n_target_max))
    n_target = int(rng.integers(n_lo, n_hi + 1))

    a_hi = min(float(a_target_max), float(max_occ_cap))
    a_lo = min(float(a_target_min), a_hi)
    a_goal = float(rng.uniform(a_lo, a_hi)) if a_hi > a_lo else a_hi
    delta_n = max(0, n_target - n0)

    if delta_n == 0 and a0 <= max_occ_cap - 0.015 and float(rng.random()) < 0.25:
        delta_n = 1
        a_goal = max(a_goal, min(max_occ_cap, a0 + 0.015))

    def _place_box(rem_frac: float) -> bool:
        if rem_frac < 0.002 or len(body_xs) == 0:
            return False
        free_mask = ~occ[body_ys, body_xs]
        if not free_mask.any():
            return False
        free_idx = np.flatnonzero(free_mask)
        pick = int(free_idx[int(rng.integers(0, len(free_idx)))])
        cx, cy = int(body_xs[pick]), int(body_ys[pick])

        target_area = min(float(rng.uniform(box_area_min, box_area_max)), rem_frac) * s_body
        aspect = float(np.exp(rng.uniform(np.log(0.55), np.log(1.80))))
        bw = max(4, int(round(math.sqrt(target_area * aspect))))
        bh = max(4, int(round(math.sqrt(target_area / aspect))))
        x1 = max(0, cx - bw // 2)
        y1 = max(0, cy - bh // 2)
        x2 = min(w, x1 + bw)
        y2 = min(h, y1 + bh)
        out[y1:y2, x1:x2] = fill_rgb
        occ[y1:y2, x1:x2] = True
        return True

    # 3a. Fill count deficit up to residual area budget.
    for _ in range(delta_n):
        a_curr = float((occ & body).sum()) / s_body
        rem = min(a_goal, max_occ_cap) - a_curr
        if not _place_box(rem):
            break

    # 3b. Area-driven top-up (up to 6 extra boxes while rem >= 0.004).
    for _ in range(6):
        a_curr = float((occ & body).sum()) / s_body
        rem = min(a_goal, max_occ_cap) - a_curr
        if rem < 0.004 or not _place_box(rem):
            break

    return out
```

#### Shortcut Audit (Verification Metric — Completed)
Implemented in [`python/reid/shortcut_audit.py`](../python/reid/shortcut_audit.py) using 5-fold image-level stratified probes (linear + MLP) solely from `[total_boxes, occluded_area_ratio, max_box_area_ratio]`. Full results are recorded in [`reid-baseline-eval.md`](reid-baseline-eval.md) (Section 3):
* On raw `06_final/`, predictability is **`61.3%` MLP (`21` ids) / `58.5%` MLP (`18` ids)** vs. chance `4.8% / 5.6%`.
* After reassigning the `3` heavily occluded outliers (`10030413_paint`, `10130413_paint`, `12430413`) to a held-out stress test, dropping Regime D (`clean_regime_prob=0.0`), lowering jitter (`max_expand_ratio=0.01`), and switching `apply_adaptive_occlusion` to **area-driven residual top-up** (`max_occ_cap=0.12`, `n_target=4..12`, `a_target=0.04..0.12`), probe accuracy dropped to **`16.9%` Linear / `16.8%` MLP** with mean occluded area equalized to **`7.75–8.35%`** across all `18` identities (residual gap driven only by `boxes_mean` on 4 multi-dot tortoises).
* After training, verify the CNN via **Grad-CAM** to confirm attention lies on scute pigmentation rather than neutral rectangles.

---

## 4. Background Cleanup & Other Augmentations

### 4.1 Better Background Removal & Online Background Randomization

Current black-threshold segmentation (`max(R, G, B) > 15` in `python/data/crop_carapace.py`) leaves **bright grey table-shadow halos** attached to many SOPTOM tortoises (e.g., `10030413_paint`, `10230413`, `10430413`, `12430413`) and misses a few corrupted/occluded frames (`10230413_0039`, `10230413_0040` near-empty shadows; `10230413_0206`, `10230413_0208` human hand; `10430413_0236` half-cropped frame).

1. **Clean `body_masks_clean/` generation (one-time offline step):**
   * Run `sam2.1_t.pt` or `yoloe-11l-seg.pt` (`"tortoise"`)—both already present in the repository—over the 981 kept crops to isolate the tortoise cleanly from cast table shadows and hands, and automatically flag/remove empty or severely clipped frames.
2. **Online Background Randomization during training:**
   * Replace pixels where `body_mask == 0` dynamically per training sample:
     * **`50%`:** random crop from tortoise-free regions of enclosure frames (`photo/enclosure/hiv00057_frames/` — grass, soil, wood, deep shadow),
     * **`25%`:** uniform random neutral/earth color or subtle Gaussian noise,
     * **`25%`:** original pure black background.
   * **Runtime benefit:** The Re-ID network learns background invariance directly during training, eliminating any need for background segmentation on the C++ / Verdin NPU edge runtime (Stage-1 `YOLOv8n` rectangular crops feed straight into Stage-2 Re-ID).

### 4.2 Geometric, Photometric & Domain-Bridge Augmentations

| Category | Transform | Policy & Parameters | Rationale |
| :--- | :--- | :--- | :--- |
| **Forbidden** | `RandomHorizontalFlip`, `RandomVerticalFlip` | **Never use** | Carapace scute patterns are chiral/asymmetric; mirroring creates a different biometric identity. |
| **Forbidden** | Aggressive `RandomResizedCrop` (`scale < 0.7`) | **Never use** | Stage-1 YOLO always outputs a full carapace; disjoint sub-crops break positive pairs. |
| **Aspect Ratio** | Square Letterbox (`pad to square` before resize) | **Always (train, val, C++)** | Prevents aspect distortion as tortoises rotate (`1499×2000` vs. `2000×1499`). |
| **Geometry** | Full Rotation (`0–360°`) | `p = 1.0` | Tortoises walk in arbitrary orientations in the enclosure. |
| **Geometry** | Mild Perspective & BBox Jitter | `RandomPerspective(0.15, p=0.3)`, `scale=(0.82, 1.05)`, `translate=0.08` | Mimics camera viewing angle changes and `YOLOv8n` box jitter / grass-edge clipping. |
| **Domain Bridge** | Resolution Degradation + Blur + JPEG | `p = 0.5`: downscale to `48–128 px` then upscale to `224×224`; `GaussianBlur(p=0.3)`; JPEG `quality=40–90 (p=0.4)` | Crucial bridge between `~1800 px` SOPTOM photos and `48×31`–`150×100 px` enclosure video detections. |
| **Photometry** | `ColorJitter` + Directional Shadow | `brightness=0.35`, `contrast=0.35`, `saturation=0.30`, **`hue=0.04`**; linear brightness gradient (`p=0.4`) | Handles white-balance drift and harsh partial sunlight/shadow without distorting natural pigmentation hues. |

---

## 5. Stage-2 Re-ID Implementation & Evaluation Roadmap

1. **Data Finalization & Enclosure Gallery (`python/data/` — completed):**
   * Archived `11230413`, `11430413`, `11630413` to `photo/re-id_excluded/` and merged cleaned body masks (`05_clean_masks_auto/`) with `04_sanitized/` into `photo/re-id_work/06_final/` (`977` images, `21` identities; 4 frames without valid masks dropped).
   * Built the `432`-patch background randomization pool in `photo/re-id_work/05_bg_pool/` (`133` from `encloser` grass + `299` from `finetune_roi960`).
   * Populated `photo/gallery/tortoise_A/selected/` (`25` diverse crops) via `python/data/prepare_gallery.py` (target tortoise B can be added with the same script when available).

2. **Evaluation Protocol & Zero-Shot Baseline (`python/reid/eval.py`):**
   * **Primary Split (Open-Set / Identity-Disjoint):** **5-fold cross-validation across the `18` main SOPTOM identities** (each fold trains on `14–15` identities using **both** lighting sessions and validates on `3–4` unseen SOPTOM identities for `best.pt` selection). Both **`tortoise_A`** (cross-domain enclosure check) and the **3 heavy-occlusion stress-test identities** (`10030413_paint`, `10130413_paint`, `12430413`) are **strictly held out** from training and checkpoint selection, and evaluated separately via `eval.py`.
   * **Gallery vs. Query Split per Test Identity ([`reid-gallery-query-splits.md`](reid-gallery-query-splits.md)):** Uses the manually verified session/lighting boundary frames per tortoise and runs **symmetric bidirectional evaluation** (`Section 1 → Section 2` and `Section 2 → Section 1`, averaged) with no artificial transition gap required. Reports **all-gallery Rank-1 / Rank-5 / mAP**, **prototype/centroid Rank-1** (1 $L_2$-normalized mean gallery vector per identity), and intra- vs. inter-identity cosine-distance separation.
   * **Zero-Shot Baseline First:** Benchmark frozen ImageNet-pretrained `MobileNetV2` and `ResNet18` (and optionally `DINOv2-Small` as an upper reference bound) directly on `06_final/images/` + `photo/gallery/tortoise_A/selected/` before fine-tuning.

3. **Metric Learning Training (`configs/reid.yaml`, `python/reid/train.py`):**
   * **Backbones:** Compare `ResNet18` and `MobileNetV2` (input `224×224` letterbox, **BNNeck** + `128-D` $L_2$-normalized embedding, FP32 `amp=False` on GTX 1060 6GB).
   * **Sampling:** Balanced $P \times K$ batch sampler (`P = 8` identities × `K = 4` images = batch `32`).
   * **Losses to Compare:** Cosine **Batch-Hard / Semi-Hard Triplet Margin Loss** (planned baseline) vs. **Supervised Contrastive (SupCon) / Multi-Similarity Loss**, which typically converges more stably when training on only `16–17` identities per fold.
   * **Overfitting Control:** Differential learning rates (e.g., `1e-4` backbone, `1e-3` BNNeck/head), `AdamW` with weight decay `1e-2`, cosine LR schedule, optional initial backbone warmup freeze, and the full online augmentation pipeline above.

4. **Ablation & Shortcut Verification (for Final Report):**
   * Compare models trained/evaluated on **sanitized (`04_sanitized`) vs. raw unmasked (`02_dedup`)** data to quantify the *Clever Hans* inflation present in unmasked benchmarks.
   * Run the **mask-statistics probe** (Section 3.2) and **Grad-CAM** visualizations to verify genuine scute-pattern reliance.

5. **ONNX Export & Video Pipeline Integration (`python/reid/export.py`, `python/eval/`, `cpp/`):**
   * Export the selected model to static-shape ONNX (`[1, 3, 224, 224]`) and build `artifacts/gallery/` containing the 2 enclosure tortoises + 21 SOPTOM tortoises as distractors.
   * Pair Stage-1 `YOLOv8n` with **track-level temporal embedding aggregation** (averaging $L_2$-normalized embeddings across high-confidence, unoccluded frames of a track and rejecting tiny/blurry boxes) to stabilize identification on `~50×35 px` enclosure crops before porting inference to C++ (`cpp/`).
