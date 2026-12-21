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
* **Target Enclosure Gallery & Background Pool (ready):** `photo/gallery/turtle_A/selected/` (`25` diverse crops of enclosure tortoise A) and `photo/re-id_work/05_bg_pool/` (`432` tortoise-free `256×256` enclosure background patches: `133` grass + `299` enclosure video).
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
* Validation and test evaluations run deterministically on `04_sanitized/` without synthetic erasing.

### 2.3 Outward-Only Jitter of Real Tag Masks (Monotonic Expansion)

Rather than feeding static pre-baked rectangles from `06_final/images/` during training, the training loader reads directly from the unified `photo/re-id_work/06_final/` directory:
* the clean unmasked crop (`06_final/unmasked/<id>/<file>`),
* the clean tortoise body mask (`06_final/body_masks/<id>/<file>`), and
* the reviewed binary tag mask (`06_final/tag_masks/<id>/<file>`).

Before applying synthetic `RandomErasing`, each connected component of the real tag mask is converted to its baseline bounding box using `base_pad_px = 4` (guaranteeing complete coverage of the tag edge) and then **expanded strictly outward** by independent non-negative random margins on all four sides:

$$\Delta_{\text{side}} \sim \text{Uniform}\!\left(0,\; \alpha \cdot \max(H, W)\right), \quad \text{side} \in \{\text{left}, \text{top}, \text{right}, \text{bottom}\}, \quad \Delta_{\text{side}} \ge 0$$

* **Why strictly outward ($\Delta_{\text{side}} \ge 0$):** Shrinking a box even by a few pixels could expose colored paint edges or metallic tag rims, re-enabling shortcut learning.
* **Scale-invariant parameterization:** Because native crops are `~1800–2000 px` and get resized to `224×224` (`~8×` downscale), fixed `4–12 px` jitter in native coordinates would shrink to `< 1.5 px` at network input. Using $\alpha \in [0.015, 0.025]$ corresponds to `0–45 px` in native space (`~0–5 px` at `224×224`)—large enough to break exact mask-geometry memorization without swallowing the carapace.
* **Safety clamp:** Expanded boxes are clipped to image bounds `[0, W] × [0, H]` and constrained so total expanded real-mask area inside `body_mask` does not exceed $A_{\max}$ (if an expansion sample exceeds a per-box growth budget, resample $\Delta$).

---

## 3. Exact Procedure: Budget-Aware, Distribution-Matching Online `RandomErasing`

### 3.1 Why Unconditional `RandomErasing` Fails

Adding a fixed number of random rectangles (e.g., `1–6` boxes) unconditionally to every image does **not** eliminate the masking shortcut:
* Clean tortoises (`11030413`) end up with `1–6` boxes (`~1–5%` area).
* Painted tortoises (`10030413_paint`) end up with `15–20` boxes (`~10–15%` area)—still linearly separable by box count or grey pixel fraction.
* Large-patch tortoises (`12430413`, already `10–15%` masked) risk losing `> 25–30%` of their carapace pattern.

### 3.2 Target-Budget Conditioning Algorithm

Instead of adding a fixed increment on top of existing masks, every training sample draws a **target occlusion profile independent of identity**, and synthetic boxes are added only to fill the **residual deficit** up to a hard occlusion cap.

#### State Measurement (Relative to `body_mask`)
Let $M_{\text{body}} \in \{0, 1\}^{H \times W}$ be the clean tortoise mask (area $S_{\text{body}} = \sum M_{\text{body}}$), and let $B_{\text{real}}$ be the list of outward-jittered real tag boxes from Section 2.3. Let $M_{\text{occ}} \in \{0, 1\}^{H \times W}$ be the union binary mask of all boxes in $B_{\text{real}}$ intersected with $M_{\text{body}}$. Measure:

* Current box count: $N_0 = |B_{\text{real}}|$
* Current carapace occlusion fraction: $A_0 = \dfrac{\sum (M_{\text{occ}} \land M_{\text{body}})}{S_{\text{body}}}$
* Current largest single-box fraction (within carapace): $M_0 = \max_{b \in B_{\text{real}}} \dfrac{\text{area}(b \cap M_{\text{body}})}{S_{\text{body}}}$ (or `0` if $B_{\text{real}} = \emptyset$)
* Hard occlusion ceiling: **$A_{\max} = 0.22$** (`22%` of visible tortoise area; prevents destroying biometric texture on heavily masked individuals).

*(Note: Using $S_{\text{body}}$ instead of full $H \times W$ makes occlusion fractions invariant to letterbox padding and crop aspect ratio. Since a tortoise typically occupies `~55–65%` of its tight crop, `10%` of full image area corresponds to `~15–18%` of $S_{\text{body}}$.)*

#### Step 1 — Sample an Identity-Independent Target Occlusion Regime
Draw one target regime from a fixed mixture that spans all real regimes observed in SOPTOM:

| Regime | Prob. | Mimics | Target Count $N_{\text{target}}$ | Target Carapace Area $A_{\text{target}}$ | Synthetic Box Area Range (of $S_{\text{body}}$) | Large-Box Requirement |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **A: Light / Standard** | `0.45` | Most SOPTOM turtles (`1–4` tags) | `UniformInt(1, 5)` | `Uniform(0.015, 0.06)` | `0.004 – 0.030` | None |
| **B: Multi-Patch (Paint)** | `0.30` | `10030413_paint`, `10130413_paint`, `10430413` | `UniformInt(6, 16)` | `Uniform(0.07, 0.16)` | `0.003 – 0.025` | None |
| **C: Large-Patch (Scar)** | `0.20` | `12430413` | `UniformInt(2, 6)` | `Uniform(0.10, 0.20)` | `1` large (`0.08 – 0.16`) + small (`0.004 – 0.020`) | At least 1 box with area $\ge 0.07$ |
| **D: Clean / Minimal** | `0.05` | Enclosure inference (`0` artificial tags) | `0` | `0.0` | — | None |

*Note on Regime D (`p = 0.05`):* Target enclosure tortoises carry no artificial masks at inference time. Keeping a small `5%` clean-regime weight (or running an ablation with `p_D = 0.0` vs. `0.05`) tests whether exposure to zero-mask examples improves enclosure calibration without leaking identity on the 3 clean SOPTOM turtles.

#### Step 2 — Compute Residual Budget & Guard Conditions
Clamp target area to the hard cap: $A_{\text{goal}} = \min(A_{\text{target}}, A_{\max})$.

1. **Residual count and area:**
   $$\Delta N = \max(0,\; N_{\text{target}} - N_0), \qquad \Delta A = \max(0,\; A_{\text{goal}} - A_0)$$
2. **Large-box guard (prevents double-occluding `12430413`):**
   * In Regime C, a synthetic large box (`0.08–0.16` of $S_{\text{body}}$) is generated **only if** $M_0 < 0.07$ **and** $A_0 + 0.08 \le A_{\max}$. If the tortoise already has a large real mask, skip the synthetic large box and only top up with small boxes if $\Delta A > 0.01$.
3. **Anti-memorization decoy for already-heavy tortoises:**
   * If a tortoise already satisfies the sampled target ($\Delta N = 0$ or $\Delta A \le 0.005$, e.g., `10030413_paint` when Regime A is sampled), it still receives outward expansion jitter on its real boxes (Section 2.3). Additionally, with probability $p_{\text{decoy}} = 0.25$, if $A_0 \le A_{\max} - 0.025$, add `1` small decoy box (`0.005–0.020` of $S_{\text{body}}$) so its mask topology is never completely static across epochs.

#### Step 3 — Carapace-Aware Placement & Termination
For each synthetic box to be added (large box first if required by Regime C, then remaining $\Delta N$ small/medium boxes):
1. Check current occluded carapace fraction $A_{\text{curr}}$ from the union mask $M_{\text{occ}}$. Stop immediately if $A_{\text{curr}} \ge A_{\text{goal}}$ or $A_{\text{curr}} \ge A_{\max}$.
2. Sample target box area $a_{\text{box}}$ from the regime's range, clamped to $\min(a_{\text{box}},\; A_{\max} - A_{\text{curr}})$ (if the remaining headroom is `< 0.002`, stop).
3. Sample aspect ratio $r = w/h \sim \text{LogUniform}(0.55, 1.80)$ (matching the empirical `p10–p90` range `[0.61, 1.75]` of real tag masks). Compute $w = \sqrt{a_{\text{box}} S_{\text{body}} \cdot r}$ and $h = \sqrt{a_{\text{box}} S_{\text{body}} / r}$.
4. Sample box center $(c_x, c_y)$ uniformly from pixels where `M_body == 1` and `M_occ == 0` (up to `10` retries so synthetic boxes cover actual carapace texture rather than background or already-masked pixels).
5. Clip box to image bounds, update $M_{\text{occ}}$, and fill pixels with `NEUTRAL_FILL_RGB = (124, 116, 104)`.

#### Reference Pseudocode

```python
def apply_adaptive_occlusion(
    img_rgb: np.ndarray,
    body_mask: np.ndarray,
    real_tag_mask: np.ndarray,
    rng: np.random.Generator,
    base_pad_px: int = 4,
    max_expand_ratio: float = 0.02,
    max_occ_cap: float = 0.22,
    fill_rgb: tuple[int, int, int] = (124, 116, 104),
) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    body = body_mask > 0
    s_body = max(1, int(body.sum()))

    # 1. Real tag boxes with strictly outward random expansion
    real_boxes = compute_mask_bboxes(real_tag_mask, pad_px=base_pad_px, min_area=16)
    max_extra = int(round(max_expand_ratio * max(h, w)))
    occ = np.zeros((h, w), dtype=bool)
    max_box_frac = 0.0
    out = img_rgb.copy()

    for x1, y1, x2, y2 in real_boxes:
        nx1 = max(0, x1 - int(rng.integers(0, max_extra + 1)))
        ny1 = max(0, y1 - int(rng.integers(0, max_extra + 1)))
        nx2 = min(w, x2 + int(rng.integers(0, max_extra + 1)))
        ny2 = min(h, y2 + int(rng.integers(0, max_extra + 1)))
        out[ny1:ny2, nx1:nx2] = fill_rgb
        box_body_area = int(body[ny1:ny2, nx1:nx2].sum())
        max_box_frac = max(max_box_frac, box_body_area / s_body)
        occ[ny1:ny2, nx1:nx2] = True

    n0 = len(real_boxes)
    a0 = float((occ & body).sum()) / s_body

    # 2. Sample identity-independent target occlusion regime
    u = rng.random()
    need_large = False
    if u < 0.45:  # Regime A: Light / Standard
        n_target = int(rng.integers(1, 6))
        a_target = float(rng.uniform(0.015, 0.06))
        small_range = (0.004, 0.030)
    elif u < 0.75:  # Regime B: Multi-Patch (Paint-like)
        n_target = int(rng.integers(6, 17))
        a_target = float(rng.uniform(0.07, 0.16))
        small_range = (0.003, 0.025)
    elif u < 0.95:  # Regime C: Large-Patch (Scar-like)
        n_target = int(rng.integers(2, 7))
        a_target = float(rng.uniform(0.10, 0.20))
        small_range = (0.004, 0.020)
        need_large = (max_box_frac < 0.07) and (a0 + 0.08 <= max_occ_cap)
    else:  # Regime D: Clean / Minimal
        return out

    a_goal = min(a_target, max_occ_cap)
    delta_n = max(0, n_target - n0)

    # Anti-memorization decoy if already at/above target
    if delta_n == 0 and a0 <= max_occ_cap - 0.025 and rng.random() < 0.25:
        delta_n = 1
        a_goal = min(max_occ_cap, a0 + 0.020)

    # 3. Place synthetic boxes inside body_mask up to residual budget
    box_specs: list[tuple[float, float]] = []
    if need_large:
        box_specs.append((0.08, 0.16))
        delta_n = max(0, delta_n - 1)
    box_specs.extend([small_range] * delta_n)

    for lo, hi in box_specs:
        a_curr = float((occ & body).sum()) / s_body
        rem = min(a_goal, max_occ_cap) - a_curr
        if rem < 0.002:
            break

        avail_ys, avail_xs = np.where(body & ~occ)
        if len(avail_xs) == 0:
            break

        target_area = min(float(rng.uniform(lo, hi)), rem) * s_body
        aspect = float(np.exp(rng.uniform(np.log(0.55), np.log(1.80))))
        bw = max(4, int(round(np.sqrt(target_area * aspect))))
        bh = max(4, int(round(np.sqrt(target_area / aspect))))

        idx = int(rng.integers(0, len(avail_xs)))
        cx, cy = int(avail_xs[idx]), int(avail_ys[idx])
        x1 = max(0, cx - bw // 2)
        y1 = max(0, cy - bh // 2)
        x2 = min(w, x1 + bw)
        y2 = min(h, y1 + bh)

        out[y1:y2, x1:x2] = fill_rgb
        occ[y1:y2, x1:x2] = True

    return out
```

#### Shortcut Audit (Verification Metric)
Before full training, sample 10 augmented passes of the training set and fit a simple **logistic regression / random forest** predicting tortoise identity solely from `[total_boxes, occluded_area_ratio, max_box_area_ratio]`:
* On raw `04_sanitized/` without adaptive erasing, accuracy will be far above chance (`1/21 ≈ 4.8%`).
* After adaptive budget-aware erasing, predictability from mask statistics must drop sharply toward chance; additionally, verify the trained Re-ID model via **Grad-CAM** to confirm attention lies on scute pigmentation rather than neutral rectangles.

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
   * Populated `photo/gallery/turtle_A/selected/` (`25` diverse crops) via `python/data/prepare_gallery.py` (target tortoise B can be added with the same script when available).

2. **Evaluation Protocol & Zero-Shot Baseline (`python/reid/eval.py`):**
   * **Primary Split (Open-Set / Identity-Disjoint):** **5-fold cross-validation across the `18` main SOPTOM identities** (each fold trains on `14–15` identities using **both** lighting sessions and validates on `3–4` unseen SOPTOM identities for `best.pt` selection). Both **`turtle_A`** (cross-domain enclosure check) and the **3 heavy-occlusion stress-test identities** (`10030413_paint`, `10130413_paint`, `12430413`) are **strictly held out** from training and checkpoint selection, and evaluated separately via `eval.py`.
   * **Gallery vs. Query Split per Test Identity ([`reid-gallery-query-splits.md`](reid-gallery-query-splits.md)):** Uses the manually verified session/lighting boundary frames per tortoise and runs **symmetric bidirectional evaluation** (`Section 1 → Section 2` and `Section 2 → Section 1`, averaged) with no artificial transition gap required. Reports **all-gallery Rank-1 / Rank-5 / mAP**, **prototype/centroid Rank-1** (1 $L_2$-normalized mean gallery vector per identity), and intra- vs. inter-identity cosine-distance separation.
   * **Zero-Shot Baseline First:** Benchmark frozen ImageNet-pretrained `MobileNetV2` and `ResNet18` (and optionally `DINOv2-Small` as an upper reference bound) directly on `06_final/images/` + `photo/gallery/turtle_A/selected/` before fine-tuning.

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
