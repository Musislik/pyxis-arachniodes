# Stage-2 Re-ID: Manual Gallery / Query Session Splits

**Related Docs:** [`reid-training-plan.md`](reid-training-plan.md) | [`reid-data-prep.md`](reid-data-prep.md)  
**Source Data:** `photo/re-id_work/06_final/images/` (`18` main SOPTOM identities, `906` images + `3` heavy-occlusion stress-test identities, `71` images) + `photo/gallery/tortoise_A/selected/` (`25` images)

---

## Split Convention

For each tortoise, the **`First Query Frame`** column specifies the first frame of the second capture session / lighting change:

* All frames **strictly before** `First Query Frame` form **Section 1**.
* `First Query Frame` and all frames **after** it form **Section 2**.
* If a tortoise has no distinct session/lighting break (a single uniform sequence), leave the column blank (or set `auto`) — `eval.py` automatically falls back to the 50/50 **`Midpoint (fallback)`** frame.
* If a tortoise spans 3+ sessions or needs special handling, record it in the **`Notes`** column.

---

## Policy: Training vs. Evaluation Usage

1. **Training (5-Fold Open-Set Split Across Identities) — Always Use BOTH Sections Together:**
   * For every training identity (`14–15` main identities per fold across `18` main SOPTOM identities), **all images from both Section 1 and Section 2 are included in training**.
   * The three heavily occluded identities (`10030413_paint`, `10130413_paint`, `12430413`; `71` images, `14–18%` masked carapace area) are **reassigned to a separate heavy-occlusion stress test** (`eval.py` only, excluded from both training and `best.pt` validation selection) so they do not dominate occlusion matching or force excessive synthetic erasing on the remaining `18` identities.
   * Seeing the same training tortoise under two different lighting / camera white-balance setups is a major advantage — it directly teaches the network **cross-lighting invariance**.
   * The split frames in the table below **do not split train vs. test** (test identities are completely unseen during training); they are used **exclusively to partition Gallery vs. Query on unseen test identities during evaluation**.

2. **Evaluation (Gallery vs. Query on Unseen Test Identities) — Symmetric Bidirectional Protocol (`1 → 2` & `2 → 1`):**
   * **Why NOT align lighting colors across identities:** Some tortoises start in cooler lighting and transition to warmer lighting, while others go in the opposite order. Keeping this natural mix is **beneficial, not a flaw**: both lighting conditions appear in both Gallery and Query across different identities. If a model attempts a white-balance shortcut, it will match a *different* tortoise captured under the same lighting and its Rank-1 score will drop—forcing genuine carapace-pattern matching.
   * **Why NOT manually pick only the larger section for Gallery:** Because section sizes vary (e.g., `11730413`: `43` vs. `8`), `eval.py` runs **both directions** for every fold and averages them:
     * **Direction A:** `Section 1 = Gallery`, `Section 2 = Query`
     * **Direction B:** `Section 2 = Gallery`, `Section 1 = Query`
   * This eliminates bias from unequal section sizes and lighting order, ensuring every test image serves once as a `Query` against the opposite lighting condition in `Gallery`.
   * **Metrics invariant to gallery size imbalance:** Alongside standard **all-gallery Rank-1 / mAP** (each gallery image as a separate entry), `eval.py` also reports **prototype/centroid Rank-1** (each identity in the gallery represented by a single $L_2$-normalized mean embedding of its Gallery section), removing gallery-size skew and mirroring the target C++ runtime.

---

## SOPTOM (`06_final/images/`)

| Identity | Count | First Frame | Last Frame | Midpoint (fallback) | First Query Frame | Notes |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `10030413_paint` | 17 | `10030413_paint_0000.png` | `10030413_paint_0115.png` | `10030413_paint_0064.png` | | heavy-occlusion stress test (excluded from train/val) |
| `10130413_paint` | 19 | `10130413_paint_0000.png` | `10130413_paint_0102.png` | `10130413_paint_0061.png` | `10130413_paint_0063.png` | heavy-occlusion stress test (excluded from train/val) |
| `10230413` | 78 | `10230413_0000.png` | `10230413_0285.png` | `10230413_0138.png` | `10230413_0112.png` | |
| `10330413` | 58 | `10330413_0000.png` | `10330413_0274.png` | `10330413_0143.png` | `10330413_0117.png` | |
| `10430413` | 74 | `10430413_0000.png` | `10430413_0332.png` | `10430413_0183.png` | `10430413_0151.png` | |
| `10530413` | 40 | `10530413_0000.png` | `10530413_0252.png` | `10530413_0171.png` | `10530413_0158.png` | |
| `10630413` | 48 | `10630413_0000.png` | `10630413_0299.png` | `10630413_0116.png` | `10630413_0158.png` | |
| `10730413` | 69 | `10730413_0000.png` | `10730413_0282.png` | `10730413_0166.png` | `10730413_0151.png` | |
| `10830413` | 51 | `10830413_0000.png` | `10830413_0244.png` | `10830413_0130.png` | `10830413_0104.png` | |
| `10930413` | 80 | `10930413_0000.png` | `10930413_0275.png` | `10930413_0116.png` | `10930413_0157.png` | |
| `11030413` | 21 | `11030413_0000.png` | `11030413_0212.png` | `11030413_0134.png` | `11030413_0134.png` | |
| `11130413` | 39 | `11130413_0000.png` | `11130413_0254.png` | `11130413_0116.png` | `11130413_0125.png` | |
| `11330413` | 53 | `11330413_0000.png` | `11330413_0274.png` | `11330413_0139.png` | `11330413_0139.png` | |
| `11530413` | 19 | `11530413_0000.png` | `11530413_0248.png` | `11530413_0155.png` | `11530413_0114.png` | |
| `11730413` | 51 | `11730413_0000.png` | `11730413_0218.png` | `11730413_0085.png` | `11730413_0131.png` | |
| `11830413` | 22 | `11830413_0000.png` | `11830413_0245.png` | `11830413_0139.png` | `11830413_0135.png` | |
| `11930413` | 48 | `11930413_0000.png` | `11930413_0276.png` | `11930413_0116.png` | `11930413_0151.png` | |
| `12130413` | 56 | `12130413_0000.png` | `12130413_0254.png` | `12130413_0102.png` | `12130413_0125.png` | |
| `12230413` | 54 | `12230413_0000.png` | `12230413_0279.png` | `12230413_0109.png` | `12230413_0126.png` | |
| `12330413` | 45 | `12330413_0000.png` | `12330413_0290.png` | `12330413_0126.png` | `12330413_0170.png` | |
| `12430413` | 35 | `12430413_0000.png` | `12430413_0236.png` | `12430413_0115.png` | `12430413_0143.png` | heavy-occlusion stress test (excluded from train/val) |

---

## Enclosure Gallery (`photo/gallery/tortoise_A/selected/`)

| Identity | Count | First Frame | Last Frame | Midpoint (fallback) | First Query Frame | Notes |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `tortoise_A` | 25 | `DSC04232.png` | `DSC04312.png` | `DSC04291.png` | | soil/shelter vs. grass/shade |
