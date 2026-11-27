# Stage-1 Detector (`YOLOv8n`): Baseline Training & Enclosure Video Validation

**Related Docs:** [`detector-selection.md`](detector-selection.md) | [`proposal.md`](proposal.md)  
**Training Config & Script:** [`configs/detector.yaml`](../configs/detector.yaml), [`python/detector/train.py`](../python/detector/train.py)

---

## 1. Baseline Training Setup & Results

* **Architecture & Hardware:** `YOLOv8n` (COCO-pretrained `yolov8n.pt`, 73 fused layers, 3.13M parameters) trained locally on Fedora 45 / NVIDIA GTX 1060 6GB (`sm_61`, PyTorch `2.6.0+cu124`, `amp=False` FP32 for numerical stability).
* **Dataset:** Roboflow tortoise dataset (`tortoise.v1-1.yolov8.zip`, single class, predominantly *Gopherus* spp. close-ups): `1,224` train images (`673` unique source stems) / `216` validation images (`207` unique stems; `105` stems overlapped with `train`), mixed aspect ratios.
* **Hyperparameters:** `100` epochs, `imgsz=640`, `rect=False`, `batch=16`, `AdamW` (`lr0=0.002`).
* **Validation Metrics (Roboflow `valid` split, 216 images / 238 instances):**
  * **Precision:** `0.987`
  * **Recall:** `0.967`
  * **mAP@0.5:** `0.988`
  * **mAP@0.5:0.95:** `0.866` (`5.4 ms` inference/frame on GTX 1060 6GB)
  * *Caveat:* Metrics were optimistic due to train/val source-stem overlap (`105/207`) and narrow domain diversity.

---

## 2. Validation on Target Enclosure Videos (Failure)

* **Test Data:** Two `1920×1080` (~4 FPS effective) field recordings of *Testudo hermanni* in the target enclosure: `hiv00057_opraveno.mp4` (`1,377` frames) and `hiv00059_opraveno.mp4` (`1,345` frames).
* **Inference Config:** `best.pt` at `imgsz=(384, 640)`, `conf=0.25`, `iou=0.60`.
* **Result:** **Failure** — only **`1` detection across all `2,722` frames** (`hiv00059_opraveno` frame 1041, `conf=0.43`, box `~5% × 7%` of frame). Diagnostic inference on a clearly visible tortoise frame (`v57_f500`) down to `conf=0.01` across `imgsz=(384, 640)`, `640`, and `1280` produced `0` detections.

---

## 3. Scale vs. Domain-Shift Isolation (ROI Crop Experiment)

* **Hypothesis:** Failure on 1080p enclosure footage could be caused by small apparent target size (`~32×27 px` when downscaled to `640×384`).
* **Test:** Applied a static ROI crop around the active enclosure zone (`x=480, y=390, 840×440`), enlarging the tortoise to ~`20%` of frame width, and re-ran inference (`imgsz=(384, 640)`, `conf=0.25`, `iou=0.60`) over all `2,722` frames.
* **Result:** Detection rate remained near zero:
  * `hiv00057_opraveno.mp4`: `2 / 1,377` frames (`0.1%`, `avg_conf=0.454`)
  * `hiv00059_opraveno.mp4`: `2 / 1,345` frames (`0.1%`, `avg_conf=0.351`)
  * Centered, sharp tortoise in `v57_f500` still yielded `0` detections.
* **Conclusion:** Target scale is **not** the primary bottleneck; failure is caused by **domain shift** (*Gopherus* close-ups on sand/soil vs. patterned *Testudo hermanni* in grass and deep shadow).

---

## 4. Video 1 Frame Export & Off-the-Shelf Auto-Labeling Probe

* **Adaptive Frame Export ([`python/data/extract_frames.py`](../python/data/extract_frames.py)):** Extracted `107` full-resolution (`1920×1080`) JPEG frames from `hiv00057_opraveno.mp4` (`1,377` native frames, `344.90 s`) into `photo/enclosure/hiv00057_frames/` (with `manifest.csv`):
  * **Motion interval (`1:10–2:30`, `70.0–150.0 s`):** `1.0 FPS` (`81` frames) covering the active tortoise trajectory without 4 FPS near-duplicates.
  * **Static / post-disappearance intervals (`0:00–1:10` and `2:30–5:45`):** `0.1 FPS` (`7` pre-motion + `19` post-motion = `26` frames) to capture background/lighting drift and the stationary tortoise without dominating the dataset.
  * **Full-frame preservation:** Kept at `1920×1080` rather than pre-cropped to `x=480, y=390, 840×440`, because near `2:30` the moving tortoise enters tall grass around `x≈440` (left of `x=480`) and the stationary second tortoise sits under the right platform outside that ROI.
* **Off-the-Shelf Pretrained Model Evaluation:** Tested Ultralytics `yolov8m-oiv7.pt` (Open Images V7 classes `Tortoise`/`Turtle`/`Sea turtle`) and prompt-free `yoloe-11l-seg-pf.pt` on representative frames (`f0040`, `f0399`, `f0499`, `f0519`, `f0798`; `iou=0.60`):
  * **Full-frame (`1920×1080` at `imgsz=1280`, `conf=0.10` / `imgsz=(384, 640)`, `conf=0.05`) & downscaled `640×360` (`imgsz=640`, `conf=0.05`):** Both `yolov8m-oiv7` and `yoloe-11l-seg-pf` produced **`0` target detections** across all tested frames.
  * **Wide crop (`1100×500`, `imgsz=640`, `conf=0.05`) on `v57_f0519`:** `yolov8m-oiv7` yielded a weak hit (`Tortoise: 0.060`), while `yoloe-11l-seg-pf` localized the tortoise but misclassified it (`pigeon: 0.414`).
  * **Static ROI crop (`x=480, y=390, 840×440`, `imgsz=(384, 640)`, `conf=0.05`):** `yolov8m-oiv7` improved on unobstructed grass frames (`v57_f0499`: `Tortoise: 0.294`; `v57_f0519`: `Tortoise: 0.101`; pre-resizing ROI to `640×336` lowered scores to `0.168` and `0.085`), but still missed the shadowed tortoise near the shelter (`v57_f0399`: `0` detections). `yoloe-11l-seg-pf` continued to misclassify the localized tortoise (`bonnet: 0.620`, `rodent: 0.580`, `pet: 0.523`).
* **Conclusion:** Neither `yolov8m-oiv7` nor prompt-free `yoloe-11l-seg-pf` provides reliable unsupervised pseudo-labels across shadowed/occluded poses, and the stationary tortoise lies outside the `840×440` ROI. Generating training annotations therefore requires either OpenCV median background subtraction + tracking (paired with static-tortoise handling), a text-prompted VLM/detector (`yoloe-11l-seg` / `Grounding DINO`), or manual annotation of the `107` exported frames.

---

## 5. Video 1 Manual Annotation & ROI Fine-Tuning (`960×544`)

* **Annotation & Export ([`python/data/export_label_studio.py`](../python/data/export_label_studio.py)):** Manually annotated all `107` frames from `hiv00057_opraveno.mp4` in Label Studio (`171` tortoise boxes total: `43` frames with `1` box, `64` frames with `2` boxes).
  * **Box Envelope & Target Scale:** Across all `171` annotations, boxes span `x=[384.5, 1116.4], y=[472.9, 712.5]` px in `1920×1080` (meaning the earlier `x=480` ROI would clip the moving tortoise on the left). The stationary tortoise in the shelter entrance measures only `47.8×30.6 px` (min) to `54.8×38.0 px` (`p10`; median `62.3×38.0 px`).
* **Native-Resolution ROI Dataset ([`python/data/prepare_yolo.py`](../python/data/prepare_yolo.py)):** Cropped all `107` frames to a static 16:9 ROI **`960×540` at `x=270, y=320`** (`0` clipped boxes; ≥`114 px` horizontal and ≥`147 px` vertical margin), and applied a stratified temporal split (`85` train / `133` boxes, `22` valid / `38` boxes) into `photo/enclosure/finetune_roi960/`.
* **Fine-Tuning Setup ([`configs/detector_finetune.yaml`](../configs/detector_finetune.yaml), [`python/detector/train.py`](../python/detector/train.py)):** Resumed fine-tuning from baseline `artifacts/runs/yolov8n_tortoise/weights/best.pt` at **`imgsz=960, rect=True`** (effective `960×544` input — preserving **`1:1` native pixel resolution** on the tiny static tortoise), `batch=8`, `amp=False` (FP32), `AdamW` (`lr0=0.002` auto-selected), `scale=0.25`, `patience=20` (`2.88 GB` VRAM on GTX 1060 6GB). Early stopping triggered at epoch `58`; best weights saved at epoch `38` (`artifacts/runs/yolov8n_tortoise_roi960/weights/best.pt`).
* **Validation Metrics (Video 1 ROI `valid` split, `22` images / `38` instances):**
  * **Precision:** `0.994`
  * **Recall:** `0.974`
  * **mAP@0.5:** `0.998`
  * **mAP@0.5:0.95:** `0.775` (`7.4 ms` inference / `0.3 ms` preprocess / `0.5 ms` postprocess per frame on GTX 1060 6GB)
* **Full-Video Evaluation (`960×540` ROI @ `imgsz=(544, 960)`, `conf=0.25`, `iou=0.60`):**
  * **`hiv00057_opraveno.mp4` (Video 1):** `1,377 / 1,377` frames with detections (**`100.0%`**), `1,897` total boxes, `avg_conf=0.854` (`1` det: `859` frames, `2` dets: `516`, `3` dets: `2`), up from `0.1%` baseline. Rendered output: `artifacts/runs/yolov8n_tortoise_roi960/eval_videos/hiv00057_opraveno_roi960.mp4`.
  * **`hiv00059_opraveno.mp4` (Unseen Video 2):** `1,117 / 1,345` frames with detections (**`83.0%`**), `1,141` total boxes, `avg_conf=0.814` (`0` dets: `228` frames, `1` det: `1,093`, `2` dets: `24`), up from `0.1%` baseline. Spot-checked frames (`f0100`, `f0600`, `f1041`, `f1200`) confirm detections on both the sheltered tortoise (`0.85–0.87`) and the grass-occluded moving tortoise (`0.84` clear, `0.33` behind grass blades) with zero false positives on the reflective water dish. Rendered output: `artifacts/runs/yolov8n_tortoise_roi960/eval_videos/hiv00059_opraveno_roi960.mp4`.

---

## 6. Next Steps

1. Visually review `hiv00059_opraveno_roi960.mp4` and annotate a small validation subset of **Video 2 (`hiv00059_opraveno.mp4`)** frames to measure formal `mAP@0.5`, recall, and false-positive rate on unseen footage.
2. Benchmark whether downscaling the `960×540` ROI to `640×384` (`1.5×`, static tortoise `~37×25 px`) retains sufficient recall for Verdin NPU compute targets, or export ONNX at `[544, 960]` for native-resolution detection.
3. Integrate the fine-tuned Stage-1 detector with Stage-2 carapace Re-ID cropping and temporal tracking (`cpp/` / `python/eval/`).
