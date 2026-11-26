# Stage-1 Tortoise Detector Selection for Embedded Tracking and Re-Identification

**Target Platforms:** Toradex Verdin i.MX8M Plus / i.MX8M Mini & Verdin i.MX95  
**Pipeline Role:** Stage-1 Localization of Small, Overlapping Tortoises for Tracking and Stage-2 Re-Identification

---

## 1. Executive Summary

For detecting **small, frequently overlapping** Hermann's tortoises (*Testudo hermanni*) on Toradex Verdin i.MX8M and i.MX95 modules while preserving compute headroom for downstream tracking and **Stage-2 Carapace Re-Identification (Re-ID)**, **`YOLOv8n` at rectangular input resolution $640 \times 384$ (INT8, decoupled C++ NMS)** is selected as the primary architecture.

Standard low-resolution mobile detectors ($320 \times 320$) collapse small tortoises onto sub-cell feature-map strides, causing severe recall drops and bounding-box jitter that break tracking and corrupt Re-ID crops. Conversely, default square $640 \times 640$ YOLO inference wastes ~44% of NPU compute on 16:9 letterboxing padding. Pairing a **$640 \times 384$ `YOLOv8n`** (optionally substituting `SiLU` with `ReLU`/`LeakyReLU` on i.MX8M Plus) with **keyframe detection (3–5 Hz) + CPU tracking** delivers high small-object and occlusion robustness while leaving the majority of the SoM budget free for Stage-2 Re-ID.

---

## 2. System Constraints: Detection, Tracking, and Stage-2 Re-ID

In this pipeline, the detector feeds both a multi-object tracker and an embedding-based Re-ID network:

1. **Stage-2 Compute Multiplier:** For every processed frame containing $K$ tortoises, the system runs **1 detector pass + $K$ Stage-2 Re-ID passes** (e.g., MobileNetV2 generating 128-D $L_2$-normalized embeddings) plus cosine-similarity gallery matching and track state updates.
2. **Small Target Stride Physics:** Modern one-stage detectors (`YOLOv8n`, `NanoDet-Plus`) detect smallest objects on the **P3** feature map (**stride 8**); `SSDLite-MobileNetV2` starts at stride 16. If a tortoise spans $50 \times 50\text{ px}$ in a 1080p frame, downscaling the frame to $320 \times 320$ shrinks the target to ~$8 \times 8\text{ px}$—a single $1 \times 1$ grid cell on P3—causing missed detections and large quantization jitter in track coordinates. At $640 \times 384$, the same tortoise covers ~$17 \times 17\text{ px}$ (~$2 \times 2$ to $3 \times 3$ P3 cells), preserving stable localization.
3. **High-Resolution Re-ID Cropping:** Regardless of detector input size, Stage-2 Re-ID crops must always be extracted from the **original full-resolution camera frame** using rescaled bounding-box coordinates so fine epidermal scute textures are preserved.
4. **Overlap & Occlusion Resilience:** Tortoises frequently climb over each other or partially hide under foliage/rocks. The detector must separate adjacent carapaces without merging them or eroding crop boundaries.

---

## 3. Target Hardware Constraints: Verdin i.MX8M vs. Verdin i.MX95

| Parameter | Verdin i.MX8M **Mini** | Verdin i.MX8M **Plus** *(Quad/Dual)* | Verdin **i.MX95** |
| :--- | :--- | :--- | :--- |
| **CPU** | 4× Arm Cortex-A53 | 4× Arm Cortex-A53 | Up to 6× Arm Cortex-A55 |
| **NPU** | **None** (CPU-only) | Vivante VIP8000 (**2.3 TOPS**) | NXP eIQ Neutron N3-1024S (**2.0 TOPS**) |
| **NPU Delegate** | XNNPACK / ONNX Runtime (CPU) | TFLite + `libvx_delegate.so` | TFLite + `libneutron_delegate.so` |
| **Required Precision** | INT8 / FP32 | **Full static INT8** | **Full static INT8** |
| **Key Constraints** | Strictly GFLOP-bound | `SiLU`, DFL reshapes, and on-graph NMS risk Cortex-A53 CPU fallback | Native Ultralytics `format="nxp"` export; keep NMS off-NPU |

### Hardware Bottleneck Mitigation
* **Rectangular Input ($640 \times 384$ vs. $640 \times 640$):** For 16:9 enclosure cameras (1280×720 / 1920×1080), letterboxing into $640 \times 640$ wastes ~43.75% of all NPU operations on padding bars ($640 \times 360$ active area). Using **$640 \times 384$** (divisible by 32) preserves identical pixel density on the tortoises while cutting FLOPs and DDR bandwidth by **40%**.
* **VIP8000 Fallback Prevention (i.MX8M Plus):** Validate full-graph NPU delegation via `benchmark_model --external_delegate_path=/usr/lib/libvx_delegate.so`. If `SiLU` activations trigger CPU fallback on Vivante VIP8000, replace `SiLU` with `ReLU6` or `LeakyReLU` in the model definition prior to fine-tuning.
* **Decoupled Detection Cadence:** Because tortoises move slowly, running the detector at **3–5 Hz** (every 200–330 ms) rather than 30 Hz keeps $640 \times 384$ NPU occupancy low even on i.MX8M Plus, while a lightweight CPU tracker bridges intermediate frames.

---

## 4. Candidate Model Comparison

Compute figures at **$640 \times 384$** are scaled proportionally by spatial area ($0.60\times$) from published $640 \times 640$ (or $416 \times 416$) benchmarks:

| Model | Input Size | Params | Compute (GFLOPs) | Small + Overlap Fit | Core Ops & Activations | i.MX8M Plus NPU Fit | i.MX95 Neutron Fit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SSDLite-MobileNetV2** | $320 \times 320$ | ~4.3M | ~1.5 G | **Poor** *(stride 16, anchor-based)* | `Conv2D`, `DWConv2D`, `ReLU6` | **Excellent** | **Excellent** |
| **NanoDet-Plus-m** | $640 \times 384$ | **~1.17M** | **~2.2 G** | **Moderate** *(lighter backbone)* | ShuffleNetV2, Ghost-PAN, `LeakyReLU` | **Good** *(verify 5D shuffle)* | **Good** |
| **YOLOv5n** | $640 \times 384$ | ~1.9M | ~2.7 G | **Good** *(anchor-based)* | CSP, `SiLU` *(swappable to ReLU)* | **Moderate–Good** | **Good** |
| **YOLOv8n** | $640 \times 384$ | ~3.2M | ~5.2 G | **Very Good** *(decoupled + TAL)* | C2f, `SiLU`, DFL Softmax | **Fair–Good** *(verify/swap `SiLU`)* | **Very Good** (`format="nxp"`) |
| **YOLO11n** | $640 \times 384$ | ~2.6M | ~3.9 G | **Very Good** | C3k2, `C2PSA` attention, `SiLU` | **Poor–Fair** *(attention risk)* | **Very Good** (`format="nxp"`) |

---

## 5. Defense of the Selected Choice

### Primary Choice: `YOLOv8n` ($640 \times 384$, INT8, Decoupled NMS)
1. **Superior Overlap & Small-Target Localization:** Unlike `SSDLite-MobileNetV2` (anchor-based, stride 16) and `NanoDet-Plus-m` (shared lightweight head, aggressive ShuffleNetV2 downsampling), `YOLOv8n` pairs a **decoupled classification/regression head** with the **Task-Aligned Assigner (TAL)** and **Distribution Focal Loss (DFL)**. Decoupling prevents neighboring carapace features from corrupting edge regression during overlaps, while TAL aligns confidence scores with box IoU—producing tighter, cleaner ROIs for Stage-2 Re-ID.
2. **Scalability to Extreme Small Targets (Optional P2 Head):** If field footage shows tortoises smaller than ~15 px at $640 \times 384$, `YOLOv8n`'s modular Ultralytics YAML allows adding a stride-4 **P2** detection head without switching frameworks.
3. **40% Compute Savings via $640 \times 384$ + Keyframe Cadence:** Scaling from $640 \times 640$ (8.7 GFLOPs) to $640 \times 384$ (~5.2 GFLOPs) and executing detection at 3–5 Hz yields ample NPU headroom on both i.MX95 and i.MX8M Plus for per-instance Stage-2 Re-ID.
4. **Mature Quantization & Export Pipeline:** Native PyTorch training and `format="nxp"` export streamline deployment on the long-term target **Verdin i.MX95**, while standard ONNX/TFLite export supports i.MX8M Plus (`ReLU`/`LeakyReLU` variant if needed to avoid `SiLU` fallback).

### When to Choose `NanoDet-Plus-m` ($640 \times 384$ or $416 \times 416$) Instead
Choose **`NanoDet-Plus-m`** (~2.2 GFLOPs at $640 \times 384$, ~1.52 GFLOPs at $416 \times 416$) if:
* Target hardware includes the NPU-less **Verdin i.MX8M Mini** (Cortex-A53 CPU-only execution), or
* High-FPS continuous detection (>15 Hz) is strictly required on i.MX8M Plus without keyframe skipping and `YOLOv8n` `SiLU` fallback cannot be mitigated.

---

## 6. Tracking & Overlap Pipeline Guidelines

1. **Tune NMS for Overlapping Tortoises:** Standard greedy NMS (`IoU = 0.45`) often suppresses one tortoise when two individuals climb onto each other. Increase the C++ NMS threshold to **`IoU = 0.60–0.65`** (or use **Soft-NMS**) and rely on the tracker + Stage-2 Re-ID embeddings to resolve overlapping boxes.
2. **Embedding-Assisted Tracking (ByteTrack / DeepSORT Pattern):** Combine IoU/Kalman motion prediction with Stage-2 Re-ID cosine similarity during track association, and retain low-confidence detections in a second association pass to bridge temporary partial occlusions.
3. **Static Enclosure ROI Pre-Crop & Box Smoothing:** Crop fixed margins (walls, fence, exterior ground) before resizing frames to $640 \times 384$ to maximize pixels-on-tortoise at zero extra compute, and apply mild temporal box smoothing (EMA) before extracting full-resolution Stage-2 Re-ID crops.
4. **Representative INT8 Calibration:** Calibrate INT8 quantization using 100–300 enclosure frames containing small tortoises, overlapping pairs, shadows, and empty-enclosure negative scenes, keeping box decoding and NMS in C++ outside the NPU graph.
