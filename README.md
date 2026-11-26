# Pyxis Arachniodes — Detekce a re-identifikace želv zelenavých (*Testudo hermanni*)

Projekt pro lokalizaci želv zelenavých ve videozáznamu a individuální re-identifikaci (Re-ID) jedinců na základě textury krunýře. Trénink neuronových sítí a příprava dat probíhají v **Pythonu**, zatímco runtime video pipeline je navržena v **C++** (OpenCV + ONNX Runtime) s ohledem na budoucí nasazení na edge platformě Toradex Verdin i.MX95 / i.MX8M Plus.

Podklady a rozhodnutí projektu:
* Zadání: [`docs/sem-zadani.md`](docs/sem-zadani.md) / [`docs/assignment.md`](docs/assignment.md)
* Návrh řešení a evaluační plán: [`docs/proposal.md`](docs/proposal.md)
* Výběr Stage-1 detektoru (`YOLOv8n` při `640×384`): [`docs/detector-selection.md`](docs/detector-selection.md)

---

## Struktura projektu

```text
pyxis-arachniodes/
├── .gitignore                   # Ignoruje datasety, .venv, váhy, ONNX/TFLite, C++ build
├── .python-version              # Pin na Python 3.12 pro uv
├── pyproject.toml               # Python závislosti (PyTorch cu124 pro GTX 1060 sm_61)
├── README.md
├── docs/                        # Zadání, proposal, výběr detektoru, glosář
│
├── configs/                     # Verzované YAML/JSON konfigurace
│   ├── detector.yaml            # Dataset cesty, 640×384 (rect), amp=False, NMS IoU
│   ├── reid.yaml                # MobileNetV2/ResNet18, 128-D, Triplet Loss, margin
│   └── pipeline.yaml            # Statický ROI ořez výběhu, keyframe Hz, prahy trackeru
│
├── photo/                       # Vstupní datasety a videa (ignorováno v Gitu)
│   ├── re-id/                   # SOPTOM dataset (24 jedinců)
│   ├── enclosure/               # Fotky z výběhu (se želvami i negativní pozadí)
│   ├── gallery/                 # Referenční snímky krunýřů 2 cílových želv
│   ├── calibration/             # 100–300 snímků pro INT8 kalibraci
│   └── videos/                  # Testovací videozáznamy z výběhu
│
├── python/                      # Příprava dat, trénink a offline evaluace
│   ├── data/
│   │   ├── dedup_bursts.py      # Redukce burst sekvencí v SOPTOM datasetu
│   │   ├── mask_tags.py         # Začernění umělých značek / poranění krunýře
│   │   └── prepare_yolo.py      # Split train/val, prázdné snímky, statický ROI crop
│   ├── detector/
│   │   ├── train.py             # YOLOv8n (imgsz=640, rect=True, amp=False)
│   │   └── export.py            # Export ONNX [384, 640] bez NMS (+ TFLite/NXP)
│   ├── reid/
│   │   ├── dataset.py           # Loader oříznutých krunýřů + augmentace
│   │   ├── model.py             # MobileNetV2 / ResNet18 -> L2-norm 128-D embedding
│   │   ├── train.py             # Triplet Margin Loss + online semi-hard mining
│   │   ├── build_gallery.py     # Výpočet referenčních prototypů (2 cíle + 24 distraktorů)
│   │   └── export.py            # Export Re-ID enkodéru do ONNX
│   └── eval/
│       ├── eval_detector.py     # mAP@0.5, IoU, analýza překryvů
│       ├── eval_reid.py         # Rank-1 (CMC), mAP, intra/inter-class cosine distance
│       └── eval_video.py        # Frame-level a track-level přesnost na videu
│
├── cpp/                         # C++ runtime inference (OpenCV + ONNX Runtime)
│   ├── CMakeLists.txt
│   ├── include/
│   │   ├── detector.hpp         # Pre-crop, letterbox 640×384, YOLOv8n decode + NMS (0.60–0.65)
│   │   ├── reid_encoder.hpp     # Full-res ROI crop -> 128-D L2 embedding + cosine match
│   │   └── tracker.hpp          # Keyframe cadence (3–5 Hz) + Kalman/IoU + Re-ID asociace + EMA
│   └── src/
│       ├── main.cpp             # Zpracování videa / benchmark výstupu
│       ├── detector.cpp
│       ├── reid_encoder.cpp
│       └── tracker.cpp
│
└── artifacts/                   # Natrénované váhy, exporty a galerie (ignorováno v Gitu)
    ├── models/                  # yolov8n_tortoise.onnx, reid_mobilenetv2.onnx, *.pt
    ├── gallery/                 # gallery_embeddings.json / .npz
    └── runs/                    # Tréninkové logy a metriky
```

---

## Lokální vývojové prostředí (Fedora + NVIDIA GTX 1060 6GB)

Prostředí je spravované přes **`uv`** a izolované v `.venv` s **Pythonem 3.12**.

> **Poznámka ke GPU (Pascal `sm_61`):** GTX 1060 není podporovaná v novějších PyTorch CUDA kolečkách (`cu128` / `cu130`). Soubor [`pyproject.toml`](pyproject.toml) proto explicitně váže `torch==2.6.0` a `torchvision==0.21.0` na index `pytorch-cu124`, který si nese vlastní CUDA 12.4 runtime a obsahuje jádra pro `sm_61`.

### Synchronizace a aktivace prostředí

```bash
uv sync --inexact
source .venv/bin/activate
```

Ověření GPU:

```bash
python -c "import torch; x = torch.randn(4, 4, device='cuda'); print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

### Doporučení pro lokální trénink `YOLOv8n` na GTX 1060 6GB

* Používat **`amp=False`** (čisté FP32 – Pascal nemá Tensor Cores a FP16 může být pomalejší nebo způsobovat `NaN` ztráty).
* Používat **`imgsz=640, rect=True`** pro 16:9 snímky z výběhu (efektivní rozlišení `640×384` šetří ~40 % výpočtu i VRAM oproti `640×640`).
* Začít s **`batch=16`** (při nedostatku VRAM vedle běžícího desktopu snížit na `batch=8`).
* Při exportu pro C++ / Verdin NPU fixovat vstupní tvar: `imgsz=[384, 640]`.
