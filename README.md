# Pyxis Arachniodes — Detekce a re-identifikace želv zelenavých (*Testudo hermanni*)

Projekt pro lokalizaci želv zelenavých ve videozáznamu a individuální re-identifikaci (Re-ID) jedinců na základě textury krunýře. Trénink neuronových sítí a příprava dat probíhají v **Pythonu**, zatímco runtime video pipeline je navržena v **C++** (OpenCV + ONNX Runtime) s ohledem na budoucí nasazení na edge platformě Toradex Verdin i.MX95 / i.MX8M Plus.

Podklady a rozhodnutí projektu:
* Zadání: [`docs/sem-zadani.md`](docs/sem-zadani.md) / [`docs/assignment.md`](docs/assignment.md)
* Zadání 2. domácího úkolu (POV): [`docs/assignment2.md`](docs/assignment2.md)
* Návrh řešení a evaluační plán: [`docs/proposal.md`](docs/proposal.md)
* Výběr Stage-1 detektoru (`YOLOv8n` při `640×384`): [`docs/detector-selection.md`](docs/detector-selection.md)
* Baseline trénink, validace na videu a ROI fine-tuning (`960×544`): [`docs/detector-baseline-eval.md`](docs/detector-baseline-eval.md)

---

## Struktura projektu

```text
pyxis-arachniodes/
├── .gitignore                   # Ignoruje datasety, .venv*, váhy, ONNX/TFLite, C++ build
├── .python-version              # Pin na Python 3.12 pro uv
├── pyproject.toml               # Python závislosti (PyTorch cu124 pro GTX 1060 sm_61)
├── uv.lock
├── README.md
├── docs/                        # Zadání, proposal, výběr a evaluace detektoru, glosář
│
├── configs/                     # Verzované YAML/JSON konfigurace
│   ├── detector.yaml            # Baseline YOLOv8n (640, rect=False, amp=False)
│   ├── detector_finetune.yaml   # Fine-tuning na ROI 960×540 (imgsz=960, rect=True)
│   ├── reid.yaml                # (plán) MobileNetV2/ResNet18, 128-D, Triplet Loss
│   └── pipeline.yaml            # (plán) Statický ROI ořez výběhu, keyframe Hz, tracker
│
├── photo/                       # Vstupní datasety a videa (ignorováno v Gitu)
│   ├── re-id/                   # SOPTOM dataset (24 jedinců)
│   ├── enclosure/               # Roboflow dataset, extrahované snímky a finetune_roi960/
│   ├── gallery/                 # Referenční snímky krunýřů 2 cílových želv
│   ├── calibration/             # 100–300 snímků pro INT8 kalibraci
│   └── videos/                  # Testovací videozáznamy z výběhu
│
├── python/                      # Příprava dat, trénink a offline evaluace
│   ├── data/
│   │   ├── extract_frames.py    # Adaptivní export snímků z videa (pohyb vs. statika)
│   │   ├── export_label_studio.py # Export anotací z Label Studio SQLite do YOLO .txt
│   │   ├── prepare_yolo.py      # Statický ROI ořez a stratifikovaný split train/valid
│   │   ├── dedup_bursts.py      # (plán) Redukce burst sekvencí v SOPTOM datasetu
│   │   └── mask_tags.py         # (plán) Začernění umělých značek / poranění krunýře
│   ├── detector/
│   │   ├── train.py             # YOLOv8n trénink & --resume podle YAML konfigurace
│   │   └── export.py            # (plán) Export ONNX bez NMS (+ TFLite/NXP)
│   ├── reid/                    # (plán) Dataset, model, Triplet Loss trénink, galerie, export
│   └── eval/
│       └── render.py            # Šablona pro vykreslení YOLO detekcí do videa (assignment2)
│
├── cpp/                         # (plán) C++ runtime inference (OpenCV + ONNX Runtime)
│   ├── include/
│   └── src/
│
└── artifacts/                   # Natrénované váhy, exporty a galerie (ignorováno v Gitu)
    ├── models/                  # Základní a exportované modely (např. yolov8n.pt, *.onnx)
    ├── gallery/                 # gallery_embeddings.json / .npz
    └── runs/                    # Tréninkové běhy, váhy (best.pt/last.pt) a eval videa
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
