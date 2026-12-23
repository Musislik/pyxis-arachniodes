# Pyxis Arachniodes — Detekce a re-identifikace želv zelenavých (*Testudo hermanni*)

Projekt pro lokalizaci želv zelenavých ve videozáznamu a individuální re-identifikaci (Re-ID) jedinců na základě textury krunýře. Trénink neuronových sítí a příprava dat probíhají v **Pythonu**, zatímco runtime video pipeline je navržena v **C++** (OpenCV + ONNX Runtime) s ohledem na budoucí nasazení na edge platformě Toradex Verdin i.MX95.

Podklady a rozhodnutí projektu:
* Závěrečná zpráva projektu: [`docs/report.md`](docs/report.md)
* Zadání: [`docs/sem-zadani.md`](docs/sem-zadani.md) / [`docs/assignment.md`](docs/assignment.md)
* Zadání 2. domácího úkolu (POV): [`docs/assignment2.md`](docs/assignment2.md)
* Návrh řešení a evaluační plán: [`docs/proposal.md`](docs/proposal.md)
* Výběr Stage-1 detektoru (`YOLOv8n` při `640×384`): [`docs/detector-selection.md`](docs/detector-selection.md)
* Baseline trénink, validace na videu a ROI fine-tuning (`960×544`): [`docs/detector-baseline-eval.md`](docs/detector-baseline-eval.md)
* Příprava dat pro Stage-2 Re-ID (SOPTOM + galerie): [`docs/reid-data-prep.md`](docs/reid-data-prep.md)
* Plán tréninku, augmentací a adaptivní okluze (Stage-2 Re-ID): [`docs/reid-training-plan.md`](docs/reid-training-plan.md)
* Manuální split `gallery`/`query` a obousměrná evaluace: [`docs/reid-gallery-query-splits.md`](docs/reid-gallery-query-splits.md)
* Evaluace, shortcut audit, Grad-CAM a video smoke test (Stage-2 Re-ID): [`docs/reid-baseline-eval.md`](docs/reid-baseline-eval.md)

---

## Struktura projektu

```text
pyxis-arachniodes/
├── .gitignore                   # Ignoruje datasety, .venv*, váhy, ONNX/TFLite, C++ build
├── .python-version              # Pin na Python 3.12 pro uv
├── pyproject.toml               # Python závislosti (PyTorch cu124 pro GTX 1060 sm_61)
├── uv.lock
├── README.md
├── docs/                        # Zadání, proposal, zpráva (report.md), dokumentace detektoru a Re-ID, glosář
│
├── configs/                     # Verzované YAML/JSON konfigurace
│   ├── detector.yaml            # [Stage-1] Baseline YOLOv8n (640, rect=False, amp=False)
│   ├── detector_finetune.yaml   # [Stage-1] Fine-tuning na ROI 960×540 (imgsz=960, rect=True)
│   ├── reid.yaml                # [Stage-2] 128-D Re-ID (výchozí MobileNetV2/Triplet; i ResNet18/SupCon, adaptivní okluze)
│   └── pipeline.yaml            # (plán) Statický ROI ořez výběhu, keyframe Hz, tracker
│
├── photo/                       # Vstupní datasety a videa (ignorováno v Gitu)
│   ├── re-id/                   # SOPTOM dataset (24 jedinců, 6 153 fotografií)
│   ├── re-id_work/              # Finální dataset (06_final/: 21 jedinců, 977 snímků) a pool pozadí (05_bg_pool/: 95 výřezů)
│   ├── enclosure/               # Roboflow dataset, extrahované snímky a finetune_roi960/ (107 snímků)
│   ├── gallery/                 # Referenční snímky cílových želv (tortoise_A/, tortoise_A_raw/, tortoise_B/, tortoise_B_raw/)
│   ├── calibration/             # 100–300 snímků pro INT8 kalibraci
│   └── videos/                  # Testovací videozáznamy z výběhu
│
├── python/                      # Příprava dat, trénink a offline evaluace
│   ├── data/
│   │   ├── _reid_utils.py              # [Utility] Sdílené funkce pro přípravu Re-ID dat (třídění, masky, resolve_model_ref, contact sheets)
│   │   ├── extract_frames.py           # [Stage-1: příprava dat] Adaptivní export snímků z videa (pohyb 1,0 FPS vs. statika 0,1 FPS; 107 snímků)
│   │   ├── export_label_studio.py      # [Stage-1: příprava dat] Export anotací z Label Studio SQLite do YOLO .txt (171 boxů)
│   │   ├── prepare_yolo.py             # [Stage-1: příprava dat] Statický ROI ořez (960×540) a split train/valid (85/22) bez časového překryvu
│   │   ├── inspect_reid.py             # [Stage-2: průzkum datasetu] Diagnostika surových Re-ID a gallery fotek (summary.csv, contact_sheet.jpg)
│   │   ├── crop_carapace.py            # [Stage-2: zpracování datasetu] Prahování pozadí, těsný ořez krunýře a předběžné masky těla
│   │   ├── mask_tags_auto.py           # [Stage-2: maskování – alternativa, nepoužito] Automatický návrh masek značek (HSV + YOLOE)
│   │   ├── mask_tags_sam2.py           # [Stage-2: maskování – použito] Interaktivní SAM2 sledování štítků a značek napříč sekvencí
│   │   ├── dedup_bursts.py             # [Stage-2: zpracování datasetu] Redukce burst sekvencí (5 334 → 981 snímků) s přenosem masek značek
│   │   ├── review_and_apply_masks.py   # [Stage-2: sanitace datasetu] Ruční revize/oprava masek značek a zakrytí obdélníky RGB(124, 116, 104)
│   │   ├── clean_body_masks.py         # [Stage-2: sanitace – 1. varianta, nahrazeno] Čištění masek těla (YOLOv8n + SAM2.1)
│   │   ├── clean_body_masks_auto.py    # [Stage-2: sanitace datasetu – použito] Subtrakční čištění okrajů masek těla (barva, textura, SAM2.1)
│   │   ├── edit_body_masks.py          # [Stage-2: sanitace datasetu] Interaktivní editor masek těla (SAM2 kliky + štětec/guma)
│   │   ├── apply_clean_body_masks.py   # [Stage-2: zpracování datasetu] Sloučení snímků a masek do soběstačného 06_final/ (21 jedinců, 977 snímků)
│   │   ├── prepare_gallery.py          # [Stage-2: galerie a pozadí] Výřezy galerie výběhu (YOLOv8n + SAM2.1) a pool pozadí (05_bg_pool/)
│   │   ├── dedup_bg_pool.py            # [Stage-2: galerie a pozadí] Deduplikace 05_bg_pool/ dle kosinové vzdálenosti (95 výřezů)
│   │   ├── prepare_gallery_masks.py    # [Stage-2: galerie a ověření] Generování masek těla (YOLOv8n + SAM2.1) pro selected/ v galerii
│   │   ├── edit_gallery_masks.py       # [Stage-2: galerie a ověření] Interaktivní editor masek těla pro referenční snímky galerie
│   │   ├── sam2.1_t.pt                 # Váhy SAM2.1 (ignorováno v Gitu)
│   │   └── yoloe-11l-seg.pt            # Váhy YOLOE pro mask_tags_auto.py (ignorováno v Gitu)
│   ├── detector/
│   │   ├── train.py                    # [Stage-1: trénink] Trénink a --resume YOLOv8n dle YAML (baseline i ROI fine-tuning)
│   │   └── export.py                   # (plán) [Stage-1: export] Export ONNX bez NMS (+ TFLite/NXP)
│   ├── reid/
│   │   ├── __init__.py                 # Definice balíčku Stage-2 Re-ID
│   │   ├── splits.py                   # [Stage-2: rozdělení dat] Načtení 06_final/ a galerie, manuální splity seancí a 5-fold open-set CV
│   │   ├── dataset.py                  # [Stage-2: trénink / augmentace] P×K sampler a online augmentace (adaptivní okluze, pozadí, geometrie bez zrcadlení, fotometrie, degradace)
│   │   ├── model.py                    # [Stage-2: architektura] MobileNetV2 / ResNet18 + GAP + projekce + BNNeck + L2-normalizace (128-D)
│   │   ├── losses.py                   # [Stage-2: trénink] Cosine Batch-Hard Triplet Margin Loss a Supervised Contrastive Loss (SupCon)
│   │   ├── train.py                    # [Stage-2: trénink] 5-fold open-set CV trénink (FP32, AdamW, výběr podle mAP)
│   │   ├── eval.py                     # [Stage-2: evaluace] Obousměrná evaluace (1→2, 2→1) zero-shot i trénovaných modelů a test 3 zakrytých jedinců
│   │   ├── shortcut_audit.py           # [Stage-2: audit zkratek] Test Clever Hans efektu pouze ze statistik maskovacích boxů
│   │   └── gradcam.py                  # [Stage-2: interpretace] Mapy pozornosti Grad-CAM a podíl aktivace na krunýři, maskách a pozadí
│   └── eval/
│       ├── render.py                       # [Stage-1: evaluace] Vykreslení YOLO detekcí do videa (assignment2)
│       ├── video_smoke_test.py             # [Stage-1+2: ověření na videu] Test detektoru s trackingem a fold_0 Re-ID modely na videích (podobnosti, latence)
│       ├── render_reid_videos.py           # [Stage-1+2: ověření na videu] Vykreslení anotovaných ROI videí s predikovanou identitou a kosinovou podobností
│       ├── verify_phase1_gallery.py        # [Stage-2: ověření na videu] Porovnání nemaskované vs. SAM2-maskované galerie A/B s Gray-World vyvážením bílé
│       ├── verify_phase2_matching.py       # [Stage-2: ověření na videu] Test open-set párování na videu (Top-k, CSLS, S-Norm, prahování neznámých)
│       └── verify_phase3_quality_gating.py # [Stage-2: ověření na videu] Test galerie na pozadí z 05_bg_pool/, filtrace kvality a Top-3/CSLS vč. videí
│
├── cpp/                         # (plán) C++ runtime inference (OpenCV + ONNX Runtime)
│   ├── include/
│   └── src/
│
└── artifacts/                   # Natrénované váhy, exporty a galerie (ignorováno v Gitu)
    ├── models/                  # Základní a exportované modely (např. yolov8n.pt, *.onnx)
    ├── gallery/                 # Embeddingy galerie (.npz) a statistiky (.json)
    └── runs/                    # Tréninkové běhy, váhy (best.pt/last.pt), Grad-CAM a eval videa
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
