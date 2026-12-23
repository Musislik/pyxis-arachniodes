# Kostra technického reportu — Detekce a re-identifikace želv zelenavých (*Testudo hermanni*)

> Finalizovaná struktura reportu zaměřená jen na klíčové sekce a reálně dokončené výsledky. Rutinní volby jsou shrnuty stručně; hlavní prostor dostávají kurátorská rozhodnutí při sanitaci datasetu, kontrola zkratek (shortcut audit + Grad-CAM) a pilotní evaluace na reálném videu (Phase 1–3). V hranatých závorkách jsou uvedena místa pro doplnění konkrétních hodnot, tabulek a obrázků.

---

## Název práce a metadata

* **Název:** [Doplnit finální název — např. *Detekce a individuální re-identifikace želv zelenavých z videozáznamu na základě textury krunýře*]
* **Autor / Kontakt / Předmět / Datum:** [Doplnit]
* **Abstrakt:** [1 krátký odstavec: problém, dvou-fázový návrh Stage-1 + Stage-2, sanitace dat proti *Clever Hans* zkratkám, hlavní výsledky na SOPTOM i reálném videu a hlavní omezení]

---

## 1. Úvod a zadání projektu

*Zdroje: `docs/sem-zadani.md`, `docs/assignment.md`, `docs/proposal.md`*

* **Motivace a cíl:** Význam neinvazivního sledování jedinců *Testudo hermanni* pomocí textury krunýře; cíl detekovat želvu ve videozáznamu a re-identifikovat ji proti referenční galerii.
* **Zasazení a hlavní rizika biologických datasetů:** riziko úniku dat přes *burst* sekvence; riziko *shortcut learning* (*Clever Hans effect*) způsobeného umělými značkami na krunýřích a zasazení referenční studie DL-ID (2025).

*(Samostatná teoretická kapitola je vynechána; dílčí pojmy jako `L2`-normalizace, kosinová podobnost, `BNNeck`, `Triplet Loss` a `SupCon` se vysvětlí stručně přímo v místě použití.)*

---

## 2. Stage-1: Detekce želv

*Zdroje: `docs/detector-selection.md`, `docs/detector-baseline-eval.md`, `artifacts/runs/yolov8n_tortoise/`, `artifacts/runs/yolov8n_tortoise_roi960/`*

### 2.1 Výběr modelu a vstupní data *(stručně)*
* Volba `YOLOv8n` a úprava vstupního poměru stran pro 16:9 kameru.
* Veřejný dataset (Roboflow) pro úvodní baseline trénink.

### 2.2 Selhání baseline modelu a izolace *domain shiftu* *(stručně)*
* Zdánlivě vysoké validační metriky na Roboflow (`mAP@0.5 = 0.988`), které však byly zkreslené skrytým *data leakage* přímo ve veřejném datasetu: `105` sdílených zdrojových snímků zasahuje **`114 / 216` (`52.8 %`) validačních snímků** (všechny s korelací pixelů `r > 0.90`, `106/114` s totožným anotačním souborem — liší se jen jas/expozice, přestože `README.roboflow.txt` uvádí, že nebyly použity augmentace). vysoké validační skóre tak zakrylo nedostatečnou generalizaci modelu a spolu s *domain shiftem* je pravděpodobnou příčinou tak výrazného selhání v testu. (Vlastní split pro fine-tuning `finetune_roi960/` má překryv `0 / 22`.)
* Praktické selhání na cílových videozáznamech z výběhu (`1 / 2 722` snímků).
* Izolační experiment **velikost cíle vs. *domain shift***: statický ROI ořez výrazně zvětšil želvu v obraze, přesto detekce zůstala téměř na nule — pravděpodobnou příčinou byl *domain shift*, nikoli jen malé rozlišení.
* Stručné konstatování neúspěchu *off-the-shelf* předznačení (`yolov8m-oiv7`, `yoloe-11l-seg-pf`) a důvod přechodu k manuální anotaci snímků přímo z kamery.

### 2.3 Dotrénování na snímcích z cílové kamery *(stručně)*
* Hlavní praktické zjištění: **bez dotrénování na snímcích přímo z cílové kamery detekce nefungovala**.
* Adaptivní export snímků z videa 1 (`hiv00057_opraveno.mp4`, pohybové vs. statické úseky), manuální anotace v Label Studio a statický nativní ROI `960×540` (efektivní vstup `960×544` bez zmenšování malé stojící želvy).
* Výsledky fine-tuningu na validačním splitu i celých videích (včetně neviděného videa 2 `hiv00059_opraveno.mp4` — skok z `0.1 %` na `100.0 %` / `83.0 %`).

---

## 3. Stage-2: Datasety a sanitace značek (*Clever Hans* prevence)

*Zdroje: `docs/reid-data-prep.md`, `docs/reid-training-plan.md`, `docs/reid-gallery-query-splits.md`, `photo/re-id_work/`*

### 3.1 Složení datasetů a vyřazené identity
* Surový dataset SOPTOM (`24` jedinců), rozdělení na hlavní *train/val* sadu (`18` identit), oddělený *heavy-occlusion stress test* (`3` identity).
* Terénní galerie výběhu (`tortoise_A`, pro pilot na videu doplněná i o `tortoise_B`) jako čistě *cross-domain* kontrola a pool pozadí z výběhu (`05_bg_pool/`, deduplikace).
* **Tabulka 2 (definice):** Souhrn finálního datasetu `06_final/` a galerie (skupina, počet identit, počet snímků, účel — train/val, stress test, vyřazené, cross-domain kontrola).

### 3.2 Kurátorská rozhodnutí při maskování *(rozvést)*
* **Co bylo zamaskováno (umělé / nepřirozené značky):** kovové plechy, barevné značky/nátěry a další nebiologické zásahy na krunýři [doplnit konkrétní přehled případů/identit].
* **Co bylo ponecháno (přirozené znaky):** přirozená pigmentace a kresba štítků krunýře, případné přirozené oděrky/jizvy/nepravidelnosti [doplnit konkrétní zdůvodnění, kde byla hranice nejednoznačná].
* **Volba způsobu vyplnění:** proč **neutrální obdélníková výplň `(124, 116, 104)`** (sladěná s `RandomErasing`) místo černé barvy i místo klasického nebo generativního inpaintingu.

### 3.3 Postup čištění a ruční práce s maskami *(rozvést)*
* Popis celé iterativní práce od surových fotografií po soběstačný dataset `06_final/` (zdůraznit pečlivost a praktickou náročnost přípravy dat):
  1. průzkum datasetu a automatický ořez pozadí s tvorbou počátečních masek těla,
  2. srovnání dvou přístupů pro maskování značek (automatický HSV + YOLOE vs. sekvenční sledování pomocí SAM2) a důvod volby SAM2,
  3. **ruční kontrola a oprava masek značek** napříč sekvencemi (dokreslování přehlédnutých značek, mazání falešných zásahů do kresby krunýře),
  4. deduplikace *burst* sekvencí při přenesení již hotových masek,
  5. **čištění a interaktivní úprava masek těla** (odstranění zbytků pozadí a nekonzistentních okrajů) a sloučení do `06_final/`.
* **Obrázek 2 (definice):** Schéma pipeline přípravy a sanitace dat od surových fotek po `06_final/`.
* **Obrázek 3 (definice):** Ukázka před a po ořezu, maskování umělých značek neutrálním obdélníkem a dočištění masky těla.

---

## 4. Stage-2: Trénink metrického modelu a *shortcut audit*

*Zdroje: `docs/reid-training-plan.md`, `docs/reid-gallery-query-splits.md`, `docs/reid-baseline-eval.md`*

### 4.1 Architektura, trénink a evaluační protokol *(stručně)*
* Enkodér (předtrénovaný `MobileNetV2` / `ResNet18`, projekce do embeddingu, `BNNeck`, `L2`-normalizace) a dvě porovnávané ztrátové funkce (`Triplet Margin Loss` a `SupCon`).
* `P × K` vzorkování a základní nastavení tréninku (optimalizátor, rozlišení, epochy — stručný přehled bez detailního rozebírání rutinních hyperparametrů).
* *Open-set* 5-fold křížová validace přes `18` hlavních identit, manuální rozdělení `gallery`/`query` podle světelných/časových seancí, obousměrné vyhodnocení (`1→2` a `2→1`), definice sledovaných metrik (`Rank-1`, `Rank-5`, `mAP`, `Proto R1`, *intra*/*inter* vzdálenost, `Sep`, `Pair ROC-AUC`) a striktní oddělení *stress testu* a `tortoise_A` od výběru `best.pt`.

### 4.2 Augmentace a adaptivní okluze *(středně stručně)*
* Klíčové biometrické a *domain-bridge* augmentace: nepoužití *flipu* a agresivního ořezu, *square letterbox*, plná rotace, online randomizace pozadí z výběhu (`05_bg_pool/`), degradace rozlišení/rozostření/JPEG komprese a fotometrické úpravy.
* Hlavní princip adaptivní okluze: monotónní rozšiřování reálných masek (*outward-only jitter*) a *budget-aware area-driven top-up* tak, aby počet a plocha obdélníků neprozrazovaly identitu.
* **Obrázek 4 (definice):** Ukázka účinku adaptivní okluze a randomizace pozadí na jednom trénovacím snímku.

---

## 5. Výsledky Stage-2 na referenčním benchmarku

*Zdroje: `docs/reid-baseline-eval.md`, `docs/reid-baseline-protocol.md`, `artifacts/runs/*/cv_summary.json`, `artifacts/runs/reid_gradcam/`*

### 5.1 Zero-shot baseline a 5-fold open-set CV
* Zmrazené ImageNet příznaky (`blackpad`, `22` identit) jako spodní referenční kotva ukazující nutnost metrického učení.
* Souhrnné porovnání 4 natrénovaných variant (`MobileNetV2` / `ResNet18` × `Triplet` / `SupCon`) napříč 5 foldy na hlavních `18` SOPTOM identitách, na *heavy-occlusion stress testu* (`3` identity) i na *cross-domain* kontrole `tortoise_A`.
* Poznámka k neporovnatelnosti rank metrik mezi `22` identitami (zero-shot) a `3–4` identitami na fold (5-fold CV) — důraz na párové metriky (`Sep`, `Pair AUC`).
* **Tabulka 4 (definice):** Srovnání zero-shot baseline a 4 dotrénovaných modelů (`Rank-1`, `mAP`, `Proto R1`, `Sep`, `Pair AUC`, `tortoise_A R1`, `stress-3`).
* **Tabulka 5 (definice):** Detailní výsledky po jednotlivých foldech pro hlavní/vybraný model (`fold`, nejlepší epocha, všechny hlavní metriky + samostatná evaluace `tortoise_A`).
* **Obrázek 5 (definice):** Distribuce *intra-class* vs. *inter-class* kosinových vzdáleností (případně CMC křivka).

### 5.2 Grad-CAM kontrola zkratek a srovnání `MobileNetV2` vs. `ResNet18` *(dokončeno)*
* Výsledky z `artifacts/runs/reid_gradcam/` (5-fold `best.pt` + zero-shot `fold_0` reference): potvrzení, že u všech dotrénovaných modelů dominuje aktivace na čistém krunýři nad neutrálními obdélníky značek.
* Zbytková nuance u 4 více-tečkovaných identit (`10430413`, `10530413`, `11330413`, `12330413`).
* Interpretace rozdílu mezi `MobileNetV2` a `ResNet18` na `tortoise_A` (vyšší citlivost `ResNet18` na okraje/pozadí vs. rovnoměrnější rozptyl záměn napříč SOPTOM identitami).
* **Tabulka 6 (definice):** Souhrn Grad-CAM atribucí (`run`, subset, `Proto Acc`, energie čistý krunýř / značka / pozadí, hustota aktivace na čistém krunýři vs. značkách).
* **Obrázek 6 (definice):** Ukázky Grad-CAM map (správné vs. chybné přiřazení `query → gallery` a srovnání `MobileNetV2` vs. `ResNet18` na `tortoise_A`).

---

## 6. Pilotní evaluace na reálném videu (end-to-end Stage-1 + Stage-2)

*Zdroje: `artifacts/runs/reid_video_smoke_test/`, `artifacts/runs/reid_video_ab_test/`, `artifacts/runs/phase1_gallery_verify/`, `artifacts/runs/phase2_matching_verify/`, `artifacts/runs/phase3_quality_gating/`, `artifacts/runs/phase3_bg_gallery/`*

### 6.1 První smoke test a vliv podmínek ve výběhu
* End-to-end propojení Stage-1 (`YOLOv8n` ROI `960×544`) a Stage-2 (`fold_0`) na `hiv00057` a `hiv00059` (smoke test / A-B test).
* Hlavní pozorování: vliv expozice, stínu vs. slunce a IR posunu na stabilitu kosinové podobnosti.

### 6.2 Iterativní zlepšování ověření na videu (Phase 1–3) *(stručně a přehledně)*
* **Phase 1 — úprava galerie (`phase1_gallery_verify`):** porovnání nemaskované vs. SAM2-maskované galerie (`tortoise_A`, `tortoise_B`) s *masked Gray-World WB* (raw snímek po snímku bez vyhlazování).
* **Phase 2 — open-set matching (`phase2_matching_verify`):** porovnání *single-centroid* baseline oproti *Top-k* (`k=3`), anti-hubness metodám (`CSLS`, `S-Norm`) a odmítnutí neznámé identity.
* **Phase 3 — quality gating a sjednocená galerie na pozadí výběhu (`phase3_quality_gating`, `phase3_bg_gallery`):** filtrování nekvalitních výřezů a skládání maskovaného krunýře na patche z `05_bg_pool/` (eliminace černých okrajů), výsledné porovnání Top-3 s/bez CSLS a výstupní anotovaná videa.
* **Tabulka 7 (definice):** Souhrn výsledků Phase 1–3 (varianta galerie / matchingu / quality gatingu, klíčové metriky z `phase*_summary.json` na obou videích).
* **Obrázek 7 (definice):** Ukázka referenční galerie (`gallery_masked_wb_contact_sheet` / `gallery_bg_contact_sheet`) a reprezentativních výřezů z videa.

---

## 7. Závěr a omezení

* **Hlavní závěr:** Nakolik textura krunýře na sanitovaných datech umožňuje spolehlivou *open-set* re-identifikaci a jak dobře funguje přechod z ateliérových fotek do reálného videozáznamu.
* **Klíčová metodická poučení:**
  1. Bez dotrénování detektoru na snímcích z cílové kamery Stage-1 selhává.
  2. Bez důkladné sanitace značek a *shortcut auditu* (doplněného o Grad-CAM) by výsledky Re-ID nešly věrohodně interpretovat.
  3. Na reálném videu jsou hlavním limitem rozdíly pozadí, expozice a kvality jednotlivých snímků.
* **Omezení současného stavu:** Malý počet trénovacích identit, omezená rozmanitost terénních záběrů (jedna scéna/výběh), závislost kvality datasetu na manuální kurátorské práci s maskami a vyhodnocení pilotu bez temporální agregace.

---

## Literatura a zdroje

* Referenční studie DL-ID (2025) a dataset SOPTOM.
* Použité nástroje a modely: Ultralytics YOLOv8, PyTorch, torchvision, SAM2 / YOLOE, OpenCV.
* Odkaz na repozitář projektu (konfigurace, skripty a plné logy běhů).
