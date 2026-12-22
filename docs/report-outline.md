# Kostra technického reportu — Detekce a re-identifikace želv zelenavých (*Testudo hermanni*)

> Šablona struktury reportu bez konkrétních naměřených hodnot a vyplněných tabulek. V hranatých závorkách jsou uvedena místa pro doplnění dat a definice navrhovaných tabulek a obrázků.

---

## Název práce a metadata

* **Název:** [Doplnit finální název — např. *Detekce a individuální re-identifikace želv zelenavých z videozáznamu na základě textury krunýře*]
* **Autor / Kontakt / Předmět / Datum:** [Doplnit]
* **Abstrakt:** [1 krátký odstavec: problém, dvou-fázový návrh Stage-1 + Stage-2, prevence *Clever Hans* zkratek, hlavní zjištění proveditelnosti a omezení]

---

## 1. Úvod a zadání projektu

*Zdroje: `docs/sem-zadani.md`, `docs/assignment.md`, `docs/proposal.md`*

### 1.1 Motivace a definice problému
* Význam neinvazivního sledování jedinců *Testudo hermanni* v chovu a ochraně přírody.
* Jedinečnost a stabilita textury krunýře oproti invazivnímu značení.

### 1.2 Cíl a rozsah práce
* Hlavní cíl: detekce želvy ve videozáznamu a její re-identifikace na základě referenční galerie.
* Rozsah semestrální fáze (*Proof-of-Concept*) vs. budoucí nasazení na edge platformu (Toradex Verdin i.MX95 / i.MX8M Plus).

### 1.3 Architektonické rozdělení a přínos autora
* Zdůvodnění hybridní architektury: Python (příprava dat, trénink, evaluace) vs. C++ (cílový runtime inference s OpenCV / ONNX Runtime).
* Vymezení převzatých komponent (předtrénované backbone sítě, YOLO, SAM2, OpenCV) vs. vlastní práce autora (kurátorství dat, maskování značek, *shortcut audit*, tréninková a evaluační pipeline).

---

## 2. Teoretická východiska a související práce

*Zdroje: `docs/proposal.md`, `docs/technical-glossary.md`*

### 2.1 Closed-set klasifikace vs. open-set Re-ID a Deep Metric Learning
* Omezení klasifikace s pevným počtem tříd pro úlohy monitorování zvířat.
* Reprezentace obrazu pomocí kompaktních `L2`-normalizovaných embeddingů a vyhledávání v referenční galerii pomocí kosinové podobnosti.
* Role *BNNeck* a význam *distraktorů* v galerii při vyhodnocování.

### 2.2 Ztrátové funkce pro metrické učení
* Princip *Triplet Margin Loss* a *online semi-hard / batch-hard negative mining*.
* Princip *Supervised Contrastive Loss (SupCon)* jako alternativa pro menší počet trénovacích identit.

### 2.3 Rizika při vyhodnocování biologických datasetů
* *Burst* fotografie a únik dat (*data leakage*) mezi trénovací a testovací sadou.
* *Shortcut learning* (*Clever Hans effect*) způsobený umělými značkami, barvou a poraněním krunýře.
* Kritické zasazení referenční studie DL-ID (2025) a zdůvodnění potřeby sanitovaného benchmarku.

---

## 3. Datasety a předzpracování dat

*Zdroje: `docs/detector-baseline-eval.md`, `docs/reid-data-prep.md`, `docs/reid-training-plan.md`, `docs/reid-gallery-query-splits.md`*

### 3.1 Data pro Stage-1 detekci
* Veřejný dataset (Roboflow) pro úvodní baseline trénink a jeho doménová omezení.
* Terénní videozáznamy z cílového výběhu a strategie adaptivního exportu snímků (pohybové vs. statické úseky).
* Manuální anotace v Label Studio a příprava statického ROI datasetu v nativním rozlišení.
* **Obrázek 1 (definice):** Ukázka snímků z veřejného datasetu vs. cílového výběhu včetně vyznačeného statického ROI a velikosti stojící želvy.
* **Tabulka 1 (definice):** Přehled datasetů pro detekci (zdroj, počet snímků a boxů, rozlišení, split train/valid, poznámka k překryvu nebo doméně).

### 3.2 Data pro Stage-2 Re-ID (SOPTOM a galerie výběhu)
* Průzkum surového datasetu SOPTOM a důvody vyřazení nevhodných identit.
* Rozdělení použitelných identit na hlavní *train/val* sadu a oddělený *heavy-occlusion stress test*.
* Galerie cílového jedince z výběhu (`tortoise_A`) jako čistě *cross-domain* kontrola a pool pozadí výběhu (`05_bg_pool/`, deduplikace).
* **Tabulka 2 (definice):** Souhrn složení finálního datasetu `06_final/` a galerie (skupina, počet identit, počet snímků, účel použití — train/val, stress test, cross-domain kontrola).

### 3.3 Pipeline čištění a maskování značek
* Krok za krokem: průzkum → ořez pozadí a tvorba masek těla → maskování umělých značek → deduplikace *burst* sekvencí → kontrola a dočištění masek těla → sloučení do soběstačné složky.
* Srovnání dvou navržených postupů (automatický HSV + segmentátor vs. sekvenční sledování pomocí SAM2) a zdůvodnění finální volby.
* Zdůvodnění volby neutrální obdélníkové výplně místo klasického i generativního inpaintingu.
* **Obrázek 2 (definice):** Schéma pipeline předzpracování dat od surových fotografií po finální `06_final/`.
* **Obrázek 3 (definice):** Vizuální ukázka před a po ořezu, maskování značky neutrálním obdélníkem a dočištění masky těla.

---

## 4. Stage-1: Lokalizace a detekce želv

*Zdroje: `docs/detector-selection.md`, `docs/detector-baseline-eval.md`*

### 4.1 Výběr architektury a systémová omezení
* Fyzika mřížky příznakových map (*stride*) pro malé cíle a potřeba zachovat rozlišení pro Stage-2 výřezy z plného obrazu.
* Optimalizace vstupního poměru stran pro 16:9 kameru a omezení cílového hardwaru (Verdin i.MX8M / i.MX95, INT8, oddělené NMS, kadence klíčových snímků).
* Srovnání kandidátních detektorů a obhajoba zvoleného modelu.
* **Tabulka 3 (definice):** Porovnání kandidátních detektorů (model, vstupní rozlišení, parametry, GFLOPs, vhodnost pro malé/překrývající se cíle, kompatibilita s NPU).

### 4.2 Baseline trénink a diagnostika selhání na videu
* Nastavení baseline tréninku na veřejném datasetu a zhodnocení validačních metrik (včetně upozornění na překryv zdrojových snímků).
* Výsledek vyhodnocení na cílových videozáznamech.
* Experiment izolující vliv velikosti cíle vs. *domain shiftu* pomocí statického ROI ořezu.
* Ověření možnosti automatického předznačení (*off-the-shelf* předtrénované modely) a důvod přechodu k manuální anotaci.

### 4.3 Fine-tuning na ROI v nativním rozlišení
* Nastavení fine-tuningu na ručně anotovaných snímcích z videa 1.
* Kvantitativní vyhodnocení na validačním splitu a na obou celých videích (trénovaném i neviděném).
* **Tabulka 4 (definice):** Vývoj úspěšnosti detektoru (varianta modelu / ROI, validační metriky P/R/mAP@0.5/mAP@0.5:0.95, úspěšnost detekce na videu 1 a videu 2, průměrná konfidence).
* **Obrázek 4 (definice):** Ukázky detekcí (úspěšné i problémové — stín, tráva, nízká viditelnost) z neviděného videa.

---

## 5. Stage-2: Re-identifikace podle textury krunýře

*Zdroje: `docs/reid-training-plan.md`, `docs/reid-gallery-query-splits.md`, `docs/reid-baseline-eval.md`*

### 5.1 Architektura enkodéru a tréninkové nastavení
* Popis sítě (předtrénovaný backbone, projekce do embeddingu, `BNNeck`, `L2`-normalizace).
* Vzorkování mini-batchů (`P × K`), volba optimalizátoru, diferenciální rychlosti učení, warmup zmrazení backbone a hardwarová omezení.
* Srovnávané varianty architektur a ztrátových funkcí.

### 5.2 Online augmentace a přemostění domény (*domain bridge*)
* Zákaz zrcadlení (*flip*) a agresivního ořezu z důvodu zachování biometrické identity.
* Zachování poměru stran (*square letterbox*), plná rotace, jemná perspektiva a jitter boxu.
* Online randomizace pozadí (výřezy z výběhu vs. neutrální/zemitá výplň vs. černé pozadí) a její přínos pro budoucí C++ runtime.
* Degradace rozlišení, rozostření, JPEG komprese a fotometrické úpravy jako most mezi studiovými fotkami a videem.
* **Tabulka 5 (definice):** Přehled online augmentací (kategorie, transformace, parametry/pravděpodobnost, technický důvod).

### 5.3 Adaptivní okluze a verifikace proti zkratkám (*shortcut audit*)
* Proč nestačí obyčejný `RandomErasing` ani samotný jitter reálných masek.
* Princip monotónního rozšiřování reálných masek (*outward-only jitter*).
* Algoritmus *budget-aware area-driven top-up* (sjednocení počtu a plochy okluze napříč identitami bez přetržení informativního vzoru krunýře).
* Metodika *shortcut auditu* (lineární a MLP sonda nad statistikami masek bez pixelů krunýře) a rozhodnutí, která z něj vzešla (vyčlenění *heavy-occlusion* jedinců, odstranění režimu bez masek).
* **Obrázek 5 (definice):** Schéma / ukázka účinku adaptivní okluze a randomizace pozadí na jednom trénovacím snímku.
* **Tabulka 6 (definice):** Vývoj *shortcut auditu* napříč iteracemi (verze/režim, počet identit a šance, přesnost lineární a MLP sondy, průměrný počet boxů, pokrytá plocha, podíl snímků s 0 boxy).

### 5.4 Evaluační protokol a splity
* *Open-set* 5-fold křížová validace přes hlavní identity (obě světelné seance jedné identity společně v tréninku).
* Manuální rozdělení `gallery`/`query` podle světelných/časových seancí a zdůvodnění symetrického obousměrného vyhodnocení (`1→2` a `2→1`).
* Definice sledovaných metrik (`Rank-1`, `Rank-5`, `mAP`, `Prototype Rank-1`, průměrná *intra*/*inter* kosinová vzdálenost, separace, `Pair ROC-AUC`).
* Zásada oddělení `tortoise_A` a *stress-test* identit od výběru `best.pt`.
* **Tabulka 7 (definice):** Rozdělení hlavních identit do 5 foldů (fold, trénovací identity, neviděné testovací identity) — volitelně odkaz na kompletní seanci tabulku v příloze.

---

## 6. Výsledky a diskuse

*Zdroje: `docs/reid-baseline-eval.md`, `artifacts/runs/*/cv_summary.json`, `artifacts/runs/*/stress_test_eval.json`, `artifacts/runs/*/eval_with_turtle_a/`*

### 6.1 Zero-shot baseline
* Chování zmrazených ImageNet příznaků na sanitovaném datasetu a galerii výběhu.
* Interpretace výrazného rozdílu mezi čistými jedinci, silně maskovanými jedinci a `tortoise_A` (důkaz nutnosti adaptivní okluze a randomizace pozadí).
* **Tabulka 8 (definice):** Zero-shot výsledky pro jednotlivé backbone sítě (směr `1→2`, `2→1`, průměr; všechny hlavní metriky).

### 6.2 Výsledky dotrénovaných metrických modelů (5-fold CV)
* Souhrnné porovnání architektur a ztrátových funkcí napříč 5 foldy.
* Chování na *heavy-occlusion stress testu* a na *cross-domain* kontrole `tortoise_A`.
* **Tabulka 9 (definice):** Srovnání experimentů (experiment, backbone, loss, augmentace/maskování, `Rank-1`, `mAP`, `Proto R1`, `Sep`, `Pair AUC`, poznámka — průměr ± směrodatná odchylka).
* **Tabulka 10 (definice):** Detailní výsledky nejlepšího modelu po jednotlivých foldech (fold, nejlepší epocha, všechny metriky + samostatná evaluace `tortoise_A`).
* **Obrázek 6 (definice):** Graf distribuce *intra-class* vs. *inter-class* kosinových vzdáleností (a případně CMC křivka / UMAP nebo t-SNE projekce embeddingů).

### 6.3 Ablace, kontrola zkratek a kvalitativní analýza
* Vliv maskování vs. nemaskovaných dat (*Clever Hans* rozdíl), pokud je doplněn.
* Interpretace zbytkové predikovatelnosti v *shortcut auditu* (počet boxů u více-tečkovaných jedinců).
* Plán / výsledky Grad-CAM vizualizace (zda se síť zaměřuje na kresbu štítků krunýře místo obdélníků).
* **Obrázek 7 (definice):** Ukázky Grad-CAM map / typických správných a chybných přiřazení `query → gallery`.

### 6.4 Omezení současného stavu
* Malý počet trénovacích identit a omezená rozmanitost terénního videa (pouze jedna scéna/výběh).
* Chybějící formální anotace testovacího videa 2 pro výpočet přesného `mAP` detektoru.
* Neprovedená end-to-end integrace Stage-1 + Stage-2, temporální agregace stop a C++ / NPU benchmark.

---

## 7. Závěr a budoucí práce

*Zdroje: `docs/detector-baseline-eval.md`, `docs/reid-baseline-eval.md`, `docs/proposal.md`*

* Shrnutí hlavního výzkumného závěru (nakolik textura krunýře na sanitovaných datech umožňuje spolehlivou *open-set* re-identifikaci).
* Přehled klíčových metodických poučení (vliv *domain shiftu* u detektoru, nutnost *shortcut auditu* u Re-ID).
* Konkrétní návazné kroky: formální evaluace detektoru na videu 2, dokončení Grad-CAM / ablace na `02_dedup`, export do ONNX a implementace C++ video pipeline s temporální agregací embeddingů pro Verdin i.MX95.

---

## Literatura a zdroje

* Referenční studie DL-ID (2025) a dataset SOPTOM.
* Ultralytics YOLOv8, PyTorch, torchvision, SAM2 / YOLOE, OpenCV, ONNX Runtime.
* Dokumentace cílového hardwaru Toradex Verdin i.MX8M Plus / i.MX95.

---

## Přílohy (volitelné)

* **Příloha A:** Kompletní tabulka manuálních hranic `gallery`/`query` seancí (`docs/reid-gallery-query-splits.md`).
* **Příloha B:** Klíčové konfigurační soubory (`configs/detector.yaml`, `configs/detector_finetune.yaml`, `configs/reid.yaml`).
* **Příloha C:** Reprodukovatelné příkazy pro spuštění *shortcut auditu*, evaluace a tréninku.
