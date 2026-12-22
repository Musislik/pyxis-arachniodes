# Příprava fotek pro Stage-2 Re-ID (`photo/re-id/` a `photo/gallery/`)

**Související dokumenty:** [`proposal.md`](proposal.md) | [`technical-glossary.md`](technical-glossary.md) | [`detector-baseline-eval.md`](detector-baseline-eval.md)

---

## 1. Cíl a zásady předzpracování

Dataset SOPTOM (`photo/re-id/`, 24 jedinců *Testudo hermanni*) má tři specifika, která je nutné vyřešit před tréninkem Re-ID enkodéru:

1. **Nedokonale začerněné pozadí:** Kolem krunýře zůstávají drobné zbytky pozadí. Ruční anotace bounding boxů není nutná — polohu želvy i čistou masku lze získat automaticky prahováním nad šumem černé a výběrem největší souvislé komponenty.
2. **Burst sekvence (typicky 2+ záběry za odlišného nasvícení na jedince):** Snímky jednoho jedince obsahují husté burst sekvence, obvykle rozdělené alespoň do dvou samostatných záběrů za mírně odlišných světelných podmínek. Je nutné sekvence proředit podle vizuální rozdílnosti (kosinová vzdálenost po ořezu) a při následném vyhodnocení používat primárně **identity-disjoint (open-set) split**; pro rozdělení `gallery` vs. `query` uvnitř testovací identity pak oddělit první a druhou polovinu (jednotlivé světelné bloky, nikoli náhodný výběr — po deduplikaci už není potřeba uměle vyhazovat přechodovou mezeru).
3. **Umělé značky (kovové plechy a barevné značky na krunýři):** Musí být zamaskovány (minimálně povinně pro validační/testovací sadu a ideálně i pro trénink), aby síť nepoužívala zkratky (*Clever Hans effect*).
   - Pracuje se vždy s **celým krunýřem** (odpovídá výstupům Stage-1 `YOLOv8n` ve videu, kde má stojící želva jen cca `48×31 px` až `62×38 px`), nikoli s malými náhodnými výřezy.
   - Zamaskované oblasti (plechy i barevné značky, bez inpaintingu) se vyplňují **obdélníkovou maskou (bounding boxem) neutrální barvy** `(124, 116, 104)` (blízká nule po ImageNet normalizaci), nikoli čistou černou, aby se nepletly s černým pigmentem krunýře.
   - **Sladění s `RandomErasing`:** Při tréninku musí `RandomErasing` na všech želvách používat **stejný obdélníkový tvar i stejnou barvu výplně** (a případně lehce randomizovat velikost masky), aby síť nepoznala rozdíl mezi zamaskovanou značkou a běžnou augmentací.

---

## 2. Dva postupy ke srovnání

Skripty jsou navržené modulárně tak, aby šlo vyzkoušet oba způsoby maskování značek. Liší se pouze pořadím kroků **deduplikace** a **maskování**:

* **Postup 1 (rychlá automatika: HSV + textově řízený segmentátor):**
  ```text
  inspect_reid.py -> crop_carapace.py -> dedup_bursts.py -> mask_tags_auto.py -> review_and_apply_masks.py
  ```
  Deduplikace proběhne dříve, takže automatické maskování i vizuální kontrola běží jen na ~15–30 vybraných snímcích na želvu.

* **Postup 2 (SAM2 sledování přes sekvenci):**
  ```text
  inspect_reid.py -> crop_carapace.py -> mask_tags_sam2.py -> dedup_bursts.py -> review_and_apply_masks.py
  ```
  SAM2 potřebuje malé kroky mezi snímky, aby neztratil stopu značky; běží proto na husté (příp. mírně proředěné) sekvenci a deduplikace následně přenese k vybraným snímkům už hotové masky.

> **Stav volby postupu:** Pro finální dataset (`photo/re-id_work/06_final/`) byl zvolen a použit **Postup 2** (`mask_tags_sam2.py` → `dedup_bursts.py` → `review_and_apply_masks.py`). **Postup 1** (`mask_tags_auto.py`, HSV + `yoloe-11l-seg.pt`) je v repozitáři záměrně ponechán jako alternativní automatická pipeline; váhy `sam2.1_t.pt` a `yoloe-11l-seg.pt` jsou uloženy přímo v `python/data/`.

---

## 3. Specifikace 5 pomocných skriptů (`python/data/`)

### 3.1 `python/data/inspect_reid.py` — Průzkum a diagnostika datasetu
* **Účel:** Získat rychlý přehled o surových datech v `photo/re-id/` a `photo/gallery/` před spuštěním dalších kroků.
* **Vstup:** Cesta k `photo/re-id/` (a volitelně `photo/gallery/`).
* **Chování:**
  * Projde adresářovou strukturu, spočítá soubory na jedince, vypíše formáty (`.jpg`/`.png`), rozlišení a ověří přítomnost EXIF časových značek.
  * Vygeneruje přehledový arch (`contact_sheet.jpg`) s 1–3 reprezentativními snímky od každé želvy.
* **Výstup:** Textový souhrn / `summary.csv` + `contact_sheet.jpg` (okamžitě je vidět, které želvy mají plechy, které barvy a jak výrazné jsou zbytky pozadí).

---

### 3.2 `python/data/crop_carapace.py` — Vyčištění pozadí a těsný ořez
* **Účel:** Odstranit zbytky nedokonale začerněného pozadí kolem želvy a vytvořit jednotně oříznuté snímky s binární maskou těla/krunýře.
* **Vstup:** Surové snímky z `photo/re-id/` (pro `photo/gallery/` volitelně Stage-1 detektor `YOLOv8n`).
* **Chování:**
  * **SOPTOM (`photo/re-id/`):**
    1. Prahování nad JPEG šumem černé (`max(R, G, B) > práh`, výchozí cca `15`).
    2. Morfologické otevření (`MORPH_OPEN`) pro odstranění izolovaných smítek.
    3. `cv2.connectedComponentsWithStats` — ponechání pouze **největší souvislé komponenty** (želvy).
    4. Volitelná jemná eroze okraje masky (např. 2–5 px), pokud kolem obvodu drží barevný lem pozadí.
    5. Těsný bounding box kolem výsledné masky s jednotným paddingem (např. `5 %`).
  * **Galerie (`photo/gallery/`):** Pro 2 cílové želvy z výběhu (bez černého pozadí) použít fine-tunovaný Stage-1 `YOLOv8n` (`artifacts/runs/yolov8n_tortoise_roi960/weights/best.pt`), aby výřezy odpovídaly rámování detekcí z videa.
* **Výstup:**
  * Oříznuté a vyčištěné snímky (`cropped/<id>/*.png`),
  * Binární masky želvy (`body_masks/<id>/*.png`) využitelné v dalších krocích,
  * Kontrolní mřížka ořezů pro vizuální ověření prahu a paddingu.

---

### 3.3 `python/data/dedup_bursts.py` — Redukce burst sekvencí podle rozdílnosti
* **Účel:** Zredukovat burst sekvence u každé želvy na menší sadu vizuálně odlišných pohledů bez téměř duplicitních snímků při zachování rozmanitosti úhlů i světelných podmínek.
* **Vstup:** Oříznuté snímky z `crop_carapace.py` (a případně už vytvořené masky značek z Postupu 2).
* **Chování:**
  * Seřadí snímky jedince v sekvenci burstu (podle EXIF času, pokud existuje, jinak podle názvu souboru).
  * Postupně prochází sekvenci a ponechá snímek jen tehdy, když se dostatečně liší od již vybraných snímků (práh konfigurovatelný parametrem, příp. cílový maximální počet snímků na želvu).
  * Podporuje dva přepínatelné režimy rozdílnosti:
    1. **Embeddingová vzdálenost (výchozí):** kosinová vzdálenost $L_2$-normalizovaných příznaků z předtrénovaného ImageNet `MobileNetV2` / `ResNet18` (bez tréninku) — odolnější vůči drobným posunům.
    2. **Klasická (SSIM po zarovnání):** orientační zarovnání hlavní osy masky krunýře (`cv2.minAreaRect`, vhodné pro pohledy seshora) + SSIM.
  * Pokud běží v Postupu 2 (po SAM2), přenáší k vybraným snímkům i jejich odpovídající masky značek.
* **Výstup:** `manifest.csv` se seznamem vybraných snímků + náhledová mřížka vybraných záběrů pro každou želvu.

---

### 3.4 Tvorba masek plechů a barevných značek (2 alternativní skripty)

Oba skripty pracují nedestruktivně — originální ořezy nemění, pouze ukládají binární masky značek (`tag_masks/<id>/*.png`) a kontrolní náhledy.

#### A) `python/data/mask_tags_auto.py` (Postup 1 — automatický návrh)
* **Účel:** Plně automaticky navrhnout masky barevných značek i kovových plechů uvnitř masky želvy.
* **Chování:**
  * Kombinuje dvě větve a ukládá jejich masky **odděleně** (pro diagnostiku) i **sloučeně**:
    1. **HSV filtr nepřirozených barev:** uvnitř `body_masks` označí oblasti s odstínem mimo přirozenou žluto-okrovo-hnědo-černou paletu *Testudo hermanni* (modrá, zelená, červená, růžová, fialová) při dostatečné sytosti.
    2. **Textově řízený segmentátor (`yoloe-11l-seg` z `ultralytics`):** s prompty typu `"metal tag"`, `"paint mark"`, `"number label"`, `"sticker"` pro zachycení šedých kovových plechů a světlých/žlutých značek, které HSV nepokryje.
* **Výstup:** Binární masky (`tag_masks_hsv/`, `tag_masks_yoloe/`, `tag_masks_merged/`) + kontrolní náhledové mřížky s poloprůhledným červeným překryvem.

#### B) `python/data/mask_tags_sam2.py` (Postup 2 — sekvenční sledování přes SAM2)
* **Účel:** Přesné zamaskování plechů a barev napříč celou sekvencí burstu s minimem klikání pomocí `SAM2VideoPredictor` (`sam2.1_t.pt` / `sam2.1_s.pt` z již nainstalovaného `ultralytics`).
* **Chování:**
  1. Pro jednu želvu otevře 1. snímek oříznuté sekvence v OpenCV okně (čisté želvy bez značek lze jedním stiskem klávesy přeskočit).
  2. Uživatel klikne myší do plechu/barvy (levé tlačítko = kladný bod, pravé = záporný bod na krunýř, příp. box) a hned vidí náhled masky.
  3. Po potvrzení `SAM2VideoPredictor` propaguje masku přes celou sekvenci burstu.
  4. Pokud se při výraznějším otočení želvy maska ztratí, lze na zlomovém snímku doplnit korekční bod a dopropagovat zbytek.
* **Výstup:** Binární masky (`tag_masks_sam2/<id>/*.png`) + kontrolní náhledová mřížka s červeným překryvem.

---

### 3.5 `python/data/review_and_apply_masks.py` — Kontrola, rychlá oprava a finální aplikace
* **Účel:** Společný finální krok pro oba postupy, který zajistí snadnou vizuální kontrolu, případnou ruční korekci masek a vygenerování finálního datasetu pro Re-ID.
* **Vstup:** Oříznuté snímky (`cropped/`), vybrané `tag_masks/` (z Postupu 1 nebo 2) a volitelně `body_masks/`.
* **Chování:**
  1. **Kontrolní mřížky:** Vygeneruje přehledy (originál s poloprůhledně červenou maskou vedle zamaskovaného výsledku), aby bylo na první pohled vidět jak přehlédnuté místo, tak falešný zásah do kresby krunýře.
  2. **Interaktivní oprava (volitelný režim):** V OpenCV okně projde problémové snímky:
     * `Enter` / `Space` = schválit masku,
     * levý tah myší = dokreslit masku (přehlédnutý plech/barva),
     * pravý tah myší = vygumovat falešný zásah,
     * prostřední klik (`MMB`) / `Shift+RMB` / klávesa `x` nad shlukem = smazat celý souvislý shluk masky najednou.
  3. **Finální aplikace:** Kolem každé schválené komponenty masky vezme obdélník (bounding box s malým paddingem, aby nezůstal barevný okraj) a vyplní jej neutrální barvou `(124, 116, 104)` sladěnou s `RandomErasing`, poté uloží čistý dataset připravený pro split a trénink v `python/reid/`.
* **Výstup:** Finální sanitované snímky (`sanitized/<id>/*.png`) + aktualizovaný `manifest.csv`.

---

## 4. Doporučená struktura mezivýstupů

Aby zůstala surová data v `photo/re-id/` nedotčená a bylo snadné porovnat oba postupy i ablace (s maskováním vs. bez maskování), ukládají skripty výstupy do samostatné pracovní složky (ignorované v Gitu):

```text
photo/re-id_work/
├── 00_inspect/          # summary.csv, contact_sheet.jpg
├── 01_cropped/          # cropped/<id>/, body_masks/<id>/, previews/
├── 02_dedup/            # manifest.csv, vybrané snímky, mřížky
├── 03_masks_auto/       # (Postup 1, alternativa) HSV + YOLOE masky a kontrolní překryvy
├── 03_masks_sam2/       # (Postup 2, použito) SAM2 masky a kontrolní překryvy
├── 04_sanitized/        # Zkontrolované a zamaskované výřezy z review_and_apply_masks.py
├── 05_clean_masks_auto/ # Vyčištěné masky těla (clean_body_masks_auto.py; editace přes edit_body_masks.py)
├── 05_bg_pool/          # Výřezy pozadí výběhu (prepare_gallery.py)
└── 06_final/            # Soběstačný finální dataset (apply_clean_body_masks.py): images/, unmasked/, body_masks/, tag_masks/, manifest.csv
```

> **Poznámka k čištění masek těla a finálnímu složení:** Po kroku `04_sanitized/` navazují skripty pro dočištění masek těla (`clean_body_masks.py` jako první varianta s YOLOv8n + SAM2.1, nahrazený `clean_body_masks_auto.py`, a ruční editor `edit_body_masks.py` s výchozí cestou na `05_clean_masks_auto/`), příprava galerie a pozadí (`prepare_gallery.py` → `photo/gallery/tortoise_A/` a `05_bg_pool/`) a finální sloučení do soběstačné složky `06_final/` (`apply_clean_body_masks.py`). Po vytvoření `06_final/` lze objemné mezisložky (`01_cropped/`, `02_dedup/`, `04_sanitized/`) smazat.
