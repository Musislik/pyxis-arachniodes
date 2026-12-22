# Detekce a individuální re-identifikace želv zelenavých z videozáznamu na základě textury krunýře

**Autor:** Pavel Musil (`256540@vutbr.cz`)  
**Předmět:** Počítačové vidění (POV), FIT VUT v Brně  
**Datum:** prosinec 2026  

---

## Abstrakt

> *[Abstrakt bude dokončen po doplnění kapitol 5–7. Dvou-fázová architektura řeší automatickou lokalizaci želv zelenavých (Testudo hermanni) ve videozáznamu z venkovního výběhu (Stage-1: YOLOv8n dotrénovaný na statickém ROI 960×540 při měřítku pixelů 1:1) a následnou open-set re-identifikaci podle epidermální textury krunýře (Stage-2: metrické učení s BNNeck a L2-normalizovanými embeddingy). Hlavní metodický důraz je kladen na eliminaci úniku dat v burst sekvencích a prevenci zkratek (Clever Hans effect) pomocí kurátorského maskování umělých značek neutrální výplní, čištění masek těla, online adaptivní okluze s plošným top-upem a kvantitativního shortcut auditu. Výsledky na referenčním benchmarku SOPTOM (5-fold open-set CV, Grad-CAM) a pilotní evaluace na reálných videích (Phase 1–3) budou doplněny v navazujících sekcích 5–7.]*

---

## 1. Úvod a zadání projektu

Neinvazivní monitorování ohrožených či chovaných jedinců želvy zelenavé (*Testudo hermanni*) vyžaduje spolehlivé rozpoznávání konkrétních zvířat bez nutnosti opakovaného odchytu nebo trvalých invazivních zásahů. Ačkoliv se v terénní praxi běžně používají umělé identifikační značky (barevné nátěry či štítky), přirozená epidermální kresba a pigmentace štítků krunýře tvoří jedinečný a dlouhodobě stabilní biometrický vzor.

Hlavním cílem projektu je navrhnout, implementovat a ověřit algoritmus počítačového vidění, který v reálném videozáznamu z venkovního výběhu automaticky detekuje želvu zelenavou a na základě referenční galerie fotografií určí její identitu v otevřeném režimu (*open-set* Re-ID). Systém je navržen jako dvou-fázová pipeline (detekce + extrakce příznaků a párování proti galerii) s cílovou platformou Verdin I.MX95.

---

## 2. Stage-1: Detekce želv

§předělej sekci 2 dle upravené sekce 3 - na tu jsem koukal. Je potřeba odstranit nepotřebné informace a smrsknout to§

Úkolem první fáze (*Stage-1*) je lokalizovat všechny želvy ve snímcích z pevně umístěné kamery nad výběhem a poskytnout těsné výřezy krunýře pro následnou re-identifikaci.

### 2.1 Výběr modelu a vstupní data

Z kandidátských architektur vhodných pro *edge* NPU (`SSDLite-MobileNetV2`, `NanoDet-Plus-m`, `YOLOv5n`, `YOLOv8n`, `YOLO11n`) byl jako hlavní detektor zvolen **`YOLOv8n`** (`~3.13 M` parametrů po fúzi, `73` vrstev; [`configs/detector.yaml`](../configs/detector.yaml)). Oproti `SSDLite-MobileNetV2`, jehož nejjemnější detekční mapa začíná až na `stride 16` a malé cíle se na ní rozpadají na jedinou buňku, detekuje `YOLOv8n` již na úrovni `P3` (`stride 8`). Současně kombinuje oddělenou klasifikační a regresní hlavu s *Task-Aligned Assignerem* (TAL) a *Distribution Focal Loss* (DFL), což zlepšuje oddělení těsně sousedících nebo po sobě šplhajících želv oproti `NanoDet-Plus-m`, a vyhýbá se pozornostním blokům `C2PSA` v `YOLO11n` rizikovým pro delegaci na NPU Vivante VIP8000 (i.MX8M Plus).

Pro 16:9 kameru bylo navrženo obdélníkové vstupní rozlišení `640×384` (místo čtvercového `640×640`), které eliminuje přibližně `43.75 %` neaktivní plochy *letterbox* pruhů a snižuje výpočetní náročnost z ~`8.7` na ~`5.2 GFLOPs` (~`40 %` úspora) při zachování hustoty pixelů na cíli. Pro cílové nasazení v C++ je *Non-Maximum Suppression* (NMS) ponechána mimo výpočetní graf NPU s prahem `IoU = 0.60–0.65`, aby se vzájemně překrývající se jedinci nepotlačovali. Výřezy pro Stage-2 se vždy berou z původního plného rozlišení snímku.

Úvodní *baseline* model byl natrénován na veřejném datasetu z Roboflow (`tortoise.v1-1.yolov8`, `1 224` trénovacích snímků a `216` validačních snímků s `238` instancemi — převážně detailní záběry želv rodu *Gopherus* na písku a hlíně). Trénink probíhal lokálně na GPU NVIDIA GTX 1060 6GB (`sm_61`, PyTorch `2.6.0+cu124`) po dobu `100` epoch při `imgsz=640`, `rect=False`, `batch=16`, `AdamW` (`lr0=0.002`) a povinné plné přesnosti FP32 (`amp=False`, neboť architektura Pascal nemá Tensor Cores a FP16 vede k numerické nestabilitě).

### 2.2 Selhání baseline modelu a izolace *domain shiftu*

Na validačním splitu Roboflow dosáhl baseline model na první pohled vynikajících metrik: **`Precision = 0.987`**, **`Recall = 0.967`**, **`mAP@0.5 = 0.988`** a **`mAP@0.5:0.95 = 0.866`** (`5.4 ms` na snímek). Detailní audit samotného datasetu však odhalil závažný skrytý ***data leakage***: mezi `673` unikátními kmeny v trénovací sadě a `207` kmeny ve validační sadě bylo **`105` sdílených zdrojových snímků**, což přímo zasáhlo **`114 / 216` (`52.8 %`) validačních snímků** (všechny s korelací pixelů `r > 0.90` a `106 / 114` s totožným anotačním souborem — liší se pouze jasem či expozicí, přestože soubor `README.roboflow.txt` uvádí, že nebyly použity žádné augmentace). Vysoké validační skóre tak pouze zakrylo nedostatečnou generalizaci modelu.

Při testování na dvou reálných Full-HD (`1920×1080`, ~`4 FPS`) videozáznamech z cílového výběhu (`hiv00057_opraveno.mp4`: `1 377` snímků; `hiv00059_opraveno.mp4`: `1 345` snímků) při nastavení `imgsz=(384, 640)`, `conf=0.25`, `iou=0.60` baseline model prakticky úplně selhal — zachytil jedinou detekci ze všech **`2 722` snímků** (`hiv00059` snímek 1041, `conf=0.43`). Diagnostika na snímku s ostře viditelnou želvou (`v57_f500`) nedala žádnou detekci ani po snížení prahu na `conf=0.01` a zvětšení vstupu až na `imgsz=1280`.

Aby se ověřilo, zda je příčinou selhání pouze malá velikost cíle (přibližně `32×27 px` po zmenšení na `640×384`), nebo **doménový posun** (*domain shift*), byl proveden izolační experiment se statickým výřezem aktivní části výběhu (`840×440 px` na `(x=480, y=390)`). Tento výřez zvětšil želvu na ~`20 %` šířky snímku, avšak úspěšnost detekce zůstala prakticky nulová: `2 / 1 377` snímků (`0.1 %`) na videu 1 a `2 / 1 345` snímků (`0.1 %`) na videu 2, přičemž vycentrovaná ostrá želva na `v57_f500` měla nadále `0` detekcí. Z toho vyplynulo, že hlavním úzkým hrdlem není měřítko, nýbrž doménový posun mezi světlými záběry *Gopherus* na písku a vzorovanou *Testudo hermanni* v trávě a hlubokém stínu (Obrázek 1).

| Varianta detektoru (Stage-1) | Trénovací / eval. sada | Val `mAP@0.5` | Val `mAP@0.5:0.95` | Video 1 (`1 377` sn.) | Video 2 (`1 345` sn.) | Prům. `conf` (V1 / V2) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline `YOLOv8n` (`640`) | Roboflow (`1 224 / 216`, *leakage* `52.8 %`) | `0.988` | `0.866` | `0 / 1 377` (`0.0 %`) | `1 / 1 345` (`0.1 %`) | `— / 0.430` |
| Baseline `YOLOv8n` + izolační ROI (`840×440`) | Roboflow (beze změny vah, test na ROI) | — | — | `2 / 1 377` (`0.1 %`) | `2 / 1 345` (`0.1 %`) | `0.454 / 0.351` |
| **Fine-tuned `YOLOv8n` ROI (`960×544`, epocha `38`)** | **Video 1 ROI (`85 / 22`, *overlap* `0 / 22`)** | **`0.998`** | **`0.775`** | **`1 377 / 1 377` (`100.0 %`)** | **`1 117 / 1 345` (`83.0 %`)** | **`0.854 / 0.814`** |

*Tabulka 1: Vývoj úspěšnosti detektoru Stage-1 (`YOLOv8n`) od veřejného baseline přes izolační experiment po dotrénování na cílovou kameru (prahování `conf=0.25`, `iou=0.60`).*

Před ruční anotací bylo ověřeno také automatické předznačení pomocí volně dostupných předtrénovaných modelů `yolov8m-oiv7.pt` (Open Images V7) a bezpromptového `yoloe-11l-seg-pf.pt`. Oba modely na celých snímcích (`1920×1080` i `640×360`) selhaly s `0` detekcemi; na výřezu ROI `840×440` zachytil `yolov8m-oiv7` necloněnou želvu v trávě jen slabě (`0.101–0.294`), úplně však minul želvu ve stínu přístřešku (`v57_f0399`), zatímco `yoloe-11l-seg-pf` želvu sice lokalizoval, ale chybně ji klasifikoval jako `bonnet` (`0.620`), `rodent` (`0.580`) či `pet` (`0.523`). Bez manuální anotace snímků přímo z cílové kamery tedy detektor spolehlivě nastartovat nešel.

![Srovnání domén Stage-1 a statický ROI výběhu](figures/fig1_stage1_roi.png)

*Obrázek 1: Vizuální ukázka doménového posunu mezi veřejným datasetem Roboflow (a) a cílovou Full-HD kamerou ve výběhu (b) s vyznačeným statickým 16:9 ROI `960×540 px` (`x=270, y=320`) a oběma anotovanými jedinci včetně malé stojící želvy ve vchodu do přístřešku.*

### 2.3 Dotrénování na snímcích z cílové kamery

Hlavním praktickým zjištěním Stage-1 je, že **bez dotrénování na snímcích přímo z cílové kamery detekce v reálném výběhu nefunguje**. Pro efektivní přípravu trénovací sady byl napsán adaptivní exportér [`python/data/extract_frames.py`](../python/data/extract_frames.py), který z videa 1 (`hiv00057_opraveno.mp4`, délka `344.90 s`) vybral `107` snímků v plném rozlišení `1920×1080`: `81` snímků v aktivním pohybovém úseku (`70–150 s`, vzorkování `1.0 FPS`) a `26` snímků ze statických úseků před pohybem a po něm (`0.1 FPS`).

Všech `107` snímků bylo ručně anotováno v nástroji Label Studio (`171` bounding boxů: `43` snímků s jedním boxem, `64` se dvěma). Rozměry stojící želvy u vchodu do přístřešku klesaly až na **`47.8×30.6 px`** (minimum; `p10 = 54.8×38.0 px`, medián `62.3×38.0 px`) a celková obálka všech anotací zabírala `x ∈ [384.5, 1116.4]`, `y ∈ [472.9, 712.5] px`. Původní užší ROI (`x=480`) by tedy aktivní želvu vlevo ořezal. Skript [`python/data/prepare_yolo.py`](../python/data/prepare_yolo.py) proto vytvořil statický 16:9 ROI **`960×540` na `(x=270, y=320)`** (`0` oříznutých boxů, horizontální rezerva ≥ `114 px`, vertikální ≥ `147 px`) a rozdělil snímky stratifikovaným časovým splitem na `85` trénovacích (`133` boxů) a `22` validačních (`38` boxů) bez jakéhokoli překryvu zdrojů (`0 / 22`).

Dotrénování ([`configs/detector_finetune.yaml`](../configs/detector_finetune.yaml)) navázalo na váhy baseline při **`imgsz=960, rect=True`** (efektivní vstup `960×544`, tedy nativní měřítko `1:1` bez zmenšování drobné stojící želvy pod hranici kroku `P3`), s `batch=8`, `amp=False` (FP32), `lr0=0.0005`, `scale=0.25` a `patience=20`. Předčasné zastavení proběhlo v epoše `58` s nejlepšími váhami z epochy **`38`**. Na validačním splitu dosáhl model `Precision = 0.994`, `Recall = 0.974`, `mAP@0.5 = 0.998` a `mAP@0.5:0.95 = 0.775` (`7.4 ms` inference na snímek na GTX 1060). Při vyhodnocení nad celými videozáznamy (`conf=0.25, iou=0.60`) vyskočilo pokrytí snímků na **`100.0 %` (`1 377 / 1 377`, `1 897` boxů, `avg_conf = 0.854`)** na videu 1 a **`83.0 %` (`1 117 / 1 345`, `1 141` boxů, `avg_conf = 0.814`)** na zcela neviděném videu 2 (`hiv00059_opraveno.mp4`) bez jediné falešné detekce na odlescích misky s vodou.

---

## 3. Stage-2: Datasety a sanitace značek (*Clever Hans* prevence)

Druhá fáze (*Stage-2*) převádí detekovaný výřez krunýře na kompaktní vektor příznaků (*embedding*) a určuje identitu jedince. 

Referenční studie *DL-ID* (2025, SOPTOM, Francie///), demonstrovala využitelnost hlubokého učení pro identifikaci želv zelenavých na souboru `24` jedinců. §jako jediní poskytli dataset, uvest že pochází ze záchrané stanice SOPTOM, která se asi stará o želvy ve špatném stavu - ověřit§. 

§uvodni veta§:

1. **Únik dat přes sériové snímání,** §želvy byly snímány ve dvou sekvencích§
2. ***rozpoznávání umělých značek*:** §některé želvy byly označeny barvou a většina jedinců byla označena štítkem§.

Příprava a sanitace dat představovala nejpracnější část projektu. 

### 3.1 §detailnější popis datasetu§

Dataset obsahuje celkem `6 153` fotografií s rozlišením `2000×2000 px`. V surovém souboru byly želvy podle vizuální kontroly předtříděny do `8` skupin podle přítomnosti značek a poranění §dát do názorné tabulky, české označení§ (`clean`: 5 jedinců, `mark`: 6, `injury`: 2, `injury-mark`: 3, `color-mark`: 2, `slight-color`: 2, `slight-color-mark`: 1, `injury-mark-color`: 3).

Během přípravy byly z dalšího zpracování vyřazeny 3 jedinci kvůli rozsáhlému poškození krunýře.

### 3.2 Maskování

Klíčovou fází maskování bylo přesné stanovení §maskovacích objektů§.

* **Maskované prvky:**
  * *kovové identifikační štítky*,
  * *barevné značky*,
  * *bílé značky / odumřelé kostní části krunýře* z fotografií nebylo možné poznat, zda-li se jedná o bílé barevné značky nebo o odumřelé kostní části krunýře (pravděpodobně po předešlém zrenění).
* **Ponechané §speciální znaky§:**
  * Přirozené oděrky, poranění bez značně viditelného ošetření a rýhy v rohovině krunýře.
  * Chybějící části krunýře (1 případ).

§přepsat aby to bylo velmi stručné bez popisu ostatních možností:§**Volba způsobu vyplnění — neutrální obdélník `RGB(124, 116, 104)`:**
  * Každá souvislá komponenta schválené masky značky je obalena těsným osově zarovnaným obdélníkem s okrajem `base_pad_px = 4` (aby nikdy nezůstal barevný lem na hraně) a vyplněna konstantní barvou **`RGB(124, 116, 104)`** (`NEUTRAL_FILL_RGB`), která po ImageNet normalizaci odpovídá přibližně nulovému signálu.
  * Černá barva `(0, 0, 0)` byla zamítnuta, neboť splývá s přirozeným černým pigmentem krunýře *Testudo hermanni*.
  * Klasický *inpainting* (`cv2.inpaint` Telea/NS) byl odmítnut, protože na středních a větších plochách (`12430413`, `10030413_paint`) vytváří hladké rozmazané přechody; konvoluční síť tento umělý rozmazaný gradient snadno rozpozná, avšak na rozdíl od jednoduchého obdélníku jej nelze při tréninku symetricky aplikovat na čisté želvy.
  * Generativní *inpainting* (LaMa / difuzní modely) byl odmítnut, protože do zamaskovaných míst halucinuje smyšlenou kresbu štítků, která se mění mezi snímky téhož jedince a zanáší do dat falešnou vnitrotřídní variabilitu.
  * Jednotný neutrální obdélník naopak umožňuje přesnou shodu s online augmentací `RandomErasing` stejného tvaru a barvy u všech jedinců.

### 3.3 Postup přípravy datasetu

1. **Automatický ořez pozadí§to se dělalo až po 3§**
2. **Srovnání dvou postupů maskování značek a volba SAM2§opět přepsat a výrazně zkrátit. zde se zmínit že byly vyzkoušeny obě metody a pro efektivitu byla zvolena SAM2§:** v projektu byly navrženy a implementovány dvě alternativní větve. *Postup 1* (`mask_tags_auto.py`) kombinuje filtraci nepřirozených odstínů v prostoru HSV s textově řízeným segmentátorem `yoloe-11l-seg.pt` až po deduplikaci; při ověření však nedokázal spolehlivě oddělit šedé kovové plechy a vybledlé tečky bez falešných zásahů do přirozené kresby. Proto byl zvolen **Postup 2 (`mask_tags_sam2.py` se `sam2.1_t.pt`)**, který pracuje na husté sekvenci před deduplikací: operátor označí kladným/záporným klikem značku na úvodním snímku a `SAM2VideoPredictor` masku sleduje napříč celou sekvencí (s možností korekčního zásahu při pootočení jedince).
3. **Deduplikace *burst* sekvencí s přenosem masek (`dedup_bursts.py`):** §opět výrazně zkrátit§ husté sekvence `21` použitelných identit (`5 334` snímků) byly sekvenčně proředěny na `981` vizuálně odlišných pohledů podle kosinové vzdálenosti zmrazených ImageNet příznaků (případně SSIM po zarovnání hlavní osy masky), přičemž se k vybraným snímkům automaticky přenesly již vytrasované SAM2 masky (`02_dedup/`).
4. **Ruční kontrola a oprava masek značek (`review_and_apply_masks.py`):** všech `981` vybraných snímků prošlo ruční vizuální revizí v OpenCV editoru///. V rámci oprav byly maskovány nedetekované značky a odstraňovány nepotřebné zásahy do kresby krunýře.
5. **Čištění masek těla a sloučení:** prahování nebylo dostatečné. /popsat pouze postup, nikoliv skript/Skript `clean_body_masks_auto.py` proto provedl subtrakční dočištění okrajů kombinací lokální směrodatné odchylky barvy a textury (`Lab`/`HSV`), `SAM2.1` segmentace a odstranění dlouhých tenkých výčnělků při zachování končetin a hlavy. Snímky byly následně opět opraveny v interaktivním OpenCV editoru.

![Ukázka sanitace masek těla a značek](figures/fig3_sanitation_example.png)

*Obrázek 3: Ukázka maskování.*

## Rozdělení

Fotografie zbývajících `21` želv byly rozděleny na:
* **Hlavní trénovací/validační sadu (`18` jedinců, `906` snímků):** želvy s nulovým nebo mírným až středním maskováním
* **Oddělenou testovací sadu (`3` jedinci, `71` snímků):** želvy s velkou zakrytou plochou byly vyřazeni z hlavní sady především pro výrazné snížení průměrného zakrytí krunýřů (§napsat že méně zamaskovaní jedinci byly maskováni, aby to bylo vyvážené, blíže popsané v sekci X§)

## §úpravy pro trénování (generování za běhu)§
§seznam:
náhodná expanze maskovacích boxů 
přidání nových maskovacích boxů pro dorovnání plochy zakrytí
Zarovnání do čtverce bez deformace poměru stran
náhodná rotace
změna měřítka
translace
perspektivní deformace (nevím co to je - napiš to jinak)
přidáno upravované pozadí z fotek (50 %) nebo náhodná barva (25 %) a nebo ponecháno černé (25%)
změna jasu, kontrastu, saturace a hue (co to je? - napsat jinak)
§

---

## 4. Stage-2: Trénink metrického modelu a *shortcut audit*
§sekci 4 jsem nečetl - dle předchozího stylu ho zkus smrsknout a odstranit z něj nepotřebné věci. Audit zmiňovat nemusíme, jen třeba na co jsme přišli pomocí toho kam kouká model §
### 4.1 Architektura, trénink a evaluační protokol

Protože cílový systém musí rozpoznat i jedince, kteří se vůbec nevyskytovali v trénovací sadě (*open-set* Re-ID), neprovádí síť klasifikaci do pevného počtu tříd, ale mapuje vstupní obraz krunýře (`224×224`) do kompaktního `128`-rozměrného vektoru příznaků (**embeddingu**).

**Architektura `TortoiseReIDNet` ([`python/reid/model.py`](../python/reid/model.py)):** Základ tvoří předtrénovaná konvoluční páteřní síť z `torchvision` (`MobileNetV2` s `1 280` výstupními kanály nebo `ResNet18` s `512` kanály), za níž následuje *Global Average Pooling*, lineární projekce bez biasu `Linear(feat_dim, 128, bias=False)` a vrstva **`BNNeck`** (`BatchNorm1d(128)` se zmrazeným posunem `bias = 0`), která centruje příznaky kolem počátku souřadnic. Výstupní vektor je následně **`L2`-normalizován** na jednotkovou hypersféru. Podobnost dvou výřezů pak vyjadřuje **kosinová podobnost** $\cos(\mathbf{e}_1, \mathbf{e}_2) = \mathbf{e}_1^\top \mathbf{e}_2 \in [-1, 1]$, resp. kosinová vzdálenost $d = 1 - \mathbf{e}_1^\top \mathbf{e}_2 \in [0, 2]$.

**Porovnávané ztrátové funkce ([`python/reid/losses.py`](../python/reid/losses.py)):**
1. ***Cosine Batch-Hard Triplet Margin Loss* (`margin = 0.3`):** pro každý kotevní snímek v dávce vybere v rámci téže dávky nejtěžší pozitivní příklad (maximální kosinová vzdálenost v rámci identity) a nejtěžší negativní příklad (minimální vzdálenost k jiné identitě) a optimalizuje $L = \max(0,\; d_{\text{pos}} - d_{\text{neg}} + 0.3)$.
2. ***Supervised Contrastive Loss (SupCon)* (`temperature = 0.07`):** kontrastivně přitahuje embeddingy všech pozitivních párů v dávce a současně je odděluje od všech negativních párů v jediném normalizovaném *softmax* kroku, což bývá stabilnější při menším počtu identit v trénovací dávce (`14–15` identit na fold).

**Tréninkové nastavení ([`configs/reid.yaml`](../configs/reid.yaml), [`python/reid/train.py`](../python/reid/train.py)):** Každá tréninková dávka je sestavena vyváženým `P × K` vzorkovačem (`P = 8` identit × `K = 4` snímků = `32` vzorků, `30` kroků za epochu). Síť je optimalizována metodou `AdamW` (`weight_decay = 1e-2`) s oddělenou učící rychlostí pro předtrénovaný enkodér (`lr_backbone = 1e-4`) a projekční hlavu s `BNNeck` (`lr_head = 1e-3`), kosinovým rozpadem učící rychlosti do `1e-6`, `5` úvodními zahřívacími epochami se zmrazeným enkodérem a celkovou délkou `80` epoch v plné přesnosti FP32 (`amp=False`, `cache_max_side=512`, `num_workers=6`).

**Evaluační protokol ([`docs/reid-gallery-query-splits.md`](reid-gallery-query-splits.md), [`python/reid/eval.py`](../python/reid/eval.py)):** Model je hodnocen v **5-fold *open-set* křížové validaci** (`seed = 42`) napříč `18` hlavními SOPTOM identitami (`14–15` trénovacích a `3–4` zcela neviděné testovací identity v každém foldu). U trénovacích identit vstupují do tréninku snímky z obou světelných seancí společně, aby se síť přímo učila světelné invarianci. U neviděných testovacích identit jsou snímky manuálně rozděleny na *Section 1* a *Section 2* přesně na hranici změny seance/osvětlení (celkem `521` vs. `456` snímků v SOPTOM) a vyhodnocení probíhá symetricky **obousměrně** (`1→2` a `2→1`, průměr), což odstraňuje zkreslení dané rozdílným počtem snímků v sekcích i rozdílným pořadím chladného/teplého nasvícení (pokud by síť sledovala vyvážení bílé místo krunýře, spárovala by želvu s jiným jedincem ze stejného světla).

Vyhodnocení sleduje celogaleriové metriky **`Rank-1`**, **`Rank-5`**, **`mAP`**, dále **`Proto R1`** (porovnání dotazu vůči jedinému `L2`-normalizovanému centroidu každé identity v galerii — metrika invariantní k velikosti galerie a odpovídající plánovanému C++ runtime), průměrnou vnitrotřídní a mezitřídní kosinovou vzdálenost (`intra`, `inter`), jejich separaci **`Sep = inter - intra`** a párové **`Pair ROC-AUC`**. Nejlepší váhy (`best.pt`) se v každém foldu vybírají výhradně podle **`mAP`** na neviděných SOPTOM identitách; *stress test* (`3` silně okludované identity) i terénní kontrola `tortoise_A` jsou od výběru modelu přísně odděleny. Při evaluaci dostávají ateliérové výřezy SOPTOM černý *letterbox* padding `RGB(0, 0, 0)` (aby nevznikaly ostré umělé okraje), zatímco terénní výřezy `tortoise_A` neutrální šedou `RGB(124, 116, 104)`.

### 4.2 Augmentace a adaptivní okluze

Veškeré augmentace probíhají **online** uvnitř `TortoiseTrainDataset` ([`python/reid/dataset.py`](../python/reid/dataset.py)), takže během `80` epoch vidí síť každý trénovací snímek v desítkách unikátních kombinací pozadí, natočení, degradace a okluzí bez rizika úniku dat na disku.

* **Biometrická omezení a geometrie:** Horizontální i vertikální zrcadlení (*flip*) je **přísně zakázáno**, protože vzor štítků krunýře je chirální/asymetrický a zrcadlení vytváří neexistujícího jedince. Zakázán je rovněž agresivní ořez (`scale < 0.7`), neboť Stage-1 `YOLOv8n` předává vždy celý krunýř. Každý vstup je nejprve doplněn čtvercovým *letterboxem* na `224×224`, podroben plné rotaci `0–360°` (`p = 1.0`), mírné změně měřítka (`0.82–1.05`), posunu (`±8 %`) a volitelné perspektivní deformaci (`0.15, p = 0.30`).
* ***Domain-bridge* a fotometrické úpravy:** Pro překlenutí propasti mezi ostrými ateliérovými snímky (`~1800 px`) a rozmazanými výřezy z venkovní kamery (`~48×31` až `150×100 px`) se pixely mimo `body_mask` online nahrazují (`50 %` náhodný výřez z `95` terénních patchů v `05_bg_pool/` s náhodnou `90°` rotací, `25 %` náhodná zemitá barva s šumem, `25 %` původní černá), čímž se síť učí ignorovat pozadí bez nutnosti jeho segmentace v cílovém C++ runtime. Následuje úprava jasu, kontrastu, sytosti a úzkého odstínu (`hue = 0.04`, `p = 0.80`), směrový ztmavující stín (`p = 0.40`, násobitel `≤ 1.0`), náhodné snížení rozlišení na `48–128 px` a zpětné zvětšení na `224×224` (`p = 0.50`), Gaussovské rozostření (`p = 0.30`) a JPEG komprese v kvalitě `40–90` (`p = 0.40`).
* **Adaptivní okluze (*outward-only jitter* + plošný *top-up*):** Místo statických obdélníků z `06_final/images/` čte trénovací dataset čisté ořezy `unmasked/`, masku těla `body_masks/` a binární masku reálných značek `tag_masks/` (Obrázek 4):
  1. Každý reálný box značky (`base_pad_px = 4`) se nejprve náhodně rozšíří **výhradně směrem ven** ($\Delta \in [0, 0.01 \cdot \max(H, W)]$), aby se nezapamatovala přesná geometrie masky a nikdy nedošlo k odhalení okraje barvy či plechu.
  2. Pro každý snímek nezávisle na jeho identitě se vylosuje cílový počet boxů $N_{\text{target}} \sim \text{UniformInt}(4, 12)$ a cílová zakrytá plocha $A_{\text{goal}} \sim \text{Uniform}(0.04, 0.12)$ s pevným stropem $A_{\max} = 0.12$ plochy `body_mask`.
  3. Pokud je $N_{\text{target}} > N_0$, doplní se deficit počtu $\Delta N$ syntetickými obdélníky v barvě `RGB(124, 116, 104)` (`box_area = 0.005–0.030` plochy těla, poměr stran $w/h \sim \text{LogUniform}(0.55, 1.80)$) se středy v nezakryté části `body_mask`. Při $\Delta N = 0$ se s pravděpodobností `0.25` přidá `1` klamný (*decoy*) box, pokud zbývá rezerva plochy.
  4. Nakonec proběhne až `6` kroků **plošného *top-upu*** (*area-driven top-up*), dokud aktuální zakrytá plocha zaostává za $\min(A_{\text{goal}}, A_{\max})$ o více než `0.4 %`. Tím je zajištěno, že ani jedinci s mnoha drobnými tečkami (např. `10530413`) nesplní pouze počet boxů bez vyrovnání zakryté plochy.

![Ukázka adaptivní okluze a randomizace pozadí](figures/fig4_adaptive_occlusion_aug.png)

*Obrázek 4: Průběh online augmentace na čistém jedinci `11030413` (`0` reálných značek, horní řada) a více-tečkovaném `10430413` (dolní řada): od nezamaskovaného vstupu (a) přes adaptivní okluzi vyrovnávající počet i plochu boxů (b), letterbox + rotaci + výměnu pozadí z `05_bg_pool/` (c) až po finální *domain-bridge* degradaci simulující kameru ve výběhu (d).*

### 4.3 *Shortcut audit* nad statistikami masek

Aby se kvantitativně ověřilo, že samotné rozmístění a velikost neutrálních obdélníků neumožňují síti uhodnout identitu želvy (*Clever Hans* zkratka), byla ve skriptu [`python/reid/shortcut_audit.py`](../python/reid/shortcut_audit.py) zavedena standardizovaná 5-fold stratifikovaná sonda na úrovni snímků (všechny augmentované průchody téhož snímku zůstávají v témže foldu). Lineární (*softmax*) i nelineární (2-vrstvý MLP) klasifikátor dostávají **pouze trojici statistik uvnitř `body_mask` bez jediného pixelu krunýře**: `[total_boxes, occluded_area_ratio, max_box_area_ratio]`.

| Iterace a režim auditu | Identity (šance) | Lineární sonda | MLP sonda | Prům. boxů | Zakrytá plocha (`p95`) | Max. box | Snímky s `0` boxy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Počáteční `v1` — `raw_static` | `21` (`4.8 %`) | `56.4 % ± 1.3 %` | `61.3 % ± 0.9 %` | `2.22` | `2.06 %` *(—)* | `1.41 %` | `17.4 %` |
| Počáteční `v1` — `jitter_only` (`0.02`) | `21` (`4.8 %`) | `53.3 % ± 1.3 %` | `56.0 % ± 1.1 %` | `2.01` | `3.34 %` *(—)* | `2.12 %` | `17.4 %` |
| Počáteční `v1` — `adaptive_occlusion` (`p_clean=0.05`) | `21` (`4.8 %`) | `21.1 % ± 0.7 %` | `29.0 % ± 0.7 %` | `4.42` | `8.07 %` *(—)* | `4.25 %` | `0.9 %` |
| Počáteční `v1` — `adaptive_no_clean` (`p_clean=0.0`) | `21` (`4.8 %`) | `20.4 % ± 0.6 %` | `27.5 % ± 0.4 %` | `4.65` | `8.38 %` *(—)* | `4.34 %` | `0.0 %` |
| Ablace (`21` id, `j=0.01`, `cap=0.26`, srovnání) | `21` (`4.8 %`) | `18.8 % ± 1.2 %` | `24.2 % ± 0.7 %` | `5.21` | `11.79 %` (`21.09 %`) | — | `0.0 %` |
| Ablace (`18` id, pouze početní doplnění, `cap=0.12`) | `18` (`5.6 %`) | `16.6 % ± 0.7 %` | `19.8 % ± 1.4 %` | `5.54` | `5.87 %` (`10.35 %`) | — | `0.0 %` |
| **Finální `v2` — `raw_static` (`06_final/`)** | **`18` (`5.6 %`)** | **`56.2 % ± 2.7 %`** | **`58.5 % ± 1.5 %`** | **`1.92`** | **`0.93 %` (`3.24 %`)** | **`0.65 %`** | **`18.8 %`** |
| **Finální `v2` — `jitter_only` (`0.01`)** | **`18` (`5.6 %`)** | **`55.0 % ± 2.4 %`** | **`57.2 % ± 1.7 %`** | **`1.86`** | **`1.41 %` (`5.10 %`)** | **`0.92 %`** | **`18.8 %`** |
| **Finální `v2` — finální adaptivní okluze (`top-up`)** | **`18` (`5.6 %`)** | **`16.9 % ± 0.9 %`** | **`16.8 % ± 0.5 %`** | **`5.92`** | **`7.95 %` (`11.50 %`)** | **`2.69 %`** | **`0.0 %`** |

*Tabulka 3: Vývoj *shortcut auditu* nad statistikami masek napříč iteracemi (zdroje: `artifacts/runs/reid_shortcut_audit/`, `reid_shortcut_audit_ablation/`, `reid_shortcut_audit_v2/`).*

Audit přímo vynutil čtyři zásadní úpravy finální tréninkové pipeline:

1. **Samotný *outward jitter* zkratku neodstraní:** Rozšíření reálných boxů bez syntetického zakrývání sotva snížilo přesnost MLP sondy (`61.3 % → 56.0 %` na `21` identitách, `58.5 % → 57.2 %` na `18` identitách), protože čisté želvy zůstávají na `0` boxech (`17.4–18.8 %` snímků) a silně zamaskované jedince jitter ještě více oddělí.
2. **Vyřazení `3` extrémních identit do samostatného *stress testu*:** Na `21` identitách zůstávali jedinci `10030413_paint` (`21.2 %` plochy), `10130413_paint` (`24.5 %`) a `12430413` (`20.9 %`, max. `31.5 %`) snadno oddělitelní nad `20 %` plochy a nutili zbytek datasetu k agresivnímu zakrývání (`cap = 0.26`, `p95 = 21.09 %`). Jejich vyčlenění snížilo potřebnou okluzi na `18` hlavních identitách téměř na polovinu (`7.95 %` průměr, `11.50 %` `p95`).
3. **Zrušení čistého režimu (`p_clean = 0.0`):** Odstranění zbytkové šance na `0` boxů eliminovalo jednoznačný podpis čistých jedinců (`11030413`, `11830413`, `12130413`, `12230413`) a snížilo přesnost MLP sondy z `29.0 %` na `27.5 %` již v iteraci `v1`.
4. **Přechod na plošný *top-up*:** Při pouhém doplňování počtu boxů zůstával jedinec `10530413` (mnoho drobných teček) oddělitelný nelineární MLP sondou (`19.8 %` vs. `16.6 %` lineární) díky nízké zakryté ploše (`4.04 %` vs. ~`6 %`) a malému největšímu boxu (`1.30 %`). Po nasazení plošného *top-upu* leží **všech `18` hlavních identit** v úzkém pásu **`7.75–8.35 %`** průměrné zakryté plochy a **`2.48–2.81 %`** největšího boxu při `0.0 %` snímků bez okluze. Lineární a MLP přesnost se srovnaly (`16.9 %` vs. `16.8 %`, pokles z `58.5 %`), což potvrzuje odstranění nelineárních prahových zkratek. Zbývající odstup od náhody (`5.6 %`) je dán výhradně mírně vyšším průměrným počtem boxů u `4` více-tečkovaných jedinců (`10430413`: `7.93`, `10530413`: `8.77`, `11330413`: `7.27`, `12330413`: `7.06` oproti `5.07–6.05` u ostatních `14`), což se po tréninku přímo ověřuje pomocí Grad-CAM atribucí v následující kapitole.
