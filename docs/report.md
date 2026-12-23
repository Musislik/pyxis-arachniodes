# Detekce a individuální re-identifikace želv zelenavých z videozáznamu na základě textury krunýře

## 1. Úvod a zadání projektu

Hlavním cílem práce je navrhnout a implementovat algoritmus počítačového vidění, který v zadaném videozáznamu detekuje želvu zelenavou a na základě referenčních snímků krunýře určí, o kterého ze dvou specifických jedinců se jedná. Systém je navržen jako dvoufázová pipeline (detekce + extrakce příznaků a párování proti galerii) s cílovou platformou Verdin i.MX95.

## 2. Fáze 1: Detekce želv

Úkolem první fáze bylo lokalizovat želvy ve snímcích z pevně umístěné kamery ve výběhu a poskytnout těsné výřezy krunýře pro následnou re-identifikaci.

### 2.1 Výběr modelu a vstupní data

Z odlehčených architektur vhodných pro nasazení na Verdin modul byl jako hlavní detektor zvolen **`YOLOv8n`** (`~3,1 M` parametrů).

Pro 16:9 kameru byl pro snížení výpočetní náročnosti navržen obdélníkový vstup (výřez, ROI). Úvodní model byl natrénován na veřejném datasetu z Roboflow (`1 224` trénovacích a `216` validačních snímků).

Na validačním splitu Roboflow dosáhl model vynikajících výsledků (**`mAP@0.5 = 0,988`**, **`mAP@0.5:0.95 = 0,866`**). Pozdější kontrolou datasetu však byla odhalena výrazná podobnost trénovacích a validačních snímků. Při testování na dvou videozáznamech z cílového výběhu model selhal. 

Z prvního videa bylo proto vybráno `107` snímků (`1,0 FPS` během aktivního pohybu, `0,1 FPS` ve statických pasážích), které byly ručně anotovány v nástroji Label Studio (`171` ohraničujících boxů). Snímky byly bez časového překryvu rozděleny na `85` trénovacích a `22` validačních.

Při vyhodnocení nad celými videi vzrostlo pokrytí snímků na **`100,0 %`** na prvním (trénovaném) videu a **`83,0 %`** na druhém (neviděném) videu bez značných falešných detekcí, viz Tabulka 1.

*Tabulka 1: Výsledky detektoru na validačních splitech a celých videích z cílové kamery*

| Varianta detektoru (Fáze 1) | Trénovací / val. sada| Video 1 | Video 2 | Průměrná jistota (V1 / V2) |
| :--- | :--- | :---: | :---: | :---: |
| Baseline `YOLOv8n` | Roboflow | `0 / 1 377` (`0,0 %`) | `1 / 1 345` (`0,1 %`) | `— / 0,430` |
| **Fine-tuned `YOLOv8n`** | **Video 1 ROI** | **`1 377 / 1 377` (`100,0 %`)** | **`1 117 / 1 345` (`83,0 %`)** | **`0,854 / 0,814`** |

## 3. Fáze 2: Datasety a sanitace značek (*Clever Hans* prevence)

Druhá fáze převádí detekovaný výřez krunýře na kompaktní vektor příznaků (*embedding*) a určuje identitu jedince.

Referenční studie *DL-ID* [1] demonstrovala využitelnost hlubokého učení pro re-identifikaci želv zelenavých. Její autoři pro účely tohoto projektu jako jediní poskytli svůj jinak neveřejný dataset obsahující `24` jedinců. Snímky pocházejí z francouzské záchranné a výzkumné stanice **SOPTOM** (*Station d'Observation et de Protection des Tortues et de leurs Milieux*) [2], která pečuje mimo jiné o poraněné, handicapované či zabavené jedince — z toho pramení i častý výskyt poškození krunýře a identifikačního značení v datasetu.

Při prvotní kontrole dat byla odhalena dvě zásadní rizika zkreslující učení i vyhodnocení modelu v případě použití neupravených fotografií:

1. **Únik dat přes sériové snímání:** Každá želva byla focena ve dvou hustých fotografických sekvencích (rozdílné světelné podmínky). Náhodné rozdělení dat by proto vedlo k výskytu téměř identických snímků v trénovací i testovací sadě.
2. **Rozpoznávání umělých značek:** Většina jedinců byla označena kovovým identifikačním štítkem a část z nich navíc barvou. Cílem je však rozpoznávat přirozenou texturu a tvar krunýře, nikoliv umělé značky.

Příprava dat představovala nejpracnější část projektu.

### 3.1 Popis datasetu

Dataset obsahuje celkem `6 153` fotografií v rozlišení `2000×2000 px`. V surovém souboru byli jedinci na základě vizuální kontroly předtříděni do `8` skupin podle přítomnosti značek a poranění (Tabulka 2).

| Stav krunýře a značení | Počet jedinců |
| :--- | :---: |
| Bez značek a poranění | `5` |
| Štítek | `6` |
| Poranění | `2` |
| Poranění + štítek | `3` |
| Výrazné zabarvení + štítek | `2` |
| Lehké zabarvení | `2` |
| Lehké zabarvení + štítek | `1` |
| Poranění + štítek + výrazné zabarvení | `3` |
| **Celkem** | **`24`** |

*Tabulka 2: Rozdělení jedinců v původním datasetu SOPTOM podle vizuální kontroly značek a poranění.*

Během přípravy byli z dalšího zpracování vyřazeni `3` jedinci kvůli rozsáhlému poškození krunýře.

### 3.2 Maskování

Klíčovým krokem bylo přesné vymezení prvků, které je nutné v obraze zakrýt:

- **Maskované prvky:**
  - *kovové identifikační štítky*,
  - *barevné značky*,
  - *bílé značky / odumřelé kostní části krunýře* — z fotografií nebylo možné spolehlivě rozlišit, zda jde o bílé barevné značky, nebo o odumřelé kostní části krunýře (pravděpodobně po dřívějším zranění).
- **Ponechané přirozené znaky:**
  - přirozené oděrky, rýhy v rohovině a poranění bez výrazného viditelného ošetření,
  - chybějící části krunýře (`1` případ).

Pro zakrytí byly použity šedé obdélníky. Pro označení značek byly otestovány dva přístupy — automatická kombinace barevné filtrace s textově řízenou segmentací (`YOLOE`) a interaktivní sledování masky v sekvenci pomocí modelu **`SAM2`**. Pro spolehlivější zachycení nevýrazných kovových štítků a vyšší efektivitu práce byl zvolen postup s modelem `SAM2`, kde značka byla označena na úvodním snímku a model ji automaticky sledoval napříč celou sekvencí.

### 3.3 Následující postup přípravy datasetu

1. **Deduplikace *burst* sekvencí s přenosem masek:** Husté sekvence `21` použitelných jedinců (`5 334` snímků) byly deduplikovány na `981` vizuálně odlišných pohledů na základě podobnosti obrazových příznaků, přičemž se k vybraným snímkům automaticky přenesly již vytrasované masky značek.
2. **Automatický ořez pozadí:** Vybrané snímky byly automaticky oříznuty na oblast želvy s vygenerováním předběžných masek těla.
3. **Ruční kontrola a oprava masek značek:** Všech `981` vybraných snímků prošlo manuální vizuální revizí v interaktivním editoru postaveném na knihovně OpenCV, kde byly domaskovány opomenuté značky a odstraněny zbytečné zásahy do kresby krunýře.
4. **Čištění masek těla a sloučení:** Protože jednoduché prahování pozadí nebylo dostatečné, byly okraje masek těla subtrakčně dočištěny kombinací lokální variace barvy a textury, segmentace `SAM2` a odstranění tenkých okrajových artefaktů při zachování končetin a hlavy. Výsledné masky byly následně opět zkontrolovány a upraveny v interaktivním editoru.

![Ukázka sanitace masek těla a značek](figures/fig3_sanitation_example.png)

*Obrázek 1: Ukázka maskování značek želv*

### 3.4 Rozdělení dat

Fotografie zbývajících `21` želv byly rozděleny na dvě sady:

- **Hlavní trénovací/validační sada (`18` jedinců, `906` snímků):** želvy bez maskování nebo s mírným až středním rozsahem masek.
- **Oddělená testovací sada (`3` jedinci, `71` snímků):** želvy s velmi velkou zakrytou plochou. Protože méně maskovaným jedincům byly masky doplněny pro vyrovnání míry zakrytí (viz sekce 3.5 a 4.2), vyčlenění těchto `3` velmi zakrytých jedinců umožnilo výrazné snížení průměrného zakrytí krunýřů v hlavní sadě.
- **Galerie jedinců z cílového výběhu (mimo trénink):** pro *cross-domain* kontrolu a testy na reálném videu byly samostatně připraveny referenční snímky dvou cílových želv z výběhu — **želva A** (`22` vybraných snímků; zařazena i do *zero-shot* srovnání jako `22.` identita v Tabulce 3 a použita pro vizualizaci Grad-CAM v sekci 4.2) a **želva B** (`12` vybraných snímků; použita při testech na reálném videu v sekci 4.3). Obě želvy byly striktně vynechány z trénování i z výběru nejlepších vah modelu.

### 3.5 Úpravy snímků pro trénování (generování za běhu tréninku)

Za běhu tréninku byly aplikovány následující augmentace, které generují nové variace v každém kroku. Tento postup byl zvolen tak, aby se síť naučila ignorovat pozadí i horší ostrost a odstranila se tím nutnost segmentace želv od pozadí na cílovém Verdin modulu:

- náhodné rozšiřování existujících maskovacích boxů,
- přidávání nových maskovacích boxů pro vyrovnání počtu masek a celkové zakryté plochy,
- zarovnání do čtverce bez deformace poměru stran,
- náhodná rotace (bez zrcadlení kvůli asymetrii kresby krunýře, viz Obrázek 2),
- mírná změna měřítka a posun,
- mírné naklonění pohledu,
- náhrada pozadí upravovanými výřezy z terénních fotografií (`50 %`), náhodnou barvou (`25 %`) nebo ponechání černého pozadí (`25 %`),
- úprava jasu, kontrastu, sytosti a lehký posun barevného odstínu.

![Ukázka asymetrie kresby krunýře želvy zelenavé](figures/asymetrie-krunyre.jpg)

*Obrázek 2: Ukázka asymetrie kresby krunýře želvy zelenavé.*

![Ukázka výsledných trénovacích snímků](figures/fig4_adaptive_occlusion_aug.png)

*Obrázek 3: Ukázka výsledných trénovacích snímků. V levém sloupci jsou původní maskované želvy bez augmentace.*

## 4. Fáze 2: Trénink metrického modelu

### 4.1 Architektura, trénink a evaluace

Základ re-identifikační části tvoří předtrénovaná páteřní síť, za níž následuje *Global Average Pooling*, lineární projekce bez biasu, vrstva **`BNNeck`** (`BatchNorm1d` se zmrazeným nulovým posunem) a **`L2`-normalizace**. Podobnost dvou výřezů pak vyjadřuje kosinová vzdálenost $d = 1 - \mathbf{e}_1^\top \mathbf{e}_2 \in [0, 2]$.

Porovnávány jsou kombinace dvou páteřních sítí se dvěma ztrátovými funkcemi: ***Cosine Batch-Hard Triplet Margin Loss***, která v každé dávce optimalizuje nejtěžší pozitivní (nejvzdálenější) a nejtěžší negativní (nejbližší) příklad, a ***Supervised Contrastive Loss (SupCon)***, která současně využívá všechny pozitivní i negativní páry v dávce. Trénink probíhá ve vyvážených dávkách `8` želv × `4` snímky v průběhu `80` epoch s optimalizátorem `AdamW` a kosinovým poklesem učící rychlosti.

Model je hodnocen pomocí pětinásobné křížové validace v rámci `18` hlavních jedinců, přičemž v každém foldu je trénován na `14–15` jedincích a validován pouze na `3–4` zcela neviděných želvách. V tréninku vstupují obě světelné variace snímků jedince (viz úvod sekce 3) společně (pro učení světelné invariance), zatímco u testovacích identit jsou snímky rozděleny striktně mezi obě seance a vyhodnocují se obousměrně (`1→2` a `2→1`, průměr), aby se vyloučilo zkreslení vlivem osvětlení. Sledují se metriky **`Rank-1`**, **`Rank-5`**, **`mAP`**, **`Proto R1`** (porovnání vůči jednomu normalizovanému centroidu každé identity v galerii — vhodnější pro nasazení na Verdin modul) a **`Pair ROC-AUC`**. Nejlepší váhy se vybírají výhradně podle **`mAP`** na neviděných identitách.

Souhrnné výsledky všech čtyř natrénovaných variant oproti referenčním předtrénovaným modelům bez dotrénování (*zero-shot*) shrnuje Tabulka 3.

*Tabulka 3: Srovnání metrických modelů Fáze 2 Re-ID v 5-fold open-set křížové validaci na sanitovaném datasetu SOPTOM oproti zero-shot baseline (průměr ± směrodatná odchylka přes 5 foldů).*

| Model (páteřní síť) | Ztrátová funkce | Vyhodnocení | `Rank-1` | `Rank-5` | `mAP` | `Proto R1` | `Pair ROC-AUC` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV2` | *Zero-shot* (ImageNet) | `22` identit najednou | `18,9 %` | `47,5 %` | `14,6 %` | `21,3 %` | `0,622` |
| `ResNet18` | *Zero-shot* (ImageNet) | `22` identit najednou | `21,6 %` | `46,8 %` | `14,9 %` | `23,2 %` | `0,634` |
| `MobileNetV2` | `Triplet Margin Loss` | 5-fold CV (`18` hl. identit) | `82,2 % ± 6,2 %` | `95,4 % ± 3,6 %` | `76,6 % ± 4,7 %` | `85,7 % ± 7,5 %` | `0,878 ± 0,034` |
| `MobileNetV2` | `SupCon` | 5-fold CV (`18` hl. identit) | `82,8 % ± 6,7 %` | `95,5 % ± 2,8 %` | `75,0 % ± 3,6 %` | `86,4 % ± 9,5 %` | `0,871 ± 0,021` |
| `ResNet18` | `Triplet Margin Loss` | 5-fold CV (`18` hl. identit) | `88,8 % ± 6,3 %` | `95,5 % ± 3,3 %` | `83,5 % ± 5,8 %` | `89,6 % ± 6,2 %` | **`0,918 ± 0,028`** |
| **`ResNet18`** | **`SupCon`** | **5-fold CV (`18` hl. identit)** | **`89,1 % ± 4,5 %`** | `95,0 % ± 2,4 %` | **`84,3 % ± 4,6 %`** | **`90,0 % ± 3,6 %`** | `0,913 ± 0,035` |

*(Poznámka k interpretaci: Zero-shot baseline hodnotí všech `22` identit současně, zatímco v každém foldu 5-fold CV jsou `3–4` neviděné identity; pro přímé srovnání nezávislé na počtu identit v galerii slouží zejména párové `Pair ROC-AUC`, které po metrickém dotrénování vzrostlo z `0,622 / 0,634` na `0,871–0,918`.)* Nejvyšší přesnosti na neviděných SOPTOM identitách dosáhla kombinace **`ResNet18 + SupCon`** (`Rank-1 = 89,1 %`, `mAP = 84,3 %`, `Proto R1 = 90,0 %` s nejnižším rozptylem mezi foldy), zatímco `ResNet18 + Triplet` dosáhl nejvyššího `Pair ROC-AUC` (`0,918`). Na oddělené testovací sadě `3` silně zakrytých jedinců si všechny dotrénované varianty udržely `98,0–100,0 %` `Rank-1` (`mAP = 93,3–97,9 %`).


### 4.2 Vizualizace map pozornosti

Zmíněné augmentace byly přidávány postupně během ladění tréninkové pipeline. Mimo sledování hodnotících metrik byla prováděna vizualizace map pozornosti (**Grad-CAM**). Následující obrázky zobrazují mapy pozornosti pro kombinace páteřních sítí a ztrátových funkcí na třech snímcích želvy A. V každé trojici je zleva původní vstupní výřez, mapa pozornosti pro pozitivní podobnost a mapa pozornosti pro separaci od nejbližší negativní identity.

![Grad-CAM MobileNetV2 SupCon (fold 0, želva A)](figures/gradcam_reid_mobilenetv2_supcon_baseline_fold_0_turtle_A_row.png)

*Obrázek 4: Grad-CAM pro dotrénovaný model `MobileNetV2` se ztrátovou funkcí `SupCon` (`fold_0`, želva A).*

![Grad-CAM MobileNetV2 Triplet (fold 0, želva A)](figures/gradcam_reid_mobilenetv2_triplet_baseline_fold_0_turtle_A_row.png)

*Obrázek 5: Grad-CAM pro dotrénovaný model `MobileNetV2` se ztrátovou funkcí `Triplet Margin Loss` (`fold_0`, želva A).*

![Grad-CAM ResNet18 SupCon (fold 0, želva A)](figures/gradcam_reid_resnet18_supcon_baseline_fold_0_turtle_A_row.png)

*Obrázek 6: Grad-CAM pro dotrénovaný model `ResNet18` se ztrátovou funkcí `SupCon` (`fold_0`, želva A).*

![Grad-CAM ResNet18 Triplet (fold 0, želva A)](figures/gradcam_reid_resnet18_triplet_baseline_fold_0_turtle_A_row.png)

*Obrázek 7: Grad-CAM pro dotrénovaný model `ResNet18` se ztrátovou funkcí `Triplet Margin Loss` (`fold_0`, želva A).*

![Grad-CAM MobileNetV2 zero-shot (fold 0, želva A)](figures/gradcam_zeroshot_mobilenet_v2_fold_0_ref_turtle_A_row.png)

*Obrázek 8: Referenční Grad-CAM pro předtrénovaný model `MobileNetV2` bez dotrénování (*zero-shot*, `fold_0`, želva A).*

![Grad-CAM ResNet18 zero-shot (fold 0, želva A)](figures/gradcam_zeroshot_resnet18_fold_0_ref_turtle_A_row.png)

*Obrázek 9: Referenční Grad-CAM pro předtrénovaný model `ResNet18` bez dotrénování (*zero-shot*, `fold_0`, želva A).*

Zbývající foldy (`fold_1`–`fold_4`) pro všechny čtyři dotrénované varianty jsou pro úplnost uvedeny v **Příloze A** na konci dokumentu.

### 4.3 Ověření na reálném videu z výběhu

Přes dobré výsledky na sanitovaném benchmarku praktické nasazení na reálných videích z výběhu nefungovalo. V testech s neviděnou (netrénovanou) galerií na videích z výběhu (včetně začlenění galerie SOPTOM želv) nedokázaly modely ve videu rozpoznávat správného jedince. Hlavní příčinou tohoto selhání je pravděpodobně příliš nízké rozlišení želvy v celkovém záběru pevně umístěné kamery. Jemná kresba štítků nezbytná pro odlišení jedinců se tak v obraze ztratí. V praxi bude tento problém vyřešen automatickým optickým přiblížením v okamžiku detekce želvy. Tím bude zajištěn snímek krunýře v dostatečném rozlišení. Teprve po ověření takto snímaných detailních záběrů bude zahájena implementace na cílovém zařízení Toradex Verdin i.MX95.

## 5. Závěr

V rámci projektu byla navržena a ověřena dvoufázová pipeline pro lokalizaci a individuální *open-set* re-identifikaci želv zelenavých (*Testudo hermanni*) na základě textury krunýře. Výsledky dílčích fází ukázaly výrazný kontrast mezi validací na připraveném benchmarku a praktickým nasazením v reálném videu z výběhu:

1. **Detekce želv (Fáze 1) vyžadovala data z cílového prostředí:** Model `YOLOv8n` natrénovaný pouze na veřejném datasetu z Roboflow na cílových videích selhal pravděpodobně v důsledku skrytého překryvu v původní validační sadě. Po manuální anotaci `107` snímků z prvního videa a dotrénování vzrostlo pokrytí na `100,0 %` na prvním videu a **`83,0 %`** na neviděném druhém videu.
2. **Re-identifikace na základě textury krunýře:** Odstraněním burst duplicit (`6 153 → 977` snímků), zamaskováním kovových štítků i barevných značek obdélníky, lepším odstraněním pozadí a adaptivní okluzí za běhu tréninku s generováním pozadí dosáhl model `ResNet18 + SupCon` v pětinásobné křížové validaci na neviděných SOPTOM jedincích nejvyšších metrik (`Rank-1 = 89,1 %`, `mAP = 84,3 %`, `Proto R1 = 90,0 %`). Vizualizace Grad-CAM i kvantitativní analýza napříč všemi 5 foldy však ukázaly výrazný rozdíl mezi architekturami: `MobileNetV2` se na samotný krunýř zaměřuje více než `ResNet18` (na snímcích želvy A z výběhu `44,7 %` Triplet / `40,4 %` SupCon na krunýři oproti `22,2 %` / `29,4 %` u `ResNet18`). Jako kompromis pro nasazení na modulu Verdin bez nutnosti segmentace pozadí se proto jeví **`MobileNetV2 + Triplet`** s metrikami `Rank-1 = 82,2 %`, `mAP = 76,6 %` jako nejčistší z pohledu zaměření na texturu krunýře a nízké výpočetní náročnosti.
3. **Nasazení na reálném videu a navrhované řešení:** V testech na reálných videích z výběhu modely správného jedince spolehlivě nerozpoznávaly, pravděpodobně kvůli příliš nízkému rozlišení krunýře v přehledovém záběru (sekce 4.3). Řešením je automatický optický zoom po detekci želvy.

## Využití nástrojů umělé inteligence

Veškerý kód použitý v rámci tohoto projektu (skripty pro přípravu a sanitaci dat, trénování modelů i jejich evaluaci) byl napsán s využitím modelu Gemini. Vzhledem k tomu, že většina implementovaných operací spočívala v úpravách a zpracování fotografií (maskování, ořezy, čištění pozadí a augmentace), bylo možné jejich správnost průběžně a jednoduše vizuálně kontrolovat přímo na výsledných snímcích.

## Literatura a zdroje

[1] DURR, N., RODRIGUEZ-OLMOS, M., COURTECUISSE, J., GILBERT, C., LAIDEBEURE, S., LÉCU, A., NORD, A. L., PEDACI, F., WHITTINGTON, J. D., LE MAHO, Y. et al. *Deep learning-based photo-identification for non-invasive monitoring of animal populations: Application to penguins and tortoises*. Preprint, bioRxiv, 2025. DOI: [10.1101/2025.07.01.661353](https://doi.org/10.1101/2025.07.01.661353). Dostupné také na: https://www.researchgate.net/publication/393415287_Deep_learning-based_photo-identification_for_non-invasive_monitoring_of_animal_populations_Application_to_penguins_and_tortoises

[2] SOPTOM (*Station d'Observation et de Protection des Tortues et de leurs Milieux*). Záchranná a výzkumná stanice pro želvy, Carnoules, Francie. Dostupné na: https://www.tortuesoptom.org

[3] MUSIL, P. *pyxis-arachniodes* [zdrojový kód a dokumentace projektu]. GitHub. Dostupné na: https://github.com/Musislik/pyxis-arachniodes

## Příloha A: Doplňkové Grad-CAM vizualizace pro želvu A (`fold_1`–`fold_4`)

Následující obrázky rozšiřují sekci 4.2 (Obrázky 4–7) o zbývající čtyři foldy pětinásobné křížové validace pro stejné tři snímky želvy A (`DSC04291`, `DSC04297`, `DSC04298`). V každé trojici je zleva původní vstupní výřez, mapa pozornosti pro pozitivní podobnost a mapa pozornosti pro separaci od nejbližší negativní identity.

### Fold 1

![Grad-CAM MobileNetV2 SupCon (fold 1, želva A)](figures/gradcam_reid_mobilenetv2_supcon_baseline_fold_1_turtle_A_row.png)

*Obrázek A1: Grad-CAM pro `MobileNetV2` + `SupCon` (`fold_1`, želva A).*

![Grad-CAM MobileNetV2 Triplet (fold 1, želva A)](figures/gradcam_reid_mobilenetv2_triplet_baseline_fold_1_turtle_A_row.png)

*Obrázek A2: Grad-CAM pro `MobileNetV2` + `Triplet Margin Loss` (`fold_1`, želva A).*

![Grad-CAM ResNet18 SupCon (fold 1, želva A)](figures/gradcam_reid_resnet18_supcon_baseline_fold_1_turtle_A_row.png)

*Obrázek A3: Grad-CAM pro `ResNet18` + `SupCon` (`fold_1`, želva A).*

![Grad-CAM ResNet18 Triplet (fold 1, želva A)](figures/gradcam_reid_resnet18_triplet_baseline_fold_1_turtle_A_row.png)

*Obrázek A4: Grad-CAM pro `ResNet18` + `Triplet Margin Loss` (`fold_1`, želva A).*

### Fold 2

![Grad-CAM MobileNetV2 SupCon (fold 2, želva A)](figures/gradcam_reid_mobilenetv2_supcon_baseline_fold_2_turtle_A_row.png)

*Obrázek A5: Grad-CAM pro `MobileNetV2` + `SupCon` (`fold_2`, želva A).*

![Grad-CAM MobileNetV2 Triplet (fold 2, želva A)](figures/gradcam_reid_mobilenetv2_triplet_baseline_fold_2_turtle_A_row.png)

*Obrázek A6: Grad-CAM pro `MobileNetV2` + `Triplet Margin Loss` (`fold_2`, želva A).*

![Grad-CAM ResNet18 SupCon (fold 2, želva A)](figures/gradcam_reid_resnet18_supcon_baseline_fold_2_turtle_A_row.png)

*Obrázek A7: Grad-CAM pro `ResNet18` + `SupCon` (`fold_2`, želva A).*

![Grad-CAM ResNet18 Triplet (fold 2, želva A)](figures/gradcam_reid_resnet18_triplet_baseline_fold_2_turtle_A_row.png)

*Obrázek A8: Grad-CAM pro `ResNet18` + `Triplet Margin Loss` (`fold_2`, želva A).*

### Fold 3

![Grad-CAM MobileNetV2 SupCon (fold 3, želva A)](figures/gradcam_reid_mobilenetv2_supcon_baseline_fold_3_turtle_A_row.png)

*Obrázek A9: Grad-CAM pro `MobileNetV2` + `SupCon` (`fold_3`, želva A).*

![Grad-CAM MobileNetV2 Triplet (fold 3, želva A)](figures/gradcam_reid_mobilenetv2_triplet_baseline_fold_3_turtle_A_row.png)

*Obrázek A10: Grad-CAM pro `MobileNetV2` + `Triplet Margin Loss` (`fold_3`, želva A).*

![Grad-CAM ResNet18 SupCon (fold 3, želva A)](figures/gradcam_reid_resnet18_supcon_baseline_fold_3_turtle_A_row.png)

*Obrázek A11: Grad-CAM pro `ResNet18` + `SupCon` (`fold_3`, želva A).*

![Grad-CAM ResNet18 Triplet (fold 3, želva A)](figures/gradcam_reid_resnet18_triplet_baseline_fold_3_turtle_A_row.png)

*Obrázek A12: Grad-CAM pro `ResNet18` + `Triplet Margin Loss` (`fold_3`, želva A).*

### Fold 4

![Grad-CAM MobileNetV2 SupCon (fold 4, želva A)](figures/gradcam_reid_mobilenetv2_supcon_baseline_fold_4_turtle_A_row.png)

*Obrázek A13: Grad-CAM pro `MobileNetV2` + `SupCon` (`fold_4`, želva A).*

![Grad-CAM MobileNetV2 Triplet (fold 4, želva A)](figures/gradcam_reid_mobilenetv2_triplet_baseline_fold_4_turtle_A_row.png)

*Obrázek A14: Grad-CAM pro `MobileNetV2` + `Triplet Margin Loss` (`fold_4`, želva A).*

![Grad-CAM ResNet18 SupCon (fold 4, želva A)](figures/gradcam_reid_resnet18_supcon_baseline_fold_4_turtle_A_row.png)

*Obrázek A15: Grad-CAM pro `ResNet18` + `SupCon` (`fold_4`, želva A).*

![Grad-CAM ResNet18 Triplet (fold 4, želva A)](figures/gradcam_reid_resnet18_triplet_baseline_fold_4_turtle_A_row.png)

*Obrázek A16: Grad-CAM pro `ResNet18` + `Triplet Margin Loss` (`fold_4`, želva A).*
