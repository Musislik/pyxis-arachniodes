# Identifikace jedinců želvy zelenavé z videozáznamu na základě textury krunýře
Smyslem projektu je otestování využitelnosti jedinečné textury želvího krunýře k rozpoznání konkrétních jedinců želvy zelenavé.

## 1. Cíl projektu
Hlavním cílem práce je navrhnout a implementovat algoritmus počítačového vidění, který v zadaném videozáznamu detekuje želvu zelenavou a na základě referenčních snímků krunýře určí, o kterého ze dvou specifických jedinců se jedná.

## 2. Vstupní data
*   Fotografie krunýřů želv pro referenční galerii
*   Sada fotek z výběhu želv (se želvami i bez nich)
*   Testovací videozáznam zachycující pohybující se želvy ve výběhu

## 3. Technické řešení
Postup zpracování bude rozdělen do následujících kroků, implementovaných v C++ za pomoci knihovny OpenCV, přičemž trénink sítí proběhne v Pythonu.

### 3.1. Detekce želvy
*   Nalezení objektu v obraze pomocí detektoru objektů (např. YOLOv8 nano / MobileNet-SSD), získání ROI. Síť bude dotrénována pomocí sady fotek z výběhu želv.

### 3.2. Rozpoznání konkrétního jedince
*   Rozpoznání bude probíhat pomocí extrakce příznaků. K extrakci bude využita konvoluční neuronová síť (např. MobileNetV2), dotrénovaná přístupem Deep Metric Learning (např. za využití Triplet Loss funkce). Síť nebude provádět přímou klasifikaci, ale převede obraz krunýře na kompaktní vícerozměrný číselný vektor (embedding), který reprezentuje jeho unikátní vizuální charakteristiky. Tento vektor bude porovnán s referenčními vektory obou želv.
