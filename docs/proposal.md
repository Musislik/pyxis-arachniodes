# Project Proposal: Individual Re-Identification of Hermann's Tortoises Based on Carapace Pattern

<div class="header-meta">
<strong>Author:</strong> Pavel Musil (<code>256540@vutbr.cz</code>) &nbsp;|&nbsp; <strong>Course:</strong> Computer Vision (POV), FIT VUT Brno &nbsp;|&nbsp; <strong>Date:</strong> October 2026
</div>

### 1. Project Definition & Scope
The objective of this project is to evaluate the feasibility of and implement a computer vision system for automated individual re-identification (Re-ID) of Hermann's tortoises (*Testudo hermanni*) in video recordings. In conservation and husbandry, non-invasive individual tracking is critical. While manual tagging can be invasive, tortoise carapaces display unique, stable epidermal scute textures and pigmentation patterns.

**Project Scope:**
* **Tortoise Localization:** Robust detection of tortoises in video frames and extraction of bounding box regions of interest (ROI) containing the carapace.
* **Carapace Re-Identification:** Mapping carapace images into compact, discriminative numerical embedding vectors using deep metric learning, and matching query crops against a reference gallery dictionary of known individuals.
* **Feasibility Evaluation:** Verifying whether visual carapace features provide sufficient discriminative stability under natural enclosure variations (rotations, partial shadows, dirt, and perspective changes).

### 2. Preliminary Work Plan & Methodology
A hybrid architecture is adopted: deep learning model training and metric experimentation are implemented in **Python**, while the runtime video inference pipeline is implemented in **C++**. Python provides a vastly superior deep learning ecosystem (PyTorch, torchvision, flexible data loaders, and rapid prototyping) compared to C++ for model training. Conversely, C++ is chosen for the runtime inference pipeline to ensure compatibility with the project's long-term target edge platform (**Toradex Verdin i.MX95** SoM), although direct hardware deployment is out of scope for this semester project due to hardware availability and testing constraints.

* **Detection Module:** A lightweight detector (**YOLOv8 nano** / **MobileNet-SSD**) fine-tuned on enclosure photos (including empty enclosure backgrounds as negative samples) to localize tortoises and crop normalized carapace ROIs.
* **Feature Extraction & Deep Metric Learning:** A convolutional neural network (**MobileNetV2** / **ResNet18**) pre-trained on ImageNet and fine-tuned using a **Triplet Margin Loss** (with online semi-hard negative mining) and cosine distance. Instead of fixed-class classification (which cannot generalize to unseen individuals), the network outputs an L2-normalized embedding vector (e.g., 128-D) encoding unique scute textures.
* **Gallery Dictionary & Video Tracking:** Stills of the target tortoises from the enclosure, augmented with reference embeddings of the 24 tortoises from the training set to serve as distractors and enrich the gallery dictionary, are stored as prototypes. Query embeddings detected in the video stream are matched against dictionary entries using cosine similarity.
* **Existing Components vs. Custom Work:**
  * *Existing components:* Pre-trained backbones (PyTorch `torchvision`, Ultralytics YOLO), OpenCV, and ONNX Runtime.
  * *Custom work by author:* Data curation, burst reduction, tag/crack masking, metric learning training pipeline, reference gallery builder, C++ inference wrapper using OpenCV DNN / ONNX Runtime, and quantitative evaluation suite.
* **Team Contribution & Solo Justification:**
  * *Solo author:* Pavel Musil (pipeline design, data preparation, network training, C++ implementation, and evaluation).
  * *Compelling reason for individual work:* This project forms the algorithmic computer vision core (Phase 1 Proof-of-Concept) of a larger hardware edge-monitoring system utilizing a Toradex Verdin i.MX95 SoM and multi-camera spatial fusion in an outdoor enclosure.

### 3. Evaluation Plan
The evaluation validates individual scute discriminability on a sanitized benchmark and end-to-end video pipeline performance.

* **Datasets:**
  1. *Provided Research Dataset:* A dataset generously provided by the authors of *Deep learning-based photo-identification for non-invasive monitoring of animal populations: Application to penguins and tortoises* (2025, collected at SOPTOM, France), comprising 24 individuals of *Testudo hermanni*. Because the original data was collected in burst mode (producing highly correlated frames) and several animals carry artificial numbering tags or shell injuries, the dataset will be strictly filtered to remove burst redundancy, and artificial tags will be blacked out (masked) to prevent the network from taking shortcuts.
  2. *Enclosure Dataset & Reference Gallery:* High-resolution reference stills of the two target enclosure tortoises (for the gallery dictionary), empty enclosure background images (for negative detector training), and continuous test video footage of the tortoises moving in the enclosure.
* **Evaluation Metrics:**
  * *Re-ID Model:* **Rank-1 Identification Accuracy** (CMC curve) and **mean Average Precision (mAP)** on test splits of the sanitized 24-individual dataset; embedding separation margins (intra-class vs. inter-class cosine distances).
  * *Detection & Video Pipeline:* **mAP@0.5** / IoU for carapace localization; **frame-level and track-level identification accuracy** (percentage of video frames correctly assigned to Turtle A vs. Turtle B).
* **Reference Baseline Result:**
  * The baseline study (DL-ID, 2025) demonstrated successful identification on raw photos of these 24 tortoises. However, because their raw dataset included visible tags and burst sequences that likely inflated classification metrics, our evaluation establishes an unbiased, realistic baseline on sanitized, tag-masked scute patterns.
