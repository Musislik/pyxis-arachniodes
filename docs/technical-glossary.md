# Technical Concepts & Terminology Guide: Hermann's Tortoise Re-Identification

This document provides technical explanations for the machine learning and computer vision concepts, terminology, and methodologies referenced in the project proposal and discussions.

---

## 1. Python vs. C++ in Deep Learning: Training vs. Runtime Inference

### Why is Python used for Model Training?
* **Ecosystem & Libraries:** Modern deep learning research is almost exclusively built on Python. Frameworks such as **PyTorch**, **Torchvision**, **PyTorch Metric Learning**, and **Ultralytics YOLO** provide native Python APIs.
* **Autograd & Optimization:** Dynamic computation graphs, automatic differentiation, GPU kernel dispatch (CUDA/cuDNN), and mixed-precision training (`torch.cuda.amp`) are developed and tested first (and often exclusively) in Python.
* **Data Processing & Augmentation:** Libraries like **Albumentations**, **NumPy**, and **OpenCV-Python** allow rapid construction of complex augmentation pipelines (random rotations, color jitter, affine transformations) essential for small biological datasets.
* **Why not train in C++?** While C++ bindings like *LibTorch* exist, training in C++ is notoriously verbose, lacks community implementations for modern metric learning losses, has rigid data-loading pipelines, and dramatically slows down research experimentation due to compilation cycles.

### Why is C++ used for Runtime Inference?
* **Edge & Embedded Platforms:** The long-term objective of this project involves deployment on the **Toradex Verdin i.MX95** System-on-Module (SoM). Embedded edge devices require deterministic execution, low memory overhead, and minimal dependency footprints.
* **Hardware Accelerators (NPU/VPU):** Vendor runtimes (e.g., NXP eIQ, ONNX Runtime C++ API, OpenCV DNN) interface directly with hardware acceleration units through optimized C/C++ drivers, avoiding the memory and latency overhead of the Python Global Interpreter Lock (GIL).
* **Scope Boundary:** Direct deployment onto physical Verdin i.MX95 hardware is omitted from this semester project due to hardware availability and testing logistics; the C++ inference pipeline is developed on standard workstations to ensure future code portability.

---

## 2. Closed-Set vs. Open-Set Classification vs. Deep Metric Learning

### What is Closed-Set Classification?
A standard neural network classifier uses a fixed output layer (e.g., Softmax over $N$ classes).
* **The Assumption:** It assumes every test image belongs to one of the exact $N$ classes seen during training.
* **The Limitation:** If an unknown tortoise (individual $N+1$) appears, a closed-set network cannot recognize that it is new. It will forcefully classify the new tortoise as one of the existing $N$ individuals with high (and misleading) confidence. Adding a new animal requires restructuring the network and completely retraining it.

### What is Open-Set Recognition?
In open-set scenarios (typical of wildlife monitoring), the system must perform two tasks:
1. Determine whether an animal belongs to the known set of individuals.
2. If known, identify which one it is; if unknown, flag it as a new individual.

### What is Deep Metric Learning?
Instead of predicting a categorical class label, the network acts as a feature extractor (encoder) $f(x)$ that maps an image $x$ into a compact geometric space (an **embedding vector** in $\mathbb{R}^D$, e.g., $D = 128$).
* **Geometric Objective:** Images of the *same* tortoise are mapped close together in the vector space (small Euclidean or cosine distance). Images of *different* tortoises are pushed far apart.
* **Extensibility:** To register a new tortoise, one does not retrain the network. Instead, reference images are passed through the network once, and the resulting embeddings are saved in a reference database (gallery). Re-identification is performed via a simple nearest-neighbor lookup.

---

## 3. Triplet Margin Loss and Online Semi-Hard Negative Mining

### How Triplet Loss Works
Triplet loss trains an encoder using three images at a time:
1. **Anchor ($A$):** An image of a specific tortoise (e.g., Turtle 1).
2. **Positive ($P$):** A different image of the *same* tortoise (Turtle 1).
3. **Negative ($N$):** An image of a *different* tortoise (e.g., Turtle 2).

The network is trained using the objective:
$$L = \max\left(0, D(f(A), f(P)) - D(f(A), f(N)) + \alpha\right)$$
where $D(\cdot, \cdot)$ is the distance metric (typically squared Euclidean distance on $L_2$-normalized vectors) and $\alpha > 0$ is a predefined margin. The loss penalizes the network unless the negative is further from the anchor than the positive by at least margin $\alpha$.

```
[Anchor] <--- d(A, P) ---> [Positive]
[Anchor] <---------------- d(A, N) ----------------> [Negative]  (Satisfies margin α)
```

### What is "Negative Mining"?
A dataset with $M$ images contains $O(M^3)$ possible triplets. If triplets are selected purely at random:
* Most negatives are **Easy Negatives** ($D(A, N) \gg D(A, P) + \alpha$). These already satisfy the margin condition, yielding $L = 0$ and zero gradient. Training stalls because the model learns nothing from obvious pairs.
* Conversely, **Hard Negatives** ($D(A, N) < D(A, P)$) can cause violent gradient updates that collapse the representation early in training.

### What is "Semi-Hard Negative Mining"?
**Semi-Hard Negatives** are defined as negatives that are further from the anchor than the positive, but still lie within the margin boundary:
$$D(f(A), f(P)) < D(f(A), f(N)) < D(f(A), f(P)) + \alpha$$
These examples are neither trivially easy nor destructively hard. They provide consistent, informative gradients that guide the network to separate fine-grained visual differences (such as minor suture curves on tortoise scutes).

### Why "Online"?
Instead of searching through millions of images on a hard drive prior to each epoch (offline mining), **online mining** processes an entire mini-batch on the GPU simultaneously. All pairwise distances between batch embeddings are computed in parallel, and all valid semi-hard triplets within that batch are extracted instantly.

---

## 4. ImageNet and Pre-training (Transfer Learning)

### What is ImageNet?
ImageNet is a benchmark computer vision dataset containing over 1.4 million annotated photographs across 1,000 object categories (ranging from vehicles and tools to animals and plants).

### Why use an ImageNet-pre-trained Model?
Training deep convolutional neural networks (e.g., MobileNetV2, ResNet18) from random initialization requires tens of thousands of diverse images. If initialized randomly on a small biological dataset, the network quickly overfits.
* **Transfer Learning:** A model pre-trained on ImageNet has already learned universal low-level visual features in its early layers (edge detectors, color gradients, corner filters, Gabor-like textures).
* When fine-tuning on tortoises, we retain these robust feature extractors and only adapt the higher layers to specialize in carapace scute geometries.

---

## 5. Embeddings and the Reference Gallery / "Dictionary"

### What is an Embedding?
An embedding is a fixed-length numerical array (e.g., a 128-dimensional vector of floating-point numbers) produced by the network's final layer, normalized so its Euclidean length is 1 ($\|v\|_2 = 1$). It represents the high-level semantic "fingerprint" of a carapace.

### What is a Gallery / Dictionary?
In re-identification terminology:
* **Gallery (Dictionary):** A stored database of reference embeddings of known individuals.
* **Query:** A newly detected carapace crop from a video frame whose embedding is generated on the fly.
* **Matching:** The query embedding is compared against all entries in the gallery using **Cosine Similarity** ($\cos(\theta) = u \cdot v$). The identity corresponding to the highest similarity above a confidence threshold is assigned.

### Why include Training Individuals as "Distractors"?
If the gallery only contained 2 target individuals (Turtle A and Turtle B):
* A random binary guess would yield 50% accuracy.
* Any noisy crop would be forced to match either A or B, masking subtle model failures.

By populating the gallery dictionary with embeddings of the **24 tortoises from the training dataset** alongside the two enclosure tortoises, the gallery is significantly enriched. These 24 individuals act as **distractors**: if the model extracts a flawed embedding from Turtle A, it will likely match one of the 24 distractors rather than falsely confirming Turtle A or B, providing a much more rigorous and realistic evaluation.

---

## 6. Dataset Challenges: Burst Mode and Masking Tags / Injuries

### What is Burst Photography and why is it problematic?
In burst mode, a camera captures multiple frames per second. If 100 photos of a tortoise are taken in a 20-second burst:
* The lighting, camera angle, tortoise pose, and background are practically identical across adjacent frames.
* **Data Leakage:** If photos from the same burst are randomly split into training and test sets, the neural network does not learn the tortoise's anatomical scute pattern. Instead, it memorizes the specific glare spot, camera angle, or background blade of grass present in that burst.
* **Solution:** Burst reduction (subsampling images taken at different times, angles, and lighting setups) to ensure each image represents genuine variance.

### Why Black Out (Mask) Artificial Tags and Cracks? (Clever Hans Effect)
The user noted that several tortoises in the provided dataset carry metal tags with engraved numbers or have visible shell injuries (e.g., cracked carapaces).
* **Shortcut Learning (The Clever Hans Effect):** Deep neural networks are notorious for taking the easiest mathematical path to minimize loss. If Turtle #7 has a shiny metal plate with "07" stamped on it, the network will learn to detect the shiny metal plate and read the number, rather than analyzing the scute morphology. It will score 100% on the training set but fail completely on untagged wild tortoises.
* **Is Blacking Out Correct? Yes.** Masking or inpainting artificial identifiers (drawing a neutral black box or synthetic patch over tags and distinct fractures) forces the network's attention onto the natural scute boundaries, epidermal growth rings, and pigmentation patterns. This is standard scientific best practice in animal biometrics.

---

## 7. Negative Samples in Object Detection: Empty Enclosure Photos

### Why are Photos of the Enclosure *Without* Tortoises Needed?
When training an object detector (like YOLO):
* If the training set only contains images *with* tortoises, the detector learns what a tortoise looks like, but has no examples of "hard background."
* In an outdoor tortoise enclosure, natural elements—such as round smooth rocks, clumps of dry grass, patches of mulch, or dome-shaped mounds of earth—visually resemble tortoise carapaces.
* Providing photos of the **empty enclosure** (images with zero bounding box annotations) teaches the detector what constitutes pure background. This dramatically suppresses **false positive detections** during continuous video monitoring.

---

## 8. Why Published Benchmark Accuracies (e.g., 99.7%) Can Be Biased

The preprint (*DL-ID: Deep learning-based photo-identification...*, 2025) reported 99.7% identification accuracy on the 24 Hermann's tortoises.
* If that benchmark was evaluated on raw burst photographs containing visible numbered tags and shell injuries, the reported 99.7% metric reflects tag identification and burst memorization in addition to pattern recognition.
* By acknowledging these data artifacts, removing burst correlation, and masking tags, our project evaluates true morphological texture discriminability. Even if the resulting accuracy on sanitized data is numerically lower (e.g., 85–95%), it represents genuine, scientifically valid biological re-identification.
