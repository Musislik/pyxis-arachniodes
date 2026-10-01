# Identification of Hermann's Tortoise Individuals from Video Footage Based on Carapace Texture

The purpose of the project is to evaluate the feasibility of using the unique texture of the tortoise carapace to recognize specific individuals of Hermann's tortoise (*Testudo hermanni*).

## 1. Project Objective

The main objective of the project is to design and implement a computer vision algorithm that detects a Hermann's tortoise in a given video recording and, based on reference images of the carapace, identifies which of the two specific individuals it is.

## 2. Input Data

* Photographs of tortoise carapaces for the reference gallery
* A dataset of photos from the tortoise enclosure (both with and without tortoises)
* Test video footage capturing moving tortoises in the enclosure

## 3. Technical Solution

The processing pipeline will be divided into the following steps, implemented in C++ using the OpenCV library, with neural network training carried out in Python.

### 3.1. Tortoise Detection

* Object localization in the frame using an object detector (e.g., YOLOv8 nano / MobileNet-SSD) and extracting the Region of Interest (ROI). The network will be fine-tuned using the dataset of photos from the tortoise enclosure.

### 3.2. Individual Identification

* Recognition will be performed via feature extraction. A convolutional neural network (e.g., MobileNetV2), fine-tuned using a Deep Metric Learning approach (e.g., using a Triplet Loss function), will be used for extraction. Rather than performing direct classification, the network will map the carapace image into a compact multidimensional numerical vector (embedding) representing its unique visual features. This vector will then be compared against the reference vectors of both tortoises.