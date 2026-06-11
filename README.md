# Cell_death_classification
Cell death classification using Efficientnet V2 S to differentiate among different cell death status in leukemic cell lines.

# AI-Driven Ferroptosis Kinetics Pipeline for Nanolive Holotomography

This repository contains a complete Python pipeline for analyzing high-content, single-cell kinetics and morphology from Nanolive 3D Cell Explorer (holotomography) data. 

It uses **Cellpose** for instance segmentation and **PyTorch (EfficientNetV2-S / EfficientNet-B1)** for deep-learning classification to track cells through the stages of ferroptotic cell death. Finally, it integrates optical physics (Refractive Index) to extract quantitative metrics identical to the Nanolive Eve Analytics dashboard.

## 🧬 Features
* **Pure Single-Cell Cropping:** Extracts isolated single cells from dense timelapses using Cellpose masks, automatically erasing neighboring cells and ignoring edge artifacts.
* **Deep Learning Classification:** Trains an EfficientNet model to classify 4 primary stages of Ferroptosis (Healthy, Transformation, Vesicles, Dissolution) and 1 Debris stage (Small Vesicles).
* **Automated Inference & Feature Extraction:** Tracks cell state, 2D Area, Circularity, and Eccentricity (ballooning) across thousands of frames.
* **Optical Physics Calibration:** Maps 2D masks back onto raw 32-bit Refractive Index (RI) TIFFs to calculate physical Area (µm²) and Estimated Absolute Dry Mass (pg).
* **Publication-Ready Dashboards:** Automatically generates Nanolive-style dark-theme line graphs tracking population kinetics and morphological changes over time.
* **Colored Timelapse Generation:** Overlays transparent classification masks onto the original timelapse to visually track the AI's predictions.

## ⚙️ Hardware Specifications & Assumptions
This pipeline is mathematically calibrated for the following Nanolive setup:
* **Objective:** 60x/0.8 DRY
* **Detector:** Sony CMOS 1024 x 1024 (Pixel size: 6.5 µm)
* **FOV:** 90 x 90 µm
* **Calculated Pixel Width:** 0.08789 µm/pixel
* **Medium Refractive Index:** 1.338 (RPMI)
* **Assumed Cell Z-Thickness:** 5.0 µm (for 2D-to-3D Dry Mass estimation)

---

## 🛠️ Installation & Requirements

Ensure you have a Python environment (e.g., Anaconda) with PyTorch and CUDA enabled.

```bash
pip install torch torchvision numpy pandas matplotlib seaborn opencv-python tifffile


