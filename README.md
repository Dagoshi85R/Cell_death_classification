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


## 🚀 Pipeline Workflow
Run the scripts in the following chronological order:
1. Extract Training Data (crop_pure_cells.py)
Extracts training images from your raw timelapses using existing Cellpose masks.
What it does: Locates cells via the _cp_masks.tif, checks if they touch the image border (skips them if they do), uses cv2.bitwise_and to erase neighboring cells, and pads the crop to a perfect 240x240 or 384x384 canvas.
Output: A folder of pure, single-cell .png images ready for manual sorting into training folders.
2. Train the Model (train_model.py)
Trains the PyTorch model (EfficientNet-B1 or EfficientNetV2-S) on your sorted folders.
Data Structure: Requires a standard train (80%) and val (20%) folder structure.
Details: Uses data augmentation (flips) and saves the best model weights to a .pth file. Automatically logs the final Validation Accuracy to a running .txt logbook.3. Run Inference & Tracking (run_inference.py)
Deploys the trained model across your entire timelapse.
What it does: Iterates through every frame, isolates every cell via Cellpose masks, formats the crop, and asks the AI for a classification.Feature Extraction: Simultaneously calculates 2D Area (pixels), Circularity (0-1), and Eccentricity (0-1) for ballooning analysis.Output: ferroptosis_kinetics_data.csv and integer-based _class_mask.tif files for video generation.4. Extract Optical Dry Mass (extract_dry_mass.py)Calibrates the AI tracking data with actual optical physics.What it does: Reads the CSV, opens the massive, unnormalized 32-bit RAW Refractive Index .tiff file, and uses the original Cellpose masks to measure the absolute RI of every segmented cell.Calculations: Converts Area to µm² and calculates Estimated Dry Mass (pg).Output: ferroptosis_kinetics_calibrated.csv5. Generate Dashboards (plot_advanced_analytics.py)Generates a suite of professional, Nanolive-styled analytics graphs.Filters: Automatically filters out "Stage 5" (debris/small vesicles) from calculations so true-cell population kinetics add up to exactly 100%.Outputs 7 Graphs:Population Kinetics (Area Chart / Line Chart)Healthy Cell IndexAbsolute Object CountMean Cell Footprint (µm²)Mean CircularityMean Eccentricity (Ballooning)Estimated Dry Mass (pg)6. Create Colored Timelapse (create_movie.py)Stitches the original images and the AI classifications into a final video.What it does: Uses natural_sort_key to properly chronologize frames (1, 2... 100, 1000). Overlays the 5 distinct cell stages using a colorblind-friendly RGB palette.Output: A multi-gigabyte, uncompressed .tiff video stack.🎨 Color Palette ReferenceThe plotting and video scripts utilize the following colorblind-friendly palette to track the stages of ferroptosis:Stage 1 (Healthy): #2ca02c (Green)Stage 2 (Transformation): #56B4E9 (Light Blue)Stage 3 (Vesicles): #ff7f0e (Orange)Stage 4 (Dissolution): #d62728 (Red)Stage 5 (Small Vesicles/Debris): #9467bd (Purple)⚠️ Known Limitations2D vs 3D Dry Mass: Because this pipeline operates on 2D Maximum Intensity Projections (MIPs) rather than the raw 3D tomograms natively accessible to Nanolive's Eve software, a Z-thickness constant ($5.0 \, \mu\text{m}$) is assumed. Therefore, the absolute Dry Mass values in picograms are estimates. However, the relative changes (kinetics) in dry mass over time are mathematically robust and accurate.Data Leakage in Timelapses: If training and validation frames are pulled from the same continuous timelapse without adequate temporal spacing, validation accuracy may be artificially inflated due to sibling-cell memorization.
