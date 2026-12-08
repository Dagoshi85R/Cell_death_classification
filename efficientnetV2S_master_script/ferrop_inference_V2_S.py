import os
import torch
import torch.nn as nn
from torchvision import transforms, models
import tifffile
import numpy as np
import cv2
import pandas as pd
from PIL import Image

def pad_to_size(img_crop, target_size=240):
    """Pads a cropped cell with black pixels to exactly 240x240."""
    h, w = img_crop.shape[:2]
    if h > target_size or w > target_size:
        scale = target_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        img_crop = cv2.resize(img_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h, w = img_crop.shape[:2]

    delta_w, delta_h = target_size - w, target_size - h
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)

    return cv2.copyMakeBorder(img_crop, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0])

def run_inference(image_dir, model_path, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 1. Load the AI Model
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on: {device}")
    
    # Define the 4 stages (Make sure these match the alphabetical order of your training folders)
    class_names = ['01_High_prob_living', '02_Low_prob_living', '03_Early_ferroptosis', '04_Late_ferroptosis', '05_Large_EVs']
    
    print("Loading EfficientNet-V2-S model...")
    # <-- CHANGED TO V2_S
    model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, len(class_names))
    
    # Point it to your new V2 weights file
    model.load_state_dict(torch.load(model_path, weights_only=True)) #THIS LINE HAS BEEN MODIFIED FOR THE MASTER SCRIPT!
    model = model.to(device)
    model.eval()

    # Image transformations
    transform = transforms.Compose([
        transforms.Resize((384, 384)), # <-- CHANGED TO 384
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 2. Prepare Data Storage
    results_data = []
    mask_files = [f for f in os.listdir(image_dir) if f.endswith("_cp_masks.tif")]

    print(f"Processing {len(mask_files)} frames...")

    with torch.no_grad(): # No gradients needed for inference (saves memory)
        for mask_file in mask_files:
            base_name = mask_file.replace("_cp_masks.tif", ".tif")
            image_path = os.path.join(image_dir, base_name)
            mask_path = os.path.join(image_dir, mask_file)

            if not os.path.exists(image_path): continue

            img = tifffile.imread(image_path)
            mask = tifffile.imread(mask_path)
            img_h, img_w = img.shape[:2]
            
            # Create a blank array for our new "Class Mask"
            class_mask = np.zeros_like(mask, dtype=np.uint8)

            cell_ids = np.unique(mask)

            for cell_id in cell_ids:
                if cell_id == 0: continue 

                coords = np.column_stack(np.where(mask == cell_id))
                if coords.size == 0: continue
                
                y_min, x_min = coords.min(axis=0)
                y_max, x_max = coords.max(axis=0)

                # Border Check (Skip edge cells for clean stats)
                if y_min == 0 or x_min == 0 or y_max == (img_h - 1) or x_max == (img_w - 1):
                    continue 

                # Crop and pad
                cell_crop = img[y_min:y_max+1, x_min:x_max+1]
                padded_img = pad_to_size(cell_crop, target_size=240)
                
                # Convert to PIL Image then to Tensor
                pil_img = Image.fromarray(padded_img).convert('RGB')
                input_tensor = transform(pil_img).unsqueeze(0).to(device)

                # AI Prediction
                output = model(input_tensor)
                _, predicted_idx = torch.max(output, 1)
                predicted_stage_num = predicted_idx.item() + 1 # +1 so stages are 1, 2, 3, 4
                predicted_class = class_names[predicted_idx.item()]

                # Calculate basic morphology (Area in pixels)
                cell_area = coords.shape[0]

                # Calculate Circularity (with a max cap of 1.0)
                cell_mask_binary = (mask == cell_id).astype(np.uint8)
                contours, _ = cv2.findContours(cell_mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                perimeter = cv2.arcLength(contours[0], True) if contours else 0
                raw_circularity = (4 * np.pi * cell_area) / (perimeter ** 2) if perimeter > 0 else 0
                circularity = min(raw_circularity, 1.0) # Clips anything above 1.0

                # --- NEW: Calculate Eccentricity (for ballooning) ---
                # cv2.fitEllipse requires a contour with at least 5 points
                if contours and len(contours[0]) >= 5:
                    _, (minor_axis, major_axis), _ = cv2.fitEllipse(contours[0])
                    if major_axis > 0:
                        # Formula: sqrt(1 - (minor_axis^2 / major_axis^2))
                        eccentricity = np.sqrt(1 - (minor_axis**2) / (major_axis**2))
                    else:
                        eccentricity = 0
                else:
                    eccentricity = 0

                # Save data to our spreadsheet list
                results_data.append({
                    "Frame": base_name,
                    "Cell_ID": cell_id,
                    "Area_pixels": cell_area,
                    "Circularity": circularity,
                    "Eccentricity": eccentricity, # <-- NEW DATA POINT
                    "Predicted_Stage_Num": predicted_stage_num,
                    "Predicted_Stage_Name": predicted_class
                })

                # Paint the cell on the new class mask with its stage number
                class_mask[mask == cell_id] = predicted_stage_num

            # Save the new Class Mask
            class_mask_filename = base_name.replace(".tif", "_class_mask.tif")
            tifffile.imwrite(os.path.join(output_dir, class_mask_filename), class_mask)

    # 3. Export the Spreadsheet
    df = pd.DataFrame(results_data)
    csv_path = os.path.join(output_dir, "ferroptosis_kinetics_data.csv")
    df.to_csv(csv_path, index=False)
    
    print(f"Done! Labeled masks and data saved to {output_dir}")
    print(f"Data sheet saved to: {csv_path}")

# --- Paths ---
# NEW CODE FOR MASTER SCRIPT!

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    
    # This calls the function above and passes the arguments from the Master Script
    run_inference(args.input_dir, args.model_path, args.output_dir)