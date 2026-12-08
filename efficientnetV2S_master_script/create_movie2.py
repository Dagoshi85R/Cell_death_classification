import os
import numpy as np
import tifffile
import cv2
import re  # <-- NEW IMPORT: Required for human sorting

def natural_sort_key(s):
    """Allows Python to sort numbers inside strings like a human (1, 2, 10, 100, etc.)"""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

def create_colored_overlay(raw_dir, mask_dir, output_path, alpha=0.4):
    print("Preparing to generate colored overlay timelapse...")
    
    # 1. Define the colors (Converted from your Graph Hex codes to RGB)
    # 1: Green, 2: Light Blue, 3: Orange, 4: Red, 5: Purple
    color_map = {
        1: [44, 160, 44],    
        2: [86, 180, 233],   
        3: [255, 127, 14],   
        4: [214, 39, 40],    
        5: [148, 103, 189]   
    }

    # Find all original normalized frames
    all_files = os.listdir(raw_dir)
    unsorted_frames = [f for f in all_files if f.endswith(".tif") and "_mask" not in f]
    
    # <-- NEW CODE: Apply the natural sort key here!
    original_frames = sorted(unsorted_frames, key=natural_sort_key)
    
    print(f"Found {len(original_frames)} frames to process. Compiling video...")

    # 2. Use TiffWriter to save frame-by-frame safely without eating all your RAM
    with tifffile.TiffWriter(output_path, bigtiff=True) as tif:
        for frame_name in original_frames:
            
            img_path = os.path.join(raw_dir, frame_name)
            mask_name = frame_name.replace(".tif", "_class_mask.tif")
            mask_path = os.path.join(mask_dir, mask_name)

            # Load the original grayscale image and convert it to a 3-channel RGB canvas
            img_gray = tifffile.imread(img_path)
            img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)

            # Check if the AI generated a class mask for this specific frame
            if os.path.exists(mask_path):
                class_mask = tifffile.imread(mask_path)
                
                # Create a blank, pitch-black RGB canvas
                color_overlay = np.zeros_like(img_rgb)
                
                # Paint the specific stage colors onto the blank canvas
                for stage_num, color in color_map.items():
                    color_overlay[class_mask == stage_num] = color
                
                # Create a master blend of the whole image with transparency
                blended = cv2.addWeighted(img_rgb, 1 - alpha, color_overlay, alpha, 0)
                
                # Apply the color WHERE cells actually exist.
                cells_exist = class_mask > 0
                img_rgb[cells_exist] = blended[cells_exist]
            
            # Save this single frame into the giant .tiff movie file
            tif.write(img_rgb, photometric='rgb')

    print(f"Success! Colored timelapse saved to: {output_path}")

# --- Setup your paths here ---
# NEW CODE FOR MASTER SCRIPT!

import argparse
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original_dir", required=True)
    parser.add_argument("--masks_dir", required=True)
    parser.add_argument("--output_file", required=True)
    args = parser.parse_args()
    create_colored_overlay(args.original_dir, args.masks_dir, args.output_file, alpha=0.4)