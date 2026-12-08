import pandas as pd
import numpy as np
import tifffile
import os
import re

def augment_csv_with_physics(raw_tiff_path, mask_dir, csv_path, output_csv):
    print(f"Loading existing analytics from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # --- HARDWARE CONSTANTS ---
    RI_MEDIUM = 1.338  # RPMI Medium
    PIXEL_WIDTH_UM = 90.0 / 1024.0  # 0.08789 um
    PIXEL_AREA_UM2 = PIXEL_WIDTH_UM ** 2  # 0.007725 um^2
    REFRACTIVE_INCREMENT = 0.18  # um^3/pg
    ASSUMED_THICKNESS_UM = 5.0  # Estimated Z-thickness

    df['Area_um2'] = np.nan
    df['Mean_RI'] = np.nan
    df['Estimated_Dry_Mass_pg'] = np.nan

    print(f"Opening RAW 32-bit timelapse: {raw_tiff_path}")
    
    with tifffile.TiffFile(raw_tiff_path) as tif:
        # Get the EXACT frame names present in the CSV to avoid guessing zeros
        unique_frames = df['Frame'].unique()
        print(f"Found {len(unique_frames)} unique frames in the CSV to process.\n")
        
        for frame_name in unique_frames:
            # Extract the actual number from the frame name string
            match = re.search(r'(\d+)', frame_name)
            if not match:
                print(f"⚠️ Could not find a number in {frame_name}, skipping.")
                continue
                
            frame_idx = int(match.group(1))
            
            # 1. Try to load the correct page from the raw TIFF
            try:
                raw_image = tif.pages[frame_idx].asarray()
            except IndexError:
                print(f"⚠️ ERROR: Frame index {frame_idx} is out of bounds for the raw TIFF!")
                continue
                
            # 2. Try to load the corresponding mask
            mask_name = frame_name.replace(".tif", "_cp_masks.tif")
            mask_path = os.path.join(mask_dir, mask_name)
            
            if not os.path.exists(mask_path):
                print(f"⚠️ Missing mask file: {mask_name}")
                continue
                
            mask = tifffile.imread(mask_path)
            
            # Isolate the data for this specific frame
            frame_data = df[df['Frame'] == frame_name]
            cells_processed = 0
            
            for index, row in frame_data.iterrows():
                # Enforce integer to ensure it perfectly matches the mask values
                cell_id = int(row['Cell_ID']) 
                cell_pixels = raw_image[mask == cell_id]
                
                if len(cell_pixels) > 0:
                    physical_area = len(cell_pixels) * PIXEL_AREA_UM2
                    mean_ri = np.mean(cell_pixels)
                    
                    delta_ri = mean_ri - RI_MEDIUM
                    if delta_ri < 0:
                        delta_ri = 0 
                        
                    dry_mass_pg = (delta_ri * physical_area * ASSUMED_THICKNESS_UM) / REFRACTIVE_INCREMENT
                    
                    df.at[index, 'Area_um2'] = physical_area
                    df.at[index, 'Mean_RI'] = mean_ri
                    df.at[index, 'Estimated_Dry_Mass_pg'] = dry_mass_pg
                    
                    cells_processed += 1
            
            # Print a status update every 50 frames to confirm it's actually doing the math
            if frame_idx % 50 == 0:
                print(f"✅ Processed {frame_name}: Calculated mass for {cells_processed} cells.")

    df.to_csv(output_csv, index=False)
    print(f"\nSuccess! Hardware-calibrated data injected. Saved to {output_csv}")

# --- Setup Paths ---
# Double-check that these paths are pointing to your exact files!
# NEW CODE FOR MASTER SCRIPT!

import argparse
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_tiff", required=True)
    parser.add_argument("--masks_dir", required=True)
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    args = parser.parse_args()
    augment_csv_with_physics(args.raw_tiff, args.masks_dir, args.input_csv, args.output_csv)