import tifffile
import numpy as np
import os

def normalize_and_split(tiff_path, output_folder):
    """
    Reads a multi-page 32-bit Nanolive TIFF, normalizes the contrast using 
    percentiles, converts to 8-bit, and saves each frame individually.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output folder: {output_folder}")

    print(f"Loading {tiff_path}... this might take a moment.")
    
    with tifffile.TiffFile(tiff_path) as tif:
        total_frames = len(tif.pages)
        print(f"Found {total_frames} frames. Normalizing and extracting...")
        
        for i, page in enumerate(tif.pages):
            # Load the raw 32-bit float Nanolive data
            img = page.asarray()
            
            # Find the 1st and 99.8th percentiles to ignore hot/dead pixels
            # This ensures consistent, high-contrast grayscale across all images
            p_low, p_high = np.percentile(img, (1, 99.8))
            
            # Clip outlier pixels and normalize the math to a 0.0 to 1.0 scale
            img_normalized = np.clip(img, p_low, p_high)
            img_normalized = (img_normalized - p_low) / (p_high - p_low)
            
            # Convert to standard 8-bit grayscale (0 to 255) for Cellpose
            img_8bit = (img_normalized * 255).astype(np.uint8)
            
            # Save the new normalized frame
            filename = f"frame_{i:03d}.tif"
            output_path = os.path.join(output_folder, filename)
            
            tifffile.imwrite(output_path, img_8bit)
            
    print(f"Success! {total_frames} normalized frames saved to '{output_folder}'.")

# --- Setup your paths here ---
# Using the 'r' prefix prevents Windows path errors
# NEW CODE FOR THE MASTER SCRIPT!
import argparse
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    normalize_and_split(args.input, args.output)