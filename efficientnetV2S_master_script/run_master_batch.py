import os
import subprocess
import sys
import glob

# ==========================================
# 1. BATCH CONFIGURATION
# ==========================================
BASE_DIR = r"D:\Nanolive\ferroptosis_model\Giusi_Nanolive_summary\final_predictions_and_results"
SUBFOLDERS = ["1x1", "5x5", "extra"]

# --- Run Logic ---
TARGET_KEYWORD = "MOLM"
PROCESS_ONLY_TARGET = False  # True = Only run MOLM. False = Run everything EXCEPT MOLM.

# --- Models ---
GENERAL_MODEL = r"D:\Nanolive\ferroptosis_model\training\efficientnetV2_S_retrained\ferroptosis_efficientnet_v2s_retrained3.pth"
MOLM_MODEL = r"D:\Nanolive\ferroptosis_model\training\efficientnetV2S_MOLM\ferroptosis_efficientnet_v2s_MOLMonly.pth"
CELLPOSE_MODEL = r"D:\Nanolive\ferroptosis_model\training\selected_frames_cellpose\models\cpsam_SEM_ferroptosis"

# --- Scripts Locations ---
# Update these paths to where your scripts are actually saved
SCRIPT_NORMALIZE = r"D:\Nanolive\ferroptosis_model\training\efficientnetV2S_master_script\split_tiff_normalize_RI.py"
SCRIPT_INFERENCE = r"D:\Nanolive\ferroptosis_model\training\efficientnetV2S_master_script\ferrop_inference_V2_S.py"
SCRIPT_MOVIE = r"D:\Nanolive\ferroptosis_model\training\efficientnetV2S_master_script\create_movie2.py"
SCRIPT_DRY_MASS = r"D:\Nanolive\ferroptosis_model\training\efficientnetV2S_master_script\extract_dry_mass.py"
SCRIPT_PLOT_MORPH = r"D:\Nanolive\ferroptosis_model\training\efficientnetV2S_master_script\plot_morphology2.py"
SCRIPT_PLOT_DASH = r"D:\Nanolive\ferroptosis_model\training\efficientnetV2S_master_script\plot_advanced_analytics3anddrymass.py"

# Current python executable (ferro_env)
PYTHON_EXE = sys.executable 

# ==========================================
# 2. BATCH PROCESSOR
# ==========================================
def process_experiment(condition_dir, raw_tiff_path, model_weights):
    condition_name = os.path.basename(condition_dir)
    print(f"\n{'='*50}")
    print(f"🚀 STARTING PIPELINE FOR: {condition_name}")
    print(f"{'='*50}")

    # Standardized output paths inside the condition folder
    norm_dir = os.path.join(condition_dir, "normalized_frames")
    pred_dir = os.path.join(condition_dir, "prediction")
    dash_dir = os.path.join(pred_dir, "dashboard_plots_with_dry_mass")
    
    os.makedirs(norm_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)

    # Output file paths
    movie_file = os.path.join(pred_dir, f"ferroptosis_{condition_name}_movie.tiff")
    csv_raw = os.path.join(pred_dir, "ferroptosis_kinetics_data.csv")
    csv_calibrated = os.path.join(pred_dir, "ferroptosis_kinetics_calibrated.csv")

    try:
        # STEP 1: Normalize & Split
        print("\n--- STEP 1: Normalizing TIFF ---")
        subprocess.run([PYTHON_EXE, SCRIPT_NORMALIZE, "--input", raw_tiff_path, "--output", norm_dir], check=True)

        # STEP 2: Cellpose (Environment Hop)
        print("\n--- STEP 2: Cellpose Segmentation (Hopping to 'cellpose' env) ---")
        # conda run safely executes the command in the target environment
        cellpose_cmd = [
            "conda", "run", "-n", "cellpose", 
            "python", "-m", "cellpose", 
            "--dir", norm_dir, 
            "--pretrained_model", CELLPOSE_MODEL, 
            "--save_tif", "--no_npy", "--use_gpu"
        ]
        subprocess.run(cellpose_cmd, check=True, shell=True)

        # STEP 3: Inference
        print("\n--- STEP 3: Deep Learning Inference ---")
        subprocess.run([PYTHON_EXE, SCRIPT_INFERENCE, "--input_dir", norm_dir, "--model_path", model_weights, "--output_dir", pred_dir], check=True)

        # STEP 4: Colored Movie
        print("\n--- STEP 4: Generating Colored Timelapse ---")
        subprocess.run([PYTHON_EXE, SCRIPT_MOVIE, "--original_dir", norm_dir, "--masks_dir", pred_dir, "--output_file", movie_file], check=True)

        # STEP 5: Dry Mass Extraction
        print("\n--- STEP 5: Extracting Optical Dry Mass ---")
        subprocess.run([PYTHON_EXE, SCRIPT_DRY_MASS, "--raw_tiff", raw_tiff_path, "--masks_dir", norm_dir, "--input_csv", csv_raw, "--output_csv", csv_calibrated], check=True)

        # STEP 6: Morphology Plots
        print("\n--- STEP 6: Generating Morphology Plots ---")
        subprocess.run([PYTHON_EXE, SCRIPT_PLOT_MORPH, "--data_file", csv_calibrated, "--output_dir", pred_dir], check=True)

        # STEP 7: Analytics Dashboard
        print("\n--- STEP 7: Generating Analytics Dashboard ---")
        subprocess.run([PYTHON_EXE, SCRIPT_PLOT_DASH, "--data_file", csv_calibrated, "--output_dir", dash_dir], check=True)

        print(f"\n✅ PIPELINE COMPLETE FOR: {condition_name}")

    except subprocess.CalledProcessError as e:
        print(f"\n❌ ERROR: Pipeline failed for {condition_name} at step: {e.cmd}")
        print("Moving to the next folder...")

# ==========================================
# 3. DIRECTORY SCANNER
# ==========================================
print("Scanning directories...")
for sub in SUBFOLDERS:
    search_path = os.path.join(BASE_DIR, sub)
    if not os.path.exists(search_path):
        continue
        
    for condition_folder in os.listdir(search_path):
        condition_dir = os.path.join(search_path, condition_folder)
        
        if not os.path.isdir(condition_dir):
            continue
            
        # Logic Gate: Check if we should process this based on MOLM keyword
        is_target = TARGET_KEYWORD in condition_folder
        if PROCESS_ONLY_TARGET and not is_target:
            continue
        if not PROCESS_ONLY_TARGET and is_target:
            continue

# --- THE BULLETPROOF SKIP CHECK ---
        # Explicitly look inside the 'prediction' folder for the final calibrated CSV
        final_csv_path = os.path.join(condition_dir, "prediction", "ferroptosis_kinetics_calibrated.csv")
        
        if os.path.exists(final_csv_path):
            print(f"⏩ SKIPPING {condition_folder}: Already processed!")
            continue # Instantly jumps to the next folder!
        # ----------------------------------

        # Select the correct model
        current_model = MOLM_MODEL if is_target else GENERAL_MODEL

        # Find the _raw folder and the TIFF inside it
        raw_dir_name = f"{condition_folder}_raw"
        raw_dir = os.path.join(condition_dir, raw_dir_name)
        
        if not os.path.exists(raw_dir):
            print(f"Skipping {condition_folder}: No '{raw_dir_name}' folder found.")
            continue
            
        # Find the first .tiff or .tif file in the raw folder
        tiff_files = glob.glob(os.path.join(raw_dir, "*.tiff")) + glob.glob(os.path.join(raw_dir, "*.tif"))
        if not tiff_files:
            print(f"Skipping {condition_folder}: No TIFF found in _raw folder.")
            continue
            
        raw_tiff = tiff_files[0]
        
        # Run the pipeline!
        process_experiment(condition_dir, raw_tiff, current_model)

print("\n🎉 ALL BATCH PROCESSING COMPLETE!")