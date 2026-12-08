import pandas as pd
import matplotlib.pyplot as plt
import seaborn as os
import os

def apply_nanolive_style(ax, title, ylabel):
    """A helper function to apply that sleek Nanolive dark theme to any axis."""
    ax.set_title(title, fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('Time (Frame Number)', fontsize=12, labelpad=10)
    ax.set_ylabel(ylabel, fontsize=12, labelpad=10)
    
    ax.grid(True, color='#333333', linestyle='-', linewidth=0.5)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#555555')
    ax.spines['bottom'].set_color('#555555')
    
    return ax

def generate_live_assay_dashboard(csv_path, output_dir):
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    df['Timepoint'] = df['Frame'].str.extract(r'(\d+)').astype(int)

    plt.style.use('dark_background')
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    color_palette = {
        '01_High_prob_living': '#2ca02c', 
        '02_Low_prob_living': '#56B4E9', 
        '03_Early_ferroptosis': '#ff7f0e', 
        '04_Late_ferroptosis': '#d62728'
        # We explicitly leave out stage 5 here so it doesn't get plotted
    }

    # Define our 4 main target stages
    target_stages = list(color_palette.keys())

    # Filter out Stage 5 globally for all graphs to prevent skewing
    df_cells_only = df[df['Predicted_Stage_Name'].isin(target_stages)]

    # ==========================================
    # GRAPH 1: Population Kinetics
    # ==========================================
    stage_counts = df_cells_only.groupby(['Timepoint', 'Predicted_Stage_Name']).size().unstack(fill_value=0)
    stage_percentages = stage_counts.div(stage_counts.sum(axis=1), axis=0) * 100
    
    # Keep only columns that exist to prevent errors
    valid_stages = [s for s in target_stages if s in stage_percentages.columns]
    stage_percentages = stage_percentages[valid_stages]
    colors = [color_palette[s] for s in valid_stages]

    fig, ax = plt.subplots(figsize=(10, 6))
    stage_percentages.plot(kind='line', ax=ax, color=colors, linewidth=2.0, marker='o', markersize=4, alpha=0.9)
    apply_nanolive_style(ax, 'Cell Death Classification Kinetics', 'Percentage of True Cell Population (%)')
    
    handles, labels = ax.get_legend_handles_labels()
    clean_labels = [label.replace('stage_', '').replace('_', ' ').title() for label in labels]
    ax.legend(handles, clean_labels, title="Cell State", bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
    plt.ylim(0, 100)
    plt.xlim(stage_percentages.index.min(), stage_percentages.index.max())
    
    plt.savefig(os.path.join(output_dir, "01_Kinetics_Cells_Only.png"), dpi=300, bbox_inches='tight', transparent=True)
    plt.close()

    # ==========================================
    # GRAPH 2: Healthy Cell Index
    # ==========================================
    fig, ax = plt.subplots(figsize=(10, 6))
    if 'stage_1_healthy' in stage_percentages.columns:
        healthy_index = stage_percentages['stage_1_healthy']
        healthy_index.plot(kind='line', ax=ax, color='#2ca02c', linewidth=2.5, marker='o', markersize=4)
        apply_nanolive_style(ax, 'Healthy Cell Index', 'Healthy Cells (%)')
        ax.legend(['Healthy Population'], frameon=False)
        plt.ylim(0, 100)
        plt.xlim(healthy_index.index.min(), healthy_index.index.max())
        plt.savefig(os.path.join(output_dir, "02_Healthy_Index.png"), dpi=300, bbox_inches='tight', transparent=True)
    plt.close()

    # ==========================================
    # GRAPH 3: Total Cell Count (By Stage)
    # ==========================================
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # We use fill_value=0 because if there are no Stage 4 cells at frame 1, the count is truly 0.
    counts_by_stage = df_cells_only.groupby(['Timepoint', 'Predicted_Stage_Name']).size().unstack(fill_value=0)
    counts_by_stage = counts_by_stage[valid_stages]
    
    counts_by_stage.plot(kind='line', ax=ax, color=colors, linewidth=2.0, marker='o', markersize=4, alpha=0.9)
    apply_nanolive_style(ax, 'Absolute Object Count by Stage', 'Number of Cells')
    
    handles, labels = ax.get_legend_handles_labels()
    clean_labels = [label.replace('stage_', '').replace('_', ' ').title() for label in labels]
    ax.legend(handles, clean_labels, title="Cell State", bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
    plt.xlim(counts_by_stage.index.min(), counts_by_stage.index.max())
    plt.ylim(0, counts_by_stage.max().max() * 1.1) 
    
    plt.savefig(os.path.join(output_dir, "03_Total_Count_By_Stage.png"), dpi=300, bbox_inches='tight', transparent=True)
    plt.close()

    # ==========================================
    # GRAPH 4: Mean Cell Area (By Stage)
    # ==========================================
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # We DO NOT use fill_value=0 here. If there are no Stage 4 cells at frame 1, the mean area is NaN (not 0).
    # A 0 would draw a line straight down to the bottom of the graph and ruin the data visually.
    area_by_stage = df_cells_only.groupby(['Timepoint', 'Predicted_Stage_Name'])['Area_um2'].mean().unstack()
    
    # Only keep the columns that actually exist
    valid_area_stages = [s for s in valid_stages if s in area_by_stage.columns]
    area_by_stage = area_by_stage[valid_area_stages]
    area_colors = [color_palette[s] for s in valid_area_stages]

    area_by_stage.plot(kind='line', ax=ax, color=area_colors, linewidth=2.0, marker='o', markersize=4, alpha=0.9)
    apply_nanolive_style(ax, 'Mean Cell Footprint by Stage', 'Mean Area (μm²)')
    
    handles, labels = ax.get_legend_handles_labels()
    clean_labels = [label.replace('stage_', '').replace('_', ' ').title() for label in labels]
    ax.legend(handles, clean_labels, title="Cell State", bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
    plt.xlim(area_by_stage.index.min(), area_by_stage.index.max())
    
    plt.savefig(os.path.join(output_dir, "04_Mean_Area_By_Stage.png"), dpi=300, bbox_inches='tight', transparent=True)
    plt.close()

    # ==========================================
    # GRAPH 5: Cell Compactness / Circularity (By Stage)
    # ==========================================
    if 'Circularity' in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        circ_by_stage = df_cells_only.groupby(['Timepoint', 'Predicted_Stage_Name'])['Circularity'].mean().unstack()
        
        valid_circ_stages = [s for s in valid_stages if s in circ_by_stage.columns]
        circ_by_stage = circ_by_stage[valid_circ_stages]
        circ_colors = [color_palette[s] for s in valid_circ_stages]

        circ_by_stage.plot(kind='line', ax=ax, color=circ_colors, linewidth=2.0, marker='o', markersize=4, alpha=0.9)
        apply_nanolive_style(ax, 'Mean Cell Sphericity by Stage', 'Circularity Index (0-1)')
        
        handles, labels = ax.get_legend_handles_labels()
        clean_labels = [label.replace('stage_', '').replace('_', ' ').title() for label in labels]
        ax.legend(handles, clean_labels, title="Cell State", bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
        plt.xlim(circ_by_stage.index.min(), circ_by_stage.index.max())
        plt.ylim(0, 1.1)
        
        plt.savefig(os.path.join(output_dir, "05_Mean_Circularity_By_Stage.png"), dpi=300, bbox_inches='tight', transparent=True)
        plt.close()
    else:
        print("Skipping Circularity plot: Column 'Circularity' not found in CSV.")


    # ==========================================
    # GRAPH 6: Cell Eccentricity (Ballooning Metric)
    # ==========================================
    if 'Eccentricity' in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ecc_by_stage = df_cells_only.groupby(['Timepoint', 'Predicted_Stage_Name'])['Eccentricity'].mean().unstack()
        
        valid_ecc_stages = [s for s in valid_stages if s in ecc_by_stage.columns]
        ecc_by_stage = ecc_by_stage[valid_ecc_stages]
        ecc_colors = [color_palette[s] for s in valid_ecc_stages]

        ecc_by_stage.plot(kind='line', ax=ax, color=ecc_colors, linewidth=2.0, marker='o', markersize=4, alpha=0.9)
        apply_nanolive_style(ax, 'Mean Cell Eccentricity (Ballooning) by Stage', 'Eccentricity Index (0-1)')
        
        handles, labels = ax.get_legend_handles_labels()
        clean_labels = [label.replace('stage_', '').replace('_', ' ').title() for label in labels]
        ax.legend(handles, clean_labels, title="Cell State", bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
        plt.xlim(ecc_by_stage.index.min(), ecc_by_stage.index.max())
        plt.ylim(0, 1.0) # Eccentricity is strictly 0 to 1
        
        plt.savefig(os.path.join(output_dir, "06_Mean_Eccentricity_By_Stage.png"), dpi=300, bbox_inches='tight', transparent=True)
        plt.close()
    else:
        print("Skipping Eccentricity plot: Column 'Eccentricity' not found in CSV.")

    # ==========================================
    # GRAPH 7: Estimated Dry Mass (By Stage)
    # ==========================================
    if 'Estimated_Dry_Mass_pg' in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Calculate the mean dry mass per stage, per frame
        mass_by_stage = df_cells_only.groupby(['Timepoint', 'Predicted_Stage_Name'])['Estimated_Dry_Mass_pg'].mean().unstack()
        
        # Filter for valid columns and map colors
        valid_mass_stages = [s for s in valid_stages if s in mass_by_stage.columns]
        mass_by_stage = mass_by_stage[valid_mass_stages]
        mass_colors = [color_palette[s] for s in valid_mass_stages]

        # Plot the lines
        mass_by_stage.plot(kind='line', ax=ax, color=mass_colors, linewidth=2.0, marker='o', markersize=4, alpha=0.9)
        apply_nanolive_style(ax, 'Mean Estimated Dry Mass by Stage', 'Estimated Dry Mass (pg)')
        
        # Clean up legend
        handles, labels = ax.get_legend_handles_labels()
        clean_labels = [label.replace('stage_', '').replace('_', ' ').title() for label in labels]
        ax.legend(handles, clean_labels, title="Cell State", bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
        
        # Format axes
        plt.xlim(mass_by_stage.index.min(), mass_by_stage.index.max())
        plt.ylim(0, mass_by_stage.max().max() * 1.1) # Add 10% padding to the top of the graph
        
        # Save output
        plt.savefig(os.path.join(output_dir, "07_Mean_Dry_Mass_By_Stage.png"), dpi=300, bbox_inches='tight', transparent=True)
        plt.close()
    else:
        print("Skipping Dry Mass plot: Column 'Estimated_Dry_Mass_pg' not found in CSV.")

    print(f"All graphs generated successfully in: {output_dir}")
    plt.style.use('default')
# --- Setup Paths ---
# NEW CODE FOR MASTER SCRIPT!
import argparse
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    generate_live_assay_dashboard(args.data_file, args.output_dir)