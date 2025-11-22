import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. Load your data ---
LABEL_FILE = 'machine_failure_train_smote.csv'
df = pd.read_csv(LABEL_FILE)

# Get the feature columns (everything except the target)
feature_columns = df.drop('Machine failure', axis=1).columns
features = df[feature_columns].values

# --- 2. Setup Parameters ---
OUTPUT_DIR = 'trend_graphs'
IMG_HEIGHT, IMG_WIDTH = 150, 150
window_size = 10 # The number of past time steps to include in each graph

# Create the output directory if it doesn't exist
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"Created directory: {OUTPUT_DIR}")

# --- 3. Generate and Save Graphs ---
print(f"Generating trend graphs from '{LABEL_FILE}'...")

# We start from 'window_size' because the first few rows don't have enough history
for i in range(window_size, len(df)):
    # Get the slice of data for the current window
    window_data = features[i-window_size:i, :]
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(IMG_WIDTH/100, IMG_HEIGHT/100), dpi=100)
    ax.plot(window_data)
    
    # --- Customize for the CNN ---
    # Remove all labels, ticks, legends, and borders for a clean image
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend().set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    
    # Save the figure
    # The image name corresponds to the row index in the CSV
    file_path = os.path.join(OUTPUT_DIR, f'trend_{i}.png')
    plt.savefig(file_path, bbox_inches='tight', pad_inches=0)
    plt.close(fig) # Close the plot to free up memory

print(f"\nSuccessfully generated {len(os.listdir(OUTPUT_DIR))} images.")
print(f"Your trend graphs are saved in the '{OUTPUT_DIR}' folder.")