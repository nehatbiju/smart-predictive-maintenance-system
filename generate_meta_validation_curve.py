import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# --- 1. CONFIGURATION ---
# Make sure these settings match your project.

DATA_FILE = "data/machine_failure_train_smote.csv"
GRAPH_INPUT_DIR = "trend_graphs"
MODEL_SAVE_DIR = "models"

# Model Filenames
ENSEMBLE_MODEL_NAME = "ensemble_model.pkl"
CNN_MODEL_NAME = "cnn_trend_graph_model.h5"

# Data and Image Parameters
WINDOW_SIZE = 10
IMG_HEIGHT = 150
IMG_WIDTH = 150

# Training Parameters
TEST_SPLIT_SIZE = 0.2
RANDOM_STATE = 42
# --- END CONFIGURATION ---

def main():
    """
    Generates a validation curve for the pre-trained meta-model.
    """
    print("--- Generating Validation Curve for Meta-Model ---")

    # --- 1. LOAD DATA ---
    print("\n[1/3] Loading and preparing data...")
    df = pd.read_csv(DATA_FILE)
    X_sensor = df.drop('Machine failure', axis=1).values[WINDOW_SIZE:]
    y = df['Machine failure'].values[WINDOW_SIZE:]

    image_files = sorted(os.listdir(GRAPH_INPUT_DIR), key=lambda x: int(x.split('_')[1].split('.')[0]))
    X_images = []
    for img_file in image_files:
        img_path = os.path.join(GRAPH_INPUT_DIR, img_file)
        img = cv2.imread(img_path)
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        X_images.append(img)
    X_images = np.array(X_images) / 255.0

    # Split data consistently
    X_sensor_train, X_sensor_test, X_images_train, X_images_test, y_train, y_test = train_test_split(
        X_sensor, X_images, y, test_size=TEST_SPLIT_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # --- 2. LOAD PRE-TRAINED EXPERT MODELS AND GENERATE FEATURES ---
    print("\n[2/3] Loading expert models and generating features...")
    ensemble_model = joblib.load(os.path.join(MODEL_SAVE_DIR, ENSEMBLE_MODEL_NAME))
    cnn_model = tf.keras.models.load_model(os.path.join(MODEL_SAVE_DIR, CNN_MODEL_NAME))
    
    try:
        cnn_feature_extractor = tf.keras.Model(inputs=cnn_model.inputs, outputs=cnn_model.get_layer('cnn_features').output)
    except ValueError:
        cnn_feature_extractor = tf.keras.Model(inputs=cnn_model.inputs, outputs=cnn_model.layers[-2].output)

    # Generate combined features for the entire dataset
    sensor_features_train = ensemble_model.predict_proba(X_sensor_train)
    image_features_train = cnn_feature_extractor.predict(X_images_train)
    X_train_combined = np.concatenate([sensor_features_train, image_features_train], axis=1)
    
    sensor_features_test = ensemble_model.predict_proba(X_sensor_test)
    image_features_test = cnn_feature_extractor.predict(X_images_test)
    X_test_combined = np.concatenate([sensor_features_test, image_features_test], axis=1)

    # --- 3. GENERATE VALIDATION CURVE DATA ---
    print("\n[3/3] Generating validation curve data points...")
    
    # We will train the meta-model on incrementally larger subsets of the data
    train_sizes = np.linspace(0.1, 1.0, 10) # 10 steps from 10% to 100% of the data
    train_scores, test_scores = [], []

    for size in train_sizes:
        # Determine the number of samples for this subset
        num_samples = int(size * len(X_train_combined))
        
        # Create the subset
        X_train_subset = X_train_combined[:num_samples]
        y_train_subset = y_train[:num_samples]
        
        # Train a new meta-model on this subset
        meta_model = LogisticRegression()
        meta_model.fit(X_train_subset, y_train_subset)
        
        # Evaluate on the training subset and the full test set
        train_pred = meta_model.predict(X_train_subset)
        test_pred = meta_model.predict(X_test_combined)
        
        train_scores.append(accuracy_score(y_train_subset, train_pred))
        test_scores.append(accuracy_score(y_test, test_pred))
        
    # --- 4. PLOT AND SAVE THE VALIDATION CURVE ---
    plt.figure(figsize=(8, 6))
    plt.plot(train_sizes * len(X_train_combined), train_scores, marker='o', linestyle='-', label='Training Score')
    plt.plot(train_sizes * len(X_train_combined), test_scores, marker='o', linestyle='-', label='Cross-Validation (Test) Score')
    
    plt.title('Validation Curve for Meta-Model')
    plt.xlabel('Number of Training Samples')
    plt.ylabel('Accuracy Score')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    plt.savefig('meta_model_validation_curve.png')
    print("\n✅ Validation curve plot saved as 'meta_model_validation_curve.png'")

if __name__ == '__main__':
    main()