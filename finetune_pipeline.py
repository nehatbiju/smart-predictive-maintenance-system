# finetune_pipeline.py

import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# --- 1. CONFIGURATION ---
# --- Paths for OLD data and models ---
# Ensure these files and folders exist before running.
ORIGINAL_DATA_FILE = "data/machine_failure_train_smote.csv"
ORIGINAL_MODEL_DIR = "models"
ORIGINAL_ENSEMBLE_NAME = "ensemble_model.pkl"
ORIGINAL_CNN_NAME = "cnn_trend_graph_model.h5"

# --- Paths for NEW data and FINETUNED models ---
# This script will create these new files and folders.
NEW_DATA_FILE = "data/motor_failure_dataset.csv"
NEW_GRAPH_DIR = "trend_graphs_finetune"
FINETUNED_MODEL_DIR = "models_finetuned"
FINETUNED_ENSEMBLE_NAME = "ensemble_model_finetuned.pkl"
FINETUNED_CNN_NAME = "cnn_model_finetuned.h5"
FINETUNED_META_NAME = "meta_model_finetuned.pkl"

# --- Common Parameters ---
WINDOW_SIZE = 10
IMG_HEIGHT = 150
IMG_WIDTH = 150
RANDOM_STATE = 42
FINETUNE_CNN_EPOCHS = 5 # Only a few epochs are needed for fine-tuning
FINETUNE_LEARNING_RATE = 1e-5 # A very low learning rate is crucial

# --- END CONFIGURATION ---

def generate_graphs_for_new_data():
    print(f"--- Generating Trend Graphs for new DC motor data ---")
    df = pd.read_csv(NEW_DATA_FILE)

    # Standardize column names to match the original dataset
    df.rename(columns={
        'Air Temperature (K)': 'Air temperature [K]',
        'Process Temperature (K)': 'Process temperature [K]',
        'Rotational Speed (RPM)': 'Rotational speed [rpm]',
        'Torque (Nm)': 'Torque [Nm]',
        'Tool Wear (min)': 'Tool wear [min]',
        'Failure': 'Machine failure'
    }, inplace=True, errors='ignore') # errors='ignore' will not raise an error if a column is already named correctly

    feature_columns = [col for col in df.columns if col != 'Machine failure' and col in ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']]
    features = df[feature_columns].values

    if not os.path.exists(NEW_GRAPH_DIR):
        os.makedirs(NEW_GRAPH_DIR)

    for i in range(WINDOW_SIZE, len(df)):
        window_data = features[i - WINDOW_SIZE:i, :]
        fig, ax = plt.subplots(figsize=(IMG_WIDTH / 100, IMG_HEIGHT / 100), dpi=100)
        ax.plot(window_data)
        ax.axis('off')
        plt.savefig(os.path.join(NEW_GRAPH_DIR, f'trend_{i}.png'), bbox_inches='tight', pad_inches=0)
        plt.close(fig)
    print(f"Generated {len(os.listdir(NEW_GRAPH_DIR))} new graphs in '{NEW_GRAPH_DIR}'")
    return df[feature_columns + ['Machine failure']] # Return the cleaned dataframe

def main():
    if not os.path.exists(FINETUNED_MODEL_DIR):
        os.makedirs(FINETUNED_MODEL_DIR)

    # --- Step 1: Preprocess New Data ---
    df_new = generate_graphs_for_new_data()

    # --- Step 2: Fine-Tune the CNN ---
    print("\n--- [Step 1/3] Fine-tuning the CNN ---")
    new_image_files = sorted(os.listdir(NEW_GRAPH_DIR), key=lambda x: int(x.split('_')[1].split('.')[0]))
    X_new_images = np.array([cv2.resize(cv2.imread(os.path.join(NEW_GRAPH_DIR, f)), (IMG_WIDTH, IMG_HEIGHT)) for f in new_image_files]) / 255.0
    y_new = df_new['Machine failure'].values[WINDOW_SIZE:]

    cnn_model = tf.keras.models.load_model(os.path.join(ORIGINAL_MODEL_DIR, ORIGINAL_CNN_NAME))
    for layer in cnn_model.layers[:-3]:
        layer.trainable = False

    optimizer = tf.keras.optimizers.Adam(learning_rate=FINETUNE_LEARNING_RATE)
    cnn_model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    cnn_model.fit(X_new_images, y_new, epochs=FINETUNE_CNN_EPOCHS, verbose=2)
    cnn_model.save(os.path.join(FINETUNED_MODEL_DIR, FINETUNED_CNN_NAME))
    print(f"CNN fine-tuned and saved.")

    # --- Step 3: Retrain the Ensemble ---
    print("\n--- [Step 2/3] Retraining the Sensor Ensemble on combined data ---")
    df_original = pd.read_csv(ORIGINAL_DATA_FILE)
    df_combined = pd.concat([df_original, df_new], ignore_index=True)

    X_combined = df_combined.drop('Machine failure', axis=1).values
    y_combined = df_combined['Machine failure'].values

    clf1 = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    clf2 = SVC(gamma='auto', probability=True, random_state=RANDOM_STATE)
    ensemble_finetuned = VotingClassifier(estimators=[('rf', clf1), ('svm', clf2)], voting='soft')
    ensemble_finetuned.fit(X_combined, y_combined)
    joblib.dump(ensemble_finetuned, os.path.join(FINETUNED_MODEL_DIR, FINETUNED_ENSEMBLE_NAME))
    print(f"Ensemble retrained and saved.")

    # --- Step 4: Retrain the Meta-Model ---
    print("\n--- [Step 3/3] Retraining the Final Meta-Model ---")
    # We will use the original dataset to train the new manager
    X_orig_sensor = df_original.drop('Machine failure', axis=1).values[WINDOW_SIZE:]
    y_orig = df_original['Machine failure'].values[WINDOW_SIZE:]
    orig_image_files = sorted(os.listdir("trend_graphs"), key=lambda x: int(x.split('_')[1].split('.')[0]))
    X_orig_images = np.array([cv2.resize(cv2.imread(os.path.join("trend_graphs", f)), (IMG_WIDTH, IMG_HEIGHT)) for f in orig_image_files]) / 255.0

    cnn_finetuned = tf.keras.models.load_model(os.path.join(FINETUNED_MODEL_DIR, FINETUNED_CNN_NAME))
    try:
        cnn_feature_extractor = tf.keras.Model(inputs=cnn_finetuned.inputs, outputs=cnn_finetuned.get_layer('cnn_features').output)
    except ValueError:
        cnn_feature_extractor = tf.keras.Model(inputs=cnn_finetuned.inputs, outputs=cnn_finetuned.layers[-2].output)

    sensor_features = ensemble_finetuned.predict_proba(X_orig_sensor)
    image_features = cnn_feature_extractor.predict(X_orig_images)
    X_combined_features = np.concatenate([sensor_features, image_features], axis=1)

    meta_model_finetuned = LogisticRegression()
    meta_model_finetuned.fit(X_combined_features, y_orig)
    joblib.dump(meta_model_finetuned, os.path.join(FINETUNED_MODEL_DIR, FINETUNED_META_NAME))
    print(f"Meta-Model retrained and saved.")

    print("\n--- ✅ FINE-TUNING PIPELINE COMPLETED SUCCESSFULLY ---")

if __name__ == '__main__':
    main()