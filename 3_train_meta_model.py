# 3_train_meta_model.py

import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import config

def run():
    print("--- 🚀 STARTING META-MODEL TRAINING ---")

    # --- 1. LOAD DATA ---
    print("\n[1/3] Loading and preparing data...")
    df = pd.read_csv(config.DATA_FILE)
    X_sensor = df.drop('Machine failure', axis=1).values[config.WINDOW_SIZE:]
    y = df['Machine failure'].values[config.WINDOW_SIZE:]

    image_files = sorted(os.listdir(config.GRAPH_INPUT_DIR), key=lambda x: int(x.split('_')[1].split('.')[0]))
    X_images = []
    for img_file in image_files:
        img_path = os.path.join(config.GRAPH_INPUT_DIR, img_file)
        img = cv2.imread(img_path)
        img = cv2.resize(img, (config.IMG_WIDTH, config.IMG_HEIGHT))
        X_images.append(img)
    X_images = np.array(X_images) / 255.0

    # Split data consistently
    X_sensor_train, X_sensor_test, X_images_train, X_images_test, y_train, y_test = train_test_split(
        X_sensor, X_images, y, test_size=config.TEST_SPLIT_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )

    # --- 2. LOAD PRE-TRAINED EXPERT MODELS ---
    print("\n[2/3] Loading pre-trained expert models...")
    ensemble_model = joblib.load(os.path.join(config.MODEL_SAVE_DIR, config.ENSEMBLE_MODEL_NAME))
    cnn_model = tf.keras.models.load_model(os.path.join(config.MODEL_SAVE_DIR, config.CNN_MODEL_NAME))
    
    # Create the CNN feature extractor
    # NOTE: Ensure your CNN has a named layer 'cnn_features' for this to work
    # If not, you may need to adjust the layer name.
    try:
        cnn_feature_extractor = tf.keras.Model(
            inputs=cnn_model.inputs,
            outputs=cnn_model.get_layer('cnn_features').output
        )
    except ValueError:
         # Fallback if no named layer: use the second to last layer
        cnn_feature_extractor = tf.keras.Model(inputs=cnn_model.inputs, outputs=cnn_model.layers[-2].output)


    # --- 3. TRAIN THE META-MODEL ---
    print("\n[3/3] Training the final meta-model...")
    
    # Get features from both expert models on the training data
    sensor_features_train = ensemble_model.predict_proba(X_sensor_train)
    image_features_train = cnn_feature_extractor.predict(X_images_train)
    
    # Combine the features into a new dataset
    X_train_combined = np.concatenate([sensor_features_train, image_features_train], axis=1)
    
    # Train the final meta-model
    meta_model = LogisticRegression()
    meta_model.fit(X_train_combined, y_train)

    # Save the final meta-model
    joblib.dump(meta_model, os.path.join(config.MODEL_SAVE_DIR, config.META_MODEL_NAME))
    print(f"Meta-Model trained and saved to '{config.MODEL_SAVE_DIR}/{config.META_MODEL_NAME}'")

    # --- EVALUATION ---
    print("\n--- FINAL MODEL EVALUATION ---")
    sensor_features_test = ensemble_model.predict_proba(X_sensor_test)
    image_features_test = cnn_feature_extractor.predict(X_images_test)
    X_test_combined = np.concatenate([sensor_features_test, image_features_test], axis=1)
    
    final_preds = meta_model.predict(X_test_combined)
    print(f"Final Combined Model Accuracy: {accuracy_score(y_test, final_preds):.4f}")
    print("\nClassification Report for Final Model:")
    print(classification_report(y_test, final_preds))

if __name__ == '__main__':
    run()