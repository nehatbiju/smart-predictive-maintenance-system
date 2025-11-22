import os
import cv2
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model

# --- PATHS ---
DATA_FILE = r"D:\predictive\KPR-Hackzilla\data\motor_failure_dataset.csv"
GRAPH_DIR = r"D:\predictive\KPR-Hackzilla\trend_graphs_finetune"
CNN_MODEL_PATH = r"D:\predictive\KPR-Hackzilla\models\cnn_trend_graph_model.h5"
ENSEMBLE_MODEL_PATH = r"D:\predictive\KPR-Hackzilla\models\ensemble_model.pkl"
META_MODEL_PATH = r"D:\predictive\KPR-Hackzilla\models\meta_model.pkl"

IMG_HEIGHT, IMG_WIDTH = 150, 150
WINDOW_SIZE = 10

# --- LOAD MODELS ---
print("Loading models...")
cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
cnn_feature_extractor = Model(inputs=cnn_model.inputs, outputs=cnn_model.layers[-2].output)

ensemble_model = joblib.load(ENSEMBLE_MODEL_PATH)
meta_model = joblib.load(META_MODEL_PATH)

# --- LOAD DATA ---
print("Loading dataset...")
df = pd.read_csv(DATA_FILE)
y_true = df['Failure'].values[WINDOW_SIZE:]  # align with graphs

rows_to_eval = list(range(WINDOW_SIZE, WINDOW_SIZE + 1))  # first 10 rows

print("\n--- Running Evaluation on First 10 Rows ---\n")

for i in rows_to_eval:
    graph_path = os.path.join(GRAPH_DIR, f"trend_{i}.png")

    # --- CNN FEATURES ---
    img = cv2.imread(graph_path)
    img_resized = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img_resized = img_resized.astype("float32") / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)  # (1,150,150,3)

    cnn_features = cnn_feature_extractor.predict(img_resized, verbose=0)  # shape (1,128)

    # --- ENSEMBLE PROBS ---
    sensor_row = df.drop('Failure', axis=1).iloc[i].values.reshape(1, -1)
    ensemble_probs = ensemble_model.predict_proba(sensor_row)

    # --- COMBINE FOR META MODEL ---
    meta_input = np.concatenate([ensemble_probs, cnn_features], axis=1)
    meta_pred = meta_model.predict(meta_input)[0]

    # --- PRINT RESULTS ---
    print(f"Row {i}:")
    print(f"   Image: {graph_path}")
    print(f"   Actual: {y_true[i - WINDOW_SIZE]}")
    print(f"   Meta Prediction: {meta_pred}")

    # --- SHOW GRAPH ---
    plt.figure(figsize=(4, 4))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img_rgb)
    plt.title(f"Row {i} | Actual: {y_true[i - WINDOW_SIZE]} | Pred: {meta_pred}")
    plt.axis("off")
    plt.show()
