# config.py

# --- FILE & DIRECTORY PATHS ---
DATA_FILE = "data/machine_failure_train_smote.csv"
GRAPH_INPUT_DIR = "trend_graphs"
MODEL_SAVE_DIR = "models"

# --- MODEL FILENAMES ---
ENSEMBLE_MODEL_NAME = "ensemble_model.pkl"
CNN_MODEL_NAME = "cnn_trend_graph_model.h5"
META_MODEL_NAME = "meta_model.pkl"

# --- DATA & IMAGE PARAMETERS ---
WINDOW_SIZE = 10
IMG_HEIGHT = 150
IMG_WIDTH = 150

# --- TRAINING PARAMETERS ---
TEST_SPLIT_SIZE = 0.2
RANDOM_STATE = 42