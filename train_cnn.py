import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.metrics import classification_report

# --- 1. DEFINE YOUR SETTINGS HERE ---

# Paths to your data
# Make sure your CSV file and trend_graphs folder are in the same directory as this script
CSV_FILE_PATH = 'machine_failure_train_smote.csv'
IMAGE_FOLDER_PATH = 'trend_graphs'

# This MUST match the setting you used to create the graphs
# It's needed to align images with their correct labels
WINDOW_SIZE = 10

# Image dimensions for the model
IMG_HEIGHT = 150
IMG_WIDTH = 150

# --- 2. LOAD DATA ---

print("Loading data and images...")

# Load the failure labels from your CSV
try:
    df_labels = pd.read_csv(CSV_FILE_PATH)
except FileNotFoundError:
    print(f"ERROR: Cannot find the file '{CSV_FILE_PATH}'. Make sure it's in the correct folder.")
    exit()

# Align labels with the images (the first 'WINDOW_SIZE' rows don't have corresponding images)
labels = df_labels['Machine failure'].values[WINDOW_SIZE:]

# Load all trend graph images from the folder
image_data = []
# Sort the filenames numerically to ensure they match the order of the labels
image_files = sorted(os.listdir(IMAGE_FOLDER_PATH), key=lambda x: int(x.split('_')[1].split('.')[0]))

for img_file in image_files:
    img_path = os.path.join(IMAGE_FOLDER_PATH, img_file)
    img = cv2.imread(img_path)
    # Resize image to a consistent size for the model
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    image_data.append(img)

# Convert data to NumPy arrays, the format required by TensorFlow
# Also, normalize pixel values from 0-255 to 0-1 for better model performance
X_images = np.array(image_data) / 255.0
y_labels = np.array(labels)

print(f"Successfully loaded {X_images.shape[0]} images and {y_labels.shape[0]} labels.")

# --- 3. BUILD THE CNN MODEL ---

print("Building the CNN model...")

model = Sequential([
    # First convolutional layer: learns basic features like edges
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    MaxPooling2D((2, 2)),

    # Second convolutional layer: learns more complex patterns from the basic features
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    # Third convolutional layer
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    # Prepare the data for the final prediction layers
    Flatten(),

    # A fully connected layer for classification
    Dense(128, activation='relu'),
    # Dropout helps prevent the model from simply memorizing the training data
    Dropout(0.5),

    # The final output layer: produces a single value indicating the probability of failure
    Dense(1, activation='sigmoid')
])

# Compile the model, preparing it for training
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()])

model.summary()

# --- 4. TRAIN THE MODEL ---

X_train, X_test, y_train, y_test = train_test_split(
    X_images, y_labels, test_size=0.2, random_state=42, stratify=y_labels
)

print("\n--- Starting Model Training ---")

# The actual training step
history = model.fit(
    X_train, y_train,
    epochs=25,  # An epoch is one full pass through the entire training data
    batch_size=32,
    validation_data=(X_test, y_test)
)

# --- 5. EVALUATE AND SAVE ---

print("\n--- Evaluating Model Performance ---")

# Use the trained model to make predictions on the unseen test data
y_pred = (model.predict(X_test) > 0.5).astype("int32")

# Print a detailed report of the model's performance
# For failure prediction, 'recall' on the 'Failure (1)' class is very important!
print(classification_report(y_test, y_pred, target_names=['No Failure (0)', 'Failure (1)']))

# Save the complete trained model to a single file
model.save('cnn_trend_graph_model.h5')
print("\n✅ Training complete. Model saved as 'cnn_trend_graph_model.h5'.")