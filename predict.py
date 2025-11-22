# predict.py

import os
import numpy as np
import joblib
import tensorflow as tf
import cv2
import config
import pandas as pd

class MultimodalPredictor:
    def __init__(self, model_dir=config.MODEL_SAVE_DIR):
        print("Loading all trained models...")
        self.sensor_model = joblib.load(os.path.join(model_dir, config.ENSEMBLE_MODEL_NAME))
        self.cnn_model = tf.keras.models.load_model(os.path.join(model_dir, config.CNN_MODEL_NAME))
        self.meta_model = joblib.load(os.path.join(model_dir, config.META_MODEL_NAME))
        
        try:
            self.cnn_feature_extractor = tf.keras.Model(inputs=self.cnn_model.inputs, outputs=self.cnn_model.get_layer('cnn_features').output)
        except ValueError:
            self.cnn_feature_extractor = tf.keras.Model(inputs=self.cnn_model.inputs, outputs=self.cnn_model.layers[-2].output)

        print("✅ All models loaded successfully.")

    def predict(self, sensor_data=None, graph_image=None):
        if sensor_data is not None and graph_image is not None:
            # This part remains the same
            print("Mode: Full Multimodal Prediction")
            
            sensor_data_reshaped = sensor_data.reshape(1, -1)
            graph_image_processed = np.expand_dims(graph_image / 255.0, axis=0)

            sensor_features = self.sensor_model.predict_proba(sensor_data_reshaped)
            image_features = self.cnn_feature_extractor.predict(graph_image_processed)
            
            combined_features = np.concatenate([sensor_features, image_features], axis=1)
            prediction = self.meta_model.predict(combined_features)[0]
            probability = self.meta_model.predict_proba(combined_features)[0][prediction]
            
            # MODIFIED: Return the prediction as a string
            return f"Predicted: {'FAILURE' if prediction == 1 else 'NORMAL'} (Confidence: {probability:.2f})"

        elif graph_image is not None:
            # This part remains the same
            print("Mode: Fallback to CNN Only")
            graph_image_processed = np.expand_dims(graph_image / 255.0, axis=0)
            probability = self.cnn_model.predict(graph_image_processed)[0][0]
            prediction = 1 if probability > 0.5 else 0
            
            return f"Predicted: {'FAILURE' if prediction == 1 else 'NORMAL'} (Confidence from CNN: {probability:.2f})"

        elif sensor_data is not None:
            # This part remains the same
            print("Mode: Fallback to Sensor Ensemble Only")
            sensor_data_reshaped = sensor_data.reshape(1, -1)
            prediction = self.sensor_model.predict(sensor_data_reshaped)[0]
            probability = self.sensor_model.predict_proba(sensor_data_reshaped)[0][prediction]

            return f"Predicted: {'FAILURE' if prediction == 1 else 'NORMAL'} (Confidence from Ensemble: {probability:.2f})"
        else:
            return "Error: No data provided."

if __name__ == '__main__':
    print("--- Example Prediction ---")
    
    if not os.path.exists(config.MODEL_SAVE_DIR):
        print(f"Models not found in '{config.MODEL_SAVE_DIR}'. Please run '3_train_meta_model.py' first.")
    else:
        predictor = MultimodalPredictor()

        # Load one of each data type for a demonstration
        df_demo = pd.read_csv(config.DATA_FILE)
        
        # Define the index of the sample you want to test
        sample_index = config.WINDOW_SIZE # We'll test the very first possible sample
        
        # Get the sensor data for the chosen sample
        sample_sensor_window = df_demo.drop('Machine failure', axis=1).values[sample_index].reshape(1, -1)
        
        # Get the corresponding image
        sample_graph_image = cv2.imread(f'trend_graphs/trend_{sample_index}.png')
        sample_graph_image = cv2.resize(sample_graph_image, (config.IMG_WIDTH, config.IMG_HEIGHT))
        
        # --- NEW: Get the actual label for this sample ---
        actual_label_value = df_demo['Machine failure'].values[sample_index]
        actual_class = "FAILURE" if actual_label_value == 1 else "NORMAL"

        print("\nTesting full model:")
        result1 = predictor.predict(sensor_data=sample_sensor_window, graph_image=sample_graph_image)
        
        # --- MODIFIED: Print both the actual and predicted results ---
        print(f"ACTUAL CLASS: {actual_class}, {result1}")