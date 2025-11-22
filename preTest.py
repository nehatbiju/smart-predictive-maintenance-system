# predict_realtime.py (Final Version with Threading, WhatsApp, and InfluxDB)
import matplotlib
matplotlib.use("Agg")  # Non-GUI backend

import serial
import joblib
import tensorflow as tf
import pandas as pd
import numpy as np
import time
import requests
import warnings
from collections import deque
import matplotlib.pyplot as plt
import io
import os
import cv2
from twilio.rest import Client
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS
import threading  # 👈 Import threading
import queue      # 👈 Import queue

warnings.filterwarnings("ignore")

# --- 1. CONFIGURATION (Unchanged) ---
MODEL_DIR = "models_finetuned"
ENSEMBLE_MODEL_NAME = "ensemble_model_finetuned.pkl"
CNN_MODEL_NAME = "cnn_model_finetuned.h5"
META_MODEL_NAME = "meta_model_finetuned.pkl"
WINDOW_SIZE = 10
IMG_HEIGHT = 150
IMG_WIDTH = 150
COLUMNS = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
RPM_MIN_SAFE = 400
RPM_MAX_SAFE = 2000

# --- TWILIO & INFLUXDB CONFIG  ---
account_sid = "replace_with_your_account_sid"
auth_token = "replace_with_your_auth_token"
client = Client(account_sid, auth_token)
TWILIO_WHATSAPP = "replace"   # Twilio sandbox number
MY_WHATSAPP = "replace_with_your_whatsapp_number"   
INFLUX_URL = "http://localhost:8086"
INFLUX_TOKEN = "replace"   # replace with generated token
INFLUX_ORG = "my-org"
INFLUX_BUCKET = "machine-data"
influx_client = InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
write_api = influx_client.write_api(write_options=SYNCHRONOUS)

def send_whatsapp_alert():
    try:
        message = client.messages.create(from_=TWILIO_WHATSAPP, body="❌ CRITICAL FAILURE DETECTED in your machine. Immediate attention required!", to=MY_WHATSAPP)
        print("📲 WhatsApp Alert Sent! Message SID:", message.sid)
    except Exception as e:
        print("❌ Failed to send WhatsApp alert:", e)

def log_to_influx(rpm, air_temp, process_temp, torque, tool_wear, prediction):
    try:
        point = (Point("motor_metrics").field("rpm", rpm).field("air_temp", air_temp).field("process_temp", process_temp).field("torque", torque).field("tool_wear", tool_wear).field("prediction", prediction))
        write_api.write(bucket=INFLUX_BUCKET, org=INFLUX_ORG, record=point)
        print("✅ Logged data to InfluxDB")
    except Exception as e:
        print("❌ Failed to log to InfluxDB:", e)

class MultimodalPredictor:
    def __init__(self, model_dir):
        self.sensor_model = joblib.load(os.path.join(model_dir, ENSEMBLE_MODEL_NAME))
        self.cnn_model = tf.keras.models.load_model(os.path.join(model_dir, CNN_MODEL_NAME))
        self.meta_model = joblib.load(os.path.join(model_dir, META_MODEL_NAME))
        try:
            self.cnn_feature_extractor = tf.keras.Model(inputs=self.cnn_model.inputs, outputs=self.cnn_model.get_layer('cnn_features').output)
        except ValueError:
            self.cnn_feature_extractor = tf.keras.Model(inputs=self.cnn_model.inputs, outputs=self.cnn_model.layers[-2].output)
        print("✅ All fine-tuned models loaded successfully.")
    def predict(self, latest_sensor_reading, graph_image):
        sensor_features = self.sensor_model.predict_proba(latest_sensor_reading)
        image_features = self.cnn_feature_extractor.predict(graph_image, verbose=0)
        combined_features = np.concatenate([sensor_features, image_features], axis=1)
        prediction = self.meta_model.predict(combined_features)[0]
        return prediction

def get_air_temperature():
    API_KEY = "replace_with_your_openweather_api_key"
    CITY = "Coimbatore"
    URL = f"http://api.openweathermap.org/data/2.5/weather?q={CITY}&appid={API_KEY}&units=metric"
    try:
        response = requests.get(URL, timeout=5)
        data = response.json()
        if response.status_code == 200:
            return data["main"]["temp"] + 273.15
    except Exception:
        pass
    print("API error. Using fallback temperature.")
    return 30 + 273.15

def generate_graph_in_memory(data_window):
    fig, ax = plt.subplots(figsize=(IMG_WIDTH / 100, IMG_HEIGHT / 100), dpi=100)
    ax.plot(data_window)
    ax.axis('off')
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    img_arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(img_arr, 1)
    return cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))

def parse_rpm_line(line: str) -> int:
    try:
        if not line.startswith("RPM:"): return None
        raw_val = line.split(":")[1].strip()
        digits = ''.join(filter(str.isdigit, raw_val))
        if digits == "": return None
        return int(digits)
    except Exception:
        return None

# =========================================================================
# === 🟢 START: NEW THREADING IMPLEMENTATION 🟢 ===
# =========================================================================

# A thread-safe queue to pass data from the reader thread to the main thread
serial_queue = queue.Queue()

def serial_reader_thread(ser, q):
    """
    This function runs in a separate thread.
    Its only job is to read lines from the serial port and put them in the queue.
    """
    print("🚀 Serial reader thread started.")
    while True:
        if ser.in_waiting > 0:
            try:
                raw_line = ser.readline().decode(errors="ignore").strip()
                if raw_line:
                    q.put(raw_line)
            except serial.SerialException as e:
                print(f"Serial error in reader thread: {e}")
                break
        time.sleep(0.01) # Small sleep to prevent CPU hogging

# =========================================================================
# === 🟢 END: NEW THREADING IMPLEMENTATION 🟢 ===
# =========================================================================


# --- 4. MAIN APPLICATION LOGIC ---
try:
    predictor = MultimodalPredictor(MODEL_DIR)
    arduino = serial.Serial("COM5", 9600, timeout=1)
    time.sleep(2)
    arduino.reset_input_buffer()
    print("✅ Connected to Arduino. AI system is online.")

    # --- Start the serial reader thread ---
    reader_thread = threading.Thread(target=serial_reader_thread, args=(arduino, serial_queue), daemon=True)
    reader_thread.start()

    failure_count = 0
    MAX_FAILURES = 3
    motor_stopped = False
    data_buffer = deque(maxlen=WINDOW_SIZE)
    
    # --- Temperature fetching logic (periodic, unchanged from last fix) ---
    print("🌡️ Fetching initial air temperature...")
    air_temp = get_air_temperature() 
    last_temp_check_time = time.time()
    
    # --- MAIN LOOP ---
    while True:
        if motor_stopped:
            time.sleep(1)
            continue
            
        if time.time() - last_temp_check_time > 600:
            print("🌡️ Fetching updated air temperature...")
            air_temp = get_air_temperature()
            last_temp_check_time = time.time()
        
        try:
            # Get data from the queue, don't block
            raw_line = serial_queue.get_nowait()
        except queue.Empty:
            # If queue is empty, loop again without doing heavy work
            time.sleep(0.05)
            continue

        rpm = parse_rpm_line(raw_line)
        if rpm is None:
            continue

        process_temp = air_temp + 5.0
        torque = 35.0
        tool_wear = 100.0

        current_reading = [air_temp, process_temp, rpm, torque, tool_wear]
        data_buffer.append(current_reading)

        print(f"Analyzing... RPM: {rpm}, Buffer: {len(data_buffer)}/{WINDOW_SIZE}")

        if len(data_buffer) == WINDOW_SIZE:
            # All the heavy work happens here, but it no longer blocks the serial reading
            latest_reading_df = pd.DataFrame([current_reading], columns=COLUMNS)
            sensor_window_np = np.array(data_buffer)
            graph_image = generate_graph_in_memory(sensor_window_np)
            graph_image_processed = np.expand_dims(graph_image / 255.0, axis=0)

            ai_prediction = predictor.predict(latest_reading_df, graph_image_processed)
            is_rpm_unsafe = (rpm < RPM_MIN_SAFE) or (rpm > RPM_MAX_SAFE)

            if ai_prediction == 1 and is_rpm_unsafe:
                failure_count += 1
                print(f"⚠ CONFIRMED WARNING: AI detected issue AND RPM is unsafe ({failure_count}/{MAX_FAILURES})")
            else:
                failure_count = 0
                print("✅ System SAFE (AI and RPM checks passed)")
                arduino.write(b"SAFE\n")

            if failure_count >= MAX_FAILURES:
                print("\n❌ CRITICAL FAILURE CONFIRMED. STOPPING MOTOR PERMANENTLY.")
                arduino.write(b"FAILURE\n")
                motor_stopped = True
                send_whatsapp_alert()

            log_to_influx(rpm, air_temp, process_temp, torque, tool_wear, int(ai_prediction))

except Exception as e:
    print(f"❌ An error occurred in the main loop: {e}")
finally:
    if 'arduino' in locals() and arduino.is_open:
        arduino.close()
        print("Arduino connection closed.")