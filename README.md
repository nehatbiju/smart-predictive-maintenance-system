# 🤖 Smart Predictive Maintenance System

<p align="center">
  <img src="https://img.shields.io/badge/AI-Multimodal-blue" />
  <img src="https://img.shields.io/badge/Python-3.8%2B-yellow" />
  <img src="https://img.shields.io/badge/Framework-TensorFlow%20%7C%20Scikit--Learn-orange" />
  <img src="https://img.shields.io/badge/Status-Active-success" />
  <img src="https://img.shields.io/badge/Project-Hackathon%20Finalist-critical" />
  <img src="https://img.shields.io/badge/Rank-Top%2020%20%2F%20300%20Teams-ff69b4" />
  <img src="https://img.shields.io/badge/System-Real--Time-brightgreen" />
  <img src="https://img.shields.io/badge/Domain-Industry%204.0-blueviolet" />
  <img src="https://img.shields.io/badge/Made%20with-Python-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white" />
  <img src="https://img.shields.io/badge/InfluxDB-22ADF6?logo=influxdb&logoColor=white" />
  <img src="https://img.shields.io/badge/Arduino-00979D?logo=arduino&logoColor=white" />
  <img src="https://img.shields.io/badge/Twilio-F22F46?logo=twilio&logoColor=white" />
  <img src="https://img.shields.io/github/actions/workflow/status/nehatbiju/smart-predictive-maintenance-system/ci.yml?label=CI&style=flat-square" />
  <img src="https://img.shields.io/github/stars/nehatbiju/smart-predictive-maintenance-system?style=social" />
</p>
### Multimodal AI for Real‑Time Machine Failure Prediction

> A production‑ready industrial **predictive maintenance platform** that combines sensor intelligence, visual trend analysis, and meta‑learning to predict machine failures before they happen.

---

## 🚀 Overview

This project is a **multimodal AI system** designed for industrial environments to continuously monitor machine health and predict failures in real time.

It integrates:

* 📊 **Sensor-Based Machine Learning**
* 🖼️ **CNN-Based Trend Graph Analysis**
* 🧠 **Meta Learning for Final Decision Making**
* 🔄 **Real-Time Monitoring with Arduino + InfluxDB + Grafana**
* 📲 **Instant WhatsApp Failure Alerts via Twilio**

This is not just a model — it’s a complete end‑to‑end system.

---

## 🧠 System Architecture

```
        Sensor Data           Trend Graph Images
              │                     │
              ▼                     ▼
    RF + SVM Ensemble       CNN Trend Model
              │                     │
              └──────▶ Meta Learning Model ◀──────┘
                             │
                             ▼
                     Failure Prediction
                             │
                             ▼
            Arduino + InfluxDB + Grafana + Alerts
```

---

## 🔥 Core Features

✅ Multimodal AI (Sensor ML + CNN Vision)
✅ Real‑time Arduino sensor integration
✅ Threaded serial communication
✅ InfluxDB logging for time-series data
✅ Grafana dashboards for visual monitoring
✅ WhatsApp alerts using Twilio
✅ Fine‑tuning pipeline for new machine data
✅ Dockerized monitoring stack

---

## 🛠️ Tech Stack

| Category         | Tools                 |
| ---------------- | --------------------- |
| Programming      | Python                |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning    | TensorFlow / Keras    |
| Visualization    | Matplotlib, Grafana   |
| Monitoring       | InfluxDB              |
| Messaging        | Twilio WhatsApp API   |
| Hardware         | Arduino               |
| Deployment       | Docker                |

---

## 📁 Project Structure

```
KPR-Hackzilla/
│
├── 3_train_meta_model.py
├── train_cnn.py
├── trend_generator.py
├── finetune_pipeline.py
├── predict.py
├── predict_realtime.py
├── preTest.py
├── Graph_eval.py
├── generate_meta_validation_curve.py
├── docker-compose.yml
├── wa.py
└── README.md
```

> 📌 Note: The folders `data/`, `models/`, and `models_finetuned/` are intentionally **not included** in this repository because they contain large datasets and generated files. They will be created automatically when you run the training / fine-tuning scripts, or you can create empty folders manually if needed.

```

---

## ⚙️ Installation

Install required packages:
```

pip install -r requirements.txt

```

Start monitoring stack:
```

docker-compose up

```

Run real-time prediction:
```

python predict_realtime.py

```

---

💡 How It Works

1. Real-time sensor data is streamed from Arduino.
2. Data is sent to both:
   - Sensor ML Model
   - Trend Graph CNN Model
3. A Meta Model combines both predictions.
4. System logs data into InfluxDB.
5. Grafana dashboard visualizes performance.
6. WhatsApp alerts are triggered on failure.

---

📊 Use Cases

✔ Smart Factories & Industry 4.0
✔ Motor & Equipment Health Monitoring
✔ Predictive Maintenance Systems
✔ Industrial Automation

---

🚧 Notes
- Trained models and full datasets are not directly included due to size constraints.
- Sample data is provided for demonstration.
- Full models can be generated using the training scripts.

---

🏆 Achievements

- **Finalist in 24-Hour Hackathon** 
- Ranked **Top 20 among 300+ teams** at KPR Hackzilla

This project was developed and presented as part of the national-level hackathon challenge focused on AI-powered industrial safety and predictive maintenance systems.

```
