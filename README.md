# IoV Edge IDS — Real-Time Intrusion Detection System

A machine learning–based IDS for Internet of Vehicles, deployed as a simulated edge node using Docker. Classifies network traffic into 7 classes (BENIGN + 6 attack types) in real time and visualizes results on a live Streamlit dashboard.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Docker Network                          │
│                                                             │
│  ┌─────────────┐     POST /predict     ┌────────────────┐  │
│  │  Simulator  │ ──────────────────── ▶│  Edge IDS API  │  │
│  │  (port 8000)│                        │  FastAPI 5000  │  │
│  └──────┬──────┘                        └───────┬────────┘  │
│         │ POST /run (scenarios)                  │           │
│         │                          GET /metrics  │           │
│         │                        ┌───────────────┘           │
│         │                        ▼                           │
│         │                 ┌─────────────┐                   │
│         └───────────────▶ │  Dashboard  │                   │
│                           │ Streamlit   │                   │
│                           │  port 8501  │                   │
│                           └─────────────┘                   │
└─────────────────────────────────────────────────────────────┘
```

---

## Quick Start

```bash
git clone <repo-url>
cd edge-ids-iov
docker-compose up --build
```

---

## Access Points

| Service        | URL                          |
|----------------|------------------------------|
| Live Dashboard | http://localhost:8501        |
| API Docs       | http://localhost:5000/docs   |
| Simulator API  | http://localhost:8000        |

---

## Dataset

**CICIDS2017** — Canadian Institute for Cybersecurity Intrusion Detection Evaluation Dataset 2017  
Source: University of New Brunswick (UNB) CIC  
7 traffic classes: BENIGN, DoS, PortScan, BruteForce, WebAttack, Bot, Infiltration

---

## Models

All models are pre-trained on CICIDS2017 using selected features from the Western-OC2-Lab MTH-IDS methodology.

| Model           | Accuracy | F1-Macro |
|-----------------|----------|----------|
| Random Forest ✓ | 99.61%   | 0.98     |
| Extra Trees     | 99.58%   | 0.98     |
| Decision Tree   | 99.55%   | 0.98     |
| Stacking        | 99.55%   | 0.98     |
| XGBoost         | 99.31%   | 0.98     |

Switch the active model live via the dashboard dropdown or `POST /model/switch`.

---

## Demo Scenarios

Click scenario buttons on the dashboard to inject 40 rows of a specific attack type:

| Button          | Injects       |
|-----------------|---------------|
| Normal Traffic  | BENIGN flows  |
| DoS Attack      | DoS flows     |
| Port Scan       | PortScan flows|
| Brute Force     | BruteForce flows |

---

## Project Structure

```
edge-ids-iov/
├── trained_models/          ← pre-trained .pkl model files
├── data/
│   ├── sim_with_labels.csv  ← labeled test set (used for scenario injection)
│   └── sim_no_labels.csv    ← unlabeled replay data
├── ids_service/
│   ├── app.py               ← FastAPI inference API
│   ├── Dockerfile
│   └── requirements.txt
├── simulator/
│   ├── simulate.py          ← traffic replay + scenario control API
│   ├── Dockerfile
│   └── requirements.txt
├── dashboard/
│   ├── dashboard.py         ← Streamlit live dashboard
│   ├── Dockerfile
│   └── requirements.txt
└── docker-compose.yml
```

---

## Academic Context

- **University:** Sejong University  
- **Course:** Intelligent Edge Systems  
- **Methodology:** Western-OC2-Lab Tree-Based IDS  
- **Reference:** MTH-IDS: A Multitiered Hybrid Intrusion Detection System for Internet of Vehicles  
  Li et al., IEEE Internet of Things Journal, 2022

---

## Running Without Docker

Set environment variables and run each service locally:

```bash
# IDS Service
cd ids_service
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 5000

# Simulator
cd simulator
IDS_URL=http://localhost:5000 python simulate.py

# Dashboard
cd dashboard
IDS_URL=http://localhost:5000 SIMULATOR_URL=http://localhost:8000 streamlit run dashboard.py
```
