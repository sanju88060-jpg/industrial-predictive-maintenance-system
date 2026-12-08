# Predictive Maintenance Dashboard with Real-Time Alerts

An end-to-end Industrial IoT & Machine Learning solution that ingests multi-sensor equipment telemetry, predicts 24-hour failure probability using a trained Random Forest pipeline, visualizes live equipment health, and triggers automated alerts when risk exceeds `0.70`.

## Architecture Overview
1. **Streaming Ingestion (`app/simulator.py`)**: Generates high-velocity telemetry across 3 industrial assets (`TURBINE-01`, `COMPRESSOR-02`, `PUMP-03`) covering **6 sensor metrics** (`temperature_c`, `vibration_mms`, `pressure_bar`, `rpm`, `power_kw`, `acoustic_db`). Handles packet drops via forward-fill imputation and tracks progressive sensor drift.
2. **ML Inference Pipeline (`app/ml_pipeline.py`)**: Trains a balanced `RandomForestClassifier` with median imputation on historical labeled data (`failure_24h`), achieving >0.96 ROC-AUC and exposing feature importances for explainable root-cause diagnostics.
3. **Real-Time API & Alert Engine (`app/main.py`)**: Streams predictions over Server-Sent Events (`/api/stream`), enforces alert cooldowns to prevent alert fatigue, and dispatches JSON webhook payloads when failure probability breaches the configured threshold (`ALERT_THRESHOLD=0.70`).
4. **Interactive Command Center (`app/static/index.html`)**: Live dashboard with real-time risk trend charts, sensor drift indicators, root-cause diagnostics, and interactive fault-injection controls.

## Deployment Runbook

### Option A: Run with Docker Compose (Recommended)
```bash
docker compose up --build -d
```
Access the dashboard at `http://localhost:8000` and interactive API docs at `http://localhost:8000/docs`.

### Option B: Local Python Execution
```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Live Demo & Verification Steps
1. Open `http://localhost:8000` to observe live nominal sensor streams across all 3 assets.
2. Select `TURBINE-01` in the top control bar and click **Simulate Equipment Fault**.
3. Observe temperature, vibration, and acoustic readings rise, pushing 24h failure probability past **70%**, changing card status to **CRITICAL**, and firing an automated alert in the Real-Time Alert panel (and external webhook if `ALERT_WEBHOOK_URL` is set).
4. Click **Restore Normal** to verify recovery.
