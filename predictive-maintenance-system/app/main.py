import os
import json
import asyncio
from datetime import datetime, timezone
from collections import deque
from typing import Dict

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.ml_pipeline import load_or_train_model, train_and_save_model, FEATURE_COLUMNS
from app.simulator import SensorStreamSimulator, MACHINES

app = FastAPI(
    title="Industrial Predictive Maintenance Platform",
    description="Real-time streaming telemetry, ML failure prediction, and automated alerting.",
    version="1.0.0"
)

app.mount("/static", StaticFiles(directory="app/static"), name="static")

model, model_metrics = load_or_train_model()
simulator = SensorStreamSimulator()

ALERT_THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.70"))
WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")
ALERT_COOLDOWN_SECONDS = 15

latest_state: Dict[str, dict] = {}
telemetry_history: Dict[str, deque] = {m["id"]: deque(maxlen=40) for m in MACHINES}
alerts_log: deque = deque(maxlen=50)
last_alert_time: Dict[str, float] = {}
total_events_processed = 0

class FaultRequest(BaseModel):
    machine_id: str = Field(..., example="TURBINE-01")
    duration_ticks: int = Field(default=12, ge=3, le=60)

class ThresholdUpdate(BaseModel):
    threshold: float = Field(..., ge=0.1, le=0.99)

def determine_root_cause(metrics: dict) -> str:
    reasons = []
    if metrics["temperature_c"] > 85:
        reasons.append(f"High Temp ({metrics['temperature_c']}°C)")
    if metrics["vibration_mms"] > 4.5:
        reasons.append(f"Excessive Vibration ({metrics['vibration_mms']} mm/s)")
    if metrics["pressure_bar"] < 5.0:
        reasons.append(f"Pressure Drop ({metrics['pressure_bar']} bar)")
    if metrics["rpm"] > 1650:
        reasons.append(f"Overspeed ({metrics['rpm']} RPM)")
    return ", ".join(reasons) if reasons else "Multi-sensor degradation pattern"

async def dispatch_webhook_alert(alert_payload: dict):
    """Sends non-blocking HTTP POST alert to external webhook if configured."""
    if not WEBHOOK_URL:
        return
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            await client.post(WEBHOOK_URL, json={
                "text": f"CRITICAL PREDICTIVE ALERT: {alert_payload['machine_id']} "
                        f"Failure Risk={alert_payload['failure_probability']*100:.1f}% | "
                        f"Cause: {alert_payload['root_cause']}",
                "details": alert_payload
            })
    except Exception as exc:
        print(f"[Webhook Warning] Failed to deliver webhook: {exc}")

async def process_sensor_cycle():
    global total_events_processed
    now_ts = datetime.now(timezone.utc).timestamp()

    for machine in MACHINES:
        reading = simulator.next_reading(machine)
        features_df = pd.DataFrame([reading["metrics"]])[FEATURE_COLUMNS]
        prob = float(model.predict_proba(features_df)[0][1])
        prob_rounded = round(prob, 4)

        status = "CRITICAL" if prob >= ALERT_THRESHOLD else ("WARNING" if prob >= 0.45 else "HEALTHY")
        root_cause = determine_root_cause(reading["metrics"]) if prob >= 0.45 else "Nominal operating parameters"

        enriched = {
            **reading,
            "prediction": {
                "failure_probability": prob_rounded,
                "risk_percentage": round(prob * 100, 1),
                "status": status,
                "threshold": ALERT_THRESHOLD,
                "root_cause": root_cause,
                "estimated_savings_usd": 100000 if status == "CRITICAL" else 0
            }
        }

        m_id = machine["id"]
        latest_state[m_id] = enriched
        telemetry_history[m_id].append({
            "timestamp": reading["timestamp"],
            "failure_probability": prob_rounded,
            "temperature_c": reading["metrics"]["temperature_c"],
            "vibration_mms": reading["metrics"]["vibration_mms"],
            "pressure_bar": reading["metrics"]["pressure_bar"],
            "rpm": reading["metrics"]["rpm"],
        })
        total_events_processed += 1

        if prob >= ALERT_THRESHOLD:
            last_fired = last_alert_time.get(m_id, 0)
            if (now_ts - last_fired) >= ALERT_COOLDOWN_SECONDS:
                last_alert_time[m_id] = now_ts
                alert_item = {
                    "alert_id": f"ALT-{total_events_processed}",
                    "timestamp": reading["timestamp"],
                    "machine_id": m_id,
                    "machine_name": machine["name"],
                    "severity": "CRITICAL",
                    "failure_probability": prob_rounded,
                    "root_cause": root_cause,
                    "action_recommended": "Dispatch maintenance engineer & inspect bearings/cooling loop immediately.",
                    "delivery_channels": ["Dashboard Real-Time Feed", "System Log"] + (["Webhook"] if WEBHOOK_URL else [])
                }
                alerts_log.appendleft(alert_item)
                print(f"[ALERT TRIGGERED] {json.dumps(alert_item)}")
                asyncio.create_task(dispatch_webhook_alert(alert_item))

async def stream_worker():
    while True:
        await process_sensor_cycle()
        await asyncio.sleep(1.5)

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(stream_worker())

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    with open("app/static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "events_processed": total_events_processed,
        "active_machines": len(MACHINES),
        "alert_threshold": ALERT_THRESHOLD,
        "webhook_configured": bool(WEBHOOK_URL)
    }

@app.get("/api/snapshot")
async def get_snapshot():
    return {
        "machines": latest_state,
        "history": {k: list(v) for k, v in telemetry_history.items()},
        "alerts": list(alerts_log),
        "model_metrics": model_metrics,
        "stats": {
            "events_processed": total_events_processed,
            "alert_threshold": ALERT_THRESHOLD
        }
    }

@app.get("/api/stream")
async def sse_stream():
    async def event_generator():
        while True:
            payload = {
                "machines": latest_state,
                "alerts": list(alerts_log)[:10],
                "events_processed": total_events_processed,
                "alert_threshold": ALERT_THRESHOLD
            }
            yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(1.5)

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.post("/api/simulate/fault")
async def inject_fault(req: FaultRequest):
    valid_ids = [m["id"] for m in MACHINES]
    if req.machine_id not in valid_ids:
        raise HTTPException(status_code=404, detail=f"Unknown machine_id. Choose from {valid_ids}")
    simulator.trigger_fault_simulation(req.machine_id, req.duration_ticks)
    return {"message": f"Fault degradation injected on {req.machine_id} for {req.duration_ticks} cycles."}

@app.post("/api/simulate/reset")
async def reset_simulation():
    simulator.reset_fault_simulation()
    return {"message": "All machines restored to nominal operating parameters."}

@app.post("/api/config/threshold")
async def update_threshold(req: ThresholdUpdate):
    global ALERT_THRESHOLD
    ALERT_THRESHOLD = req.threshold
    return {"message": "Alert threshold updated.", "alert_threshold": ALERT_THRESHOLD}

@app.post("/api/model/retrain")
async def retrain_model():
    global model, model_metrics
    model_metrics = train_and_save_model()
    model, _ = load_or_train_model()
    return {"message": "Model retrained successfully.", "metrics": model_metrics}
