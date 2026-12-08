import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "failure_predictor.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.json")

FEATURE_COLUMNS = [
    "temperature_c",
    "vibration_mms",
    "pressure_bar",
    "rpm",
    "power_kw",
    "acoustic_db"
]

def generate_historical_dataset(n_samples: int = 8000, random_state: int = 42) -> pd.DataFrame:
    """Generates realistic industrial equipment sensor data with 24h failure labels."""
    rng = np.random.default_rng(random_state)

    temperature = rng.normal(72.0, 8.5, n_samples)
    vibration = rng.gamma(shape=2.5, scale=1.1, size=n_samples)
    pressure = rng.normal(6.2, 0.7, n_samples)
    rpm = rng.normal(1480, 95, n_samples)
    power = 18.0 + 0.015 * rpm + 0.8 * vibration + rng.normal(0, 1.5, n_samples)
    acoustic = 68.0 + 2.4 * vibration + 0.05 * temperature + rng.normal(0, 2.0, n_samples)

    # Non-linear physical failure risk score within 24-hour window
    risk_score = (
        0.09 * np.maximum(0, temperature - 78)
        + 0.65 * np.maximum(0, vibration - 3.8)
        + 0.55 * np.maximum(0, 5.2 - pressure)
        + 0.45 * np.maximum(0, pressure - 7.4)
        + 0.006 * np.maximum(0, rpm - 1620)
        + 0.08 * np.maximum(0, acoustic - 82)
        + rng.normal(0, 0.35, n_samples)
    )

    failure_24h = (risk_score > 1.65).astype(int)

    df = pd.DataFrame({
        "temperature_c": temperature,
        "vibration_mms": vibration,
        "pressure_bar": pressure,
        "rpm": rpm,
        "power_kw": power,
        "acoustic_db": acoustic,
        "failure_24h": failure_24h
    })

    # Inject 3% missing sensor values to train a resilient imputation pipeline
    for col in FEATURE_COLUMNS:
        missing_mask = rng.random(n_samples) < 0.03
        df.loc[missing_mask, col] = np.nan

    return df

def train_and_save_model() -> dict:
    """Trains the Random Forest pipeline and saves artifact + performance metrics."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = generate_historical_dataset()

    X = df[FEATURE_COLUMNS]
    y = df["failure_24h"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    importances = pipeline.named_steps["classifier"].feature_importances_
    feature_importance = {
        feat: round(float(imp), 4)
        for feat, imp in sorted(zip(FEATURE_COLUMNS, importances), key=lambda x: x[1], reverse=True)
    }

    metrics = {
        "model_type": "RandomForestClassifier (Balanced, Median Imputation)",
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "feature_importance": feature_importance
    }

    joblib.dump(pipeline, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics

def load_or_train_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(METRICS_PATH):
        train_and_save_model()
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics
