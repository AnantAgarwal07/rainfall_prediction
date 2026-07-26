"""
app.py — Flask backend for Precipitation Prediction Website
============================================================
Serves the frontend and provides a /predict API endpoint
that uses the trained model to predict total precipitation.

Start:
    cd "d:/agentic ai/flood_prediction/website"
    python app.py
"""

from __future__ import annotations

import json
import pickle
import os
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

# ── Flask App ─────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="static", template_folder="templates")

# ── Load model and metadata on startup ────────────────────────────────────────
model = None
scaler = None
meta = None
FEATURES = ["u10", "v10", "hcc", "lcc", "lsrr_mean"]


def load_model():
    """Load the trained model, scaler, and metadata."""
    global model, scaler, meta

    meta_path = MODELS_DIR / "model_meta.json"
    if not meta_path.exists():
        print("[WARNING] model_meta.json not found. Run merge_and_train.py first.")
        return

    with open(meta_path) as f:
        meta = json.load(f)

    # Load scaler
    scaler_path = MODELS_DIR / "scaler.pkl"
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    # Load the best model
    best = meta.get("best_model", "xgboost")
    if best == "xgboost":
        import xgboost as xgb
        model_path = MODELS_DIR / "xgb_regressor.json"
        model = xgb.Booster()
        model.load_model(str(model_path))
        print(f"[MODEL] Loaded XGBoost regressor from {model_path.name}")
    else:
        model_path = MODELS_DIR / "rf_regressor.pkl"
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        print(f"[MODEL] Loaded Random Forest regressor from {model_path.name}")

    print(f"[MODEL] Best model: {best}")
    print(f"[MODEL] R² = {meta['results'][best]['r2']}")


# ── Precipitation risk classification (IMD thresholds) ────────────────────────

RISK_LEVELS = [
    {
        "category": "No/Light Rain",
        "max_mm": 2.5,
        "severity": "safe",
        "color": "#4ade80",
        "icon": "☀️",
        "precautions": [
            "Normal conditions — no special precautions needed.",
            "Stay hydrated and carry an umbrella just in case.",
            "Good day for outdoor activities.",
        ],
    },
    {
        "category": "Moderate Rain",
        "max_mm": 15.0,
        "severity": "low",
        "color": "#60a5fa",
        "icon": "🌦️",
        "precautions": [
            "Carry a waterproof jacket or umbrella when going outdoors.",
            "Drive carefully — roads may become slippery.",
            "Secure loose outdoor items such as garden furniture.",
            "Check weather updates regularly.",
        ],
    },
    {
        "category": "Heavy Rain",
        "max_mm": 65.0,
        "severity": "moderate",
        "color": "#f59e0b",
        "icon": "🌧️",
        "precautions": [
            "Avoid unnecessary travel, especially on waterlogged roads.",
            "Stay away from rivers, streams, and drainage channels.",
            "Move vehicles to higher ground if parked in low-lying areas.",
            "Ensure proper drainage around your home — clear gutters and drains.",
            "Keep emergency supplies ready (flashlight, batteries, water, food).",
            "Charge all electronic devices fully.",
        ],
    },
    {
        "category": "Very Heavy Rain",
        "max_mm": 115.0,
        "severity": "high",
        "color": "#ef4444",
        "icon": "⛈️",
        "precautions": [
            "AVOID all travel unless absolutely necessary.",
            "Do NOT attempt to cross flooded roads or bridges.",
            "Move to higher floors if in a flood-prone area.",
            "Disconnect electrical appliances in areas at risk of flooding.",
            "Keep important documents in waterproof bags.",
            "Follow official evacuation orders immediately.",
            "Store enough drinking water (at least 3 days supply).",
            "Keep emergency contacts readily available.",
        ],
    },
    {
        "category": "Extremely Heavy Rain",
        "max_mm": float("inf"),
        "severity": "extreme",
        "color": "#dc2626",
        "icon": "🌊",
        "precautions": [
            "EXTREME DANGER — Life-threatening conditions expected.",
            "EVACUATE immediately if in low-lying or flood-prone areas.",
            "Move to the highest point available in your building.",
            "Do NOT enter floodwater — even shallow water can be deadly.",
            "Call emergency services if stranded: dial 112 (India).",
            "Avoid contact with floodwater — it may carry sewage and debris.",
            "Do NOT use electrical equipment in flooded areas.",
            "After flooding: do not consume tap water until declared safe.",
            "Watch for landslides in hilly terrain.",
            "Stay tuned to official disaster management broadcasts.",
        ],
    },
]


def classify_precipitation(mm: float) -> dict:
    """Classify precipitation amount into risk level."""
    for level in RISK_LEVELS:
        if mm <= level["max_mm"]:
            return {
                "category": level["category"],
                "severity": level["severity"],
                "color": level["color"],
                "icon": level["icon"],
                "precautions": level["precautions"],
            }
    return RISK_LEVELS[-1]  # fallback to extreme


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Predict precipitation from input parameters."""
    if model is None or scaler is None:
        return jsonify({"error": "Model not loaded. Run merge_and_train.py first."}), 500

    try:
        data = request.get_json()

        # Extract features in correct order
        values = []
        for feat in FEATURES:
            if feat not in data:
                return jsonify({"error": f"Missing feature: {feat}"}), 400
            values.append(float(data[feat]))

        # Scale and predict
        X = np.array([values], dtype=np.float32)
        X_scaled = scaler.transform(X)

        best = meta.get("best_model", "xgboost")
        if best == "xgboost":
            import xgboost as xgb
            dmatrix = xgb.DMatrix(X_scaled, feature_names=FEATURES)
            prediction = float(model.predict(dmatrix)[0])
        else:
            prediction = float(model.predict(X_scaled)[0])

        # Clamp negative predictions to 0
        prediction = max(0.0, prediction)

        # Classify risk
        risk = classify_precipitation(prediction)

        return jsonify({
            "precipitation_mm": round(prediction, 3),
            "risk": risk,
            "input": data,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/model-info", methods=["GET"])
def model_info():
    """Return model metadata and training metrics."""
    if meta is None:
        return jsonify({"error": "Model metadata not found."}), 500

    return jsonify(meta)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    load_model()
    print("\n  Starting Flask server at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
