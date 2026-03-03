import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

MODEL_PATH = "artifacts/model.joblib"

app = FastAPI(title="Diabetes Classic ML Service", version="1.0.0")

try:
    model = joblib.load(MODEL_PATH)  # pipeline saved from train script
except Exception as e:
    raise RuntimeError(f"Failed to load model from {MODEL_PATH}: {e}")

REQUIRED_FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

@app.get("/healthz")
def healthz():
    return {"status": "ok"}

@app.post("/predict")
def predict(payload: dict):
    missing = [c for c in REQUIRED_FEATURES if c not in payload]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing fields: {missing}")

    df = pd.DataFrame([{k: payload[k] for k in REQUIRED_FEATURES}])
    pred = model.predict(df)
    proba = model.predict_proba(df)[:, 1] if hasattr(model, "predict_proba") else None

    return {
        "prediction": int(pred[0]),
        "probability": None if proba is None else float(proba[0]),
    }
