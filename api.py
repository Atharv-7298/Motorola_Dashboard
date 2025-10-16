
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Experiment 8 Prediction API")

class InferenceRequest(BaseModel):
    data: list  # list of records (dicts) OR 2D arrays
    columns: list = None  # optional if data is list of dicts

def load_model():
    return joblib.load("models/model.pkl")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: InferenceRequest):
    pipe = load_model()
    if isinstance(req.data[0], dict):
        df = pd.DataFrame(req.data)
    else:
        df = pd.DataFrame(req.data, columns=req.columns)
    preds = pipe.predict(df)
    out = {"predictions": preds.tolist()}
    try:
        proba = pipe.predict_proba(df)
        out["probabilities"] = proba.tolist()
    except Exception:
        pass
    return out
