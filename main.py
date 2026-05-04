# main.py
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List
import joblib
from pathlib import Path

MODEL_FILE = Path("models/iris_model.joblib")

class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., example=5.1)
    sepal_width: float = Field(..., example=3.5)
    petal_length: float = Field(..., example=1.4)
    petal_width: float = Field(..., example=0.2)

class PredictionResult(BaseModel):
    predicted_class: str
    predicted_class_index: int
    probabilities: List[float]

app = FastAPI(
    title="Iris Classifier API",
    description="A simple FastAPI service that serves an Iris classification model.",
    version="1.0.0",
)

model = None
target_names = None
feature_names = None

@app.on_event("startup")
def load_model():
    global model, target_names, feature_names
    if not MODEL_FILE.exists():
        raise RuntimeError(
            f"Model file not found at {MODEL_FILE}. "
            f"Run train_model.py first."
        )
    artifact = joblib.load(MODEL_FILE)
    model = artifact["model"]
    target_names = artifact["target_names"]
    feature_names = artifact["feature_names"]
    print("Model loaded successfully.")

@app.get("/")
def root():
    return {
        "message": "Welcome to the Iris ML API",
        "predict_endpoint": "/predict",
        "docs": "/docs",
    }

@app.post("/predict", response_model=PredictionResult)
def predict(features: IrisFeatures):
    if model is None:
        raise RuntimeError("Model is not loaded.")
    X = [[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]]
    proba = model.predict_proba(X)[0]
    class_index = int(proba.argmax())
    class_name = str(target_names[class_index])
    return PredictionResult(
        predicted_class=class_name,
        predicted_class_index=class_index,
        probabilities=proba.tolist(),
    )