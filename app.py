import pandas as pd
import mlflow.sklearn
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Heart Disease MLOps API")
MODEL_URI = "models:/HeartDiseaseClassifier@Production"
model = None
metrics_counter = {"total_requests": 0, "predictions_served": 0}


class PatientInput(BaseModel):
    age: int = Field(..., ge=1, le=120)
    sex: int = Field(..., ge=0, le=1)
    cp: int = Field(..., ge=0, le=3)
    trestbps: float = Field(..., gt=0)
    chol: float = Field(..., gt=0)
    fbs: int = Field(..., ge=0, le=1)
    restecg: int = Field(..., ge=0, le=2)
    thalach: float = Field(..., gt=0)
    exang: int = Field(..., ge=0, le=1)
    oldpeak: float = Field(..., ge=0)
    slope: int = Field(..., ge=0, le=2)
    ca: int = Field(..., ge=0, le=4)
    thal: int = Field(..., ge=0, le=3)


@app.on_event("startup")
def load_prod_model():
    global model
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    model = mlflow.sklearn.load_model(MODEL_URI)


@app.get("/")
def root():
    metrics_counter["total_requests"] += 1
    return {"message": "Heart Disease Prediction Service Active"}


@app.get("/health")
def health():
    metrics_counter["total_requests"] += 1
    return {"status": "healthy", "model_loaded": model is not None}


@app.get("/model-info")
def model_info():
    metrics_counter["total_requests"] += 1
    return {"model_name": "HeartDiseaseClassifier", "alias": "Production", "algorithm": "LogisticRegression"}


@app.post("/predict")
def predict(payload: PatientInput):
    metrics_counter["total_requests"] += 1
    row = payload.model_dump()
    row["BP_Age_Ratio"] = row["trestbps"] / (row["age"] + 1e-5)
    row["Chol_Age_Ratio"] = row["chol"] / (row["age"] + 1e-5)
    df = pd.DataFrame([row])
    pred = int(model.predict(df)[0])
    prob = float(model.predict_proba(df)[0][1])
    metrics_counter["predictions_served"] += 1
    return {"prediction": pred, "disease_probability": round(prob, 4)}


@app.get("/metrics")
def get_metrics():
    return metrics_counter