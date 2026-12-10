
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="MetroGuard AI",
    description="Unsupervised Anomaly Detection for Railway Compressor Systems",
    version="1.0.0"
)

model_path = Path("models/best_isolation_forest.pkl")

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

saved_model = joblib.load(model_path)

model = saved_model["model"]
preprocessor = saved_model["preprocessor"]
best_params = saved_model["params"]


class SensorData(BaseModel):
    TP2: float
    TP3: float
    H1: float
    DV_pressure: float
    Reservoirs: float
    Oil_temperature: float
    Motor_current: float

    COMP: int = Field(ge=0, le=1)
    DV_eletric: int = Field(ge=0, le=1)
    Towers: int = Field(ge=0, le=1)
    MPG: int = Field(ge=0, le=1)
    LPS: int = Field(ge=0, le=1)
    Pressure_switch: int = Field(ge=0, le=1)
    Oil_level: int = Field(ge=0, le=1)

    pressure_diff: float
    temperature_change: float


@app.get("/")
def home():
    return {
        "message": "Welcome to MetroGuard AI API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict(sensor: SensorData):
    try:
        input_data = pd.DataFrame([sensor.model_dump()])

        processed_data = preprocessor.transform(input_data)

        prediction = model.predict(processed_data)[0]
        anomaly_score = model.score_samples(processed_data)[0]

        result = "Anomaly" if prediction == -1 else "Normal"

        return {
            "prediction": result,
            "is_anomaly": bool(prediction == -1),
            "anomaly_score": float(anomaly_score),
            "model": "Isolation Forest",
            "parameters": best_params
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
