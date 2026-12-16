"""FastAPI service for the ETA model, the cancellation model and the support assistant."""
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from enum import Enum

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from app import rag
from mlops.monitoring import monitor
from src.features import BAND_EDGES, BAND_LABELS, CATEGORICAL, NUMERIC, RAW_INPUTS

ETA_PATH, CANCEL_PATH = "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib"
THRESHOLD_PATH, LOG_PATH = "models/cancel_threshold.json", "logs/predictions.jsonl"
STATE = {}


class Weather(str, Enum):
    clear = "clear"
    rain = "rain"
    heavy_rain = "heavy_rain"


class City(str, Enum):
    bengaluru = "Bengaluru"
    mumbai = "Mumbai"
    delhi = "Delhi"
    hyderabad = "Hyderabad"
    pune = "Pune"


class Payment(str, Enum):
    upi = "upi"
    card = "card"
    cod = "cod"
    wallet = "wallet"


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")
    restaurant_id: int = Field(ge=1, le=240)
    order_ts: datetime
    city: City
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0, allow_inf_nan=False)
    distance_km: float = Field(gt=0, allow_inf_nan=False)
    rider_load: float = Field(ge=0, allow_inf_nan=False)
    weather: Weather
    payment_mode: Payment
    promo_used: int = Field(ge=0, le=1)

    def frame(self) -> pd.DataFrame:
        row = self.model_dump(mode="json")
        row["order_ts"] = self.order_ts.replace(tzinfo=None).isoformat()
        return pd.DataFrame([row])[RAW_INPUTS]


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=1000)


def _version(path: str) -> str:
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


@asynccontextmanager
async def lifespan(_: FastAPI):
    # joblib files can execute code: only load the models built by this repository
    STATE["eta"], STATE["cancel"] = joblib.load(ETA_PATH), joblib.load(CANCEL_PATH)
    STATE["threshold"] = json.load(open(THRESHOLD_PATH))["threshold"]
    STATE["eta_version"], STATE["cancel_version"] = _version(ETA_PATH), _version(CANCEL_PATH)
    STATE["eta_confidence"] = json.load(open("app/eta_confidence.json"))["by_band"]
    os.makedirs("logs", exist_ok=True)
    yield
    STATE.clear()


app = FastAPI(title="Order Intelligence API", lifespan=lifespan)


@app.middleware("http")
async def count_errors(request: Request, call_next):
    try:
        response = await call_next(request)
    except Exception:
        monitor.error()
        raise
    if response.status_code >= 400:
        monitor.error()
    return response


def log_prediction(endpoint, version, prediction, confidence, start, flagged=None):
    """One JSON line per prediction: no request body, no identifiers, no question text."""
    latency = (time.perf_counter() - start) * 1000
    monitor.record(latency, flagged)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "endpoint": endpoint,
            "model_version": version, "prediction": prediction, "confidence": confidence,
            "latency_ms": round(latency, 3)}
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(line) + "\n")


@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"name": type(STATE["eta"]["model"]).__name__, "version": STATE["eta_version"]},
                       "cancel_risk": {"name": type(STATE["cancel"]["model"]).__name__, "version": STATE["cancel_version"]}},
            "request_fields": RAW_INPUTS, "model_features": {"numeric": NUMERIC, "categorical": CATEGORICAL}}


@app.post("/predict/eta")
def predict_eta(order: Order):
    start = time.perf_counter()
    eta = float(STATE["eta"].predict(order.frame())[0])
    # confidence = share of validation orders in this distance band predicted within 10 minutes
    band = pd.cut([order.distance_km], BAND_EDGES, labels=BAND_LABELS)[0]
    log_prediction("/predict/eta", STATE["eta_version"], eta, STATE["eta_confidence"][band], start)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: Order):
    start = time.perf_counter()
    p = float(STATE["cancel"].predict_proba(order.frame())[0, 1])
    flag = int(p >= STATE["threshold"])
    log_prediction("/predict/cancel-risk", STATE["cancel_version"], flag, p if flag else 1 - p, start, flag)
    return {"cancel_probability": p, "flag": flag, "threshold": STATE["threshold"],
            "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support_ask(q: Question):
    start = time.perf_counter()
    result = rag.answer(q.question)
    log_prediction("/support/ask", "rag-" + rag.config()["retriever"],
                   {"refused": result["refused"], "sources": result["sources"]},
                   result["guardrails"]["top_similarity"] or 0.0, start)
    return result
