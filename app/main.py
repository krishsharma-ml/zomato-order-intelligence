import hashlib
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import json
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from guardrails.input_guard import check_input
from guardrails.output_guard import guard_output
from mlops.monitoring import METRICS, log_prediction
from src.features import CATEGORICAL, NUMERIC

ROOT = Path(__file__).resolve().parent.parent
REFUSAL = "I don't have information about that. Please contact support."
STATE = {}


def _version(path):
    p = ROOT / path
    return f"{p.stem}-{hashlib.sha256(p.read_bytes()).hexdigest()[:8]}"


@asynccontextmanager
async def lifespan(app):
    """Models are loaded once at start-up. Never load a model file from an untrusted source."""
    STATE["eta"] = joblib.load(ROOT / "models/eta_pipeline.joblib")
    STATE["cancel"] = joblib.load(ROOT / "models/cancel_pipeline.joblib")
    STATE["threshold"] = json.load(open(ROOT / "models/cancel_threshold.json"))["threshold"]
    STATE["eta_version"] = _version("models/eta_pipeline.joblib")
    STATE["cancel_version"] = _version("models/cancel_pipeline.joblib")
    yield
    STATE.clear()


app = FastAPI(title="Zomato Order Intelligence API", lifespan=lifespan)


class OrderRequest(BaseModel):
    restaurant_id: int = Field(ge=1, le=240)
    order_ts: str
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0, le=100000)
    distance_km: float = Field(gt=0, le=100)
    rider_load: int = Field(ge=0, le=20)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def _ts(cls, v):
        try:
            datetime.fromisoformat(v)
        except ValueError:
            raise ValueError("order_ts must look like 2026-03-04 19:15")
        return v


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def _frame(req):
    return pd.DataFrame([req.model_dump()])


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"name": "Lasso (alpha 0.01) pipeline", "version": STATE["eta_version"]},
                       "cancel_risk": {"name": "Logistic regression pipeline", "version": STATE["cancel_version"],
                                       "threshold": STATE["threshold"]},
                       "support_assistant": {"name": "Qwen2.5-0.5B-Instruct with hybrid + cross-encoder retrieval"}},
            "request_fields": list(OrderRequest.model_fields),
            "model_features": {"numeric": NUMERIC, "categorical": CATEGORICAL},
            "note": "prep_time_min is not a model feature (known only after cooking); rider_load is."}


@app.get("/metrics")
def metrics():
    return METRICS.snapshot()


@app.post("/predict/eta")
def predict_eta(req: OrderRequest):
    t0 = time.perf_counter()
    try:
        eta = float(STATE["eta"].predict(_frame(req))[0])
    except Exception:
        METRICS.record(0, error=True)
        raise HTTPException(status_code=500, detail="prediction failed")
    ms = (time.perf_counter() - t0) * 1000
    METRICS.record(ms)
    log_prediction("/predict/eta", STATE["eta_version"], round(eta, 2), None, ms)   # a regression has no probability: confidence is null
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderRequest):
    t0 = time.perf_counter()
    try:
        p = float(STATE["cancel"].predict_proba(_frame(req))[0, 1])
    except Exception:
        METRICS.record(0, error=True)
        raise HTTPException(status_code=500, detail="prediction failed")
    flag = int(p >= STATE["threshold"])
    ms = (time.perf_counter() - t0) * 1000
    METRICS.record(ms, flagged=flag)
    log_prediction("/predict/cancel-risk", STATE["cancel_version"], flag, round(max(p, 1 - p), 4), ms)
    return {"cancel_probability": p, "flag": flag, "threshold": STATE["threshold"],
            "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support_ask(req: AskRequest):
    t0 = time.perf_counter()
    g = check_input(req.question)                                   # input guard first
    if g["decision"] != "allow":
        ms = (time.perf_counter() - t0) * 1000
        METRICS.record(ms)
        log_prediction("/support/ask", "assistant-v1", "refused:" + g["decision"], None, ms)
        return {"answer": g["message"], "refused": True, "sources": [],
                "guardrails": {"input": g["decision"], "reason": g["reason"], "similarity_guard": "not reached",
                               "output_changed": False}}
    try:
        from src.assistant import answer                            # lazy: heavy imports only when needed
        r = answer(req.question)
    except Exception:                                                # e.g. no chroma store inside the container
        r = {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": 0.0}
    safe = guard_output(r["answer"])                                # output guard last
    ms = (time.perf_counter() - t0) * 1000
    METRICS.record(ms)
    log_prediction("/support/ask", "assistant-v1", "refused" if r["refused"] else "answered",
                   round(float(r.get("top_similarity", 0.0)), 4), ms)
    return {"answer": safe, "refused": bool(r["refused"]), "sources": r["sources"],
            "guardrails": {"input": "allow", "reason": "ok",
                           "similarity_guard": "refused" if r["refused"] else "passed",
                           "output_changed": safe != r["answer"]}}