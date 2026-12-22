import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from api import store
from api.schemas import MODEL_COLUMNS, Prediction, Reading

logger = logging.getLogger("api")

ROOT = Path(__file__).resolve().parents[1]
# Final calibrated pipeline and the operating threshold produced by the DVC pipeline.
DEFAULT_MODEL = ROOT / "models" / "final_model.joblib"
DEFAULT_THRESHOLD = ROOT / "reports" / "threshold.json"
# Prediction log. data/ is ignored by Git, so the database is never committed.
DEFAULT_DB = ROOT / "data" / "predictions.db"


# high at or above the threshold, medium from half the threshold, low below.
def risk_level(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "high"
    if probability >= threshold / 2:
        return "medium"
    return "low"


# Build the DataFrame the saved pipeline expects: one row per reading,
# with the exact training column names. No preprocessing is done here.
def to_frame(readings: list[Reading]) -> pd.DataFrame:
    rows = [{MODEL_COLUMNS[k]: v for k, v in r.model_dump().items()} for r in readings]
    return pd.DataFrame(rows, columns=list(MODEL_COLUMNS.values()))


# Score a list of readings. The batch endpoint (S4.5) will reuse this function.
def score_readings(app: FastAPI, readings: list[Reading]) -> list[Prediction]:
    probabilities = app.state.model.predict_proba(to_frame(readings))[:, 1]
    threshold = app.state.threshold
    results = []
    for p in probabilities:
        # Clip against tiny floating point errors, the schema requires [0, 1].
        p = min(max(float(p), 0.0), 1.0)
        results.append(
            Prediction(
                prediction_id=str(uuid.uuid4()),
                failure_probability=p,
                flagged=p >= threshold,
                risk_level=risk_level(p, threshold),
                threshold=threshold,
                model_version=app.state.model_version,
            )
        )
    return results


# Write the prediction log. A failure here must never break a prediction,
# so the error is logged and the response still goes out.
def record(app: FastAPI, readings, predictions, latency_ms: float) -> None:
    try:
        per_reading = latency_ms / len(readings)
        store.log_predictions(app.state.db_path, readings, predictions, per_reading)
    except Exception:
        logger.exception("could not write the prediction log")


def create_app(model_path=None, threshold_path=None, db_path=None) -> FastAPI:
    # Paths can come from arguments (tests) or environment variables (Docker, EC2).
    model_path = Path(model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL))
    threshold_path = Path(threshold_path or os.getenv("THRESHOLD_PATH", DEFAULT_THRESHOLD))
    db_path = Path(db_path or os.getenv("PREDICTION_DB", DEFAULT_DB))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once at startup. If loading fails, the API stays alive
        # but /ready answers 503, so the problem is visible and not hidden.
        app.state.model = None
        app.state.threshold = None
        app.state.model_version = os.getenv("MODEL_VERSION", "local")
        app.state.db_path = db_path
        try:
            store.init_db(db_path)
        except Exception:
            logger.exception("could not create the prediction log")
        try:
            app.state.model = joblib.load(model_path)
            config = json.loads(threshold_path.read_text())
            app.state.threshold = float(config["threshold"])
            logger.info("model loaded from %s", model_path)
        except Exception:
            app.state.model = None
            logger.exception("could not load the model or the threshold")
        yield

    app = FastAPI(
        title="Predictive maintenance API",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Liveness: no dependency, always 200 while the process runs.
    @app.get("/health")
    def health():
        return {"status": "ok"}

    # Readiness: 200 only when the model and the threshold are loaded.
    @app.get("/ready")
    def ready():
        if app.state.model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        return {
            "status": "ready",
            "model_version": app.state.model_version,
            "threshold": app.state.threshold,
        }

    # One reading in, one prediction out. Plain def: inference is CPU-bound.
    @app.post("/v1/predict", response_model=Prediction)
    def predict(reading: Reading):
        if app.state.model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        start = time.perf_counter()
        prediction = score_readings(app, [reading])[0]
        latency_ms = (time.perf_counter() - start) * 1000
        record(app, [reading], [prediction], latency_ms)
        return prediction

    return app


app = create_app()