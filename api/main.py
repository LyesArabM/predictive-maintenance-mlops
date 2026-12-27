import json
import logging
import os
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from scalar_fastapi import add_scalar_reference

from api import metrics, monitoring, store
from api.schemas import (
    MODEL_COLUMNS,
    BatchRequest,
    BatchResponse,
    Feedback,
    FeedbackResult,
    ModelInfo,
    Prediction,
    Reading,
)

logger = logging.getLogger("api")

ROOT = Path(__file__).resolve().parents[1]
# Final calibrated pipeline and the operating threshold produced by the DVC pipeline.
DEFAULT_MODEL = ROOT / "models" / "final_model.joblib"
DEFAULT_THRESHOLD = ROOT / "reports" / "threshold.json"
# Prediction log. data/ is ignored by Git, so the database is never committed.
DEFAULT_DB = ROOT / "data" / "predictions.db"
# Cross-validation scores written by the training stage.
DEFAULT_METRICS = ROOT / "reports" / "metrics.json"
# Numeric-only reference sample for online KS drift detection.
DEFAULT_REFERENCE = ROOT / "reports" / "reference_sample.csv"
DRIFT_WINDOW = int(os.getenv("DRIFT_WINDOW", "200"))
DRIFT_MIN_SAMPLES = int(os.getenv("DRIFT_MIN_SAMPLES", "50"))
DRIFT_CHECK_EVERY = int(os.getenv("DRIFT_CHECK_EVERY", "10"))
RECALL_WINDOW = int(os.getenv("RECALL_WINDOW", "200"))

API_DESCRIPTION = """
Predictive-maintenance inference API. This OpenAPI description is the contract
rendered by Scalar at `/docs`.

## Reading

Each reading has six raw inputs: `type` (`L`, `M`, or `H`), `air_temperature_k`
(290–310 K), `process_temperature_k` (300–320 K), `rotational_speed_rpm`
(1000–3000 rpm), `torque_nm` (0–100 Nm), and `tool_wear_min` (0–300 minutes).
Temperature difference, power, and strain are derived inside the saved model
pipeline and must not be sent by clients.

## Prediction

`failure_probability` is between 0 and 1. `flagged` is true at or above the
loaded threshold. `risk_level` is `high` at or above the threshold, `medium`
from half the threshold to below it, and `low` below half the threshold.

## Batch prediction

Send `{"readings": [...]}` with 1 to 100 valid readings. Predictions are
returned in the same order, with a unique ID per reading; each is logged
separately. Empty batches, oversized batches, and invalid readings return 422.

## Model information

`/v1/model/info` reports the loaded model version and alias, threshold,
calibration, and training-only cross-validation metrics when available. The
current threshold of 0.21 reflects assumptions of cost ratio 10 and recall
target 0.80; those are not measured operational requirements.
`MODEL_VERSION` and `MODEL_ALIAS` default to `local`.

## Feedback

Send `{"prediction_id": "...", "label": 0}` or a label of 1 for an existing
prediction. Label 1 means the machine failed; label 0 means it did not fail.
Unknown prediction IDs return 404.

The API has no authentication and is intended for local development.
"""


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
        level = risk_level(p, threshold)
        metrics.PREDICTIONS_TOTAL.labels(risk_level=level).inc()
        metrics.PREDICTION_PROBABILITY.observe(p)
        results.append(
            Prediction(
                prediction_id=str(uuid.uuid4()),
                failure_probability=p,
                flagged=p >= threshold,
                risk_level=level,
                threshold=threshold,
                model_version=app.state.model_version,
            )
        )
    return results


def refresh_recall_gauge(app: FastAPI) -> None:
    try:
        stats = monitoring.compute_rolling_recall(app.state.db_path, window=RECALL_WINDOW)
        if stats["recall"] is not None:
            metrics.ROLLING_RECALL.set(stats["recall"])
    except Exception:
        logger.exception("could not refresh rolling_recall gauge")


def refresh_drift_gauge(app: FastAPI) -> None:
    if app.state.reference is None:
        return
    try:
        recent = monitoring.load_recent_matrix(app.state.db_path, window=DRIFT_WINDOW)
        if len(recent) < DRIFT_MIN_SAMPLES:
            metrics.DRIFT_DETECTED.set(0)
            return
        result = monitoring.compute_ks_drift(
            app.state.reference, recent, app.state.reference_features
        )
        metrics.DRIFT_DETECTED.set(result["is_drift"])
    except Exception:
        logger.exception("could not refresh drift_detected gauge")


# Write the prediction log. A failure here must never break a prediction,
# so the error is logged and the response still goes out.
def record(app: FastAPI, readings, predictions, latency_ms: float) -> None:
    try:
        per_reading = latency_ms / len(readings)
        store.log_predictions(app.state.db_path, readings, predictions, per_reading)
        app.state.predictions_since_drift_check += len(readings)
        if app.state.predictions_since_drift_check >= DRIFT_CHECK_EVERY:
            app.state.predictions_since_drift_check = 0
            refresh_drift_gauge(app)
    except Exception:
        logger.exception("could not write the prediction log")


def create_app(
    model_path=None,
    threshold_path=None,
    db_path=None,
    metrics_path=None,
    reference_path=None,
) -> FastAPI:
    # Paths can come from arguments (tests) or environment variables (Docker, EC2).
    model_path = Path(model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL))
    threshold_path = Path(threshold_path or os.getenv("THRESHOLD_PATH", DEFAULT_THRESHOLD))
    db_path = Path(db_path or os.getenv("PREDICTION_DB", DEFAULT_DB))
    metrics_path = Path(metrics_path or os.getenv("METRICS_PATH", DEFAULT_METRICS))
    reference_path = Path(reference_path or os.getenv("REFERENCE_PATH", DEFAULT_REFERENCE))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once at startup. If loading fails, the API stays alive
        # but /ready answers 503, so the problem is visible and not hidden.
        app.state.model = None
        app.state.threshold = None
        app.state.model_version = os.getenv("MODEL_VERSION", "local")
        # Version and alias are set at deploy time; the API holds no MLflow connection.
        app.state.model_alias = os.getenv("MODEL_ALIAS", "local")
        app.state.threshold_config = {}
        app.state.metrics = None
        app.state.db_path = db_path
        app.state.reference = None
        app.state.reference_features = []
        app.state.predictions_since_drift_check = 0
        try:
            store.init_db(db_path)
        except Exception:
            logger.exception("could not create the prediction log")
        try:
            ref, ref_cols = monitoring.load_reference_matrix(reference_path)
            app.state.reference = ref
            app.state.reference_features = ref_cols
            logger.info("reference sample loaded from %s (%d rows)", reference_path, len(ref))
        except Exception as exc:
            logger.warning("drift reference sample not available at %s: %s", reference_path, exc)
        refresh_recall_gauge(app)
        refresh_drift_gauge(app)
        try:
            app.state.model = joblib.load(model_path)
            config = json.loads(threshold_path.read_text())
            app.state.threshold = float(config["threshold"])
            app.state.threshold_config = config
            logger.info("model loaded from %s", model_path)
        except Exception:
            app.state.model = None
            logger.exception("could not load the model or the threshold")
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            logger.warning("training metrics not available at %s: %s", metrics_path, exc)
        else:
            if isinstance(metrics, dict):
                app.state.metrics = metrics
            else:
                logger.warning("training metrics at %s are not a JSON object", metrics_path)
        yield

    app = FastAPI(
        title="Predictive maintenance API",
        version="0.1.0",
        description=API_DESCRIPTION,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_tags=[
            {"name": "System", "description": "Liveness and readiness checks."},
            {"name": "Predictions", "description": "Single and batch model inference."},
            {"name": "Model", "description": "Metadata for the model currently served."},
            {"name": "Feedback", "description": "Observed outcomes for logged predictions."},
        ],
    )

    @app.middleware("http")
    async def record_http_metrics(request: Request, call_next):
        if request.url.path == "/metrics":
            return await call_next(request)
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = route.path if route is not None else "unmatched"
            duration = time.perf_counter() - start
            metrics.REQUESTS_TOTAL.labels(
                method=request.method,
                path=path,
                status=str(status_code),
            ).inc()
            metrics.REQUEST_LATENCY_SECONDS.labels(
                method=request.method,
                path=path,
            ).observe(duration)

    # Prometheus scrape endpoint. Never expose this port/path publicly in EC2 SG.
    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # Liveness: no dependency, always 200 while the process runs.
    @app.get(
        "/health",
        tags=["System"],
        summary="Check that the API process is alive",
        description="Returns 200 while the process is running; does not depend on model files.",
    )
    def health():
        return {"status": "ok"}

    # Readiness: 200 only when the model and the threshold are loaded.
    @app.get(
        "/ready",
        tags=["System"],
        summary="Check model readiness",
        description="Returns the loaded model version and threshold, or 503 if the model is unavailable.",
        responses={503: {"description": "Model or threshold is unavailable"}},
    )
    def ready():
        if app.state.model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        return {
            "status": "ready",
            "model_version": app.state.model_version,
            "threshold": app.state.threshold,
        }

    # One reading in, one prediction out. Plain def: inference is CPU-bound.
    @app.post(
        "/v1/predict",
        response_model=Prediction,
        tags=["Predictions"],
        summary="Predict failure risk for one reading",
        description="Validates one reading, scores it, and logs the prediction.",
        responses={503: {"description": "Model is unavailable"}},
    )
    def predict(reading: Reading):
        if app.state.model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        start = time.perf_counter()
        prediction = score_readings(app, [reading])[0]
        latency_ms = (time.perf_counter() - start) * 1000
        record(app, [reading], [prediction], latency_ms)
        return prediction

    # A list of readings in, one prediction per reading out. The size cap is in the schema.
    @app.post(
        "/v1/predict/batch",
        response_model=BatchResponse,
        tags=["Predictions"],
        summary="Predict failure risk for a batch",
        description=(
            "Accepts 1 to 100 readings and returns one prediction per reading in request order. "
            "Each prediction is logged separately."
        ),
        responses={503: {"description": "Model is unavailable"}},
    )
    def predict_batch(request: BatchRequest):
        if app.state.model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        start = time.perf_counter()
        predictions = score_readings(app, request.readings)
        latency_ms = (time.perf_counter() - start) * 1000
        record(app, request.readings, predictions, latency_ms)
        return BatchResponse(predictions=predictions)

    # What is being served: version, alias, threshold and the assumptions behind it.
    @app.get(
        "/v1/model/info",
        response_model=ModelInfo,
        tags=["Model"],
        summary="Describe the model currently served",
        description=(
            "Returns model version and alias, threshold assumptions, calibration, "
            "and training-only cross-validation metrics when available."
        ),
        responses={503: {"description": "Model is unavailable"}},
    )
    def model_info():
        if app.state.model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        config = app.state.threshold_config
        return ModelInfo(
            model_version=app.state.model_version,
            alias=app.state.model_alias,
            threshold=app.state.threshold,
            cost_ratio=config.get("cost_ratio"),
            recall_target=config.get("recall_target"),
            calibration=config.get("calibration"),
            training_metrics=app.state.metrics,
        )

    # Attach the observed outcome to an earlier prediction for outcome monitoring.
    @app.post(
        "/v1/feedback",
        response_model=FeedbackResult,
        tags=["Feedback"],
        summary="Attach an observed outcome to a prediction",
        description=(
            "Submit label 1 if the machine failed, or 0 if it did not. The prediction ID "
            "must refer to an existing logged prediction."
        ),
        responses={
            404: {"description": "Prediction ID is unknown"},
            503: {"description": "Prediction log is unavailable"},
        },
    )
    def feedback(item: Feedback):
        try:
            found = store.set_label(app.state.db_path, item.prediction_id, item.label)
        except sqlite3.Error:
            logger.exception("could not write the feedback")
            raise HTTPException(status_code=503, detail="prediction log unavailable") from None
        if not found:
            raise HTTPException(status_code=404, detail="unknown prediction_id")
        refresh_recall_gauge(app)
        return FeedbackResult(prediction_id=item.prediction_id, label=item.label)

    add_scalar_reference(app, route="/docs")
    return app


app = create_app()