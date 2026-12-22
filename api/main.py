import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException

logger = logging.getLogger("api")

ROOT = Path(__file__).resolve().parents[1]
# Final calibrated pipeline and the operating threshold produced by the DVC pipeline.
DEFAULT_MODEL = ROOT / "models" / "final_model.joblib"
DEFAULT_THRESHOLD = ROOT / "reports" / "threshold.json"


def create_app(model_path=None, threshold_path=None) -> FastAPI:
    # Paths can come from arguments (tests) or environment variables (Docker, EC2).
    model_path = Path(model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL))
    threshold_path = Path(threshold_path or os.getenv("THRESHOLD_PATH", DEFAULT_THRESHOLD))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once at startup. If loading fails, the API stays alive
        # but /ready answers 503, so the problem is visible and not hidden.
        app.state.model = None
        app.state.threshold = None
        app.state.model_version = os.getenv("MODEL_VERSION", "local")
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

    return app


app = create_app()