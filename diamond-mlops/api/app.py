"""Load once at lifespan startup; an unloaded service stays unready."""

import logging
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException
from prometheus_client import CollectorRegistry
from prometheus_fastapi_instrumentator import Instrumentator

from diamond.feedback import LiveErrorCollector
from diamond.prediction_log import connect, database_path, record_predictions
from diamond.serving import load_model

from .schema import Diamond, Health, Liveness, ModelInfo, Prediction

logger = logging.getLogger(__name__)


def load_into(app: FastAPI, loader=load_model) -> None:
    """Load once. A failed load leaves the app running and unready."""
    app.state.model = None
    try:
        app.state.model = loader()
    except Exception:
        # Keep health and docs reachable. Never claim readiness with no model.
        logger.exception("Model load failed; provision a champion or trusted bundle and restart")


def instrument_app(app: FastAPI, prediction_db: Path | None = None) -> None:
    """One registry per app avoids duplicate collectors in tests and Lambda adapters."""
    registry = CollectorRegistry()
    registry.register(LiveErrorCollector(prediction_db or database_path()))
    Instrumentator(
        registry=registry,
        should_group_status_codes=False,
        excluded_handlers=["/metrics"],
    ).instrument(app).expose(app)


def create_app(loader=load_model, prediction_db: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        load_into(app, loader)
        try:
            # Enable WAL and create the table once; concurrent first writers can lock each other.
            connect(log_path).close()
        except (OSError, sqlite3.Error):
            # Stay up, as for a failed model load. Each prediction then fails its own write.
            logger.exception("Prediction log setup failed at %s", log_path)
        yield
        app.state.model = None

    app = FastAPI(title="Diamond price API", version="0.8.0", lifespan=lifespan)

    log_path = prediction_db if prediction_db is not None else database_path()
    instrument_app(app, log_path)

    def predict_and_log(records):
        outputs = ready_model().predict(records)
        record_predictions(log_path, records, outputs)
        return outputs

    def ready_model():
        model = getattr(app.state, "model", None)
        if model is None:
            raise HTTPException(status_code=503, detail="Model is not ready")
        return model

    @app.get("/live", response_model=Liveness)
    def live():
        # Stage 8 liveness: the process answers, nothing more. A pod whose model failed
        # to load stays running and unready for inspection; restarting it would not
        # provision a model. Readiness is /health.
        return {"status": "alive"}

    @app.get("/health", response_model=Health)
    def health():
        return {"status": "ready", "model_version": ready_model().model_version}

    @app.get("/model-info", response_model=ModelInfo)
    def model_info():
        return ready_model().info()

    @app.post("/predict", response_model=Prediction)
    def predict(record: Diamond):
        return predict_and_log([record.model_dump()])[0]

    @app.post("/predict/batch", response_model=list[Prediction])
    def predict_batch(records: Annotated[list[Diamond], Body(min_length=1, max_length=1000)]):
        return predict_and_log([record.model_dump() for record in records])

    return app


app = create_app()
