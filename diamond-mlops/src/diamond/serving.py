"""Load one immutable model version for the lifetime of a serving process."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from .config import CHAMPION_ALIAS, MLFLOW_TRACKING_URI, REGISTERED_MODEL


class ModelIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(min_length=1)
    model_version: str = Field(pattern=r"^[1-9][0-9]*$")
    alias: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


@dataclass(frozen=True)
class LoadedModel:
    pipeline: object
    model_name: str
    model_version: str
    alias: str
    run_id: str
    source: str

    def info(self) -> dict:
        return {
            key: getattr(self, key)
            for key in ("model_name", "model_version", "alias", "run_id", "source")
        }

    def predict(self, records: list[dict]) -> list[dict]:
        """One vectorized call; each result keeps its own ID and the loaded version."""
        values = self.pipeline.predict(pd.DataFrame(records))
        if len(values) != len(records):
            raise ValueError("Model returned the wrong number of predictions")
        return [
            {
                "prediction_id": str(uuid4()),
                "model_version": self.model_version,
                "prediction": float(value),
            }
            for value in values
        ]


def load_registry() -> LoadedModel:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    version = mlflow.MlflowClient().get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS)
    # Resolve the alias once. Loading by alias again could race with promotion.
    pipeline = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}/{version.version}")
    return LoadedModel(
        pipeline, REGISTERED_MODEL, str(version.version), CHAMPION_ALIAS, version.run_id, "registry"
    )


def load_bundle(directory: Path) -> LoadedModel:
    identity = ModelIdentity.model_validate_json((directory / "model.json").read_text())
    artifact = directory / "model.joblib"
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != identity.sha256:
        raise ValueError("Local model checksum does not match its identity")
    if identity.model_name != REGISTERED_MODEL or identity.alias != CHAMPION_ALIAS:
        raise ValueError("Local model is not a diamond champion export")
    # Only load trusted exports. A checksum detects damage, not a hostile publisher.
    pipeline = joblib.load(artifact)
    return LoadedModel(
        pipeline,
        identity.model_name,
        identity.model_version,
        identity.alias,
        identity.run_id,
        "local",
    )


def load_model() -> LoadedModel:
    """An explicit bundle selects offline mode; otherwise require the registry."""
    bundle = os.environ.get("DIAMOND_MODEL_BUNDLE")
    model = load_bundle(Path(bundle)) if bundle else load_registry()
    probe = {
        "carat": 0.23,
        "cut": "Ideal",
        "color": "E",
        "clarity": "SI2",
        "depth": 61.5,
        "table": 55.0,
        "x": 3.95,
        "y": 3.98,
        "z": 2.43,
    }
    if not math.isfinite(model.predict([probe])[0]["prediction"]):
        raise ValueError("Loaded model failed its readiness prediction")
    return model


def export_bundle(directory: Path) -> LoadedModel:
    """Export the resolved champion and its identity into a new directory."""
    model = load_registry()
    directory.mkdir(parents=True, exist_ok=False)
    artifact = directory / "model.joblib"
    joblib.dump(model.pipeline, artifact)
    identity = ModelIdentity(
        **{key: value for key, value in model.info().items() if key != "source"},
        sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
    )
    (directory / "model.json").write_text(json.dumps(identity.model_dump(), indent=2) + "\n")
    return replace(model, source="local")
