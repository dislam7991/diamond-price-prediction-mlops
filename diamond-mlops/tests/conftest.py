"""Shared fixtures. MLflow tests use a temporary store, never the real mlflow.db."""

import joblib
import mlflow
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from diamond import evaluate, predict, register, tracking
from diamond.train import make_pipeline

RECORDS = pd.DataFrame(
    [
        {
            "carat": 0.2,
            "cut": "Good",
            "color": "E",
            "clarity": "SI1",
            "depth": 60.0,
            "table": 55.0,
            "x": 3.9,
            "y": 4.0,
            "z": 2.4,
        },
        {
            "carat": 0.4,
            "cut": "Ideal",
            "color": "D",
            "clarity": "VS1",
            "depth": 62.0,
            "table": 57.0,
            "x": 4.9,
            "y": 5.0,
            "z": 3.0,
        },
    ]
)


@pytest.fixture
def records():
    return RECORDS.copy()


@pytest.fixture
def tiny_pipeline():
    return make_pipeline(LinearRegression()).fit(RECORDS, [300.0, 800.0])


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Point every module at a throwaway tracking store and model folder."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setattr(tracking, "MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(tracking, "MLFLOW_ARTIFACTS", tmp_path / "mlartifacts")
    monkeypatch.setattr(tracking, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(tracking, "RUN_INFO_PATH", tmp_path / "mlflow_run.json")
    monkeypatch.setattr(evaluate, "METRICS_PATH", tmp_path / "metrics.json")
    # Stage 9: promotions write the champion record; tests must not touch the committed file.
    monkeypatch.setattr(register, "CHAMPION_RECORD_PATH", tmp_path / "champion.json", raising=False)
    monkeypatch.setattr(predict, "MLFLOW_TRACKING_URI", uri, raising=False)
    monkeypatch.setattr(predict, "_model", None)
    yield tmp_path
    mlflow.set_tracking_uri(None)


def save_model(pipe, store_dir):
    joblib.dump(pipe, store_dir / "model.joblib")
