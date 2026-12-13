"""Monitoring preserves prediction identity and distinguishes rejection from drift."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from diamond.prediction_log import connect, recent_predictions, record_predictions
from diamond.serving import LoadedModel


def test_single_batch_rejection_and_metrics(tmp_path, tiny_pipeline, records):
    path = tmp_path / "predictions.db"
    loaded = LoadedModel(tiny_pipeline, "diamond-price", "7", "champion", "run", "local")
    with TestClient(create_app(lambda: loaded, path)) as client:
        payload = records.iloc[0].to_dict()
        one = client.post("/predict", json=payload).json()
        batch = client.post("/predict/batch", json=[payload, payload]).json()
        assert client.post("/predict", json={**payload, "carat": -1}).status_code == 422
        metrics = client.get("/metrics").text
        assert 'status="422"' in metrics
        assert "http_request_duration_seconds_bucket" in metrics
        # The dashboard reads p50 and p95 from this one; its buckets go past one second.
        assert 'http_request_duration_highr_seconds_bucket{le="10.0"}' in metrics
    rows = recent_predictions(path)
    assert len(rows) == 3
    assert [r["prediction_id"] for r in rows] == [one["prediction_id"]] + [
        r["prediction_id"] for r in batch
    ]
    assert all(r["model_version"] == "7" and r["timestamp"].endswith("+00:00") for r in rows)
    assert rows[0]["carat"] == payload["carat"]
    assert len(recent_predictions(path, 2)) == 2


def test_failed_log_does_not_acknowledge_prediction(tmp_path, tiny_pipeline, records):
    path = tmp_path / "directory"
    path.mkdir()
    loaded = LoadedModel(tiny_pipeline, "diamond-price", "7", "champion", "run", "local")
    with TestClient(create_app(lambda: loaded, path), raise_server_exceptions=False) as client:
        assert client.post("/predict", json=records.iloc[0].to_dict()).status_code == 500


def test_concurrent_writes_and_batch_atomicity(tmp_path):
    path = tmp_path / "records.db"

    def write(i):
        record_predictions(
            path,
            [{"carat": i + 1}],
            [{"prediction_id": str(uuid4()), "model_version": "1", "prediction": float(i)}],
        )

    # Initialize before racing writers, as the API lifespan does at startup.
    connect(path).close()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(40)))
    rows = recent_predictions(path)
    assert len(rows) == 40
    duplicate = {"prediction_id": rows[0]["prediction_id"], "model_version": "1", "prediction": 1}
    with pytest.raises(sqlite3.IntegrityError):
        record_predictions(path, [{}, {}], [dict(duplicate, prediction_id=str(uuid4())), duplicate])
    assert len(recent_predictions(path)) == 40


def test_drift_report_requires_a_useful_window(tmp_path):
    import pandas as pd

    from diamond.monitoring import drift_report

    with pytest.raises(ValueError, match="at least 100"):
        drift_report(pd.DataFrame(), pd.DataFrame(), tmp_path)
