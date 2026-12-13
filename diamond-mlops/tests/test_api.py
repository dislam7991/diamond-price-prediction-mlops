"""Exercise public HTTP behavior, lifespan isolation, and schema parity."""

from uuid import UUID

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.app import create_app
from api.schema import Diamond
from diamond.config import NUMERIC_FEATURES, ORDINAL_FEATURES
from diamond.serving import LoadedModel
from diamond.validate import schema


@pytest.fixture
def loaded(tiny_pipeline):
    return LoadedModel(tiny_pipeline, "diamond-price", "7", "champion", "test-run", "registry")


def test_health_info_single_batch_and_docs(loaded, records):
    calls = []

    def loader():
        calls.append(1)
        return loaded

    with TestClient(create_app(loader)) as client:
        assert client.get("/live").json() == {"status": "alive"}
        assert client.get("/health").json() == {"status": "ready", "model_version": "7"}
        assert client.get("/model-info").json() == loaded.info()
        record = records.iloc[0].to_dict()
        single = client.post("/predict", json=record)
        assert single.status_code == 200
        assert single.json()["prediction"] == pytest.approx(300)
        UUID(single.json()["prediction_id"])
        assert single.json()["model_version"] == "7"
        batch = client.post("/predict/batch", json=records.to_dict(orient="records"))
        assert batch.status_code == 200
        assert [row["prediction"] for row in batch.json()] == pytest.approx([300, 800])
        assert len({row["prediction_id"] for row in batch.json()}) == 2
        assert all(row["model_version"] == "7" for row in batch.json())
        assert client.get("/docs").status_code == 200
        assert "/predict/batch" in client.get("/openapi.json").json()["paths"]
        assert len(calls) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"carat": 0},
        {"x": 0},
        {"depth": -1},
        {"table": "55"},
        {"y": True},
        {"cut": "Unknown"},
        {"color": "A"},
        {"clarity": None},
        {"price": 100},
    ],
)
def test_bad_input_returns_422(loaded, records, change):
    with TestClient(create_app(lambda: loaded)) as client:
        record = records.iloc[0].to_dict() | change
        assert client.post("/predict", json=record).status_code == 422
        assert (
            client.post("/predict/batch", json=[records.iloc[0].to_dict(), record]).status_code
            == 422
        )


def test_missing_field_and_batch_bounds(loaded, records):
    record = records.iloc[0].to_dict()
    with TestClient(create_app(lambda: loaded)) as client:
        assert client.post("/predict/batch", json=[]).status_code == 422
        assert client.post("/predict/batch", json=[record] * 1001).status_code == 422
        assert client.post("/predict/batch", json=[record] * 1000).status_code == 200
        record.pop("carat")
        assert client.post("/predict", json=record).status_code == 422


def test_failed_load_keeps_health_and_prediction_unready(records):
    def unavailable():
        raise FileNotFoundError("private/path/model.joblib")

    with TestClient(create_app(unavailable)) as client:
        for path in ("/health", "/model-info"):
            response = client.get(path)
            assert response.status_code == 503
            assert "private/path" not in response.text
        assert client.post("/predict", json=records.iloc[0].to_dict()).status_code == 503
        assert client.get("/docs").status_code == 200
        # Liveness stays green: Kubernetes must not restart a pod that only lacks a model.
        assert client.get("/live").status_code == 200


@pytest.mark.parametrize("field", NUMERIC_FEATURES)
@pytest.mark.parametrize("value", [-1.0, 0.0, 0.1, float("nan"), float("inf")])
def test_numeric_rules_match_cleaned_pandera(records, field, value):
    record = records.iloc[0].to_dict() | {field: value}
    try:
        Diamond.model_validate(record)
        accepted = True
    except ValidationError:
        accepted = False
    column = schema(cleaned=True).columns[field]
    series = pd.Series([value], name=field)
    valid = (column.nullable or pd.notna(value)) and all(
        bool(check(series).check_passed) for check in column.checks
    )
    assert accepted == valid


@pytest.mark.parametrize("field", ORDINAL_FEATURES)
def test_all_categories_match_pandera(records, field):
    column = schema(cleaned=True).columns[field]
    for value in [*ORDINAL_FEATURES[field], "unknown"]:
        record = records.iloc[0].to_dict() | {field: value}
        valid = all(
            bool(check(pd.Series([value], name=field)).check_passed) for check in column.checks
        )
        if valid:
            assert getattr(Diamond.model_validate(record), field) == value
        else:
            with pytest.raises(ValidationError):
                Diamond.model_validate(record)
