"""Stage 10: the Lambda handler answers function URL events like the uvicorn service."""

import json
from uuid import UUID

import pytest

from api import lambda_handler
from diamond.serving import LoadedModel
from scripts.lambda_event import function_url_event


class Context:
    """The few context fields Mangum may read."""

    function_name = "diamond-api"
    aws_request_id = "test-request"


@pytest.fixture
def loaded(tiny_pipeline):
    return LoadedModel(tiny_pipeline, "diamond-price", "3", "champion", "run-3", "local")


def call(handler, method, path, body=None):
    response = handler(function_url_event(method, path, body), Context())
    return response["statusCode"], json.loads(response["body"])


def test_ready_handler_serves_health_info_and_predictions(loaded, records):
    calls = []

    def loader():
        calls.append(1)
        return loaded

    handler = lambda_handler.build_handler(loader)
    assert call(handler, "GET", "/health") == (200, {"status": "ready", "model_version": "3"})
    assert call(handler, "GET", "/model-info")[1]["source"] == "local"
    status, body = call(handler, "POST", "/predict", records.iloc[0].to_json())
    assert status == 200
    assert body["prediction"] == pytest.approx(300)
    assert body["model_version"] == "3"
    UUID(body["prediction_id"])
    status, body = call(handler, "POST", "/predict/batch", records.to_json(orient="records"))
    assert status == 200
    assert [row["prediction"] for row in body] == pytest.approx([300, 800])
    # Three requests, one load: the model loads at init, never once per request.
    assert len(calls) == 1


def test_invalid_input_is_rejected_by_the_same_schema(loaded):
    handler = lambda_handler.build_handler(lambda: loaded)
    status, body = call(handler, "POST", "/predict", json.dumps({"carat": 0}))
    assert status == 422
    assert body["detail"]


def test_failed_load_leaves_the_function_unready(records):
    def broken():
        raise ValueError("bad bundle")

    handler = lambda_handler.build_handler(broken)
    assert call(handler, "GET", "/live") == (200, {"status": "alive"})
    assert call(handler, "GET", "/health")[0] == 503
    assert call(handler, "POST", "/predict", records.iloc[0].to_json())[0] == 503


def test_lambda_never_falls_back_to_the_registry(monkeypatch):
    monkeypatch.delenv("DIAMOND_MODEL_BUNDLE", raising=False)
    with pytest.raises(RuntimeError, match="DIAMOND_MODEL_BUNDLE"):
        lambda_handler.bundle_loader()


def test_module_handler_is_built_at_import():
    # awslambdaric imports the module during init and calls `handler` per request.
    assert callable(lambda_handler.handler)
    assert lambda_handler.handler.lifespan == "off"
