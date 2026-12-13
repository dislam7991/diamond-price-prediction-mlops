"""Model identity must describe the exact artifact used, including offline starts."""

import json
from types import SimpleNamespace

import pytest

from diamond import serving


def test_registry_resolves_alias_before_loading(monkeypatch, tiny_pipeline):
    loaded_uris = []
    client = SimpleNamespace(
        get_model_version_by_alias=lambda *args: SimpleNamespace(version="3", run_id="run-3")
    )
    monkeypatch.setattr(serving.mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(serving.mlflow, "set_tracking_uri", lambda uri: None)

    def load(uri):
        loaded_uris.append(uri)
        return tiny_pipeline

    monkeypatch.setattr(serving.mlflow.sklearn, "load_model", load)
    model = serving.load_registry()
    assert loaded_uris == ["models:/diamond-price/3"]
    assert model.model_version == "3"
    assert model.run_id == "run-3"


def test_export_offline_identity_and_checksum(tmp_path, monkeypatch, tiny_pipeline, records):
    model = serving.LoadedModel(
        tiny_pipeline, "diamond-price", "2", "champion", "run-2", "registry"
    )
    monkeypatch.setattr(serving, "load_registry", lambda: model)
    bundle = tmp_path / "bundle"
    serving.export_bundle(bundle)
    monkeypatch.setenv("DIAMOND_MODEL_BUNDLE", str(bundle))
    monkeypatch.setattr(
        serving, "load_registry", lambda: pytest.fail("Offline mode contacted registry")
    )
    loaded = serving.load_model()
    assert loaded.source == "local"
    assert loaded.model_version == "2"
    assert loaded.predict(records.to_dict(orient="records"))[0]["prediction"] == pytest.approx(300)
    with (bundle / "model.joblib").open("ab") as output:
        output.write(b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        serving.load_model()


def test_missing_bundle_identity_is_not_invented(tmp_path, monkeypatch):
    monkeypatch.setenv("DIAMOND_MODEL_BUNDLE", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        serving.load_model()
    (tmp_path / "model.json").write_text(json.dumps({"model_version": "local"}))
    with pytest.raises(ValueError):
        serving.load_model()
