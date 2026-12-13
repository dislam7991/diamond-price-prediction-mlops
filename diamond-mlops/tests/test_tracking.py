"""Stage 4: every model traces to its run, data, code, and params, and the gate holds."""

import json

import joblib
import mlflow
import pytest
from conftest import save_model
from mlflow import MlflowClient

from diamond import evaluate, register, tracking
from diamond.config import CHAMPION_ALIAS, DATA_RAW, REGISTERED_MODEL, load_params
from diamond.train import log_training_run


def _metrics(mae: float, r2: float) -> dict:
    return {
        "mae": mae,
        "rmse": mae * 2,
        "r2": r2,
        "baseline": {"mae": 800.0},
        "n_test": 2,
        "above_10000_usd": {"n_test": 0, "mae": None},
    }


def _trained_run(store, pipe, records, mae: float, r2: float) -> str:
    """Log a training run for the saved pipeline, then evaluate it with given scores."""
    save_model(pipe, store)
    run_id = log_training_run(pipe, load_params(), "LinearRegression", None, records)
    (store / "metrics.json").write_text(json.dumps(_metrics(mae, r2)))
    evaluate.log_evaluation(_metrics(mae, r2))
    return run_id


def test_training_run_records_params_lineage_and_model(store, tiny_pipeline, records):
    save_model(tiny_pipeline, store)
    run_id = log_training_run(tiny_pipeline, load_params(), "LinearRegression", None, records)
    run = mlflow.get_run(run_id)
    params = load_params()
    assert run.data.params["seed"] == str(params["seed"])
    assert run.data.params["test_size"] == str(params["test_size"])
    assert run.data.params["model.name"] == "LinearRegression"
    assert run.data.tags["data_md5"] == tracking.file_md5(DATA_RAW)
    assert run.data.tags["git_commit"] != ""
    loaded = mlflow.sklearn.load_model(run.data.tags["model_uri"])
    assert loaded.predict(records) == pytest.approx(tiny_pipeline.predict(records))
    signature = mlflow.models.get_model_info(run.data.tags["model_uri"]).signature
    assert signature.inputs.input_names() == list(records.columns)
    info = json.loads((store / "mlflow_run.json").read_text())
    assert info["run_id"] == run_id


def test_evaluation_joins_the_training_run_only_for_the_same_model(store, tiny_pipeline, records):
    run_id = _trained_run(store, tiny_pipeline, records, mae=250.0, r2=0.99)
    assert mlflow.get_run(run_id).data.metrics["mae"] == 250.0

    # A different model file (for example after `dvc checkout`) must not reuse the run.
    joblib.dump("not the trained pipeline", store / "model.joblib")
    evaluate.log_evaluation(_metrics(500.0, 0.9))
    assert mlflow.get_run(run_id).data.metrics["mae"] == 250.0
    orphans = mlflow.search_runs(
        experiment_names=["diamond-price"],
        filter_string="tags.evaluation_only = 'true'",
        output_format="list",
    )
    assert len(orphans) == 1 and "model_uri" not in orphans[0].data.tags


def test_gate_promotes_better_rejects_worse_and_records_why(store, tiny_pipeline, records):
    first = _trained_run(store, tiny_pipeline, records, mae=290.0, r2=0.981)
    assert register.register() == 1

    worse = _trained_run(store, tiny_pipeline, records, mae=295.0, r2=0.99)
    assert register.register(worse) is None
    over_limit = _trained_run(store, tiny_pipeline, records, mae=301.0, r2=0.99)
    assert register.register(over_limit) is None
    low_r2 = _trained_run(store, tiny_pipeline, records, mae=200.0, r2=0.97)
    assert register.register(low_r2) is None

    better = _trained_run(store, tiny_pipeline, records, mae=280.0, r2=0.985)
    assert register.register(better) == 2
    champion = MlflowClient().get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS)
    assert champion.run_id == better
    assert champion.tags["run_id"] == better
    assert champion.tags["data_md5"] == tracking.file_md5(DATA_RAW)
    assert "previous champion v1" in champion.tags["promotion_reason"]
    assert first != better


def test_register_refuses_a_run_from_another_holdout(store, tiny_pipeline, records):
    save_model(tiny_pipeline, store)
    params = {**load_params(), "seed": 7}
    run_id = log_training_run(tiny_pipeline, params, "LinearRegression", None, records)
    (store / "metrics.json").write_text("{}")
    evaluate.log_evaluation(_metrics(100.0, 0.999))
    with pytest.raises(SystemExit, match="different holdout"):
        register.register(run_id)


def test_scheduled_registration_preserves_ties_and_promotes_improvement(
    store, tiny_pipeline, records
):
    first = _trained_run(store, tiny_pipeline, records, mae=290.0, r2=0.985)
    assert register.register(first, require_improvement=True) == 1
    client = MlflowClient()
    first_reason = client.get_model_version(REGISTERED_MODEL, "1").tags["promotion_reason"]
    assert "finite RMSE checked" in first_reason and "strict RMSE improvement" not in first_reason
    tied = _trained_run(store, tiny_pipeline, records, mae=290.0, r2=0.985)
    assert register.register(tied, require_improvement=True) is None
    assert client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS).run_id == first

    better = _trained_run(store, tiny_pipeline, records, mae=280.0, r2=0.99)
    assert register.register(better, require_improvement=True) == 2
    assert client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS).run_id == better
    assert (
        "strict RMSE improvement"
        in client.get_model_version(REGISTERED_MODEL, "2").tags["promotion_reason"]
    )
