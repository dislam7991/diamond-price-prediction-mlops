from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from diamond.config import CHAMPION_ALIAS, REGISTERED_MODEL
from diamond.data import load_raw
from diamond.preprocess import clean, split
from diamond.retraining import prepare_data, promote
from flows.retrain_flow import evaluate_model, promote_model, pull_data, train_model, validate_data


def recent_frame():
    cleaned = clean(load_raw())
    train, holdout, _, _ = split(cleaned)
    recent = cleaned.loc[list(train.index[:20]) + list(holdout.index[:20])].copy()
    recent["row_id"] = recent.index
    return cleaned, recent


def test_split_uses_source_ids_and_never_trains_on_evaluation():
    cleaned, recent = recent_frame()
    data = prepare_data(cleaned, recent)
    train_ids = set(data["training"].index)
    assert train_ids.isdisjoint(data["holdout"].index)
    assert train_ids.isdisjoint(data["recent_evaluation"].index)
    assert len(data["recent_training_ids"]) == 20
    assert len(data["recent_evaluation"]) == 20
    pd.testing.assert_series_equal(
        data["training"].price.astype(int), cleaned.loc[data["training"].index].price
    )


@pytest.mark.parametrize("fault", ["duplicate", "unknown", "features", "nan", "no_eval"])
def test_bad_recent_data_fails_before_training(fault):
    cleaned, recent = recent_frame()
    if fault == "duplicate":
        recent = pd.concat([recent, recent.iloc[:1]])
    elif fault == "unknown":
        recent.iloc[0, recent.columns.get_loc("row_id")] = 999999
    elif fault == "features":
        recent.iloc[0, recent.columns.get_loc("carat")] = 99.0
    elif fault == "nan":
        recent["price"] = float("nan")
    else:
        recent = recent.iloc[:20]
    with pytest.raises(ValueError):
        prepare_data(cleaned, recent)


def test_only_network_pull_retries_and_targets_both_snapshots(monkeypatch):
    assert pull_data.retries == 3
    assert pull_data.retry_delay_seconds == [10, 30, 90]
    assert all(
        task.retries == 0 for task in [validate_data, train_model, evaluate_model, promote_model]
    )
    run = Mock()
    monkeypatch.setattr("flows.retrain_flow.subprocess.run", run)
    pull_data.fn("data/recent/labeled.csv", "s3")
    args = run.call_args.args[0]
    assert args[2:] == [
        "dvc",
        "pull",
        "-r",
        "s3",
        "data/raw/diamonds.csv.dvc",
        "data/recent/labeled.csv.dvc",
    ]
    assert run.call_args.kwargs["check"]


def test_champion_change_aborts_without_writing_or_moving(monkeypatch, tmp_path):
    client = Mock()
    client.get_model_version_by_alias.return_value.version = "2"
    monkeypatch.setattr("diamond.retraining.mlflow.MlflowClient", lambda: client)
    with pytest.raises(RuntimeError, match="changed"):
        promote({"previous_version": "1"}, tmp_path / "decisions")
    client.set_registered_model_alias.assert_not_called()
    assert not (tmp_path / "decisions").exists()


def test_rejection_keeps_alias_and_records_reason(monkeypatch, tmp_path):
    client = Mock()
    client.get_model_version_by_alias.return_value.version = "1"
    monkeypatch.setattr("diamond.retraining.mlflow.MlflowClient", lambda: client)
    result = promote(
        {
            "previous_version": "1",
            "decision": "rejected",
            "run_id": "test",
            "failures": ["holdout: MAE too high"],
        },
        tmp_path,
    )
    assert result["promoted_version"] is None
    assert list(tmp_path.glob("*.json"))
    client.set_registered_model_alias.assert_not_called()


def test_rollback_reloads_and_records_failure(monkeypatch, tmp_path):
    from diamond import recovery

    client = Mock()
    client.get_model_version_by_alias.return_value.version = "2"
    client.get_model_version_by_alias.return_value.tags = {"previous_champion": "1"}
    client.get_model_version.return_value.run_id = "run-of-version-1"
    monkeypatch.setattr(recovery, "use_experiment", lambda: None)
    monkeypatch.setattr(recovery.mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(recovery.mlflow.sklearn, "load_model", Mock())
    restart = Mock(side_effect=RuntimeError("restart failed"))
    with pytest.raises(RuntimeError, match="restart failed"):
        recovery.rollback(tmp_path, "http://localhost:8000", restart)
    client.set_registered_model_alias.assert_called_once_with(REGISTERED_MODEL, CHAMPION_ALIAS, "1")
    assert '"status": "failed"' in next(Path(tmp_path).glob("*.json")).read_text()


def test_gate_rejects_recent_regression_even_when_holdout_passes(monkeypatch):
    from diamond import retraining

    champion = Mock()
    challenger = Mock()
    champion.predict.side_effect = [[100.0, 200.0, 300.0], [100.0, 200.0, 300.0]]
    challenger.predict.side_effect = [[100.0, 200.0, 300.0], [150.0, 250.0, 350.0]]
    monkeypatch.setattr(
        retraining.mlflow.sklearn, "load_model", Mock(side_effect=[challenger, champion])
    )
    monkeypatch.setattr(retraining.mlflow, "MlflowClient", Mock())
    rows = pd.DataFrame({name: [1.0, 2.0, 3.0] for name in retraining.FEATURES})
    rows["price"] = [100.0, 200.0, 300.0]
    decision = retraining.compare(
        {"holdout": rows, "recent_evaluation": rows},
        {"model_uri": "model", "run_id": "candidate"},
        "1",
    )
    assert decision["decision"] == "rejected"
    assert all(reason.startswith("recent_evaluation:") for reason in decision["failures"])
    assert any("worse than champion" in reason for reason in decision["failures"])


def test_nonfinite_metrics_reject_and_still_write_the_note(monkeypatch, tmp_path):
    from diamond import retraining

    # sklearn's scorers refuse NaN inputs, so a nonfinite score needs a broken scorer.
    bad = {"mae": float("nan"), "rmse": float("inf"), "r2": float("nan")}
    good = {"mae": 10.0, "rmse": 12.0, "r2": 0.99}
    monkeypatch.setattr(retraining, "_score", Mock(side_effect=[bad, good, bad, good]))
    monkeypatch.setattr(retraining.mlflow.sklearn, "load_model", Mock())
    client = Mock()
    client.get_model_version_by_alias.return_value.version = "1"
    monkeypatch.setattr(retraining.mlflow, "MlflowClient", lambda: client)
    rows = pd.DataFrame({name: [1.0, 2.0, 3.0] for name in retraining.FEATURES})
    rows["price"] = [100.0, 200.0, 300.0]
    decision = retraining.compare(
        {"holdout": rows, "recent_evaluation": rows},
        {"model_uri": "model", "run_id": "candidate"},
        "1",
    )
    assert decision["decision"] == "rejected"
    assert any("finite" in reason for reason in decision["failures"])
    assert decision["metrics"]["holdout"]["challenger"]["mae"] is None
    # The strict-JSON note is written; a NaN here used to raise before the note existed.
    note = promote(decision, tmp_path)
    assert note["status"] == "complete" and note["promoted_version"] is None
    assert list(tmp_path.glob("*.json"))


def test_rollback_requires_the_target_run_id(monkeypatch, tmp_path):
    from diamond import recovery

    client = Mock()
    client.get_model_version_by_alias.return_value.version = "2"
    client.get_model_version_by_alias.return_value.tags = {"previous_champion": "1"}
    client.get_model_version.return_value.run_id = "run-of-version-1"
    monkeypatch.setattr(recovery, "use_experiment", lambda: None)
    monkeypatch.setattr(recovery.mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(recovery.mlflow.sklearn, "load_model", Mock())
    seen = {}

    def fake_confirm(url, expected, timeout, run_id=None):
        seen.update(expected=expected, run_id=run_id)
        return {"model_version": expected, "run_id": run_id}

    monkeypatch.setattr(recovery, "confirm_service", fake_confirm)
    note = recovery.rollback(tmp_path, "http://localhost:8000", Mock())
    client.get_model_version.assert_called_once_with(REGISTERED_MODEL, "1")
    assert seen == {"expected": "1", "run_id": "run-of-version-1"}
    assert note["status"] == "recovered" and note["to_run_id"] == "run-of-version-1"
