"""The flow stops on failure, and scheduled promotion keeps the diamond gate."""

from types import SimpleNamespace

import pytest

from diamond.register import gate
from flows import training_flow as module


def run(mae=280.0, rmse=520.0, r2=0.99):
    return SimpleNamespace(data=SimpleNamespace(metrics={"mae": mae, "rmse": rmse, "r2": r2}))


@pytest.mark.parametrize(
    ("candidate", "passes"),
    [
        (run(), True),
        (run(rmse=530.0), False),  # tie
        (run(rmse=540.0), False),  # worse RMSE despite better MAE
        (run(mae=295.0), False),  # worse MAE despite better RMSE
        (run(mae=301.0), False),
        (run(r2=0.97), False),
        (run(rmse=float("nan")), False),
        (run(mae=float("nan")), False),
    ],
)
def test_scheduled_gate_keeps_absolute_limits_and_requires_improvement(candidate, passes):
    assert (not gate(candidate, run(mae=290.0, rmse=530.0), require_improvement=True)) == passes


def test_stage4_gate_still_allows_ties():
    assert gate(run(), run()) == []


def test_first_champion_requires_finite_rmse():
    assert gate(run(), None, require_improvement=True) == []
    assert gate(run(rmse=float("inf")), None, require_improvement=True)


def test_validation_failure_stops_the_flow_before_training(monkeypatch):
    def fail(*args):
        raise ValueError("Invalid data")

    def forbidden():
        pytest.fail("Training started after validation failed")

    monkeypatch.setattr(module, "validate_data", fail)
    monkeypatch.setattr(module, "train_model", forbidden)
    with pytest.raises(ValueError, match="Invalid data"):
        module.training_flow.fn()


def test_evaluation_refuses_another_flows_model(monkeypatch):
    monkeypatch.setattr(module.tracking, "read_run_info", lambda: {"run_id": "other"})
    with pytest.raises(RuntimeError, match="does not match"):
        module.evaluate_model.fn("this-run")
