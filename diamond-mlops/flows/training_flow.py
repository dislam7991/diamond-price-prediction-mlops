"""Run the existing diamond pipeline in order, with visible retries and lineage."""

from __future__ import annotations

import argparse

import mlflow
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
from prefect.runtime import flow_run, task_run

from diamond import evaluate, register, tracking, train, validate


@task(retries=2, retry_delay_seconds=10, cache_policy=NO_CACHE)
def validate_data(simulate_failure: bool = False) -> dict:
    """Reject bad data before training; optionally fail once without changing it."""
    if simulate_failure and task_run.run_count == 1:
        raise RuntimeError("Demonstration: transient input failure on attempt 1")
    return validate.validate()


@task(cache_policy=NO_CACHE)
def train_model() -> str:
    """Return the exact MLflow run ID, rather than passing a model between tasks."""
    train.train()
    info = tracking.read_run_info()
    if info is None:
        raise RuntimeError("Training produced no matching MLflow run")
    mlflow.MlflowClient().set_tag(info["run_id"], "prefect_flow_run_id", str(flow_run.id))
    return info["run_id"]


@task(cache_policy=NO_CACHE)
def evaluate_model(run_id: str) -> dict:
    """Evaluate only the saved model belonging to this flow's training run."""
    info = tracking.read_run_info()
    if info is None or info["run_id"] != run_id:
        raise RuntimeError("Saved model does not match this flow's MLflow run")
    return evaluate.evaluate()


@task(cache_policy=NO_CACHE)
def register_if_better(run_id: str) -> int | None:
    """Keep the diamond MAE/R2 gate, and require lower RMSE for scheduled promotion."""
    return register.register(run_id, require_improvement=True)


@flow(name="diamond-training", log_prints=True)
def training_flow(simulate_failure: bool = False) -> dict:
    """Tasks finish in order. Exceptions stop downstream work and fail the flow."""
    validate_data(simulate_failure)
    run_id = train_model()
    metrics = evaluate_model(run_id)
    version = register_if_better(run_id)
    result = {"run_id": run_id, "metrics": metrics, "promoted_version": version}
    get_run_logger().info("Training result: %s", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate-failure", action="store_true")
    args = parser.parse_args()
    training_flow(simulate_failure=args.simulate_failure)
