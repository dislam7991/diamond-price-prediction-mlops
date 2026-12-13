"""MLflow setup and lineage helpers shared by train, evaluate, and register.

Stage 4 adds one rule: every model file must trace back to its run, data, code,
and params. DVC already versions the data (Stage 3). MLflow records the run.
The tags below are the link between the two.
"""

from __future__ import annotations

import hashlib
import json
import subprocess

import mlflow
import yaml

from .config import (
    DATA_RAW,
    DVC_POINTER,
    EXPERIMENT_NAME,
    MLFLOW_ARTIFACTS,
    MLFLOW_TRACKING_URI,
    MODEL_PATH,
    PROJECT_ROOT,
    RUN_INFO_PATH,
)


def use_experiment() -> None:
    """Point MLflow at our store and select the diamond-price experiment."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        # With the SQLite file, model files go to one known folder. A tracking
        # server chooses its own artifact store, so we do not override it.
        location = MLFLOW_ARTIFACTS.as_uri() if MLFLOW_TRACKING_URI.startswith("sqlite:") else None
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=location)
    mlflow.set_experiment(EXPERIMENT_NAME)


def run_params(seed: int, test_size: float, model_name: str, hyperparams: dict | None) -> dict:
    """The params.yaml values this run used, flattened to MLflow param names."""
    logged = {"seed": seed, "test_size": test_size, "model.name": model_name}
    for key, value in (hyperparams or {}).items():
        logged[f"model.params.{key}"] = value
    return logged


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def file_md5(path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def file_sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lineage_tags() -> dict:
    """Code version and data version for this run.

    data_md5 is computed from the CSV that was actually read. DVC uses the same
    MD5 in data/raw/diamonds.csv.dvc, so the two match when the pointer is current.
    """
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    data_md5 = file_md5(DATA_RAW)
    pointer_md5 = None
    if DVC_POINTER.exists():
        pointer_md5 = yaml.safe_load(DVC_POINTER.read_text())["outs"][0]["md5"]
    return {
        "git_commit": commit or "unknown",
        # Uncommitted changes mean the commit alone cannot rebuild this run.
        "git_dirty": "unknown" if status is None else str(bool(status)).lower(),
        "data_md5": data_md5,
        "dvc_pointer_matches_data": str(pointer_md5 == data_md5).lower(),
    }


def write_run_info(run_id: str, model_uri: str) -> None:
    info = {"run_id": run_id, "model_uri": model_uri, "model_sha256": file_sha256(MODEL_PATH)}
    RUN_INFO_PATH.write_text(json.dumps(info, indent=2) + "\n")


def read_run_info() -> dict | None:
    """Return the training run for the saved pipeline, or None if they differ.

    `dvc checkout` or a copied model file can change the pipeline without a new
    training run. The checksum stops evaluate from adding metrics to the wrong run.
    """
    if not RUN_INFO_PATH.exists() or not MODEL_PATH.exists():
        return None
    info = json.loads(RUN_INFO_PATH.read_text())
    if info.get("model_sha256") != file_sha256(MODEL_PATH):
        return None
    try:
        mlflow.get_run(info["run_id"])
    except mlflow.exceptions.MlflowException:
        return None  # the run is in another tracking store
    return info
