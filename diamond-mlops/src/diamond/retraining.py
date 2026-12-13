"""Compare a challenger with a frozen champion on identical, disjoint evaluation rows."""

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

from .config import (
    CHAMPION_ALIAS,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    REGISTERED_MODEL,
    load_params,
)
from .evaluate import _score
from .preprocess import split
from .register import check_metrics, thresholds
from .tracking import file_sha256, lineage_tags, use_experiment
from .train import SKOPS_TRUSTED_TYPES, build_model, make_pipeline

FEATURES = NUMERIC_FEATURES + list(ORDINAL_FEATURES)


def prepare_data(cleaned: pd.DataFrame, recent: pd.DataFrame) -> dict:
    """Source IDs refer to the fixed cleaned dataset; repeated stones cannot cross splits."""
    required = set(FEATURES + ["row_id", "price"])
    if set(recent.columns) != required or recent.empty:
        raise ValueError("Recent snapshot needs row_id, price and exactly the nine features")
    if recent.isna().any().any() or not pd.api.types.is_integer_dtype(recent.row_id):
        raise ValueError("Recent data has nulls or noninteger source IDs")
    if recent.row_id.duplicated().any() or not recent.row_id.isin(cleaned.index).all():
        raise ValueError("Recent source IDs must be unique and present in the baseline")
    if not np.isfinite(recent.price).all() or (recent.price <= 0).any():
        raise ValueError("Recent labels must be finite and positive")
    recent = recent.set_index("row_id")
    for column in FEATURES:
        expected = cleaned.loc[recent.index, column]
        if pd.api.types.is_numeric_dtype(expected):
            matches = np.allclose(recent[column], expected, rtol=1e-12, atol=0)
        else:
            matches = (recent[column] == expected).all()
        if not matches:
            raise ValueError("Recent source features do not match baseline row IDs")
    train, holdout, _, _ = split(cleaned)
    train_recent = recent.loc[recent.index.isin(train.index)]
    evaluation = recent.loc[recent.index.isin(holdout.index)]
    if len(train_recent) < 2 or len(evaluation) < 2:
        raise ValueError("Need at least two recent train rows and two recent evaluation rows")
    # Preserve the original training order and replace labels only for training IDs.
    training = cleaned.loc[train.index].copy()
    training["price"] = training.price.astype(float)
    training.loc[train_recent.index, "price"] = train_recent.price.astype(float)
    return {
        "training": training,
        "holdout": cleaned.loc[holdout.index],
        "recent_evaluation": evaluation,
        "recent_training_ids": list(train_recent.index),
    }


def fit_challenger(data: dict, model_name: str, recent_path: Path) -> dict:
    params = load_params()
    config = params["model"]
    hyperparams = config["params"] if model_name == config["name"] else None
    pipe = make_pipeline(build_model(model_name, params["seed"], hyperparams))
    training = data["training"]
    pipe.fit(training[FEATURES], training.price)
    use_experiment()
    with mlflow.start_run(run_name="m12-" + model_name) as run:
        mlflow.log_params(
            {
                "model": model_name,
                "seed": params["seed"],
                "test_size": params["test_size"],
                "training_rows": len(training),
            }
        )
        mlflow.set_tags(lineage_tags() | {"recent_sha256": file_sha256(recent_path)})
        example = training[FEATURES].head(5)
        model = mlflow.sklearn.log_model(
            pipe,
            name="model",
            input_example=example,
            signature=infer_signature(example, pipe.predict(example)),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        mlflow.set_tag("model_uri", model.model_uri)
        mlflow.log_dict(
            {
                "training_ids": list(training.index),
                "holdout_ids": list(data["holdout"].index),
                "recent_training_ids": data["recent_training_ids"],
                "recent_evaluation_ids": list(data["recent_evaluation"].index),
            },
            "split.json",
        )
    return {"run_id": run.info.run_id, "model_uri": model.model_uri}


def compare(data: dict, candidate: dict, champion_version: str) -> dict:
    challenger = mlflow.sklearn.load_model(candidate["model_uri"])
    champion = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}/{champion_version}")
    metrics = {}
    failures = []
    max_mae, min_r2 = thresholds()
    for name in ("holdout", "recent_evaluation"):
        rows = data[name]
        pair = {
            key: _score(rows.price, pipe.predict(rows[FEATURES]))
            for key, pipe in [("challenger", challenger), ("champion", champion)]
        }
        metrics[name] = pair
        failures.extend(
            name + ": " + reason
            for reason in check_metrics(
                pair["challenger"], pair["champion"], max_mae=max_mae, min_r2=min_r2
            )
        )
        if not all(np.isfinite(list(scores.values())).all() for scores in pair.values()):
            failures.append(name + ": both models must have finite metrics")
    client = mlflow.MlflowClient()
    for split_name, pair in metrics.items():
        for role, scores in pair.items():
            for metric, value in scores.items():
                client.log_metric(candidate["run_id"], f"{split_name}_{role}_{metric}", value)
    # Stage 4 `make register` gates against the champion run's holdout mae, rmse and r2.
    for metric, value in metrics["holdout"]["challenger"].items():
        client.log_metric(candidate["run_id"], metric, value)
    # The decision note is strict JSON (allow_nan=False). MLflow keeps the raw NaN or inf
    # above; the note keeps null and the rejection reason.
    safe_metrics = {
        split_name: {
            role: {k: (v if np.isfinite(v) else None) for k, v in scores.items()}
            for role, scores in pair.items()
        }
        for split_name, pair in metrics.items()
    }
    return {
        **candidate,
        "previous_version": str(champion_version),
        "metrics": safe_metrics,
        "failures": failures,
        "decision": "rejected" if failures else "promoted",
    }


def write_decision(output: Path, decision: dict) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    path = output / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex + ".json")
    path.write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    return path


def promote(decision: dict, output: Path) -> dict:
    """Single-operator workflow; stop if the alias changed during evaluation."""
    client = mlflow.MlflowClient()
    current = client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS)
    if str(current.version) != decision["previous_version"]:
        raise RuntimeError("Champion changed during evaluation; compare again")
    note = dict(decision, timestamp=datetime.now(UTC).isoformat())
    path = write_decision(output, dict(note, status="pending"))
    try:
        if decision["decision"] == "promoted":
            version = mlflow.register_model(decision["model_uri"], REGISTERED_MODEL)
            client.set_model_version_tag(
                REGISTERED_MODEL, version.version, "previous_champion", current.version
            )
            client.set_model_version_tag(
                REGISTERED_MODEL, version.version, "decision_file", path.name
            )
            # There is no MLflow alias history. The note and version tag are the record.
            client.set_registered_model_alias(REGISTERED_MODEL, CHAMPION_ALIAS, version.version)
            note["promoted_version"] = str(version.version)
        else:
            note["promoted_version"] = None
        note["status"] = "complete"
    except Exception as error:
        note.update(status="failed", error=str(error))
        raise
    finally:
        path.write_text(json.dumps(note, indent=2, allow_nan=False) + "\n")
        client.log_artifact(decision["run_id"], str(path), artifact_path="decisions")
    return note
