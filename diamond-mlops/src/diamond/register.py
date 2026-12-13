"""Register a run and move the `champion` alias, if it passes the gate.

    python -m diamond.register                 # the run that trained models/
    python -m diamond.register --run-id <id>   # a run you chose in the UI

The default promotes what params.yaml configures and `make train` produced.
The lowest MAE is not always the best choice: see docs/model-selection.md.

The offline model gate is in docs/problem-framing.md. A candidate becomes
`champion` only if, on the same holdout:
  * MAE is 300 USD or less,
  * R2 is 0.98 or more, and
  * MAE is not worse than the current champion's MAE.

Scheduled callers also set require_improvement=True, requiring finite RMSE and
strictly lower RMSE when a champion exists. The Stage 4 manual default allows ties.

Aliases replace the old Staging/Production stages. An alias can move, so it is
not a history. Each promotion is recorded as tags on the model version.

Stage 9: a promotion also writes models/champion.json, the champion's holdout
metrics with the seed, test size and data hash they belong to. The file is
committed, so CI (scripts/quality_gate.py) can compare a fresh training run with
the champion without a registry. The thresholds live in params.yaml.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from .config import (
    CHAMPION_ALIAS,
    CHAMPION_RECORD_PATH,
    DATA_RAW,
    REGISTERED_MODEL,
    load_params,
)
from .tracking import file_md5, read_run_info, use_experiment

# Stage 4 limits. params.yaml `quality_gate` holds the values the project uses; these are
# the fallback when that block is missing, so an older params.yaml keeps the same gate.
MAX_MAE = 300.0
MIN_R2 = 0.98
# Two machines reproduce the same model to about 1e-13; the project accepts a difference below
# 1e-6. A candidate within that of the champion is a tie.
MAE_TOLERANCE = 1e-6


def thresholds(params: dict | None = None) -> tuple[float, float]:
    """Return (max_mae, min_r2) from params.yaml, or the Stage 4 defaults."""
    config = (params if params is not None else load_params()).get("quality_gate") or {}
    return float(config.get("max_mae", MAX_MAE)), float(config.get("min_r2", MIN_R2))


def current_champion(client: MlflowClient):
    try:
        return client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS)
    except MlflowException:
        return None  # no registered model or no alias yet


def check_metrics(
    candidate: dict,
    champion: dict | None,
    *,
    max_mae: float = MAX_MAE,
    min_r2: float = MIN_R2,
    require_improvement: bool = False,
) -> list[str]:
    """Apply the offline gate to plain metric dicts. Return the reasons the candidate fails.

    `candidate` and `champion` carry at least `mae` and `r2`, as metrics.json and MLflow
    runs do. An empty list means the candidate passes. CI calls this without a registry.
    """
    mae, r2 = candidate["mae"], candidate["r2"]
    failures = []
    if not all(math.isfinite(value) for value in (mae, r2)):
        failures.append("MAE and R2 must be finite")
    if mae > max_mae:
        failures.append(f"MAE {mae:.2f} is above {max_mae:.0f}")
    if r2 < min_r2:
        failures.append(f"R2 {r2:.4f} is below {min_r2}")
    if champion is not None and mae > champion["mae"] + MAE_TOLERANCE:
        failures.append(f"MAE {mae:.2f} is worse than champion {champion['mae']:.2f}")
    if require_improvement:
        rmse = candidate.get("rmse", float("nan"))
        if not math.isfinite(rmse):
            failures.append("RMSE must be finite")
        if champion is not None:
            champion_rmse = champion.get("rmse", float("nan"))
            if not math.isfinite(champion_rmse) or rmse >= champion_rmse:
                failures.append("RMSE must be lower than the champion RMSE")
    return failures


def gate(candidate, champion_run, *, require_improvement: bool = False) -> list[str]:
    """Return the reasons the candidate run fails. An empty list means it passes."""
    max_mae, min_r2 = thresholds()
    return check_metrics(
        candidate.data.metrics,
        champion_run.data.metrics if champion_run is not None else None,
        max_mae=max_mae,
        min_r2=min_r2,
        require_improvement=require_improvement,
    )


def register(run_id: str | None = None, *, require_improvement: bool = False) -> int | None:
    """Promote one run. Return the champion version number, or None if rejected."""
    use_experiment()
    client = MlflowClient()
    params = load_params()

    if run_id is None:
        info = read_run_info()
        if info is None:
            raise SystemExit("No MLflow run matches models/. Run `make train` first.")
        run_id = info["run_id"]
    candidate = client.get_run(run_id)
    if not candidate.data.tags.get("model_uri") or "mae" not in candidate.data.metrics:
        raise SystemExit(f"Run {run_id} has no evaluated model.")

    champion = current_champion(client)
    champion_run = client.get_run(champion.run_id) if champion else None
    if champion_run is not None and champion_run.info.run_id == candidate.info.run_id:
        print(f"Run {candidate.info.run_id} is already {CHAMPION_ALIAS} (v{champion.version}).")
        return int(champion.version)
    for run in (candidate, champion_run):
        if run is not None and not _on_holdout(run, params):
            raise SystemExit(
                f"Run {run.info.run_id} was scored on a different holdout. "
                "Retrain it on the current data and params before comparing."
            )

    failures = gate(candidate, champion_run, require_improvement=require_improvement)
    mae, r2 = candidate.data.metrics["mae"], candidate.data.metrics["r2"]
    if failures:
        print(f"Rejected run {candidate.info.run_id}: " + "; ".join(failures))
        return None

    version = mlflow.register_model(candidate.data.tags["model_uri"], REGISTERED_MODEL)
    reason = f"MAE {mae:.2f}, R2 {r2:.4f}"
    if require_improvement:
        reason += f"; RMSE {candidate.data.metrics['rmse']:.2f}"
        reason += "; strict RMSE improvement required" if champion else "; finite RMSE checked"
    reason += f"; previous champion v{champion.version}" if champion else "; first champion"
    tags = {
        "run_id": candidate.info.run_id,
        "git_commit": candidate.data.tags.get("git_commit", "unknown"),
        "data_md5": candidate.data.tags.get("data_md5", "unknown"),
        "promoted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "promotion_reason": reason,
    }
    for key, value in tags.items():
        client.set_model_version_tag(REGISTERED_MODEL, version.version, key, value)
    client.set_registered_model_alias(REGISTERED_MODEL, CHAMPION_ALIAS, version.version)
    write_champion_record(candidate, int(version.version), params, tags)
    print(f"{REGISTERED_MODEL} version {version.version} is now @{CHAMPION_ALIAS}: {reason}")
    return int(version.version)


def write_champion_record(candidate, version: int, params: dict, tags: dict) -> None:
    """Record the new champion's holdout metrics and the holdout they belong to.

    Commit the file with the promotion. CI reads it; the registry stays the source of
    truth for serving (Stage 6), this file is the source of truth for the gate.
    """
    metrics = candidate.data.metrics
    record = {
        "registered_model": REGISTERED_MODEL,
        "version": version,
        "run_id": candidate.info.run_id,
        "mae": metrics["mae"],
        "rmse": metrics.get("rmse"),
        "r2": metrics["r2"],
        "seed": params["seed"],
        "test_size": params["test_size"],
        "data_md5": tags["data_md5"],
        "git_commit": tags["git_commit"],
        "promoted_at": tags["promoted_at"],
        "promotion_reason": tags["promotion_reason"],
    }
    CHAMPION_RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHAMPION_RECORD_PATH.write_text(json.dumps(record, indent=2) + "\n")


def _on_holdout(run, params: dict) -> bool:
    return (
        run.data.params.get("seed") == str(params["seed"])
        and run.data.params.get("test_size") == str(params["test_size"])
        and run.data.tags.get("data_md5") == file_md5(DATA_RAW)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Register a run and set the champion alias.")
    ap.add_argument("--run-id", default=None, help="promote this run instead of the latest one")
    args = ap.parse_args()
    register(args.run_id)
