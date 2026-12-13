"""Alias rollback plus an explicit service reload and immutable-version check."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import httpx
import mlflow

from .config import CHAMPION_ALIAS, PROJECT_ROOT, REGISTERED_MODEL
from .retraining import write_decision
from .tracking import use_experiment


def confirm_service(
    url: str, expected: str, timeout: float = 60, run_id: str | None = None
) -> dict:
    """Wait until the service reports `expected`. With `run_id`, the loaded run must match too.

    Version numbers repeat across registries (the local SQLite file and the Compose
    server both count 1, 2, 3). The run ID does not, so it proves the service loaded
    the model the rollback selected and not a same-numbered version elsewhere.
    """
    deadline = time.monotonic() + timeout
    with httpx.Client(timeout=2) as client:
        while time.monotonic() < deadline:
            try:
                health = client.get(url + "/health")
                info = client.get(url + "/model-info")
                if (
                    health.status_code == info.status_code == 200
                    and health.json()["model_version"] == expected
                    and info.json()["model_version"] == expected
                    and info.json()["source"] == "registry"
                    and (run_id is None or info.json()["run_id"] == run_id)
                ):
                    return info.json()
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
    raise RuntimeError("Service did not reload expected registry version " + expected)


def rollback(output: Path, url: str, restart, *, timeout: float = 60) -> dict:
    use_experiment()
    client = mlflow.MlflowClient()
    outgoing = client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS)
    previous = outgoing.tags.get("previous_champion")
    if not previous or previous == str(outgoing.version):
        raise ValueError("No distinct previous_champion recorded on the current version")
    # Fail before changing the alias if the old model cannot actually be loaded.
    mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}/{previous}")
    target_run_id = client.get_model_version(REGISTERED_MODEL, previous).run_id
    note = {
        "action": "rollback",
        "from_version": str(outgoing.version),
        "to_version": previous,
        "to_run_id": target_run_id,
        "status": "pending",
    }
    path = write_decision(output, note)
    try:
        client.set_registered_model_alias(REGISTERED_MODEL, CHAMPION_ALIAS, previous)
        restart()
        note["service"] = confirm_service(url, previous, timeout, run_id=target_run_id)
        note["status"] = "recovered"
    except Exception as error:
        note.update(status="failed", error=str(error))
        raise
    finally:
        path.write_text(json.dumps(note, indent=2) + "\n")
        client.log_artifact(outgoing.run_id, str(path), artifact_path="decisions")
    return note


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path("docs/decisions"))
    args = parser.parse_args()

    def restart():
        subprocess.run(
            [
                "docker",
                "compose",
                "-f",
                "docker-compose.yml",
                "-f",
                "docker-compose.monitoring.yml",
                "restart",
                "api",
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )

    print(json.dumps(rollback(args.output, args.url, restart), indent=2))


if __name__ == "__main__":
    main()
