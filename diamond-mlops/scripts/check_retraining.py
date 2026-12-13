"""Offline Stage 12 acceptance: real HTTP, SQLite, MLflow, Prefect and a local DVC remote."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from prefect import flow

from diamond.config import CHAMPION_ALIAS, PROJECT_ROOT, REGISTERED_MODEL, load_params
from diamond.data import load_raw
from diamond.feedback import export_recent, import_simulated_actuals, live_report
from diamond.preprocess import clean, split
from diamond.recovery import confirm_service, rollback
from diamond.retraining import FEATURES
from diamond.tracking import use_experiment
from diamond.train import SKOPS_TRUSTED_TYPES, build_model, make_pipeline
from flows.evaluate_live import evaluate_live
from flows.retrain_flow import pull_data, retrain_flow


class LocalAPI:
    def __init__(self, output):
        self.output = output
        self.process = None
        self.log = (output / "api.log").open("w")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"

    def restart(self):
        self.stop()
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "api.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
            ],
            stdout=self.log,
            stderr=self.log,
        )

    def stop(self):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
            self.process = None

    def close(self):
        self.stop()
        self.log.close()


def register_drill_model(training, model_name, previous=None):
    """Explicit drill setup, bypassing the gate only in this disposable registry."""
    params = load_params()
    hyperparams = params["model"]["params"] if model_name == params["model"]["name"] else None
    pipe = make_pipeline(build_model(model_name, params["seed"], hyperparams))
    pipe.fit(training[FEATURES], training.price)
    with mlflow.start_run(run_name="SIMULATION-drill-" + model_name) as run:
        mlflow.set_tag("simulation", "disposable local incident/retraining drill")
        sample = training[FEATURES].head()
        model = mlflow.sklearn.log_model(
            pipe,
            name="model",
            input_example=sample,
            signature=infer_signature(sample, pipe.predict(sample)),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
    version = mlflow.register_model(model.model_uri, REGISTERED_MODEL)
    client = mlflow.MlflowClient()
    if previous:
        client.set_model_version_tag(
            REGISTERED_MODEL, version.version, "previous_champion", previous
        )
    client.set_registered_model_alias(REGISTERED_MODEL, CHAMPION_ALIAS, version.version)
    return str(version.version), run.info.run_id


def send(api, rows, output, batch):
    source = output / (batch + "-source.csv")
    rows = rows.copy()
    rows["row_id"] = rows.index
    rows.to_csv(source, index=False)
    responses = output / (batch + "-responses.jsonl")
    with httpx.Client(timeout=60) as client, responses.open("w") as handle:
        for start in range(0, len(rows), 500):
            chunk = rows.iloc[start : start + 500]
            response = client.post(
                api.url + "/predict/batch", json=chunk[FEATURES].to_dict("records")
            )
            response.raise_for_status()
            for row_id, prediction in zip(chunk.index, response.json(), strict=True):
                handle.write(
                    json.dumps(dict(row_id=int(row_id), status=200, response=prediction)) + "\n"
                )
    return source, responses


@flow(name="diamond-recovery-drill", retries=0)
def worker(output):
    use_experiment()
    cleaned = clean(load_raw())
    train, holdout, _, _ = split(cleaned)
    # Simulate a prior period missing 4,000 recently labeled training stones.
    recent_train = cleaned.loc[train.sample(4000, random_state=12).index]
    recent_eval = cleaned.loc[holdout.index]  # Fixed holdout; never enters training.
    previous_train = cleaned.loc[train.index.difference(recent_train.index, sort=False)]
    previous, _ = register_drill_model(previous_train, "HistGradientBoosting")
    database = Path(os.environ["DIAMOND_PREDICTION_DB"])
    api = LocalAPI(output)
    recent_dir = Path(tempfile.mkdtemp(prefix="recent-m12-", dir="data"))
    recent = recent_dir / "labeled.csv"
    local_config = Path(".dvc/config.local")
    saved_config = local_config.read_bytes() if local_config.exists() else None

    def dvc(*args):
        subprocess.run([sys.executable, "-m", "dvc", *args], check=True)

    try:
        api.restart()
        confirm_service(api.url, previous)
        for batch, rows in [("recent-training", recent_train), ("recent-evaluation", recent_eval)]:
            source, responses = send(api, rows, output, batch)
            assert live_report(database)["unlabeled"] == len(rows)
            assert import_simulated_actuals(database, source, responses, batch) == len(rows)
            assert import_simulated_actuals(database, source, responses, batch) == 0
        before = evaluate_live(str(database), str(output / "live-before.json"))
        export_recent(database, recent, ["recent-training", "recent-evaluation"])
        dvc("config", "--local", "cache.dir", str(output / "cache"))
        dvc("remote", "add", "--local", "m12-local", str(output / "remote"))
        dvc("commit", "data/raw/diamonds.csv.dvc")
        dvc("add", str(recent))
        dvc("push", "-r", "m12-local", "data/raw/diamonds.csv.dvc", str(recent) + ".dvc")
        # This run owns this cache and snapshot. Require a real remote download.
        shutil.rmtree(output / "cache")
        recent.unlink()
        attempts = []

        def transient_pull(*args, **kwargs):
            attempts.append(1)
            if len(attempts) < 3:
                raise subprocess.CalledProcessError(1, args[0], stderr="simulated network outage")
            return subprocess.run(*args, **kwargs)

        # Exercise Prefect's retry engine, shortening only delays in this acceptance check.
        with patch("flows.retrain_flow.subprocess", SimpleNamespace(run=transient_pull)):
            pull_data.with_options(retry_delay_seconds=[0, 0, 0])(str(recent), "m12-local")
        assert len(attempts) == 3
        rejected = retrain_flow(str(recent), "m12-local", "Ridge", str(output / "decisions"))
        assert rejected["decision"] == "rejected", rejected
        assert rejected["promoted_version"] is None
        promoted = retrain_flow(
            str(recent), "m12-local", "HistGradientBoosting", str(output / "decisions")
        )
        assert promoted["decision"] == "promoted", promoted
        version = promoted["promoted_version"]
        assert (
            promoted["metrics"]["holdout"]["challenger"]["mae"]
            < promoted["metrics"]["holdout"]["champion"]["mae"]
        )
        # Alias movement alone leaves the running API pinned to its prior version.
        with httpx.Client() as client:
            assert client.get(api.url + "/model-info").json()["model_version"] == previous
        api.restart()
        confirm_service(api.url, version)
        for batch, rows in [
            ("healthy", recent_eval),
            ("shifted", recent_eval[recent_eval.carat >= 2]),
        ]:
            source, responses = send(api, rows, output, batch)
            import_simulated_actuals(database, source, responses, batch)
        # Plant a bad model explicitly, outside the guarded retraining path.
        bad, _ = register_drill_model(previous_train, "Ridge", previous=version)
        api.restart()
        confirm_service(api.url, bad)
        source, responses = send(api, recent_eval, output, "incident")
        import_simulated_actuals(database, source, responses, "incident")
        incident = live_report(database)
        restored = rollback(output / "decisions", api.url, api.restart)
        assert restored["to_version"] == version
        source, responses = send(api, recent_eval, output, "recovered")
        import_simulated_actuals(database, source, responses, "recovered")
        recovered = evaluate_live(str(database), str(output / "live-after.json"))
        by_batch = {group["batch"]: group for group in recovered["groups"] if "batch" in group}
        assert by_batch["incident"]["mae"] > by_batch["healthy"]["mae"]
        assert by_batch["recovered"]["mae"] == by_batch["healthy"]["mae"]
        with httpx.Client() as client:
            metrics = client.get(api.url + "/metrics")
            metrics.raise_for_status()
            assert (
                'diamond_live_mae{batch="recovered",model_version="' + version + '"}'
                in metrics.text
            )
        result = {
            "status": "PASS",
            "source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "rejected": rejected,
            "promoted": promoted,
            "rollback": restored,
            "before": before,
            "incident": incident,
            "recovered": recovered,
            "scope": "local DVC remote, registry, Prefect, real HTTP API; no AWS or Docker Desktop",
        }
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print("PASS: rejected, promoted, stale process detected, rolled back, live error restored")
    finally:
        api.close()
        shutil.rmtree(recent_dir)
        if saved_config is None:
            local_config.unlink(missing_ok=True)
        else:
            local_config.write_bytes(saved_config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    output_root = PROJECT_ROOT / "monitoring" / "state"
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="m12-", dir=output_root))
    env = dict(
        os.environ,
        MLFLOW_TRACKING_URI=f"sqlite:///{output}/registry.db",
        DIAMOND_PREDICTION_DB=str(output / "predictions.sqlite3"),
        PREFECT_HOME=str(output / "prefect"),
        PREFECT_SERVER_ANALYTICS_ENABLED="false",
    )
    # A fixed offline bundle must not override this drill's disposable registry.
    env.pop("DIAMOND_MODEL_BUNDLE", None)
    # Prefect 3.8.7 treats an empty URL as a configured event endpoint.
    env.pop("PREFECT_API_URL", None)
    start = time.monotonic()
    subprocess.run(
        [sys.executable, "-m", "scripts.check_retraining", "--worker", str(output)],
        env=env,
        check=True,
    )
    print(f"Retraining evidence: {output} ({time.monotonic() - start:.0f}s)")


if __name__ == "__main__":
    main()
