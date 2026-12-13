"""Check actual local retries and two scheduled runs in a disposable clone.

The check temporarily changes raw data, restores it, and retains local logs.
It stops its own server and serve process even if an assertion fails.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from mlflow import MlflowClient

from diamond.config import CHAMPION_ALIAS, DATA_RAW, EXPERIMENT_NAME, REGISTERED_MODEL
from diamond.register import current_champion
from diamond.tracking import use_experiment

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "orchestration-evidence"
PYTHON = str(ROOT / ".venv/bin/python")
TASKS = {"validate_data", "train_model", "evaluate_model", "register_if_better"}
TARGETS = {"mae": 279.29262903257705, "rmse": 524.9243546483148, "r2": 0.982563973914643}


def wait_for(check, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(1)
    raise TimeoutError("Local Prefect acceptance check timed out")


def main():
    EVIDENCE.mkdir(exist_ok=True)
    (EVIDENCE / "result.json").unlink(missing_ok=True)
    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    if dirty:
        raise AssertionError("Acceptance requires a clean committed source checkout")
    # A separate Prefect database makes API run counts independent of prior checks.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    api = f"http://127.0.0.1:{port}/api"
    env = {
        **os.environ,
        "PREFECT_HOME": str(EVIDENCE / f"prefect-{time.time_ns()}"),
        "PREFECT_API_URL": api,
        "PREFECT_SERVER_ANALYTICS_ENABLED": "false",
        "PREFECT_SERVER_SERVICES_SCHEDULER_LOOP_SECONDS": "2",
        "PREFECT_RUNNER_POLL_FREQUENCY": "2",
    }
    processes = []
    handles = []
    serve = None

    def start(command, name):
        handle = (EVIDENCE / name).open("w")
        handles.append(handle)
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        processes.append(process)
        return process

    def request(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            api + path, data=data, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            return json.load(response)

    def runs():
        return request("/flow_runs/filter", {})

    def tasks(flow_id):
        return request("/task_runs/filter", {"flow_runs": {"id": {"any_": [flow_id]}}})

    def complete_tasks(run):
        found = tasks(run["id"])
        return (
            len(found) == 4
            and {task["name"].rsplit("-", 1)[0] for task in found} == TASKS
            and all(task["state"]["type"] == "COMPLETED" for task in found)
        )

    use_experiment()
    client = MlflowClient()
    experiment_id = client.get_experiment_by_name(EXPERIMENT_NAME).experiment_id
    prior_runs = {run.info.run_id for run in client.search_runs([experiment_id])}
    champion_before_retry = current_champion(client)
    try:
        server = start(
            [
                str(ROOT / ".venv/bin/prefect"),
                "server",
                "start",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            "server.log",
        )

        def healthy():
            if server.poll() is not None:
                raise RuntimeError("Prefect server stopped; see orchestration-evidence/server.log")
            try:
                return request("/health")
            except (OSError, urllib.error.URLError):
                return False

        wait_for(healthy, timeout=120)
        raw = DATA_RAW.read_bytes()
        try:
            # A negative price must fail raw validation before any training starts.
            lines = raw.decode().splitlines()
            header = lines[0].split(",")
            row = lines[1].split(",")
            row[header.index("price")] = "-1"
            lines[1] = ",".join(row)
            DATA_RAW.write_text("\n".join(lines) + "\n")
            bad = start([PYTHON, "-m", "flows.training_flow"], "bad-data.log")
            if bad.wait(timeout=120) == 0:
                raise AssertionError("Bad data flow incorrectly succeeded")
            bad_runs = wait_for(lambda: [run for run in runs() if run["state"]["type"] == "FAILED"])
            bad_tasks = wait_for(lambda: tasks(bad_runs[0]["id"]))
            assert len(bad_tasks) == 1 and bad_tasks[0]["run_count"] == 3
            assert {run.info.run_id for run in client.search_runs([experiment_id])} == prior_runs
        finally:
            DATA_RAW.write_bytes(raw)

        retry = start([PYTHON, "-m", "flows.training_flow", "--simulate-failure"], "retry.log")
        assert retry.wait(timeout=180) == 0, "Retry flow failed; see retry.log"
        good = wait_for(lambda: [run for run in runs() if run["state"]["type"] == "COMPLETED"])
        retry_run = good[0]
        wait_for(lambda: complete_tasks(retry_run))
        validation = next(
            task for task in tasks(retry_run["id"]) if task["name"].startswith("validate_data-")
        )
        assert validation["run_count"] == 2
        assert (
            "Demonstration: transient input failure on attempt 1"
            in (EVIDENCE / "retry.log").read_text()
        )
        champion = current_champion(client)
        assert champion is not None
        champion_version = champion.version

        serve = start([PYTHON, "-m", "flows.serve", "--interval", "20"], "serve.log")

        def scheduled_done():
            if serve.poll() is not None:
                raise RuntimeError("Serve process stopped; see orchestration-evidence/serve.log")
            scheduled = [run for run in runs() if run.get("auto_scheduled")]
            assert not any(
                run["state"]["type"] == "FAILED" for run in scheduled
            ), "Scheduled flow failed"
            done = [run for run in scheduled if run["state"]["type"] == "COMPLETED"]
            return (
                done[:2]
                if len(done) >= 2 and all(complete_tasks(run) for run in done[:2])
                else False
            )

        scheduled = wait_for(scheduled_done, timeout=240)
        completed = [retry_run, *scheduled]
        model_runs = []
        model_lineage = {}
        for run in completed:
            matching = client.search_runs(
                [experiment_id], filter_string=f"tags.prefect_flow_run_id = '{run['id']}'"
            )
            assert len(matching) == 1
            model = matching[0]
            for metric, expected in TARGETS.items():
                assert abs(model.data.metrics[metric] - expected) < 1e-6
            assert model.data.tags["data_md5"] == "d25dba43d0c7286e246a5e05e8e13605"
            assert model.data.tags["git_commit"] == source_commit
            assert model.data.tags["git_dirty"] == "false"
            assert model.data.params["seed"] == "42"
            model_runs.append(model.info.run_id)
            model_lineage[model.info.run_id] = {
                key: model.data.tags[key]
                for key in ("git_commit", "git_dirty", "data_md5", "prefect_flow_run_id")
            }
        assert len(set(model_runs)) == 3
        retry_was_tie = False
        if champion_before_retry is not None:
            previous = client.get_run(champion_before_retry.run_id)
            candidate = client.get_run(model_runs[0])
            retry_was_tie = all(
                previous.data.metrics[key] == candidate.data.metrics[key] for key in TARGETS
            )
            if retry_was_tie:
                assert champion_version == champion_before_retry.version
                assert champion.run_id == champion_before_retry.run_id
        assert (
            client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS).version
            == champion_version
        )
        evidence = {
            "source_commit": source_commit,
            "model_lineage": model_lineage,
            "retry_flow": retry_run["id"],
            "validation_attempts": 2,
            "bad_data_flow": bad_runs[0]["id"],
            "bad_data_attempts": 3,
            "scheduled_flows": [run["id"] for run in scheduled],
            "mlflow_runs": model_runs,
            "champion_version": champion_version,
            "champion_before_retry": (
                champion_before_retry.version if champion_before_retry else None
            ),
            "retry_was_tie": retry_was_tie,
            "metrics": client.get_run(model_runs[-1]).data.metrics,
            "status": "PASS",
        }
    finally:
        pause_error = None
        for process in reversed(processes):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
            if process is serve:
                try:
                    deployments = request("/deployments/filter", {})
                    if not deployments or not all(item["paused"] for item in deployments):
                        raise AssertionError("Stopped serve process left the deployment unpaused")
                except Exception as error:
                    pause_error = error  # Stop the server before reporting a pause failure.
        for handle in handles:
            handle.close()
        if pause_error is not None:
            raise pause_error
    evidence["deployment_paused"] = True
    (EVIDENCE / "result.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
