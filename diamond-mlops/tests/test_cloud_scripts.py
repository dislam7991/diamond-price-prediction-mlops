"""Stage 10: the fetch and deploy scripts, run against a stub `aws` command. No AWS account."""

import hashlib
import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ACCOUNT = "123456789012"
REPO = f"{ACCOUNT}.dkr.ecr.us-east-1.amazonaws.com/diamond-api"
NEW = f"{REPO}@sha256:{'b' * 64}"
OLD = f"{REPO}@sha256:{'a' * 64}"

# The stub plays the two AWS services the scripts call. S3 objects are files under $FAKE_S3;
# the function's image is a line in $FAKE_STATE.
STUB = r"""#!/usr/bin/env bash
set -euo pipefail
echo "$*" >> "$FAKE_LOG"
args=("$@")
[[ ${args[0]} == lambda ]] && args=("${args[@]:3}")  # drop: lambda --region <region>
case "${args[0]} ${args[1]:-}" in
  "s3 cp") src=${args[2]#s3://}; cp "$FAKE_S3/$src" "${args[3]}" ;;
  get-function\ *) cat "$FAKE_STATE" ;;
  update-function-code\ *) echo "${args[4]}" > "$FAKE_STATE"; echo InProgress ;;
  "wait function-updated-v2") ;;
  get-function-url-config\ *) printf '%s\tNONE\n' "$FAKE_URL" ;;
  *) echo "stub: unexpected $*" >&2; exit 9 ;;
esac
"""


@pytest.fixture
def stub(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "aws").write_text(STUB)
    (bin_dir / "aws").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_S3", str(tmp_path / "s3"))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "aws.log"))
    monkeypatch.setenv("FAKE_STATE", str(tmp_path / "image"))
    (tmp_path / "image").write_text(OLD + "\n")
    return tmp_path


def run(script, *args, cwd):
    return subprocess.run(
        ["bash", str(ROOT / "scripts" / script), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def project(tmp_path, version=1, run_id="run-1", tamper=False, export_version=None):
    """A checkout with a champion record, and an export of it in the fake bucket."""
    work = tmp_path / "work"
    (work / "models").mkdir(parents=True)
    record = {"registered_model": "diamond-price", "version": version, "run_id": run_id}
    (work / "models" / "champion.json").write_text(json.dumps(record))
    release = tmp_path / "s3" / "bucket" / "releases" / f"v{version}"
    release.mkdir(parents=True)
    (release / "model.joblib").write_bytes(b"model bytes")
    digest = hashlib.sha256(b"model bytes").hexdigest()
    identity = {
        "model_name": "diamond-price",
        "model_version": str(export_version or version),
        "alias": "champion",
        "run_id": run_id,
        "sha256": "0" * 64 if tamper else digest,
    }
    (release / "model.json").write_text(json.dumps(identity))
    return work


def test_fetch_downloads_the_export_the_record_names(stub):
    work = project(stub, version=3, run_id="run-3")
    result = run("fetch_release.sh", "bucket", cwd=work)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "models/release-v3"
    assert (work / "models" / "release-v3" / "model.joblib").read_bytes() == b"model bytes"
    assert "s3 cp s3://bucket/releases/v3/model.json" in (stub / "aws.log").read_text()


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"tamper": True}, "checksum"),
        ({"export_version": 2}, "the record says 1"),
    ],
)
def test_fetch_refuses_an_export_that_is_not_the_champion(stub, change, reason):
    work = project(stub, **change)
    result = run("fetch_release.sh", "bucket", cwd=work)
    assert result.returncode != 0
    assert reason in result.stderr


def test_fetch_refuses_a_run_that_differs_from_the_record(stub):
    work = project(stub, run_id="run-1")
    record = work / "models" / "champion.json"
    record.write_text(json.dumps({"version": 1, "run_id": "run-other"}))
    result = run("fetch_release.sh", "bucket", cwd=work)
    assert result.returncode != 0
    assert "the record says run-other" in result.stderr


@pytest.fixture
def unready_first(request):
    """How many /health requests answer 503 before the function is ready (a cold start)."""
    return getattr(request, "param", 0)


@pytest.fixture
def health_url(monkeypatch, unready_first):
    remaining = [unready_first]

    class Health(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (http.server's name)
            if remaining[0] > 0:
                remaining[0] -= 1
                body = json.dumps({"detail": "Model is not ready"}).encode()
                self.send_response(503)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps({"status": "ready", "model_version": "1"}).encode()
            self.send_response(200 if self.path == "/health" else 404)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/"
    monkeypatch.setenv("FAKE_URL", url)
    yield url
    server.shutdown()


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is a Stage 0 prerequisite")
def test_deploy_points_the_function_at_the_digest_and_checks_the_version(stub, health_url):
    result = run("deploy_lambda.sh", "diamond-api", NEW, "1", cwd=stub)
    assert result.returncode == 0, result.stderr
    assert f"Previous image: {OLD}" in result.stdout
    assert f"deploy_lambda.sh diamond-api {OLD}" in result.stdout  # the rollback command
    assert (stub / "image").read_text().strip() == NEW
    assert f"Deployed {NEW}" in result.stdout
    log = (stub / "aws.log").read_text()
    assert "update-function-code --function-name diamond-api --image-uri " + NEW in log
    assert "wait function-updated-v2" in log


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is a Stage 0 prerequisite")
@pytest.mark.parametrize("unready_first", [1], indirect=True)
def test_deploy_retries_a_cold_start_and_reads_only_the_ready_answer(stub, health_url):
    # A 503 then a 200: the retry succeeds, and only the 200 body is parsed.
    result = run("deploy_lambda.sh", "diamond-api", NEW, "1", cwd=stub)
    assert result.returncode == 0, result.stderr
    assert f"Deployed {NEW}" in result.stdout


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is a Stage 0 prerequisite")
def test_deploy_fails_when_the_function_serves_another_model(stub, health_url):
    result = run("deploy_lambda.sh", "diamond-api", NEW, "2", cwd=stub)
    assert result.returncode == 1
    assert "serves model version 1, expected 2" in result.stderr


def test_deploy_refuses_a_tag(stub):
    result = run("deploy_lambda.sh", "diamond-api", f"{REPO}:latest", cwd=stub)
    assert result.returncode == 2
    assert "Deploy by digest" in result.stderr
    assert not (stub / "aws.log").exists()
