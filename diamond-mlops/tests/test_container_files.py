"""Stage 7 container files keep their contract. These checks need no Docker daemon."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def read(name: str) -> str:
    return (ROOT / name).read_text()


def pins(name: str) -> dict[str, str]:
    return dict(re.findall(r"^([a-z0-9_.-]+)==([^\s\;]+)", read(name), re.MULTILINE))


def test_dockerfile_is_multi_stage_pinned_and_non_root():
    text = read("Dockerfile")
    stages = re.findall(r"^FROM\s+\S+\s+AS\s+(\S+)", text, re.MULTILINE)
    assert stages == ["builder", "runtime"]
    assert re.search(
        r"^ARG PYTHON_IMAGE=python:3\.12-slim-bookworm@sha256:[0-9a-f]{64}$", text, re.MULTILINE
    )
    assert "latest" not in text
    assert "COPY --from=builder /opt/venv /opt/venv" in text
    assert "LABEL org.opencontainers.image.revision=$GIT_REVISION" in text
    assert "--chown" not in text  # source stays root-owned; the service user only reads it
    assert re.search(r"^USER app$", text, re.MULTILINE)
    assert re.search(r"^HEALTHCHECK ", text, re.MULTILINE)
    assert 'CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]' in text
    # Configuration is given at run time. The image must not choose a registry.
    assert "MLFLOW_TRACKING_URI=" not in text


def test_dockerignore_keeps_local_state_out_of_the_image():
    ignored = {
        line.strip()
        for line in read(".dockerignore").splitlines()
        if line.strip() and not line.startswith("#")
    }
    required = {".venv/", ".git/", "data/", "models/", "mlflow.db", "mlartifacts/", ".env"}
    assert required <= ignored


def test_serving_lock_matches_the_training_lock():
    training, serving = pins("requirements.txt"), pins("requirements-api.txt")
    assert {"mlflow-skinny", "scikit-learn", "fastapi", "uvicorn", "skops"} <= set(serving)
    assert "mlflow" not in serving  # the client only; the server runs in its own container
    assert set(serving) <= set(training)
    assert {name: training[name] for name in serving} == serving


def test_compose_pins_images_and_waits_for_a_healthy_registry():
    compose = yaml.safe_load(read("docker-compose.yml"))
    services = compose["services"]
    assert set(services) == {"mlflow", "api"}
    assert re.fullmatch(
        r"ghcr\.io/mlflow/mlflow:v3\.16\.1@sha256:[0-9a-f]{64}", services["mlflow"]["image"]
    )
    assert "healthcheck" in services["mlflow"]
    command = services["mlflow"]["command"]
    assert "mlflow:*" in command[command.index("--allowed-hosts") + 1]
    assert "/mlflow" in " ".join(services["mlflow"]["volumes"])
    assert services["api"]["build"]["context"] == "."
    assert services["api"]["build"]["args"] == {"GIT_REVISION": "${GIT_REVISION:-unknown}"}
    assert services["api"]["image"] == "diamond-api:local"
    assert services["api"]["platform"] == "linux/amd64"
    assert services["api"]["environment"] == {"MLFLOW_TRACKING_URI": "http://mlflow:5000"}
    assert services["api"]["depends_on"] == {"mlflow": {"condition": "service_healthy"}}
    for service in services.values():
        ports = service.get("ports")
        assert ports and all(str(port).startswith("127.0.0.1:") for port in ports)
    assert "mlflow-data" in compose["volumes"]
    assert "latest" not in read("docker-compose.yml")


def test_push_script_tags_with_the_commit_and_logs_in_through_stdin():
    text = read("scripts/push_ecr.sh")
    assert text.startswith("#!/usr/bin/env bash")
    assert "set -euo pipefail" in text
    assert "aws ecr get-login-password" in text
    assert "--password-stdin" in text
    assert "org.opencontainers.image.revision" in text  # the tag comes from the image, not HEAD
    assert "docker tag" in text and "docker push" in text
    assert "docker logout" in text
    assert not re.search(r"AKIA[0-9A-Z]{16}", text)
