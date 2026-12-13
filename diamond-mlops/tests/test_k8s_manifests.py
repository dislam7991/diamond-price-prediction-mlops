"""Stage 8 manifests keep their contract. These checks read YAML; they need no cluster."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "k8s"


def manifests() -> dict[str, dict]:
    docs = {}
    for path in sorted(K8S.glob("*.yaml")):
        loaded = list(yaml.safe_load_all(path.read_text()))
        assert len(loaded) == 1, f"{path.name}: one object per file"
        docs[path.name] = loaded[0]
    return docs


@pytest.fixture(scope="module")
def objects():
    return manifests()


def container(deployment: dict) -> dict:
    containers = deployment["spec"]["template"]["spec"]["containers"]
    assert len(containers) == 1
    return containers[0]


def test_directory_applies_in_order_inside_one_namespace(objects):
    assert list(objects) == [
        "00-namespace.yaml",
        "10-configmap.yaml",
        "11-secret.example.yaml",
        "20-deployment.yaml",
        "21-service.yaml",
        "30-hpa.yaml",
        "40-deployment-canary.yaml",
    ]
    assert objects["00-namespace.yaml"]["kind"] == "Namespace"
    assert objects["00-namespace.yaml"]["metadata"]["name"] == "diamond"
    for name, obj in objects.items():
        if name != "00-namespace.yaml":
            assert obj["metadata"]["namespace"] == "diamond", name
    for path in K8S.glob("*.yaml"):
        assert "latest" not in path.read_text(), path.name


def test_configmap_selects_the_offline_bundle_and_secret_is_an_example(objects):
    assert objects["10-configmap.yaml"]["data"] == {"DIAMOND_MODEL_BUNDLE": "/models/champion"}
    secret = objects["11-secret.example.yaml"]
    assert secret["kind"] == "Secret" and secret["type"] == "Opaque"
    assert "data" not in secret  # readable example, not a base64 blob
    assert list(secret["stringData"]) == ["MLFLOW_TRACKING_TOKEN"]
    assert "example" in secret["stringData"]["MLFLOW_TRACKING_TOKEN"]


def test_stable_deployment_rolls_without_losing_a_request(objects):
    deployment = objects["20-deployment.yaml"]
    spec = deployment["spec"]
    assert spec["replicas"] == 3
    assert spec["selector"]["matchLabels"] == {"app": "diamond-api", "track": "stable"}
    assert spec["template"]["metadata"]["labels"] == spec["selector"]["matchLabels"]
    assert spec["strategy"] == {
        "type": "RollingUpdate",
        "rollingUpdate": {"maxSurge": 1, "maxUnavailable": 0},
    }
    assert spec["minReadySeconds"] >= 5
    pod = spec["template"]["spec"]
    assert pod["terminationGracePeriodSeconds"] >= 10
    assert pod["securityContext"] == {"runAsNonRoot": True, "runAsUser": 1000}
    api = container(deployment)
    assert re.fullmatch(r"diamond-api:v[0-9]+", api["image"])
    assert api["imagePullPolicy"] == "IfNotPresent"
    assert api["ports"] == [{"name": "http", "containerPort": 8000}]
    assert {"configMapRef": {"name": "diamond-api-config"}} in api["envFrom"]
    assert {"secretRef": {"name": "diamond-api-secret", "optional": True}} in api["envFrom"]
    assert api["readinessProbe"]["httpGet"] == {"path": "/health", "port": "http"}
    assert api["livenessProbe"]["httpGet"] == {"path": "/live", "port": "http"}
    readiness, liveness = api["readinessProbe"], api["livenessProbe"]
    assert liveness["initialDelaySeconds"] >= readiness["initialDelaySeconds"]
    resources = api["resources"]
    assert set(resources["requests"]) == set(resources["limits"]) == {"cpu", "memory"}
    assert resources["requests"]["cpu"] == "100m"
    assert api["lifecycle"]["preStop"]["exec"]["command"] == ["sleep", "5"]
    assert api["securityContext"]["allowPrivilegeEscalation"] is False
    assert api["securityContext"]["capabilities"] == {"drop": ["ALL"]}


def test_service_selects_every_track_on_one_port(objects):
    service = objects["21-service.yaml"]
    assert service["spec"]["type"] == "NodePort"
    assert service["spec"]["selector"] == {"app": "diamond-api"}  # stable and canary
    assert service["spec"]["ports"] == [
        {"name": "http", "port": 8000, "targetPort": "http", "nodePort": 30080}
    ]


def test_hpa_scales_the_stable_deployment_on_cpu(objects):
    hpa = objects["30-hpa.yaml"]
    assert hpa["apiVersion"] == "autoscaling/v2"
    assert hpa["spec"]["scaleTargetRef"] == {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "name": "diamond-api",
    }
    assert hpa["spec"]["minReplicas"] == 3 and hpa["spec"]["maxReplicas"] == 9
    assert hpa["spec"]["metrics"] == [
        {
            "type": "Resource",
            "resource": {
                "name": "cpu",
                "target": {"type": "Utilization", "averageUtilization": 50},
            },
        }
    ]


def test_canary_is_the_next_release_parked_at_zero(objects):
    stable, canary = objects["20-deployment.yaml"], objects["40-deployment-canary.yaml"]
    assert canary["metadata"]["name"] == "diamond-api-canary"
    assert canary["spec"]["replicas"] == 0
    assert canary["spec"]["selector"]["matchLabels"] == {"app": "diamond-api", "track": "canary"}
    labels = canary["spec"]["template"]["metadata"]["labels"]
    assert labels == canary["spec"]["selector"]["matchLabels"]
    stable_api, canary_api = container(stable), container(canary)
    assert canary_api["image"] != stable_api["image"]
    assert re.fullmatch(r"diamond-api:v[0-9]+", canary_api["image"])
    for key in ("ports", "envFrom", "readinessProbe", "livenessProbe", "resources", "lifecycle"):
        assert canary_api[key] == stable_api[key], key


def test_release_image_adds_only_the_export_and_bytecode():
    text = (ROOT / "docker" / "release.Dockerfile").read_text()
    assert re.search(r"^ARG BASE_IMAGE=diamond-api:local$", text, re.MULTILINE)
    assert re.search(r"^FROM \$\{BASE_IMAGE\}$", text, re.MULTILINE)
    assert "LABEL org.opencontainers.image.version=$MODEL_VERSION" in text
    assert "COPY model.json model.joblib /models/champion/" in text
    assert "ENV" not in text and "latest" not in text
    # Stage 10: root only to compile bytecode; the image ends as the service user again.
    users = re.findall(r"^USER (\S+)$", text, re.MULTILINE)
    assert users == ["root", "app"]
    assert re.search(r"^RUN python -m compileall .*/opt/venv/lib", text, re.MULTILINE)
    ignored = (ROOT / ".dockerignore").read_text().split()
    assert "k8s/" in ignored
