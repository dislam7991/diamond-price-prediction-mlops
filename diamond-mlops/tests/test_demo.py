"""The end-to-end demo keeps its contract: the demo script runs every required part, and the
architecture document names every required tool. These checks need no Docker, Terraform or data."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "scripts" / "demo.sh"
ARCHITECTURE = ROOT / "docs" / "architecture.md"

# The required parts of the system, and the command or
# file in this repository that is the evidence for each one.
REQUIRED_PART_COMMANDS = {
    "validated and versioned data": ["make validate", ".venv/bin/dvc dag"],
    "tracked experiments and a registered champion": ["make register"],
    "orchestrated training pipeline": ["flows.training_flow"],
    "tested API and batch job": ["make api", "scripts/batch_score.py", "/predict/batch"],
    "container": ["make image", "make lambda-check"],
    "CI quality gate": ["make gate"],
    "infrastructure in Terraform": ["make tf-check"],
    "monitoring with a drift report": ["make monitoring-check"],
    "feedback loop and rollback": ["make retraining-check"],
}
REQUIRED_TOOLS = [
    "pandera",
    "DVC",
    "MLflow",
    "Prefect",
    "FastAPI",
    "Docker",
    "Kubernetes",
    "GitHub Actions",
    "Terraform",
    "Lambda",
    "Prometheus",
    "Grafana",
    "Evidently",
]


def test_demo_script_parses():
    subprocess.run(["bash", "-n", str(DEMO)], check=True)
    text = DEMO.read_text()
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text


@pytest.mark.parametrize("part", sorted(REQUIRED_PART_COMMANDS))
def test_demo_runs_every_required_part(part):
    text = DEMO.read_text()
    for command in REQUIRED_PART_COMMANDS[part]:
        assert command in text, f"{part}: {command} is not in scripts/demo.sh"


def test_demo_shows_a_failed_quality_check_and_a_recovery():
    text = DEMO.read_text()
    # The planted bad change must be blocked and then undone.
    assert "max_iter: 400/max_iter: 20" in text
    assert "Diamond quality gate: FAIL" in text
    assert "git checkout -- params.yaml" in text
    # The Stage 12 drill is the recovery evidence; its result must be checked, not only run.
    assert "recovery.json" in text and "to_version" in text


def test_demo_never_touches_aws_and_restores_the_committed_champion():
    text = DEMO.read_text()
    for forbidden in ("terraform apply", "aws lambda", "push_ecr.sh", "deploy_lambda.sh"):
        assert forbidden not in text
    assert "git checkout -- models/champion.json" in text


def test_architecture_has_one_diagram_and_a_reason_for_each_tool():
    text = ARCHITECTURE.read_text()
    assert text.count("```mermaid") == 1
    diagram = re.search(r"```mermaid\n(.*?)```", text, re.DOTALL).group(1)
    assert diagram.startswith("flowchart")
    for tool in REQUIRED_TOOLS:
        assert tool in text, f"{tool} is not in docs/architecture.md"
    # The table of reasons: one row per tool, the "why" and "instead of" cells filled.
    section = text.split("## Each tool, and why")[1].split("\n## ")[0]
    rows = [line.split("|")[1:-1] for line in section.splitlines() if line.startswith("| ")]
    reasons = [cells for cells in rows[2:] if cells[-1].strip().isdigit()]
    assert len(reasons) >= len(REQUIRED_TOOLS)
    assert all(cells[2].strip() and cells[3].strip() for cells in reasons)
    assert "## Sources" in text


def test_architecture_names_files_that_exist():
    text = ARCHITECTURE.read_text()
    pattern = r"`((?:api|docs|flows|infra|k8s|monitoring|scripts|src)/[\w./-]+)`"
    for path in sorted(set(re.findall(pattern, text))):
        assert (ROOT / path).exists(), f"docs/architecture.md names {path}, which does not exist"
