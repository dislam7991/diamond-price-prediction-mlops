"""Stage 9 workflows keep their contract. These checks read YAML; they never call GitHub."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
# The workflows live at the repository root, one level above diamond-mlops/.
CANDIDATES = (ROOT / ".github" / "workflows", ROOT.parent / ".github" / "workflows")
WORKFLOWS = next((d for d in CANDIDATES if d.is_dir()), CANDIDATES[1])
PINNED_ACTION = re.compile(r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}$")


def load(name: str) -> dict:
    text = (WORKFLOWS / name).read_text()
    assert "latest" not in text.replace("ubuntu-latest", ""), name
    assert not re.search(r"AKIA[0-9A-Z]{16}", text), name  # no access key in Git
    workflow = yaml.safe_load(text)
    # PyYAML reads the bare `on:` key as boolean True.
    workflow["on"] = workflow.pop(True, workflow.get("on"))
    return workflow


def steps(job: dict) -> list[dict]:
    return job["steps"]


def uses(workflow: dict) -> list[str]:
    return [s["uses"] for job in workflow["jobs"].values() for s in steps(job) if "uses" in s]


def commands(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in steps(job))


@pytest.fixture(scope="module")
def ci():
    return load("ci.yml")


@pytest.fixture(scope="module")
def cd():
    return load("cd.yml")


def test_every_action_is_pinned_to_a_commit(ci, cd):
    for ref in uses(ci) + uses(cd):
        assert PINNED_ACTION.match(ref), ref


def test_ci_runs_on_every_pull_request_and_main_push_and_has_the_ct_triggers(ci):
    on = ci["on"]
    assert {"push", "pull_request", "schedule", "workflow_dispatch"} <= set(on)
    # Every pull request, with no paths filter: a required check must report.
    assert on["pull_request"] is None
    # Pushes to main only, when the project or this workflow changed: a branch push is
    # already tested by its pull request.
    assert on["push"]["branches"] == ["main"]
    assert set(on["push"]["paths"]) == {"diamond-mlops/**", ".github/workflows/ci.yml"}
    assert len(on["schedule"]) == 1
    assert re.fullmatch(r"[\d*/,-]+( [\d*/,-]+){4}", on["schedule"][0]["cron"])
    assert ci["permissions"] == {"contents": "read"}
    # Only pull-request runs share a group and cancel each other. A push to main, the schedule
    # and a manual run each get their own group: cd.yml waits for the main push run.
    concurrency = ci["concurrency"]
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
    assert "github.run_id" in concurrency["group"] and "github.ref" in concurrency["group"]


def test_ci_checks_the_code_before_it_trains(ci):
    check, model = ci["jobs"]["check"], ci["jobs"]["model"]
    assert check["runs-on"] == "ubuntu-24.04" and model["runs-on"] == "ubuntu-24.04"
    assert check["defaults"]["run"]["working-directory"] == "diamond-mlops"
    assert model["defaults"]["run"]["working-directory"] == "diamond-mlops"
    assert model["needs"] == "check"
    assert model["timeout-minutes"] <= 20
    assert "make lint" in commands(check) and "make test" in commands(check)
    pipeline = commands(model)
    for command in ("make install", "scripts/bootstrap_data.py", "make validate", "make train"):
        assert command in pipeline, command
    python = [s for s in steps(model) if "setup-python" in s.get("uses", "")][0]
    assert python["with"]["python-version"] == "3.12.14"
    assert python["with"]["cache"] == "pip"


def test_ci_quality_gate_blocks_and_reports(ci):
    model = ci["jobs"]["model"]
    gate = [s for s in steps(model) if s.get("id") == "gate"]
    assert gate, "the model job needs a step with id gate"
    assert "make gate" in gate[0]["run"]
    assert "continue-on-error" not in gate[0]  # a failed gate fails the job
    after = steps(model)[steps(model).index(gate[0]) + 1 :]
    summary = [s for s in after if "GITHUB_STEP_SUMMARY" in s.get("run", "")]
    comment = [s for s in after if "gh pr comment" in s.get("run", "")]
    assert summary and comment
    for step in summary + comment:
        assert "always()" in step["if"]  # the report is posted when the gate fails, too
    assert "models/gate.md" in comment[0]["run"]
    assert "--edit-last" in comment[0]["run"] and "--create-if-none" in comment[0]["run"]
    assert "github.event_name == 'pull_request'" in comment[0]["if"]
    assert "head.repo.full_name == github.repository" in comment[0]["if"]  # a fork has no token
    assert comment[0]["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert model["permissions"] == {"contents": "read", "pull-requests": "write"}
    upload = [s for s in after if "upload-artifact" in s.get("uses", "")]
    assert upload and "models/metrics.json" in upload[0]["with"]["path"]


def test_cd_publishes_only_after_a_green_ci_run_on_main_with_approval(cd):
    on = cd["on"]
    assert set(on) == {"workflow_run", "workflow_dispatch"}
    assert on["workflow_run"] == {
        "workflows": ["Diamond CI"],
        "types": ["completed"],
        "branches": ["main"],
    }
    assert cd["permissions"] == {"contents": "read"}
    assert "concurrency" not in cd  # the default group keeps one pending run and cancels the rest
    [publish] = cd["jobs"].values()
    condition = " ".join(publish["if"].split())
    assert "vars.ECR_REPOSITORY != ''" in condition  # skipped on a fork without AWS
    assert "github.ref == 'refs/heads/main'" in condition  # a manual run from a branch is refused
    assert "github.event.workflow_run.conclusion == 'success'" in condition
    assert "github.event.workflow_run.event == 'push'" in condition  # not the Monday schedule
    assert publish["environment"] == "production"
    assert publish["defaults"]["run"]["working-directory"] == "diamond-mlops"
    assert set(publish["env"]) == {
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_DEFAULT_REGION",
        "COMMIT",
    }
    assert publish["env"]["AWS_DEFAULT_REGION"] == "${{ vars.AWS_REGION }}"
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        assert publish["env"][name].startswith("${{ secrets.")
    tested = "${{ github.event.workflow_run.head_sha || github.sha }}"
    assert publish["env"]["COMMIT"] == tested
    checkout = [s for s in steps(publish) if "checkout" in s.get("uses", "")][0]
    assert checkout["with"]["ref"] == tested  # build the commit CI tested, not the latest main
    run = commands(publish)
    assert "make image" in run
    assert "scripts/push_ecr.sh" in run and "vars.ECR_REPOSITORY" in run
    assert "org.opencontainers.image.revision" in run  # the image names its commit


def test_cd_deploys_the_champion_release_to_lambda_by_digest(cd):
    # Stage 10: after the API image, the same job fetches the export, builds, pushes, deploys.
    [publish] = cd["jobs"].values()
    names = [step.get("name", "") for step in steps(publish)]
    first = names.index("Fetch the champion's export from S3")
    assert names.index("Push to ECR, tagged with the commit") < first
    deploy = steps(publish)[first:]
    assert len(deploy) == 5
    for step in deploy:
        # Skipped without a function, so a Stage 9 setup stays green.
        assert step["if"].startswith("vars.LAMBDA_FUNCTION != ''")
    # One run at a time updates the function, and no waiting run is cancelled.
    assert publish["concurrency"] == {
        "group": "diamond-cd-production",
        "cancel-in-progress": False,
        "queue": "max",
    }
    # A stale run (main has newer project files) builds and pushes, but never deploys.
    current = [step for step in deploy if step.get("id") == "current"][0]
    assert 'git diff --quiet "$COMMIT" FETCH_HEAD' in current["run"]
    assert "steps.current.outputs.deploy == 'true'" in deploy[-1]["if"]
    run = " ".join(" ".join(step["run"].split()) for step in deploy)
    assert 'scripts/fetch_release.sh "${{ vars.MODEL_BUCKET }}"' in run
    assert "models/champion.json" in run  # the version comes from the merged commit
    assert "make lambda-release PYTHON=python3" in run  # the job has no virtual environment
    assert "scripts/push_ecr.sh" in run and "diamond-api:lambda-v" in run
    assert "sed -n 's/^Digest: //p'" in run  # deploy the digest, never a tag
    assert 'scripts/deploy_lambda.sh "${{ vars.LAMBDA_FUNCTION }}"' in run
    assert "${{ steps.release.outputs.version }}" in deploy[-1]["run"]  # /health must match


def test_ci_checks_the_terraform_without_aws(ci):
    infra = ci["jobs"]["infra"]
    run = commands(infra)
    assert "scripts/install_terraform.sh" in run  # the pinned build, checksum checked
    assert "make tf-check" in run
    assert "secrets." not in str(infra)  # mocked provider: no AWS keys reach this job
