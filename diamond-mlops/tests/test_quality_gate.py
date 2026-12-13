"""Stage 9: the CI quality gate blocks a worse model and reports why. No training here."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from diamond.config import PROJECT_ROOT, load_params
from diamond.register import check_metrics, thresholds
from scripts import quality_gate

GOOD = {
    "model": "HistGradientBoosting",
    "mae": 279.29,
    "rmse": 524.92,
    "r2": 0.9826,
    "n_test": 10755,
    "seed": 42,
}


def champion_for(params: dict, data: Path, **overrides) -> dict:
    record = {
        "version": 1,
        "mae": 279.29,
        "rmse": 524.92,
        "r2": 0.9826,
        "seed": params["seed"],
        "test_size": params["test_size"],
        "data_md5": hashlib.md5(data.read_bytes()).hexdigest(),
    }
    record.update(overrides)
    return record


@pytest.fixture
def data(tmp_path):
    path = tmp_path / "diamonds.csv"
    path.write_text("carat,price\n0.2,300\n")
    return path


def test_thresholds_come_from_params_yaml():
    params = load_params()
    assert params["quality_gate"] == {"max_mae": 300, "min_r2": 0.98}
    assert thresholds(params) == (300.0, 0.98)
    assert thresholds({}) == (300.0, 0.98)  # the Stage 4 defaults when the block is missing


def test_check_metrics_names_every_broken_rule():
    champion = {"mae": 280.0, "rmse": 520.0, "r2": 0.985}
    assert check_metrics({"mae": 280.0, "r2": 0.985}, champion) == []  # a tie passes
    # Reproduction on another machine differs by rounding units, far below the 1e-6 tolerance.
    assert check_metrics({"mae": 280.0 + 5e-13, "r2": 0.985}, champion) == []
    assert check_metrics({"mae": 280.0 + 2e-6, "r2": 0.985}, champion) != []
    reasons = check_metrics({"mae": 310.0, "r2": 0.97}, champion)
    assert len(reasons) == 3
    assert any("above 300" in r for r in reasons)
    assert any("below 0.98" in r for r in reasons)
    assert any("worse than champion 280.00" in r for r in reasons)
    assert check_metrics({"mae": float("nan"), "r2": 0.99}, None)[0] == "MAE and R2 must be finite"
    candidate = {"mae": 279.0, "rmse": 520.0, "r2": 0.99}
    strict = check_metrics(candidate, champion, require_improvement=True)
    assert strict == ["RMSE must be lower than the champion RMSE"]


def test_gate_passes_a_tie_and_blocks_a_worse_run(data):
    params = load_params()
    champion = champion_for(params, data)
    assert quality_gate.evaluate_gate(GOOD, champion, params, data) == []
    worse = {**GOOD, "mae": 285.0}
    assert quality_gate.evaluate_gate(worse, champion, params, data) == [
        "MAE 285.00 is worse than champion 279.29"
    ]
    planted = {**GOOD, "mae": 912.4, "r2": 0.83}
    reasons = quality_gate.evaluate_gate(planted, champion, params, data)
    assert len(reasons) == 3


def test_gate_without_a_champion_checks_thresholds_only(data):
    params = load_params()
    assert quality_gate.evaluate_gate(GOOD, None, params, data) == []
    assert quality_gate.evaluate_gate({**GOOD, "mae": 301.0}, None, params, data) == [
        "MAE 301.00 is above 300"
    ]


def test_gate_refuses_a_champion_from_another_holdout(data):
    params = load_params()
    other_seed = champion_for(params, data, seed=params["seed"] + 1)
    [reason] = quality_gate.evaluate_gate(GOOD, other_seed, params, data)
    assert "different holdout" in reason and "seed" in reason and "make register" in reason
    other_data = champion_for(params, data, data_md5="0" * 32)
    [reason] = quality_gate.evaluate_gate(GOOD, other_data, params, data)
    assert "raw data hash" in reason


def test_report_shows_verdict_numbers_and_reasons(data):
    params = load_params()
    champion = champion_for(params, data)
    report = quality_gate.report_markdown(GOOD, champion, [], params, "abc123")
    assert report.startswith("## Diamond quality gate: PASS")
    assert "| MAE | 279.29 | 279.29 | +0.00 | at most 300 |" in report
    assert "| R2 | 0.9826 | 0.9826 | +0.0000 | at least 0.98 |" in report
    assert "Champion v1" in report and "`abc123`" in report and "10,755 rows" in report
    reasons = ["MAE 912.40 is above 300"]
    bad = {**GOOD, "mae": 912.4}
    blocked = quality_gate.report_markdown(bad, champion, reasons, params, "abc123")
    assert blocked.startswith("## Diamond quality gate: FAIL")
    assert "Blocked because:\n- MAE 912.40 is above 300" in blocked
    first = quality_gate.report_markdown(GOOD, None, [], params, "abc123")
    assert "No champion recorded yet" in first


def test_cli_writes_the_report_and_exits_nonzero_when_blocked(tmp_path, data, monkeypatch):
    params = load_params()
    monkeypatch.setattr(quality_gate, "DATA_RAW", data)
    metrics = tmp_path / "metrics.json"
    record = tmp_path / "champion.json"
    report = tmp_path / "out" / "gate.md"
    record.write_text(json.dumps(champion_for(params, data)))
    metrics.write_text(json.dumps(GOOD))
    args = ["--metrics", str(metrics), "--champion", str(record), "--markdown", str(report)]
    assert quality_gate.main([*args, "--commit", "deadbeef"]) == 0
    assert "PASS" in report.read_text() and "`deadbeef`" in report.read_text()
    metrics.write_text(json.dumps({**GOOD, "mae": 912.4}))
    assert quality_gate.main([*args, "--commit", "deadbeef"]) == 1
    assert "FAIL" in report.read_text()  # the report is written before the failure exit
    record.unlink()
    assert quality_gate.main([*args, "--commit", "deadbeef"]) == 1  # thresholds still apply


@pytest.mark.parametrize("isolated", [False, True])
def test_promotion_and_gate_share_record_without_changing_isolated_baseline(tmp_path, isolated):
    # Use a disposable project so a broken override cannot overwrite the real baseline.
    course = tmp_path / "course"
    shutil.copytree(PROJECT_ROOT / "src", course / "src")
    (course / "scripts").mkdir()
    shutil.copy2(PROJECT_ROOT / "scripts/quality_gate.py", course / "scripts/quality_gate.py")
    shutil.copy2(PROJECT_ROOT / "params.yaml", course / "params.yaml")
    (course / "data/raw").mkdir(parents=True)
    (course / "data/raw/diamonds.csv").write_text("carat,price\n0.2,300\n")
    (course / "models").mkdir()
    baseline = course / "models/champion.json"
    baseline.write_text('{"sentinel": "committed baseline"}\n')
    original = baseline.read_bytes()
    (course / "models/metrics.json").write_text(json.dumps(GOOD))
    target = tmp_path / "evidence/champion.json" if isolated else baseline
    env = {**os.environ, "PYTHONPATH": str(course / "src")}
    env.pop("DIAMOND_CHAMPION_RECORD", None)
    if isolated:
        env["DIAMOND_CHAMPION_RECORD"] = str(target)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from types import SimpleNamespace
from diamond.config import DATA_RAW, load_params
from diamond.register import write_champion_record
from diamond.tracking import file_md5
from scripts import quality_gate
candidate = SimpleNamespace(info=SimpleNamespace(run_id="promoted-run"),
                            data=SimpleNamespace(metrics={"mae": 250.0, "rmse": 500.0, "r2": 0.99}))
tags = {"data_md5": file_md5(DATA_RAW), "git_commit": "test", "promoted_at": "test",
        "promotion_reason": "test"}
write_champion_record(candidate, 2, load_params(), tags)
raise SystemExit(quality_gate.main(["--commit", "test"]))
""",
        ],
        cwd=course,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "worse than champion 250.00" in result.stdout
    assert json.loads(target.read_text())["run_id"] == "promoted-run"
    if isolated:
        assert baseline.read_bytes() == original
