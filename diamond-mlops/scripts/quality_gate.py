"""Stage 9: the quality gate that CI runs after `make train`.

    python scripts/quality_gate.py             # models/metrics.json against models/champion.json
    python scripts/quality_gate.py --markdown models/gate.md --commit <sha>

The offline model gate is in docs/problem-framing.md. A fresh training run passes when, on
the holdout: MAE is at most `quality_gate.max_mae` and R2 is at least `quality_gate.min_r2`
(both in params.yaml), and MAE is no worse than the champion recorded in models/champion.json.
A tie passes, as in Stage 4. Exit code 0 means pass; 1 means the change is blocked.

The champion record must describe the same holdout: same seed, test size and raw data.
A record from another holdout is a failure, because the two numbers cannot be compared.
Re-promote with `make register` on the current data and commit the new record.

The markdown report is written before the exit code, so CI can post it on the pull request
and in the job summary whether the gate passed or failed.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

from diamond.config import CHAMPION_RECORD_PATH, DATA_RAW, METRICS_PATH, load_params
from diamond.register import check_metrics, thresholds
from diamond.tracking import file_md5


def load_champion(path: Path) -> dict | None:
    """Return the champion record, or None when no champion was recorded yet."""
    if not path.exists():
        return None
    return json.loads(path.read_text())


def holdout_mismatch(champion: dict, params: dict, data_path: Path) -> list[str]:
    """Name every way the champion's holdout differs from the current one."""
    reasons = []
    if champion.get("seed") != params["seed"]:
        reasons.append(f"seed {champion.get('seed')} (now {params['seed']})")
    if champion.get("test_size") != params["test_size"]:
        reasons.append(f"test_size {champion.get('test_size')} (now {params['test_size']})")
    if data_path.exists() and champion.get("data_md5") != file_md5(data_path):
        reasons.append("raw data hash")
    return reasons


def evaluate_gate(
    metrics: dict, champion: dict | None, params: dict, data_path: Path | None = None
) -> list[str]:
    """Return the reasons this run is blocked. An empty list means it passes."""
    data_path = DATA_RAW if data_path is None else data_path
    max_mae, min_r2 = thresholds(params)
    if champion is None:
        return check_metrics(metrics, None, max_mae=max_mae, min_r2=min_r2)
    mismatch = holdout_mismatch(champion, params, data_path)
    if mismatch:
        return [
            "champion v{} was scored on a different holdout: {}. Run `make register` on the "
            "current data and commit models/champion.json".format(
                champion.get("version", "?"), ", ".join(mismatch)
            )
        ]
    return check_metrics(metrics, champion, max_mae=max_mae, min_r2=min_r2)


def _fmt(value, digits: int) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    return f"{value:,.{digits}f}"


def _delta(current, previous, digits: int) -> str:
    if previous is None or current is None:
        return ""
    return f"{current - previous:+,.{digits}f}"


def report_markdown(
    metrics: dict, champion: dict | None, failures: list[str], params: dict, commit: str
) -> str:
    """The pull-request comment: verdict first, then the numbers next to the champion."""
    max_mae, min_r2 = thresholds(params)
    verdict = "PASS" if not failures else "FAIL"
    title = f"## Diamond quality gate: {verdict}"
    label = f"Champion v{champion['version']}" if champion else "Champion"
    rows = [
        "| Metric | This run | " + label + " | Change | Limit |",
        "|---|---|---|---|---|",
    ]
    for key, digits, limit in (
        ("mae", 2, f"at most {max_mae:,.0f}"),
        ("rmse", 2, "none (reported)"),
        ("r2", 4, f"at least {min_r2}"),
    ):
        current = metrics.get(key)
        previous = champion.get(key) if champion else None
        rows.append(
            f"| {key.upper()} | {_fmt(current, digits)} | {_fmt(previous, digits)} "
            f"| {_delta(current, previous, digits)} | {limit} |"
        )
    lines = [title, "", *rows, ""]
    n_test = metrics.get("n_test")
    rows_text = f"{n_test:,} rows" if isinstance(n_test, int) else "holdout size unknown"
    lines.append(
        f"Model `{metrics.get('model', '?')}`, holdout {rows_text}, "
        f"seed {metrics.get('seed', '?')}, commit `{commit}`."
    )
    if champion is None:
        lines.append("No champion recorded yet (`models/champion.json`): thresholds only.")
    if failures:
        lines.append("")
        lines.append("Blocked because:")
        lines.extend(f"- {reason}" for reason in failures)
    return "\n".join(lines) + "\n"


def current_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply the offline model gate to a training run.")
    parser.add_argument("--metrics", type=Path, default=METRICS_PATH)
    parser.add_argument("--champion", type=Path, default=CHAMPION_RECORD_PATH)
    parser.add_argument("--markdown", type=Path, default=None, help="write the report here")
    parser.add_argument("--commit", default=None, help="the commit named in the report")
    args = parser.parse_args(argv)

    params = load_params()
    metrics = json.loads(args.metrics.read_text())
    champion = load_champion(args.champion)
    failures = evaluate_gate(metrics, champion, params)
    report = report_markdown(metrics, champion, failures, params, args.commit or current_commit())
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(report)
    print(report, end="")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
