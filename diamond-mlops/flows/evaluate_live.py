"""Measure delayed-label error per immutable model version and traffic batch."""

import argparse
import json
from pathlib import Path

from prefect import flow

from diamond.feedback import live_report
from diamond.prediction_log import database_path


@flow(name="diamond-live-error", retries=0)
def evaluate_live(database: str, output: str) -> dict:
    report = live_report(Path(database))
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=str(database_path()))
    parser.add_argument("--output", default="monitoring/reports/live.json")
    args = parser.parse_args()
    evaluate_live(args.database, args.output)
