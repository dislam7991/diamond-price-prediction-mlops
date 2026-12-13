"""Run after a traffic batch; a drift alert starts a human investigation."""

import argparse
from pathlib import Path

from prefect import flow, get_run_logger

from diamond.monitoring import monitor
from diamond.prediction_log import database_path


@flow(name="diamond-monitor")
def monitor_flow(database: str, output: str, limit: int = 1000):
    summary = monitor(Path(database), Path(output), limit)
    logger = get_run_logger()
    if summary["alert"]:
        logger.warning(
            "DRIFT ALERT: share=%.3f; investigate before retraining", summary["drift_share"]
        )
    else:
        logger.info("No drift alert: share=%.3f", summary["drift_share"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", default=str(database_path()))
    parser.add_argument("--output", default="monitoring/reports/latest")
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()
    monitor_flow(args.database, args.output, args.limit)
