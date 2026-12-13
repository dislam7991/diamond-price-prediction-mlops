"""Simulation only: original dataset prices arrive after their predictions."""

import argparse
from pathlib import Path

from diamond.feedback import export_recent, import_simulated_actuals
from diamond.prediction_log import database_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=database_path())
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--batches", nargs="+")
    args = parser.parse_args()
    print(
        "Simulated actuals added:",
        import_simulated_actuals(args.database, args.source, args.responses, args.batch),
    )
    if args.export:
        export_recent(args.database, args.export, args.batches or [args.batch])
