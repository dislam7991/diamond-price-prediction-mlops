"""Input drift is evidence for investigation, never proof of performance loss."""

import json
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import DriftedColumnsCount

from .config import NUMERIC_FEATURES, ORDINAL_FEATURES
from .data import load_raw
from .prediction_log import recent_predictions
from .preprocess import clean, split

FEATURES = NUMERIC_FEATURES + list(ORDINAL_FEATURES)


def reference_and_pool():
    """Stable cleaned-row IDs; reference/train and traffic/evaluation never overlap."""
    cleaned = clean(load_raw())
    train, evaluation, _, _ = split(cleaned)
    reference = cleaned.loc[train.index].copy()
    pool = cleaned.loc[evaluation.index].copy()
    reference["row_id"] = reference.index
    pool["row_id"] = pool.index
    return reference, pool


def simulated_batch(kind: str, count: int = 1000, seed: int = 42) -> pd.DataFrame:
    if count < 1:
        raise ValueError("count must be positive")
    _, pool = reference_and_pool()
    if kind == "shifted":
        # Real large diamonds retain their dimensions, price and source row identity.
        pool = pool[pool.carat >= pool.carat.quantile(0.8)]
    elif kind not in {"normal", "invalid", "concept"}:
        raise ValueError(f"Unknown batch: {kind}")
    batch = pool.sample(count, replace=True, random_state=seed).copy()
    if kind == "invalid":
        batch["carat"] = -1.0
    if kind == "concept":
        batch["price"] *= 1.2
        batch["synthetic_label_rule"] = "fictional price = original price * 1.2"
    return batch


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, output: Path) -> dict:
    if len(current) < 100:
        raise ValueError("Need at least 100 successful predictions for this report")
    definition = DataDefinition(
        numerical_columns=NUMERIC_FEATURES, categorical_columns=list(ORDINAL_FEATURES)
    )
    ref = Dataset.from_pandas(reference[FEATURES], data_definition=definition)
    cur = Dataset.from_pandas(current[FEATURES], data_definition=definition)
    result = Report([DriftedColumnsCount()]).run(cur, ref)
    output.mkdir(parents=True, exist_ok=True)
    result.save_html(str(output / "drift.html"))
    result.save_json(str(output / "drift.json"))
    payload = json.loads(result.json())
    value = payload["metrics"][0]["value"]
    share = float(value["share"])
    summary = {
        "rows": len(current),
        "drift_share": share,
        "threshold": 0.3,
        "alert": share > 0.3,
        "features": FEATURES,
        "interpretation": "Input drift only; real prices are needed to measure performance.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def monitor(database: Path, output: Path, limit: int = 1000) -> dict:
    reference, _ = reference_and_pool()
    current = pd.DataFrame(recent_predictions(database, limit))
    return drift_report(reference, current, output)
