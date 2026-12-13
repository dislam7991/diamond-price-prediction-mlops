"""Delayed, simulated labels join immutable prediction IDs, never row order alone."""

import json
import math
from pathlib import Path

import pandas as pd
from prometheus_client.core import GaugeMetricFamily

from .config import NUMERIC_FEATURES, ORDINAL_FEATURES
from .prediction_log import connect

FEATURES = NUMERIC_FEATURES + list(ORDINAL_FEATURES)


def feedback_connection(database: Path):
    connection = connect(database)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS actuals ("
        "prediction_id TEXT PRIMARY KEY REFERENCES predictions(prediction_id), "
        "row_id INTEGER NOT NULL, batch TEXT NOT NULL, actual REAL NOT NULL, "
        "label_rule TEXT NOT NULL)"
    )
    return connection


def add_actuals(database: Path, rows: list[dict]) -> int:
    """Accept an atomic batch; replay is safe, conflicting labels need investigation."""
    connection = feedback_connection(database)
    inserted = 0
    try:
        with connection:
            for row in rows:
                if not math.isfinite(row["actual"]) or row["actual"] <= 0:
                    raise ValueError("Actual prices must be finite and positive")
                values = tuple(
                    row[key] for key in ("prediction_id", "row_id", "batch", "actual", "label_rule")
                )
                old = connection.execute(
                    "SELECT prediction_id, row_id, batch, actual, label_rule FROM actuals "
                    "WHERE prediction_id=?",
                    (row["prediction_id"],),
                ).fetchone()
                if old is not None and old != values:
                    raise ValueError("Conflicting actual for " + row["prediction_id"])
                if old is None:
                    connection.execute("INSERT INTO actuals VALUES (?,?,?,?,?)", values)
                    inserted += 1
    finally:
        connection.close()
    return inserted


def import_simulated_actuals(database: Path, source: Path, responses: Path, batch: str) -> int:
    """Import Stage 11/12 manifests; verify source identity against logged API inputs."""
    frame = pd.read_csv(source)
    receipts = [json.loads(line) for line in responses.read_text().splitlines()]
    if len(frame) != len(receipts):
        raise ValueError("Source and response counts differ")
    rows = []
    connection = feedback_connection(database)
    try:
        for (_, row), receipt in zip(frame.iterrows(), receipts, strict=True):
            if receipt["status"] != 200:
                continue
            if int(row.row_id) != receipt["row_id"]:
                raise ValueError("Source row ID differs from response receipt")
            prediction_id = receipt["response"]["prediction_id"]
            logged = connection.execute(
                "SELECT inputs, model_version FROM predictions WHERE prediction_id=?",
                (prediction_id,),
            ).fetchone()
            if logged is None or logged[1] != receipt["response"]["model_version"]:
                raise ValueError("Unknown prediction or different model version")
            inputs = json.loads(logged[0])
            for feature in FEATURES:
                actual, expected = inputs[feature], row[feature]
                if isinstance(expected, str):
                    matches = actual == expected
                else:
                    matches = math.isclose(actual, expected, rel_tol=1e-12)
                if not matches:
                    raise ValueError("Source features differ from logged prediction")
            rows.append(
                dict(
                    prediction_id=prediction_id,
                    row_id=int(row.row_id),
                    batch=batch,
                    actual=float(row.price),
                    label_rule=str(
                        row.get(
                            "synthetic_label_rule",
                            "simulation: original dataset price delivered later",
                        )
                    ),
                )
            )
    finally:
        connection.close()
    return add_actuals(database, rows)


def joined_actuals(database: Path) -> pd.DataFrame:
    connection = feedback_connection(database)
    try:
        return pd.read_sql_query(
            "SELECT p.prediction_id, p.model_version, p.inputs, p.prediction, "
            "a.row_id, a.batch, a.actual, a.label_rule FROM predictions p "
            "JOIN actuals a ON p.prediction_id=a.prediction_id ORDER BY p.sequence",
            connection,
        )
    finally:
        connection.close()


def live_report(database: Path) -> dict:
    frame = joined_actuals(database)
    connection = feedback_connection(database)
    try:
        total = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    finally:
        connection.close()
    groups = []
    for keys in (["model_version"], ["model_version", "batch"]):
        for identity, group in frame.groupby(keys):
            groups.append(
                dict(zip(keys, identity, strict=True))
                | {
                    "rows": len(group),
                    "mae": float((group.actual - group.prediction).abs().mean()),
                    "rmse": float(((group.actual - group.prediction) ** 2).mean() ** 0.5),
                }
            )
    return {
        "predictions": total,
        "labeled": len(frame),
        "unlabeled": total - len(frame),
        "coverage": len(frame) / total if total else 0.0,
        "groups": groups,
    }


def export_recent(database: Path, output: Path, batches: list[str]) -> None:
    """Write only selected cohorts; reject conflicting prices for the same source row."""
    frame = joined_actuals(database)
    frame = frame[frame.batch.isin(batches)]
    if frame.empty:
        raise ValueError("No labeled predictions in selected batches")
    rows = [
        dict(json.loads(row.inputs), row_id=int(row.row_id), price=row.actual)
        for row in frame.itertuples()
    ]
    recent = pd.DataFrame(rows).drop_duplicates()
    if recent.row_id.duplicated().any():
        raise ValueError("Conflicting recent labels for a source row")
    output.parent.mkdir(parents=True, exist_ok=True)
    recent.to_csv(output, index=False)


class LiveErrorCollector:
    """Read persisted feedback at scrape time, so a batch report needs no Pushgateway."""

    def __init__(self, database: Path):
        self.database = database

    def collect(self):
        if not self.database.exists():
            return
        report = live_report(self.database)
        for metric in ("mae", "rmse", "rows"):
            family = GaugeMetricFamily(
                "diamond_live_" + metric,
                "Delayed labeled predictions only",
                labels=["model_version", "batch"],
            )
            for group in report["groups"]:
                if "batch" in group:
                    family.add_metric([group["model_version"], group["batch"]], group[metric])
            yield family
