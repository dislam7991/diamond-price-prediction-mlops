"""An acknowledged prediction has a durable ID, inputs and model identity."""

import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


def database_path() -> Path:
    # Lambda has only /tmp writable; it is ephemeral there. Compose mounts durable storage.
    return Path(os.environ.get("DIAMOND_PREDICTION_DB", "/tmp/diamond-predictions.sqlite3"))


def connect(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS predictions ("
        "sequence INTEGER PRIMARY KEY AUTOINCREMENT, prediction_id TEXT UNIQUE NOT NULL, "
        "timestamp TEXT NOT NULL, model_version TEXT NOT NULL, inputs TEXT NOT NULL, "
        "prediction REAL NOT NULL)"
    )
    return connection


def record_predictions(path: Path, inputs: list[dict], outputs: list[dict]) -> None:
    """Commit the whole batch before returning it. A failed write fails the request."""
    now = datetime.now(UTC).isoformat()
    rows = [
        (out["prediction_id"], now, out["model_version"], json.dumps(row), out["prediction"])
        for row, out in zip(inputs, outputs, strict=True)
    ]
    connection = connect(path)
    try:
        with connection:
            connection.executemany(
                "INSERT INTO predictions "
                "(prediction_id, timestamp, model_version, inputs, prediction) VALUES (?,?,?,?,?)",
                rows,
            )
    finally:
        connection.close()


def recent_predictions(path: Path, limit: int = 1000) -> list[dict]:
    if limit < 1:
        raise ValueError("limit must be positive")
    connection = connect(path)
    try:
        rows = connection.execute(
            "SELECT prediction_id, timestamp, model_version, inputs, prediction "
            "FROM predictions ORDER BY sequence DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            dict(
                json.loads(row[3]),
                prediction_id=row[0],
                timestamp=row[1],
                model_version=row[2],
                prediction=row[4],
            )
            for row in reversed(rows)
        ]
    finally:
        connection.close()
