"""Central configuration — paths, column definitions, and hyperparameters.

Everything the notebook hardcoded inline lives here instead, loaded from params.yaml
where possible. This is one of the core notebook -> production changes.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw" / "diamonds.csv"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "diamond_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
DVC_POINTER = DATA_RAW.with_name("diamonds.csv.dvc")

# Stage 4: MLflow. Training writes runs straight to this SQLite file, so DVC and CI
# need no server. `make mlflow` serves the same file in the UI. Set
# MLFLOW_TRACKING_URI to log to a tracking server instead.
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{MLFLOW_DB}")
MLFLOW_ARTIFACTS = PROJECT_ROOT / "mlartifacts"
EXPERIMENT_NAME = "diamond-price"
REGISTERED_MODEL = "diamond-price"
CHAMPION_ALIAS = "champion"
# Links the saved pipeline to its MLflow run. Machine-specific, so Git ignores it.
RUN_INFO_PATH = MODEL_DIR / "mlflow_run.json"
# Stage 9: the holdout metrics of the current champion, written by register.py on every
# promotion and committed. CI compares a fresh training run against it (scripts/quality_gate.py).
# Isolated validation can retain promotion evidence without changing the committed baseline.
CHAMPION_RECORD_PATH = Path(
    os.environ.get("DIAMOND_CHAMPION_RECORD", str(MODEL_DIR / "champion.json"))
)

TARGET = "price"

# Ordinal features MUST be encoded in quality order (worst -> best), not alphabetically.
# This is a correctness detail the notebook makes explicit.
ORDINAL_FEATURES = {
    "cut": ["Fair", "Good", "Very Good", "Premium", "Ideal"],
    "color": ["J", "I", "H", "G", "F", "E", "D"],
    "clarity": ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
}
NUMERIC_FEATURES = ["carat", "depth", "table", "x", "y", "z"]


def load_params() -> dict:
    """Load params.yaml (seed, test_size, model hyperparameters)."""
    path = PROJECT_ROOT / "params.yaml"
    with path.open() as f:
        return yaml.safe_load(f)
