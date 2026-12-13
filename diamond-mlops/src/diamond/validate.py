"""Reject invalid input before training; preserve the Stage 2 cleaning rules."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pandera.pandas as pa

from .config import DATA_PROCESSED, DATA_RAW, NUMERIC_FEATURES, ORDINAL_FEATURES, TARGET
from .data import load_raw
from .preprocess import clean

MIN_ROWS = 50_000
REPORT_PATH = DATA_PROCESSED / "validation.json"


def schema(*, cleaned: bool = False) -> pa.DataFrameSchema:
    """Raw zeros are cleaned; negatives, nulls, nonfinite values and bad categories fail."""
    columns = {}
    for name in NUMERIC_FEATURES:
        positive = cleaned or name not in ("x", "y", "z")
        lower_bound = pa.Check.gt(0) if positive else pa.Check.ge(0)
        columns[name] = pa.Column(float, [lower_bound, pa.Check(np.isfinite)], nullable=False)
    columns[TARGET] = pa.Column(int, pa.Check.gt(0), nullable=False)
    for name, allowed in ORDINAL_FEATURES.items():
        columns[name] = pa.Column(str, pa.Check.isin(allowed), nullable=False)
    return pa.DataFrameSchema(
        columns,
        checks=pa.Check(lambda df: len(df) >= MIN_ROWS, error="at least 50000 rows required"),
        strict=True,
        coerce=False,
    )


def validate_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Check raw data before cleaning can hide invalid rows, then check cleaned data."""
    schema().validate(raw, lazy=True)
    cleaned = clean(raw)
    schema(cleaned=True).validate(cleaned, lazy=True)
    return cleaned


def validate() -> dict:
    """Write a deterministic report only after both schemas pass."""
    # A failed rerun must not leave a previous successful report behind.
    REPORT_PATH.unlink(missing_ok=True)
    raw = load_raw()
    cleaned = validate_frame(raw)
    report = {
        "raw_sha256": hashlib.sha256(DATA_RAW.read_bytes()).hexdigest(),
        "raw_rows": len(raw),
        "duplicate_rows": int(raw.duplicated().sum()),
        "raw_zero_dimension_rows": int((raw[["x", "y", "z"]] == 0).any(axis=1).sum()),
        "cleaned_rows": len(cleaned),
        "minimum_rows": MIN_ROWS,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    validate()
