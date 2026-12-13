"""Real-data validation and failure cases at the pipeline boundary."""

import numpy as np
import pandera.errors
import pytest

from diamond import validate
from diamond.data import load_raw


def test_real_data_keeps_notebook_cleaning():
    raw = load_raw()
    cleaned = validate.validate_frame(raw)
    assert len(raw) == 53940
    assert len(cleaned) == 53775
    assert (cleaned[["x", "y", "z"]] > 0).all().all()
    assert not cleaned.duplicated().any()


@pytest.mark.parametrize(
    ("column", "value"),
    [("carat", -1.0), ("x", -1.0), ("y", np.inf), ("depth", np.nan), ("cut", "Unknown")],
)
def test_bad_row_rejected_before_cleaning(column, value):
    raw = load_raw()
    raw.loc[0, column] = value
    with pytest.raises(pandera.errors.SchemaErrors):
        validate.validate_frame(raw)


def test_ten_percent_drop_fails_row_floor():
    raw = load_raw().iloc[:48546]
    with pytest.raises(pandera.errors.SchemaErrors, match="50000"):
        validate.validate_frame(raw)


def test_missing_column_fails():
    with pytest.raises(pandera.errors.SchemaErrors):
        validate.validate_frame(load_raw().drop(columns="price"))


def test_failure_removes_previous_report(tmp_path, monkeypatch):
    report = tmp_path / "validation.json"
    report.write_text('{"cleaned_rows": 53775}')
    raw = load_raw()
    raw.loc[0, "carat"] = -1.0
    monkeypatch.setattr(validate, "REPORT_PATH", report)
    monkeypatch.setattr(validate, "load_raw", lambda: raw)
    with pytest.raises(pandera.errors.SchemaErrors):
        validate.validate()
    assert not report.exists()
