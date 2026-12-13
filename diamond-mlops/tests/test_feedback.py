import json
import sqlite3

import pandas as pd
import pytest

from diamond.feedback import add_actuals, import_simulated_actuals, live_report
from diamond.prediction_log import record_predictions


def test_join_coverage_versions_batches_and_atomic_replay(tmp_path, records):
    database = tmp_path / "predictions.db"
    inputs = [records.iloc[0].to_dict()] * 3
    record_predictions(
        database,
        inputs,
        [
            {"prediction_id": "a", "model_version": "1", "prediction": 100.0},
            {"prediction_id": "b", "model_version": "2", "prediction": 200.0},
            {"prediction_id": "c", "model_version": "2", "prediction": 300.0},
        ],
    )
    rows = [
        dict(prediction_id="b", row_id=2, batch="shifted", actual=220.0, label_rule="real"),
        dict(prediction_id="a", row_id=1, batch="normal", actual=90.0, label_rule="real"),
    ]
    assert add_actuals(database, rows) == 2
    assert add_actuals(database, rows) == 0
    report = live_report(database)
    assert report["coverage"] == 2 / 3
    assert report["unlabeled"] == 1
    assert next(x for x in report["groups"] if x.get("batch") == "shifted")["mae"] == 20
    with pytest.raises(ValueError, match="Conflicting"):
        add_actuals(database, [dict(rows[0], actual=221.0)])
    with pytest.raises(sqlite3.IntegrityError):
        add_actuals(
            database, [dict(rows[0], prediction_id="c"), dict(rows[0], prediction_id="unknown")]
        )
    assert live_report(database)["labeled"] == 2


def test_manifest_verifies_inputs_before_labeling(tmp_path, records):
    database = tmp_path / "predictions.db"
    output = {"prediction_id": "a", "model_version": "1", "prediction": 100.0}
    record_predictions(database, [records.iloc[0].to_dict()], [output])
    source = tmp_path / "source.csv"
    responses = tmp_path / "responses.jsonl"
    responses.write_text(json.dumps(dict(row_id=4, status=200, response=output)))
    row = dict(records.iloc[0], row_id=4, price=110.0)
    pd.DataFrame([dict(row, carat=3.0)]).to_csv(source, index=False)
    with pytest.raises(ValueError, match="features"):
        import_simulated_actuals(database, source, responses, "normal")
    pd.DataFrame([row]).to_csv(source, index=False)
    assert import_simulated_actuals(database, source, responses, "normal") == 1
