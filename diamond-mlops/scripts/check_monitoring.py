"""Offline acceptance with real model predictions, SQLite, metrics and drift reports."""

import json
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app
from diamond.monitoring import FEATURES, drift_report, monitor, reference_and_pool, simulated_batch
from diamond.prediction_log import recent_predictions
from diamond.serving import load_registry


def main():
    reference, pool = reference_and_pool()
    assert set(reference.row_id).isdisjoint(pool.row_id)
    output = Path("monitoring/reports/acceptance")
    output.mkdir(parents=True, exist_ok=True)
    measured = {}
    loaded = load_registry()
    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "predictions.db"
        with TestClient(create_app(lambda: loaded, database)) as client:
            for kind in ["normal", "invalid", "shifted"]:
                batch = simulated_batch(kind)
                assert set(batch.row_id).issubset(set(pool.row_id))
                # Keep real row identities in the evidence, not as model features.
                batch.to_csv(output / f"{kind}-rows.csv", index=False)
                for _, row in batch.iterrows():
                    response = client.post("/predict", json=row[FEATURES].to_dict())
                    assert response.status_code == (422 if kind == "invalid" else 200)
                if kind == "invalid":
                    assert len(recent_predictions(database, 10000)) == 1000
                    assert 'status="422"' in client.get("/metrics").text
                else:
                    measured[kind] = monitor(database, output / kind)
                    measured[kind]["mean_carat"] = float(batch.carat.mean())
            assert measured["normal"]["alert"] is False
            assert measured["shifted"]["alert"] is True
            rows = recent_predictions(database, 10000)
            assert len(rows) == 2000
            assert len({r["prediction_id"] for r in rows}) == 2000
            assert {r["model_version"] for r in rows} == {loaded.model_version}
        concept = simulated_batch("concept")
        measured["concept"] = drift_report(reference, concept, output / "concept")
        assert measured["concept"]["drift_share"] == measured["normal"]["drift_share"]
        measured["concept"]["synthetic_label_rule"] = "fictional price = original price * 1.2"
    (output / "measured.json").write_text(json.dumps(measured, indent=2) + "\n")
    print(json.dumps(measured, indent=2))
    print("PASS: identity, rejection, disjoint row IDs, real-row drift, synthetic label caveat")


if __name__ == "__main__":
    main()
