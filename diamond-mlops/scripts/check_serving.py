"""Measure local serving and 50,000-row batch scoring in a provisioned clone."""

import json
import os
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from api.app import create_app
from diamond.config import TARGET
from diamond.data import load_raw
from diamond.preprocess import clean
from diamond.serving import export_bundle
from scripts.batch_score import score_file


def main():
    # mkdtemp avoids overwriting earlier evidence or exports.
    import tempfile

    output = Path(tempfile.mkdtemp(prefix="serving-", dir="models"))
    record = json.loads(Path("examples/diamond.json").read_text())
    previous_bundle = os.environ.pop("DIAMOND_MODEL_BUNDLE", None)
    try:
        with TestClient(create_app()) as client:
            assert client.get("/health").status_code == 200
            info = client.get("/model-info").json()
            durations = []
            for _ in range(50):
                start = time.perf_counter()
                response = client.post("/predict", json=record)
                durations.append(time.perf_counter() - start)
                assert response.status_code == 200
                assert response.json()["model_version"] == info["model_version"]
        frame = clean(load_raw()).drop(columns=TARGET).head(50_000)
        assert len(frame) == 50_000
        frame.to_csv(output / "input.csv", index=False)
        start = time.perf_counter()
        assert score_file(output / "input.csv", output / "predictions.csv") == 50_000
        batch_seconds = time.perf_counter() - start
        export_bundle(output / "bundle")
        os.environ["DIAMOND_MODEL_BUNDLE"] = str((output / "bundle").resolve())
        with TestClient(create_app()) as client:
            offline = client.get("/model-info").json()
            assert offline["source"] == "local"
            assert offline["model_version"] == info["model_version"]
            assert offline["run_id"] == info["run_id"]
            assert client.post("/predict", json=record).status_code == 200
        os.environ["DIAMOND_MODEL_BUNDLE"] = str(output / "missing")
        with TestClient(create_app()) as client:
            assert client.get("/health").status_code == 503
            assert client.post("/predict", json=record).status_code == 503
        evidence = {
            "status": "PASS",
            "model": info,
            "requests": 50,
            "latency_scope": "in-process TestClient; excludes model startup and real network",
            "p95_ms": float(np.percentile(durations, 95) * 1000),
            "batch_rows": 50_000,
            "batch_seconds": batch_seconds,
            "offline_identity_matches": True,
            "missing_bundle_health": 503,
        }
        (output / "result.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print(json.dumps(evidence, indent=2))
        print(f"Serving evidence: {output}")
    finally:
        if previous_bundle is None:
            os.environ.pop("DIAMOND_MODEL_BUNDLE", None)
        else:
            os.environ["DIAMOND_MODEL_BUNDLE"] = previous_bundle


if __name__ == "__main__":
    main()
