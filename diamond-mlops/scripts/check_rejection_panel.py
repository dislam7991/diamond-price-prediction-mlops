"""Prime a scraped rejection counter, or verify the dashboard after an invalid batch."""

import argparse
import json
import time
from pathlib import Path

import httpx

DASHBOARD = Path(__file__).resolve().parents[1] / "monitoring/grafana/dashboards/diamond.json"
COUNTER = 'sum(http_requests_total{job="diamond-api",handler="/predict",status="422"})'


def check_panel(prime: bool, api: str, prometheus: str, timeout: float) -> None:
    with httpx.Client(timeout=5, trust_env=False) as client:
        if prime:
            response = client.post(f"{api}/predict", json={})
            if response.status_code != 422:
                raise RuntimeError(f"Primer expected 422, got {response.status_code}")
            query = COUNTER
        else:
            panels = json.loads(DASHBOARD.read_text())["panels"]
            panel = next(p for p in panels if p["title"] == "Rejected requests / minute")
            query = panel["targets"][0]["expr"]

        deadline = time.monotonic() + timeout
        last = "no sample"
        while time.monotonic() < deadline:
            try:
                response = client.get(f"{prometheus}/api/v1/query", params={"query": query})
                response.raise_for_status()
                payload = response.json()
                if payload["status"] != "success":
                    raise RuntimeError(f"Prometheus query failed: {payload}")
                values = [float(row["value"][1]) for row in payload["data"]["result"]]
                if values and sum(values) > 0:
                    label = "Rejection baseline scraped" if prime else "Rejection panel PASS"
                    print(f"{label}: {sum(values):g}")
                    return
                last = str(values)
            except httpx.HTTPError as error:
                last = str(error)
            time.sleep(1)
        raise RuntimeError(f"No positive sample within {timeout:g}s: {query}; last={last}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prime", action="store_true")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--prometheus", default="http://127.0.0.1:9090")
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    check_panel(args.prime, args.api, args.prometheus, args.timeout)
