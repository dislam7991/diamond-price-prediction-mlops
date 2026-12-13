"""Send reproducible batches; retain source IDs outside the prediction payload."""

import argparse
import json
from pathlib import Path

import httpx

from diamond.monitoring import FEATURES, simulated_batch


def send_batch(url: str, kind: str, count: int, output: Path) -> dict:
    batch = simulated_batch(kind, count)
    output.mkdir(parents=True, exist_ok=True)
    batch.to_csv(output / f"{kind}-source.csv", index=False)
    if kind == "concept":
        # No input changed, so feature monitoring cannot detect this fictional price rule.
        return {"kind": kind, "sent": 0, "synthetic": True}
    accepted, rejected = 0, 0
    with httpx.Client(base_url=url, timeout=60, trust_env=False) as client:
        with (output / f"{kind}-responses.jsonl").open("w") as log:
            for _, row in batch.iterrows():
                response = client.post("/predict", json=row[FEATURES].to_dict())
                expected = 422 if kind == "invalid" else 200
                if response.status_code != expected:
                    raise RuntimeError(
                        f"Expected {expected}, got {response.status_code}: {response.text}"
                    )
                accepted += response.status_code == 200
                rejected += response.status_code == 422
                log.write(
                    json.dumps(
                        {
                            "row_id": int(row.row_id),
                            "status": response.status_code,
                            "response": response.json(),
                        }
                    )
                    + "\n"
                )
    return {"kind": kind, "accepted": accepted, "rejected": rejected}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["normal", "invalid", "shifted", "concept"])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("monitoring/traffic"))
    args = parser.parse_args()
    print(json.dumps(send_batch(args.url, args.kind, args.count, args.output)))
