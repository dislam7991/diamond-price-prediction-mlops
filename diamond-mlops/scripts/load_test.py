"""Send a steady stream of predictions and count what failed, by model version.

    .venv/bin/python scripts/load_test.py http://127.0.0.1:30080 --seconds 60 --rate 20

Stage 8 uses it twice. During a rolling update it measures failed requests (the
target is zero). During a canary it counts answers per model version. Every request
opens a new connection, as a browser or another service would after an idle period,
so a pod that stops must finish its open requests and refuse new ones cleanly.
Workers run in parallel; the rate is the total across them. The summary is JSON.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

RECORD = Path(__file__).resolve().parents[1] / "examples" / "diamond.json"


def request(url: str, body: bytes, timeout: float) -> tuple[bool, str, float]:
    """One POST /predict. Return (ok, model version or error class, seconds)."""
    started = time.perf_counter()
    try:
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            version = json.load(response)["model_version"]
            return response.status == 200, str(version), time.perf_counter() - started
    except urllib.error.HTTPError as error:
        return False, f"http {error.code}", time.perf_counter() - started
    except Exception as error:  # connection refused, reset, timeout
        return False, type(error).__name__, time.perf_counter() - started


def summarize(results: list[tuple[bool, str, float]], seconds: float) -> dict:
    ok = [r for r in results if r[0]]
    latencies = sorted(r[2] for r in ok)
    return {
        "requests": len(results),
        "failed": len(results) - len(ok),
        "failures": dict(Counter(r[1] for r in results if not r[0])),
        "by_model_version": dict(Counter(r[1] for r in ok)),
        "seconds": round(seconds, 1),
        "p50_ms": round(1000 * statistics.median(latencies), 1) if latencies else None,
        "p95_ms": (
            round(1000 * latencies[int(0.95 * (len(latencies) - 1))], 1) if latencies else None
        ),
    }


def run(url: str, seconds: float, rate: float, workers: int, timeout: float) -> dict:
    body = RECORD.read_bytes()
    endpoint = url.rstrip("/") + "/predict"
    results: list[tuple[bool, str, float]] = []
    lock = threading.Lock()
    deadline = time.monotonic() + seconds
    interval = workers / rate

    def worker(offset: float):
        time.sleep(offset)
        next_send = time.monotonic()
        while next_send < deadline:
            result = request(endpoint, body, timeout)
            with lock:
                results.append(result)
            next_send += interval
            time.sleep(max(0.0, next_send - time.monotonic()))

    threads = [
        threading.Thread(target=worker, args=(i * interval / workers,)) for i in range(workers)
    ]
    started = time.monotonic()
    for thread in threads:
        thread.start()
    while any(thread.is_alive() for thread in threads):
        time.sleep(1)
        with lock:
            print(json.dumps(summarize(results, time.monotonic() - started)), file=sys.stderr)
    return summarize(results, time.monotonic() - started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("url", help="service base URL, for example http://127.0.0.1:30080")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--rate", type=float, default=20, help="requests per second, in total")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--json", type=Path, help="also write the summary to this file")
    args = parser.parse_args()
    summary = run(args.url, args.seconds, args.rate, args.workers, args.timeout)
    print(json.dumps(summary, indent=2))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + "\n")
    sys.exit(1 if summary["failed"] else 0)
