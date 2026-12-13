"""The load tester counts answers per model version and every kind of failure."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.load_test import run, summarize


class Handler(BaseHTTPRequestHandler):
    status = 200
    version = "7"

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        assert json.loads(self.rfile.read(length))["carat"] == 0.23
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        answer = {"prediction_id": "x", "model_version": self.version, "prediction": 1}
        self.wfile.write(json.dumps(answer).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()


def url(server):
    return f"http://127.0.0.1:{server.server_port}"


def test_counts_versions_and_latency(server):
    Handler.status, Handler.version = 200, "7"
    summary = run(url(server), seconds=1, rate=40, workers=2, timeout=2)
    assert summary["failed"] == 0 and summary["failures"] == {}
    assert 20 <= summary["requests"] <= 60
    assert summary["by_model_version"] == {"7": summary["requests"]}
    assert summary["p50_ms"] is not None and summary["p95_ms"] >= summary["p50_ms"]


def test_counts_http_errors_and_refused_connections(server):
    Handler.status = 503
    summary = run(url(server), seconds=0.5, rate=20, workers=1, timeout=2)
    assert summary["failed"] == summary["requests"] > 0
    assert summary["failures"] == {"http 503": summary["failed"]}
    server.shutdown()
    server.server_close()
    summary = run(url(server), seconds=0.3, rate=10, workers=1, timeout=1)
    assert summary["failed"] == summary["requests"] > 0
    assert summary["by_model_version"] == {} and summary["p50_ms"] is None


def test_summary_of_nothing():
    assert summarize([], 0) == {
        "requests": 0,
        "failed": 0,
        "failures": {},
        "by_model_version": {},
        "seconds": 0,
        "p50_ms": None,
        "p95_ms": None,
    }
