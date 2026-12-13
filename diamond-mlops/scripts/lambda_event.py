"""Stage 10: print the event a Lambda function URL sends, for one HTTP request.

A function URL uses the payload format version 2.0, the same shape as an API Gateway HTTP API.
The local check posts this event to the runtime interface emulator, which then calls the handler
exactly as Lambda does. Usage from diamond-mlops/:
    .venv/bin/python scripts/lambda_event.py GET /health
    .venv/bin/python scripts/lambda_event.py POST /predict examples/diamond.json
"""

import json
import sys
from pathlib import Path


def function_url_event(method: str, path: str, body: str | None = None) -> dict:
    headers = {"host": "example.lambda-url.us-east-1.on.aws", "x-forwarded-proto": "https"}
    if body is not None:
        headers["content-type"] = "application/json"
    return {
        "version": "2.0",
        "routeKey": "$default",
        "rawPath": path,
        "rawQueryString": "",
        "headers": headers,
        "requestContext": {
            "domainName": headers["host"],
            "http": {
                "method": method,
                "path": path,
                "protocol": "HTTP/1.1",
                "sourceIp": "127.0.0.1",
                "userAgent": "lambda-event.py",
            },
            "routeKey": "$default",
            "stage": "$default",
        },
        "body": body,
        "isBase64Encoded": False,
    }


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    body = Path(argv[2]).read_text() if len(argv) == 3 else None
    print(json.dumps(function_url_event(argv[0].upper(), argv[1], body)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
