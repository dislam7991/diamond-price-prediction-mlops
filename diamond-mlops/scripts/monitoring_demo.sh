#!/usr/bin/env bash
# Run from diamond-mlops/ after the Compose registry (make up) has a champion.
set -euo pipefail
make monitoring-up
for attempt in $(seq 1 60); do
    if curl --fail --silent http://127.0.0.1:8000/health >/dev/null; then break; fi
    sleep 2
done
curl --fail http://127.0.0.1:8000/health
make traffic TRAFFIC_KIND=normal
make monitor
cp monitoring/reports/latest/summary.json monitoring/reports/normal-summary.json
.venv/bin/python scripts/check_rejection_panel.py --prime
make traffic TRAFFIC_KIND=invalid
.venv/bin/python scripts/check_rejection_panel.py
make traffic TRAFFIC_KIND=shifted
make monitor
.venv/bin/python - <<'PY'
import json
from pathlib import Path
normal = json.loads(Path('monitoring/reports/normal-summary.json').read_text())
shifted = json.loads(Path('monitoring/reports/latest/summary.json').read_text())
assert not normal['alert'], normal
assert shifted['alert'], shifted
print({'normal': normal, 'shifted': shifted})
PY
curl --fail http://127.0.0.1:8000/metrics
printf '\nOpen Grafana at http://127.0.0.1:3000 and inspect the Diamond service dashboard.\n'
printf 'An alert is evidence for investigation, not an instruction to retrain.\n'
