#!/usr/bin/env bash
# The whole project, end to end: the twelve stages wired together, one failed quality check,
# and one recovery. Run it from a fresh clone with no local data or tracking state.
#
# Usage from diamond-mlops/: bash -euo pipefail scripts/demo.sh [--docker] [--terraform]
#   no flags     the core path: data, training, registry, pipeline, API, the quality gate,
#                monitoring, the feedback loop and the rollback. Needs the Stage 0 tools only.
#   --docker     adds Part 8: the API image, the offline container, and the release image
#                under the Lambda emulator. Needs a running Docker daemon.
#   --terraform  adds Part 9: `make tf-check` on a mocked AWS provider. Needs Terraform 1.16.5
#                (bash scripts/install_terraform.sh).
# Nothing here creates AWS resources. Evidence lands in models/demo-evidence/. The run leaves the clone
# clean: tracked files are restored and local state stays in ignored paths.
set -euo pipefail
with_docker=false
with_terraform=false
for flag in "$@"; do
    case $flag in
        --docker) with_docker=true ;;
        --terraform) with_terraform=true ;;
        *) echo "Unknown option: $flag. Use --docker and/or --terraform." >&2; exit 2 ;;
    esac
done
prerequisites=(git make python3.12 curl setsid cmp)
$with_docker && prerequisites+=(docker)
$with_terraform && prerequisites+=(terraform)
for prerequisite in "${prerequisites[@]}"; do
    command -v "$prerequisite" >/dev/null || {
        echo "Missing prerequisite: $prerequisite. See the README, "What you need"." >&2
        exit 2
    }
done
if $with_docker; then
    docker info >/dev/null 2>&1 || { echo 'The Docker daemon is not running. Start Docker Desktop.' >&2; exit 2; }
fi
cd "$(git rev-parse --show-toplevel)/diamond-mlops"
[[ -z $(git status --porcelain) ]] || { echo 'Use a clean disposable clone.' >&2; exit 1; }
[[ ! -e mlflow.db && ! -e data/raw/diamonds.csv ]] || {
    echo 'Use a fresh clone without data or tracking state.' >&2; exit 1;
}
# Refuse busy ports; never stop another process to make room.
python3.12 - <<'PY'
import socket
for port in (8000, 8001, 9000):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', port))
PY
# The same thread limits as the Makefile, so the flow in Part 3 trains the way `make train` does.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=2
# This clone's own registry and state only. A shell that still exports the Stage 7 Compose
# registry (MLFLOW_TRACKING_URI=http://127.0.0.1:5000) or an offline bundle must not make the
# demo promote a champion there or serve another model. Unset, the code uses ./mlflow.db.
unset MLFLOW_TRACKING_URI DIAMOND_MODEL_BUNDLE DIAMOND_CHAMPION_RECORD DIAMOND_PREDICTION_DB
evidence=models/demo-evidence
mkdir -p "$evidence"
server_pid=
offline_container=
# Stops this run's API process and container. Called between parts and again on exit.
cleanup() {
    if [[ -n $server_pid ]]; then
        kill -TERM -- "-$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
        server_pid=
    fi
    if [[ -n $offline_container ]]; then
        docker rm -f "$offline_container" >/dev/null 2>&1 || true
        offline_container=
    fi
}
# An interrupted run must not leave the planted parameter, a rewritten champion record or a
# half-written metrics file behind: the three tracked files the demo writes go back as committed.
on_exit() {
    cleanup
    git checkout -- params.yaml models/champion.json models/metrics.json 2>/dev/null || true
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
part() { printf '\n==> Part %s\n' "$*"; }
# Starts `make api` in its own session and waits for /health. Stores the model identity.
start_api() {
    setsid make api > "$evidence/$1-server.log" 2>&1 &
    server_pid=$!
    local ready=false
    for _ in {1..90}; do
        if curl -fsS http://127.0.0.1:8000/health > "$evidence/$1-health.json" 2>/dev/null; then
            ready=true
            break
        fi
        kill -0 "$server_pid" 2>/dev/null || { cat "$evidence/$1-server.log"; exit 1; }
        sleep 1
    done
    $ready || { cat "$evidence/$1-server.log"; exit 1; }
    curl -fsS http://127.0.0.1:8000/model-info > "$evidence/$1-model-info.json"
}

part '1 of 10: reproduce the model from a fresh clone.'
# The hash-locked install, the Stage 2 data from Git history, the pandera schema, training
# with its holdout evaluation, the test suite and the linters. The numbers must match the
# notebook within 1e-6.
make install
.venv/bin/python scripts/bootstrap_data.py
make validate
make train
cp models/metrics.json "$evidence/metrics.json"
.venv/bin/python - <<'PY'
import json
metrics = json.load(open('models/metrics.json'))
reference = {'mae': 279.29262903257705, 'rmse': 524.9243546483148, 'r2': 0.982563973914643}
for name, expected in reference.items():
    assert abs(metrics[name] - expected) < 1e-6, (name, metrics[name], expected)
print('PASS: MAE, RMSE and R2 match the notebook within 1e-6')
PY
make test
make lint
.venv/bin/dvc dag > "$evidence/dvc-dag.txt"
.venv/bin/dvc status > "$evidence/dvc-status.txt" || true

part '2 of 10: register the champion and show where it came from.'
# `make register` applies the offline gate and moves the `champion` alias. The run behind the
# alias carries the commit, the data hash and the params, so the deployed model traces back.
# The committed champion record is restored: this rehearsal promotes nothing in the repository.
make register
git checkout -- models/champion.json
.venv/bin/python - <<'PY' > models/demo-evidence/lineage.json
import json
import mlflow
from diamond.config import CHAMPION_ALIAS, REGISTERED_MODEL
from diamond.tracking import use_experiment
use_experiment()
client = mlflow.MlflowClient()
version = client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS)
run = client.get_run(version.run_id)
lineage = {
    'model': REGISTERED_MODEL,
    'alias': CHAMPION_ALIAS,
    'version': str(version.version),
    'run_id': version.run_id,
    'git_commit': run.data.tags.get('git_commit'),
    'git_dirty': run.data.tags.get('git_dirty'),
    'data_md5': run.data.tags.get('data_md5'),
    'dvc_pointer_matches_data': run.data.tags.get('dvc_pointer_matches_data'),
    'params': run.data.params,
    'metrics': run.data.metrics,
}
assert lineage['git_commit'] and lineage['data_md5'], lineage
assert lineage['dvc_pointer_matches_data'] == 'true', lineage
print(json.dumps(lineage, indent=2))
PY
.venv/bin/python -c "import json; d = json.load(open('models/demo-evidence/lineage.json')); print(f\"champion: version {d['version']}, run {d['run_id'][:8]}, commit {d['git_commit'][:8]}, data md5 {d['data_md5'][:8]}\")"

part '3 of 10: the orchestrated pipeline, with a retry.'
# The Prefect flow runs validate, train, evaluate and register-if-better as tasks. The planted
# failure fails validation once; the task retries and the flow finishes. The retrained model
# equals the champion, so the scheduled promotion rule (lower RMSE) rejects it: no new version.
# No Prefect server is started: Prefect 3 uses a temporary local one when PREFECT_API_URL is unset.
env -u PREFECT_API_URL PREFECT_HOME="$PWD/$evidence/prefect" PREFECT_SERVER_ANALYTICS_ENABLED=false \
    .venv/bin/python -m flows.training_flow --simulate-failure > "$evidence/flow.log" 2>&1
grep -q 'Demonstration: transient input failure on attempt 1' "$evidence/flow.log"
grep -q "'promoted_version': None" "$evidence/flow.log"
echo 'PASS: validate_data failed once and retried; the equal model was not promoted'

part '4 of 10: the API and the batch job serve the registered champion.'
start_api online
curl -fsS -H 'Content-Type: application/json' --data-binary @examples/diamond.json \
    http://127.0.0.1:8000/predict > "$evidence/prediction.json"
# Missing fields and carat=0 must produce 422, not a price or a server error.
code=$(curl -sS -o "$evidence/invalid.json" -w '%{http_code}' \
    -H 'Content-Type: application/json' -d '{"carat":0}' http://127.0.0.1:8000/predict)
[[ $code == 422 ]]
.venv/bin/python scripts/batch_score.py examples/diamonds.csv "$evidence/predictions.csv"
.venv/bin/python - <<'PY'
import pandas as pd
pd.read_csv('examples/diamonds.csv').to_json('models/demo-evidence/request.json', orient='records')
PY
curl -fsS -H 'Content-Type: application/json' --data-binary @"$evidence/request.json" \
    http://127.0.0.1:8000/predict/batch > "$evidence/batch.json"
.venv/bin/python - <<'PY'
import json
import pandas as pd
info = json.load(open('models/demo-evidence/online-model-info.json'))
lineage = json.load(open('models/demo-evidence/lineage.json'))
assert info['source'] == 'registry' and info['model_version'] == lineage['version'], info
assert info['run_id'] == lineage['run_id'], info
one = json.load(open('models/demo-evidence/prediction.json'))
rows = json.load(open('models/demo-evidence/batch.json'))
csv = pd.read_csv('models/demo-evidence/predictions.csv')
assert one['model_version'] == info['model_version']
assert len(rows) == len(csv) == 2 and len({r['prediction_id'] for r in rows}) == 2
for row, (_, saved) in zip(rows, csv.iterrows(), strict=True):
    assert row['model_version'] == str(saved.model_version)
    assert abs(row['prediction'] - saved.prediction) < 1e-9
print(f"PASS: the API serves registry version {info['model_version']}; HTTP and CSV prices match")
PY
cleanup

part '5 of 10: the failed quality check.'
# The CI gate first passes the reproduced model. Then a planted bad change
# (fewer boosting iterations) trains a worse model with no error anywhere; only the gate stops
# it. The parameter goes back and the restored run reproduces the reference numbers again.
make gate GATE_REPORT="$evidence/gate-pass.md"
grep -q 'Diamond quality gate: PASS' "$evidence/gate-pass.md"
sed -i 's/max_iter: 400/max_iter: 20/' params.yaml
make train
if make gate GATE_REPORT="$evidence/gate-fail.md"; then
    echo 'The gate let the bad change through.' >&2
    exit 1
fi
grep -q 'Diamond quality gate: FAIL' "$evidence/gate-fail.md"
echo 'PASS: the quality gate blocked the worse model (exit 1, models/demo-evidence/gate-fail.md)'
git checkout -- params.yaml
make train
make gate GATE_REPORT="$evidence/gate-restored.md"
grep -q 'Diamond quality gate: PASS' "$evidence/gate-restored.md"
cmp models/metrics.json "$evidence/metrics.json" || .venv/bin/python - <<'PY'
import json
now = json.load(open('models/metrics.json'))
before = json.load(open('models/demo-evidence/metrics.json'))
for name in ('mae', 'rmse', 'r2'):
    assert abs(now[name] - before[name]) < 1e-6, (name, now[name], before[name])
PY
echo 'PASS: the restored parameter reproduces the reference numbers'

part '6 of 10: monitoring: prediction log, metrics, drift report.'
# Real predictions through the API into the SQLite log, the /metrics endpoint, and Evidently
# drift reports: no alert on a normal batch, an alert on a shifted batch, invalid rows rejected
# and counted. The Grafana dashboard reads the same /metrics (Stage 11, `make monitoring-up`).
make monitoring-check > "$evidence/monitoring.log"
cp monitoring/reports/acceptance/measured.json "$evidence/drift.json"
.venv/bin/python - <<'PY'
import json
measured = json.load(open('models/demo-evidence/drift.json'))
assert measured['normal']['alert'] is False and measured['shifted']['alert'] is True
print(f"PASS: drift share normal {measured['normal']['drift_share']:.2f}, shifted {measured['shifted']['drift_share']:.2f} (alert)")
PY

part '7 of 10: the feedback loop, the champion vs challenger decision, and the rollback.'
# The Stage 12 drill in a disposable local registry: delayed actual prices join the predictions
# by prediction_id; a Ridge challenger is rejected and a retrained HistGradientBoosting is
# promoted; a planted bad model raises the live error; `rollback` restores the previous
# version and the live error on the same stones returns to the healthy value.
make retraining-check > "$evidence/retraining.log"
drill=$(sed -n 's/^Retraining evidence: \(.*\) (.*/\1/p' "$evidence/retraining.log")
[[ -d $drill ]] || { cat "$evidence/retraining.log"; exit 1; }
cp "$drill/result.json" "$evidence/recovery.json"
.venv/bin/python - <<'PY'
import json
result = json.load(open('models/demo-evidence/recovery.json'))
assert result['status'] == 'PASS'
assert result['rejected']['decision'] == 'rejected' and result['promoted']['decision'] == 'promoted'
rollback = result['rollback']
by_batch = {g['batch']: g for g in result['recovered']['groups'] if 'batch' in g}
assert by_batch['incident']['mae'] > by_batch['healthy']['mae']
assert by_batch['recovered']['mae'] == by_batch['healthy']['mae']
print(f"challenger Ridge: rejected. Retrained champion: promoted as version {result['promoted']['promoted_version']}.")
print(f"incident: live MAE {by_batch['incident']['mae']:.2f} on version {rollback['from_version']}; "
      f"rolled back to version {rollback['to_version']}: live MAE {by_batch['recovered']['mae']:.2f}")
print('PASS: a worse challenger was rejected, a better one promoted, and the rollback restored the live error')
PY

if $with_docker; then
    part '8 of 10: the same API in a container, offline, and under the Lambda emulator.'
    # The image never contains a model. Offline mode mounts an export of the champion read-only;
    # /model-info must report the same version and run as Part 4. The release image (the API
    # image plus that export) is what CD deploys to Lambda; the emulator runs it as Lambda would.
    make image
    make bundle RELEASE_TAG=demo
    # Removed by its ID, never by name: a container another clone left behind is not ours to delete.
    offline_container=$(docker run -d --rm --name demo-evidence-offline -p 127.0.0.1:8001:8000 \
        -e DIAMOND_MODEL_BUNDLE=/bundle -v "$PWD/models/release-demo:/bundle:ro" diamond-api:local)
    ready=false
    for _ in {1..60}; do
        if curl -fsS http://127.0.0.1:8001/health > "$evidence/container-health.json" 2>/dev/null; then
            ready=true
            break
        fi
        sleep 1
    done
    $ready || { docker logs "$offline_container"; exit 1; }
    curl -fsS http://127.0.0.1:8001/model-info > "$evidence/container-model-info.json"
    .venv/bin/python - <<'PY'
import json
online = json.load(open('models/demo-evidence/online-model-info.json'))
offline = json.load(open('models/demo-evidence/container-model-info.json'))
assert offline['source'] == 'local'
assert online['model_version'] == offline['model_version'] and online['run_id'] == offline['run_id']
print(f"PASS: the container serves the exported champion, version {offline['model_version']}, from a read-only bundle")
PY
    docker rm -f "$offline_container" >/dev/null
    offline_container=
    make lambda-release RELEASE_TAG=demo
    make lambda-check LAMBDA_IMAGE=diamond-api:lambda-demo > "$evidence/lambda.log"
    grep -q '^invalid input: 422' "$evidence/lambda.log"
    echo 'PASS: the release image answered /health, /predict and a 422 under the Lambda emulator'
else
    part '8 of 10: skipped. Run with --docker for the container and Lambda emulator checks.'
fi

if $with_terraform; then
    part '9 of 10: the infrastructure, checked without an AWS account.'
    # fmt, init without a backend, validate, and the tests in infra/tests on a mocked provider.
    # The real apply, push, deploy and destroy need your AWS keys and cost money.
    make tf-check > "$evidence/terraform.log"
    grep -q 'Success!' "$evidence/terraform.log"
    echo 'PASS: Terraform formatted, validated, and tested on the mocked AWS provider'
else
    part '9 of 10: skipped. Run with --terraform for the Terraform checks.'
fi

part '10 of 10: the clone is clean and the evidence is complete.'
[[ -z $(git status --porcelain) ]] || { git status --short; echo 'The demo changed tracked files.' >&2; exit 1; }
for file in metrics.json lineage.json flow.log online-model-info.json batch.json gate-fail.md \
    gate-restored.md drift.json recovery.json; do
    [[ -s $evidence/$file ]] || { echo "Missing evidence: $evidence/$file" >&2; exit 1; }
done
cat <<EOF
PASS: end-to-end demo. Evidence is in $evidence/.
  Part 1  reproduced metrics          metrics.json, dvc-dag.txt
  Part 2  champion lineage            lineage.json
  Part 3  pipeline with a retry       flow.log
  Part 4  API and batch job           online-model-info.json, prediction.json, batch.json, predictions.csv
  Part 5  failed quality check        gate-pass.md, gate-fail.md, gate-restored.md
  Part 6  monitoring and drift        monitoring.log, drift.json
  Part 7  feedback loop and rollback  retraining.log, recovery.json
  Part 8  container and Lambda        $($with_docker && echo 'container-model-info.json, lambda.log' || echo 'skipped (--docker)')
  Part 9  Terraform                   $($with_terraform && echo 'terraform.log' || echo 'skipped (--terraform)')
Architecture and the reason for each tool: docs/architecture.md.
EOF
