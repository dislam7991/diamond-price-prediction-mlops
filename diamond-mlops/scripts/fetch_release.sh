#!/usr/bin/env bash
# Stage 10: download the champion's export from S3 and check it is the champion.
# Usage from diamond-mlops/: bash scripts/fetch_release.sh <bucket> [champion-record]
#
# Promotion stays a commit (Stage 9): models/champion.json names the version and its run.
# `make bundle` exported that version; you uploaded it once, to s3://<bucket>/releases/v<N>/:
#   aws s3 cp --recursive models/release-v<N> s3://<bucket>/releases/v<N>/
# This script refuses an export whose version, run, or checksum disagrees with the record,
# so a deploy can only ship the model the merged commit names.
# Prints the directory it wrote, models/release-v<N>, on the last line.
set -euo pipefail
bucket=${1:?Usage: fetch_release.sh <bucket> [champion-record]}
record=${2:-models/champion.json}
command -v aws >/dev/null || { echo 'Missing prerequisite: aws (AWS CLI v2)' >&2; exit 2; }
[[ -f $record ]] || { echo "No champion record at $record" >&2; exit 1; }

read -r version run_id < <(python3 -c '
import json, sys
r = json.load(open(sys.argv[1]))
print(r["version"], r["run_id"])' "$record")
target=models/release-v$version
if [[ -e $target ]]; then
    echo "$target already exists. Remove it, or deploy the export you have." >&2
    exit 1
fi
mkdir -p "$target"
aws s3 cp "s3://$bucket/releases/v$version/model.json" "$target/model.json" --only-show-errors
aws s3 cp "s3://$bucket/releases/v$version/model.joblib" "$target/model.joblib" --only-show-errors

python3 - "$target" "$version" "$run_id" <<'PY'
import hashlib, json, sys
from pathlib import Path

target, version, run_id = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
identity = json.loads((target / "model.json").read_text())
digest = hashlib.sha256((target / "model.joblib").read_bytes()).hexdigest()
problems = []
if identity.get("model_version") != version:
    problems.append(f"export is version {identity.get('model_version')}, the record says {version}")
if identity.get("run_id") != run_id:
    problems.append(f"export comes from run {identity.get('run_id')}, the record says {run_id}")
if identity.get("sha256") != digest:
    problems.append("model.joblib does not match the checksum in model.json")
if problems:
    sys.exit("Refusing the export: " + "; ".join(problems))
print(f"Export v{version} matches the champion record (run {run_id}).", file=sys.stderr)
PY
echo "$target"
