#!/usr/bin/env bash
# Stage 10: run a Lambda release image on this machine, the way Lambda runs it, and call it.
# Usage from diamond-mlops/: bash scripts/check_lambda_local.sh [image]   (default diamond-api:lambda-v1)
#
# The runtime interface emulator (RIE) plays the Lambda service: it accepts an invoke on
# port 8080 and hands the event to the runtime interface client in the image. Same handler,
# same image_config as infra/main.tf. Like Lambda: read-only file system, writable /tmp,
# a user that is not the image's own. Nothing here touches AWS.
#
# The emulator binary is copied once from the AWS Lambda Python base image, pinned by digest
# (checked 2026-10-21), into .lambda-rie/ (ignored by Git).
set -euo pipefail
image=${1:-diamond-api:lambda-v1}
port=${LAMBDA_PORT:-9000}
rie_image=public.ecr.aws/lambda/python:3.12@sha256:37fe9ca4183c36ec57e4c5eabb8893cd9fbc9c0f3053b903d9a57eb2bd6bafcc
rie_dir=$PWD/.lambda-rie
name=diamond-lambda-check
python=.venv/bin/python

command -v docker >/dev/null || { echo 'Missing prerequisite: docker' >&2; exit 2; }
command -v curl >/dev/null || { echo 'Missing prerequisite: curl' >&2; exit 2; }
docker image inspect "$image" >/dev/null 2>&1 || {
    echo "Image $image does not exist. Run 'make lambda-release' first." >&2
    exit 1
}

if [[ ! -x $rie_dir/aws-lambda-rie ]]; then
    echo "Copying the emulator from $rie_image"
    mkdir -p "$rie_dir"
    holder=$(docker create --platform linux/amd64 "$rie_image")
    docker cp "$holder:/usr/local/bin/aws-lambda-rie" "$rie_dir/aws-lambda-rie"
    docker rm "$holder" >/dev/null
fi

cleanup() { docker rm -f "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup
started=$(date +%s.%N)
docker run -d --name "$name" --platform linux/amd64 \
    -p "127.0.0.1:$port:8080" \
    --read-only --tmpfs /tmp --user 993:990 \
    -e DIAMOND_MODEL_BUNDLE=/models/champion \
    -v "$rie_dir:/aws-lambda:ro" \
    --entrypoint /aws-lambda/aws-lambda-rie \
    "$image" /opt/venv/bin/python -m awslambdaric api.lambda_handler.handler >/dev/null

url="http://127.0.0.1:$port/2015-03-31/functions/function/invocations"
# invoke METHOD PATH [BODY-FILE] -> prints the function's response (statusCode, body, ...)
invoke() {
    "$python" scripts/lambda_event.py "$@" | curl -sS --retry 30 --retry-connrefused --retry-delay 1 \
        -H 'content-type: application/json' --data-binary @- "$url"
}
field() { "$python" -c "import json,sys; r=json.load(sys.stdin); print($1)"; }

health=$(invoke GET /health)
cold=$("$python" -c "import time; print(f'{time.time() - $started:.1f}')")
status=$(field 'r["statusCode"]' <<<"$health")
if [[ $status != 200 ]]; then
    echo "FAIL: /health returned $status: $health" >&2
    docker logs "$name" >&2
    exit 1
fi
echo "health: $(field 'r["body"]' <<<"$health") (first answer after ${cold} s, start included)"

info=$(invoke GET /model-info | field 'r["body"]')
echo "model-info: $info"
expected=$(docker image inspect "$image" --format '{{index .Config.Labels "org.opencontainers.image.version"}}')
served=$(field 'r["model_version"]' <<<"$info")
[[ $served == "$expected" ]] || { echo "FAIL: image label says $expected, function serves $served" >&2; exit 1; }

predicted=$(invoke POST /predict examples/diamond.json)
[[ $(field 'r["statusCode"]' <<<"$predicted") == 200 ]] || { echo "FAIL: /predict: $predicted" >&2; exit 1; }
echo "predict: $(field 'r["body"]' <<<"$predicted")"

bad=$(mktemp)
echo '{"carat": 0}' >"$bad"
rejected=$(invoke POST /predict "$bad" | field 'r["statusCode"]')
rm -f "$bad"
[[ $rejected == 422 ]] || { echo "FAIL: an invalid diamond returned $rejected, expected 422" >&2; exit 1; }
echo "invalid input: 422"

loads=$(docker logs "$name" 2>&1 | grep -c 'Model load failed' || true)
[[ $loads == 0 ]] || { echo "FAIL: the model failed to load" >&2; exit 1; }
echo "PASS: $image answers like Lambda would."
