#!/usr/bin/env bash
# Stage 10: point the Lambda function at one image, wait until it serves it, and check it.
# Usage from diamond-mlops/: bash scripts/deploy_lambda.sh <function-name> <image-uri> [model-version]
#   <image-uri>      <account>.dkr.ecr.<region>.amazonaws.com/diamond-api@sha256:<digest>
#                    A digest names exact bytes. scripts/push_ecr.sh prints it after a push.
#   [model-version]  When given, /health must report this version, or the deploy fails.
#
# CD (cd.yml) runs this after every merge. A rollback is the same command with the previous
# image: this script prints it before it deploys, and `aws ecr describe-images` lists the rest.
# Terraform ignores the image after the first apply (infra/main.tf), so neither undoes the other.
set -euo pipefail
function_name=${1:?Usage: deploy_lambda.sh <function-name> <image-uri>}
image_uri=${2:?Usage: deploy_lambda.sh <function-name> <image-uri>}
expected_version=${3:-}
command -v aws >/dev/null || { echo 'Missing prerequisite: aws (AWS CLI v2)' >&2; exit 2; }
command -v curl >/dev/null || { echo 'Missing prerequisite: curl' >&2; exit 2; }
if [[ ! $image_uri =~ ^[0-9]{12}\.dkr\.ecr\.([a-z0-9-]+)\.amazonaws\.com/[a-z0-9._/-]+@sha256:[a-f0-9]{64}$ ]]; then
    echo "Deploy by digest: <account>.dkr.ecr.<region>.amazonaws.com/<repo>@sha256:<digest>" >&2
    exit 2
fi
region=${BASH_REMATCH[1]}
lambda() { aws lambda --region "$region" "$@"; }

previous=$(lambda get-function --function-name "$function_name" \
    --query 'Code.ResolvedImageUri' --output text)
echo "Previous image: $previous"
echo "Roll back with: bash scripts/deploy_lambda.sh $function_name $previous"

lambda update-function-code --function-name "$function_name" --image-uri "$image_uri" \
    --query 'LastUpdateStatus' --output text
# Lambda swaps the image in the background. Wait until the update finished (or failed).
lambda wait function-updated-v2 --function-name "$function_name"
serving=$(lambda get-function --function-name "$function_name" \
    --query 'Code.ResolvedImageUri' --output text)
[[ $serving == "$image_uri" ]] || { echo "FAIL: the function serves $serving" >&2; exit 1; }

# The first request after an update starts a new environment: allow for the cold start.
read -r url auth_type < <(lambda get-function-url-config --function-name "$function_name" \
    --query '[FunctionUrl, AuthType]' --output text)
signing=()
if [[ $auth_type == AWS_IAM ]]; then
    # A signed request, with the keys the AWS CLI uses from the environment (CD sets them).
    : "${AWS_ACCESS_KEY_ID:?AWS_IAM URL: export AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY}"
    signing=(--aws-sigv4 "aws:amz:$region:lambda" --user "$AWS_ACCESS_KEY_ID:$AWS_SECRET_ACCESS_KEY")
    [[ -z ${AWS_SESSION_TOKEN:-} ]] || signing+=(-H "x-amz-security-token: $AWS_SESSION_TOKEN")
fi
# --fail, not --fail-with-body: with a retry, the body of a 503 before the 200 would stay
# in the output, and the version check would read two answers.
health=$(curl -sS --fail --max-time 60 --retry 3 --retry-all-errors \
    "${signing[@]}" "${url}health")
echo "${url}health: $health"
if [[ -n $expected_version ]]; then
    served=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["model_version"])' <<<"$health")
    [[ $served == "$expected_version" ]] || {
        echo "FAIL: the function serves model version $served, expected $expected_version" >&2
        exit 1
    }
fi
echo "Deployed $image_uri"
