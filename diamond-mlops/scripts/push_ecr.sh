#!/usr/bin/env bash
# Stage 7: tag the local API image with the commit it was built from and push it to a registry.
# Usage from diamond-mlops/: bash scripts/push_ecr.sh <repository-uri> [local-image]
# Stage 10 pushes a release image the same way: bash scripts/push_ecr.sh <repository-uri> diamond-api:lambda-v1
#   <repository-uri>  ECR: <account-id>.dkr.ecr.<region>.amazonaws.com/<repository>
#                     Any other registry (for example a local one) is pushed without a login.
#   [local-image]     The image `make image` built. Default: diamond-api:local.
#
# ECR prerequisites (this script creates no AWS resources):
#   1. The repository exists. Create it once:
#        aws ecr create-repository --repository-name diamond-api --region <region>
#   2. Your IAM user has a policy with ecr:GetAuthorizationToken (resource *), and on the
#      repository: ecr:DescribeRepositories, ecr:BatchCheckLayerAvailability,
#      ecr:InitiateLayerUpload, ecr:UploadLayerPart, ecr:CompleteLayerUpload, ecr:PutImage,
#      and ecr:BatchGetImage (AWS "image push IAM" page, checked 2026-10-16).
#
# The 12-hour ECR token comes from the AWS CLI on each run. `docker login` saves it in your
# credential store, or base64-encoded in ~/.docker/config.json without a store. The script
# logs out of the ECR registry at the end, so the token does not stay on disk.
set -euo pipefail
repository=${1:?Usage: push_ecr.sh <repository-uri> [local-image]}
local_image=${2:-diamond-api:local}
command -v docker >/dev/null || { echo 'Missing prerequisite: docker' >&2; exit 2; }
docker image inspect "$local_image" >/dev/null 2>&1 || {
    echo "Image $local_image does not exist. Run 'make image' first." >&2
    exit 1
}

# The tag is the commit the image was built from, read from the image itself. Reading
# the checkout instead could name a commit whose code is not in the image.
revision=$(docker image inspect "$local_image" \
    --format '{{index .Config.Labels "org.opencontainers.image.revision"}}')
if [[ ! $revision =~ ^[0-9a-f]{40}(-dirty)?$ ]]; then
    echo "Image $local_image has no commit label. Build it with 'make image'." >&2
    exit 1
fi
tag=${revision:0:12}
if [[ $revision == *-dirty ]]; then
    tag="$tag-dirty"
    echo "Warning: the image was built from uncommitted changes. Tagging as $tag." >&2
fi
# Stage 10: a release image (Stage 8) carries the model version as a label. Its tag names both,
# for example 4cfb5d19b089-model1, so it never takes the tag of the API image of that commit.
model_version=$(docker image inspect "$local_image" \
    --format '{{index .Config.Labels "org.opencontainers.image.version"}}')
if [[ $model_version =~ ^[1-9][0-9]*$ ]]; then
    tag="$tag-model$model_version"
fi

registry=
if [[ $repository =~ ^([0-9]{12}\.dkr\.ecr\.([a-z0-9-]+)\.amazonaws\.com)/(.+)$ ]]; then
    registry=${BASH_REMATCH[1]}
    region=${BASH_REMATCH[2]}
    name=${BASH_REMATCH[3]}
    command -v aws >/dev/null || { echo 'Missing prerequisite: aws (AWS CLI v2)' >&2; exit 2; }
    aws ecr describe-repositories --region "$region" --repository-names "$name" >/dev/null || {
        echo "Repository $name does not exist in $region, or your user cannot read it." >&2
        echo "Create it once: aws ecr create-repository --repository-name $name --region $region" >&2
        exit 1
    }
    # The token goes through stdin, never through an argument or the shell history.
    aws ecr get-login-password --region "$region" |
        docker login --username AWS --password-stdin "$registry"
else
    echo "Not an ECR repository: pushing to $repository without a login." >&2
fi

docker tag "$local_image" "$repository:$tag"
docker push "$repository:$tag"
# A tag can be moved later. The digest names these exact bytes; deploy by digest.
digest=$(docker image inspect "$repository:$tag" --format '{{range .RepoDigests}}{{println .}}{{end}}' |
    grep "^$repository@" | head -n 1)
if [[ -n $registry ]]; then
    docker logout "$registry"
fi
echo "Pushed $repository:$tag"
echo "Digest: $digest"
