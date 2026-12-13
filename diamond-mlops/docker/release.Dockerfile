# Stage 8: a release image is the Stage 7 API image plus one approved model export.
# Kubernetes pulls images; it never mounts your laptop. The export rides inside the
# image, so every pod of one release serves the same model version, and a rollback
# is a return to the previous image. This is the offline path of Stage 6 (X-5).
# Build context: the export directory, for example `models/release-v1`.
#   docker build -f docker/release.Dockerfile --build-arg MODEL_VERSION=1 \
#       -t diamond-api:v1 models/release-v1
# The API image itself never contains a model (Stage 7); only release images do.
ARG BASE_IMAGE=diamond-api:local
FROM ${BASE_IMAGE}
ARG MODEL_VERSION=unknown
# The registry version this release serves. Compare with /model-info at run time.
LABEL org.opencontainers.image.version=$MODEL_VERSION
# Copied as root, so the service user can read the model but not change it.
# The image sets no DIAMOND_MODEL_BUNDLE: the cluster's ConfigMap names the path.
COPY model.json model.joblib /models/champion/
# Stage 10: compile the bytecode once, at build time. Lambda's file system is read-only, so
# without this Python compiles every module again on every cold start: measured 16.7 s of
# init at 0.58 CPU (Lambda's share at 1,024 MB) against 7.1 s compiled. Init has 10 s; past
# that, Lambda starts it again inside the first request. Pods start faster too. The Stage 7 API
# image skips this to stay small; a release pays about 115 MB once.
USER root
RUN python -m compileall -q -j 0 /opt/venv/lib /app/src /app/api > /dev/null
USER app
