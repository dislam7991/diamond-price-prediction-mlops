# Stage 7: the diamond price API as one image.
# Stage 1 builds the virtual environment. Stage 2 copies only that environment and
# the source into a slim runtime: no pip cache, no build context, no local state.
# The base image is pinned by digest, so every machine builds from the same bytes
# (python:3.12-slim-bookworm, Python 3.12.15, checked 2026-10-16).
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:34386ef0cb081344d7ec1c103ba398e6e9f64e9ab3a1509accc92a4e24a07258

FROM ${PYTHON_IMAGE} AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
RUN python -m venv /opt/venv
# Dependencies first. This layer is rebuilt only when the serving lock changes,
# so a code change does not download the numerical stack again.
COPY requirements-api.txt /tmp/requirements-api.txt
# Build-time secret: on a network that inspects TLS (a company proxy), pass its CA
# with `--secret id=ca_bundle,src=<file>`. The file is readable during this step
# only and is never written to a layer. Without the secret, pip trusts PyPI as usual.
RUN --mount=type=secret,id=ca_bundle \
    if [ -f /run/secrets/ca_bundle ]; then export PIP_CERT=/run/secrets/ca_bundle; fi \
    && /opt/venv/bin/pip install --require-hashes --no-compile -r /tmp/requirements-api.txt
# Trim what the service never imports: the packages' own test suites, and pip itself.
# With --no-compile above there are no bytecode caches either. Python compiles at
# import time instead, which costs a few seconds at startup and saves about 270 MB.
RUN /opt/venv/bin/pip uninstall -y pip setuptools \
    && find /opt/venv/lib -type d \( -name tests -o -name test \) -prune -exec rm -rf {} +

FROM ${PYTHON_IMAGE} AS runtime
# The commit this image was built from. `make image` passes it; the push script reads it.
ARG GIT_REVISION=unknown
LABEL org.opencontainers.image.revision=$GIT_REVISION
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src:/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
# A process that is not root limits what a bug in the service can do.
RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin app
WORKDIR /app
# Source last: a code change rebuilds only this small layer. The files stay owned by
# root and readable by all, so the service user can run the code but not change it.
COPY src/ src/
COPY api/ api/
# Cloud checkouts can use umask 077. The non-root runtime must read copied source.
RUN chmod -R a+rX /app/src /app/api
USER app
# Configuration comes from the environment at run time, never from the image:
# MLFLOW_TRACKING_URI selects the registry, DIAMOND_MODEL_BUNDLE selects an offline export.
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"]
# Bind every interface inside the container. Compose publishes the port to localhost only.
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
