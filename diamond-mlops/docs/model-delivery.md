# Model delivery and readiness

Stage 6 introduces this contract for Stage 7 containers, Stage 8 readiness, and Stage 10 Lambda. Stage 8 adds the release image.

## Online start

1. From a fresh clone, install the hash lock and bootstrap the data (`scripts/bootstrap_data.py`).
2. Run `make train` and `make register` to provision the first approved champion.
3. Run `make api`. Startup resolves `champion` to one registry version.
4. Load that version's artifact, then run a readiness prediction before accepting traffic.

Every prediction reports the loaded version, even if another process later moves the alias.
Restart the API to adopt a newly promoted champion. The API never trains or promotes a model.
`/model-info` reports model name, version, alias, training run, and artifact source.
The alias describes the selection made at startup; it is not a promise about the alias's current registry target.

## Offline fallback

Export the approved champion while the registry is available:

```bash
.venv/bin/python scripts/export_model.py models/offline-champion
DIAMOND_MODEL_BUNDLE="$PWD/models/offline-champion" make api
```

The exporter writes `model.joblib` and `model.json` into a new directory.
The manifest contains the registry version, training run, model name, alias, and artifact SHA-256.
The loader checks the manifest and checksum before loading the artifact.
`DIAMOND_MODEL_BUNDLE` explicitly selects offline mode and makes no registry request.
Missing or invalid bundles fail readiness. There is no automatic switch to an unapproved training file.
Use a new directory for each export. Only load trusted exports; a checksum does not authenticate a publisher.

## Readiness

`GET /health` returns 200 only after a model loads and passes a sample prediction.
A missing champion, bad artifact, or invalid bundle leaves the service running but unready.
Health, model-info, and valid prediction requests return 503 in that state. `/docs` stays reachable.
Inspect server logs, repair provisioning, and restart. Startup does not poll or silently reload.
Stage 8 must use `/health` for readiness. A future liveness probe should check process health separately.

## Inputs and identity

- `/predict` accepts one diamond. `/predict/batch` accepts a JSON list of 1 to 1,000 diamonds.
- Positive, finite numeric fields and category choices match Stage 3's cleaned-data schema.
- Raw zero dimensions are removed before training. Serving rejects them because each request needs one answer.
- Input schemas omit price and training-only whole-dataset checks. Extra fields are rejected.
- Every prediction contains a UUID, model version, and price. Health and model-info describe the service, not a prediction.
- CSV scoring uses the same schemas. It rejects a whole file on any invalid row and leaves existing output unchanged.
- The CSV contains exactly the nine feature columns. Output adds prediction ID, model version, and prediction.
- IDs identify individual predictions. The same diamond scored twice gets two IDs. Persistent logging arrives in Stage 11.

## Containers (Stage 7)

The image never contains a model. `docker-compose.yml` runs an MLflow server as the service
`mlflow` with its own volume; the `api` container receives `MLFLOW_TRACKING_URI=http://mlflow:5000`
and follows the online start above. Training runs on the host against the published port.
The MLflow 3 server must allow the service name as a `Host` header (`--allowed-hosts`).
Offline mode mounts an exported bundle read-only and sets `DIAMOND_MODEL_BUNDLE`.
Docker reads `/health` for the container health status; an unready service is `unhealthy`.

## Kubernetes (Stage 8)

A release image is the API image plus one export at `/models/champion` (`docker/release.Dockerfile`).
The API image still contains no model; a release does, so every pod of a release serves one version.
The cluster's ConfigMap sets `DIAMOND_MODEL_BUNDLE`, which selects the offline path above.
A rollback is a return to the previous release image; it loads nothing from a registry.
Readiness is `/health`, as required. Liveness is `/live`, which only shows that the process answers.
A pod whose model failed to load stays running and unready, so its logs can be read; a restart would not provision a model.
A pod stops with a `preStop` pause of 5 seconds and then SIGTERM; uvicorn finishes open requests and refuses new ones.
Stage 10 builds the Lambda image the same way: one export inside the image.

## Lambda (Stage 10)

Lambda runs the Stage 8 release image. `infra/main.tf` sets the start command to the runtime
interface client and `DIAMOND_MODEL_BUNDLE=/models/champion`, the export inside the image.
`api/lambda_handler.py` loads that export once, at import (Lambda's init phase), and wraps the
same app with Mangum with the lifespan off. It never reads a registry: without the variable the
function stays unready and returns 503, as above.
CD gets the export from `s3://<bucket>/releases/v<N>/`, where `<N>` is the version in the merged
`models/champion.json`. `scripts/fetch_release.sh` refuses an export whose version, run, or
checksum differs. Deploys and rollbacks name an image digest (`scripts/deploy_lambda.sh`).

## Scope

Routes are unversioned. A `/v1/` prefix is the usual next step when the contract changes.
The service binds to localhost by default. It has no public authentication or production traffic controls.
Stage 7 may override `API_HOST` for a container. No AWS resources are provisioned here.

## Official API references checked 2026-10-15

- FastAPI lifespan: https://fastapi.tiangolo.com/advanced/events/
- TestClient lifespan: https://fastapi.tiangolo.com/advanced/testing-events/
- Pydantic field constraints: https://docs.pydantic.dev/latest/concepts/fields/
- MLflow model versions and aliases: https://mlflow.org/docs/latest/ml/model-registry/workflow/
