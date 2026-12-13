PYTHON = .venv/bin/python
# Limit parallelism for predictable laptop memory use.
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export LOKY_MAX_CPU_COUNT = 2

.PHONY: install train evaluate test lint format hooks predict
install:
	python3.12 -m venv .venv
	$(PYTHON) -m pip install --require-hashes -r requirements.txt
	$(PYTHON) -m pip install --no-deps --no-build-isolation -e .
	$(PYTHON) -m pip check

# A training run includes holdout evaluation so each run produces metrics.json.
train: validate
	$(PYTHON) -m diamond.train
	$(PYTHON) -m diamond.evaluate

evaluate:
	$(PYTHON) -m diamond.evaluate

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests flows api scripts/check_orchestration.py scripts/batch_score.py scripts/export_model.py scripts/check_serving.py scripts/load_test.py scripts/quality_gate.py scripts/lambda_event.py scripts/simulate_traffic.py scripts/check_monitoring.py scripts/check_rejection_panel.py scripts/simulate_actuals.py scripts/check_retraining.py
	$(PYTHON) -m black --check src tests flows api scripts/check_orchestration.py scripts/batch_score.py scripts/export_model.py scripts/check_serving.py scripts/load_test.py scripts/quality_gate.py scripts/lambda_event.py scripts/simulate_traffic.py scripts/check_monitoring.py scripts/check_rejection_panel.py scripts/simulate_actuals.py scripts/check_retraining.py

format:
	$(PYTHON) -m ruff check --fix src tests flows api scripts/check_orchestration.py scripts/batch_score.py scripts/export_model.py scripts/check_serving.py scripts/load_test.py scripts/quality_gate.py scripts/lambda_event.py scripts/simulate_traffic.py scripts/check_monitoring.py scripts/check_rejection_panel.py scripts/simulate_actuals.py scripts/check_retraining.py
	$(PYTHON) -m black src tests flows api scripts/check_orchestration.py scripts/batch_score.py scripts/export_model.py scripts/check_serving.py scripts/load_test.py scripts/quality_gate.py scripts/lambda_event.py scripts/simulate_traffic.py scripts/check_monitoring.py scripts/check_rejection_panel.py scripts/simulate_actuals.py scripts/check_retraining.py

hooks:
	cd .. && diamond-mlops/.venv/bin/pre-commit install --config diamond-mlops/.pre-commit-config.yaml

predict:
	$(PYTHON) -m diamond.predict '$(RECORD)'

.PHONY: validate repro mlflow register
validate:
	$(PYTHON) -m diamond.validate

repro:
	.venv/bin/dvc repro

# Stage 4. The UI reads the same SQLite file that training writes, so runs show
# without restarting. Stop the server with Ctrl+C. Open http://127.0.0.1:5000.
mlflow:
	.venv/bin/mlflow server --backend-store-uri sqlite:///mlflow.db \
		--default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000

register:
	$(PYTHON) -m diamond.register

# Stage 5. Keep the server and serve process running in separate terminals.
PREFECT_API_URL ?= http://127.0.0.1:4200/api
export PREFECT_API_URL

.PHONY: flow flow-retry prefect serve orchestration-check
flow:
	$(PYTHON) -m flows.training_flow

flow-retry:
	$(PYTHON) -m flows.training_flow --simulate-failure

prefect:
	.venv/bin/prefect server start --host 127.0.0.1

serve:
	$(PYTHON) -m flows.serve

# Only in a disposable clone. Starts its own local server and checks two ticks.
orchestration-check:
	$(PYTHON) scripts/check_orchestration.py

# Stage 6. Bind locally for development; containers can override API_HOST.
API_HOST ?= 127.0.0.1
API_PORT ?= 8000
.PHONY: api
api:
	$(PYTHON) -m uvicorn api.app:app --host $(API_HOST) --port $(API_PORT)

.PHONY: serving-check
serving-check:
	$(PYTHON) scripts/check_serving.py

# Stage 7. Docker Desktop (WSL2 integration) must be running. Start order: mlflow,
# then train and register against it, then the API. See README.md, "Stage 7".
IMAGE ?= diamond-api:local
# AWS runs amd64. Apple Silicon builds this platform through emulation (slower, works).
PLATFORM ?= linux/amd64
# The commit the image is built from, with -dirty when the tree has uncommitted changes.
GIT_REVISION := $(shell git rev-parse HEAD 2>/dev/null)$(shell [ -z "$$(git status --porcelain 2>/dev/null)" ] || echo -dirty)
# Extra build flags, for example DOCKER_BUILD_ARGS='--secret id=ca_bundle,src=/path/ca.pem'
# on a network that inspects TLS. Usually empty.
DOCKER_BUILD_ARGS ?=
.PHONY: image up down reset-stack
image:
	docker build --platform $(PLATFORM) --build-arg GIT_REVISION=$(GIT_REVISION) $(DOCKER_BUILD_ARGS) -t $(IMAGE) .

up:
	GIT_REVISION=$(GIT_REVISION) docker compose up -d --build

down:
	docker compose down

# Also deletes the registry volume: runs, models, and artifacts.
reset-stack:
	docker compose down -v


# Stage 9. The quality gate CI runs after `make train`. It compares models/metrics.json with the
# thresholds in params.yaml and with the champion recorded in models/champion.json, and writes
# the report that CI posts on the pull request. Exit 1 blocks the merge.
GATE_REPORT ?= models/gate.md
# The commit named in the report. Empty means `git rev-parse HEAD`; CI passes the branch head,
# because a pull-request checkout is a merge commit nobody can look up.
GATE_COMMIT ?=
.PHONY: gate
gate:
	$(PYTHON) scripts/quality_gate.py --markdown $(GATE_REPORT) $(if $(GATE_COMMIT),--commit $(GATE_COMMIT))

# Stage 8. Minikube with the docker driver, Kubernetes 1.37.1, kubectl 1.37.1 (docs/versions.md).
# A release image is the API image plus one model export. See README.md, "Stage 8".
RELEASE_TAG ?= v1
BUNDLE ?= models/release-$(RELEASE_TAG)
# The service address. On WSL2, Windows, and macOS, `make k8s-url` blocks while it tunnels:
# keep it running in its own terminal and pass its address as K8S_URL.
K8S_URL ?=
LOAD_SECONDS ?= 60
LOAD_RATE ?= 20
.PHONY: cluster bundle release k8s-apply k8s-status k8s-url k8s-load k8s-delete
cluster:
	minikube start --driver=docker --kubernetes-version=v1.37.1 --cpus=2 --memory=4096
	minikube addons enable metrics-server

# Export the current champion into $(BUNDLE). Point MLFLOW_TRACKING_URI at the registry.
bundle:
	$(PYTHON) scripts/export_model.py $(BUNDLE)

# Build diamond-api:$(RELEASE_TAG) from $(IMAGE) and the export in $(BUNDLE), then copy it
# into the cluster. The label records the model version; /model-info confirms it.
release:
	docker build --platform $(PLATFORM) -f docker/release.Dockerfile \
		--build-arg BASE_IMAGE=$(IMAGE) \
		--build-arg MODEL_VERSION=$$($(PYTHON) -c "import json; print(json.load(open('$(BUNDLE)/model.json'))['model_version'])") \
		-t diamond-api:$(RELEASE_TAG) $(BUNDLE)
	minikube image load diamond-api:$(RELEASE_TAG)

k8s-apply:
	kubectl apply -f k8s/
	kubectl -n diamond rollout status deployment/diamond-api --timeout=180s

k8s-status:
	kubectl -n diamond get deployments,replicasets,pods,service,hpa -o wide

k8s-url:
	minikube service diamond-api -n diamond --url

k8s-load:
	@[ -n "$(K8S_URL)" ] || { echo 'Set K8S_URL to the address printed by `make k8s-url`.' >&2; exit 2; }
	$(PYTHON) scripts/load_test.py $(K8S_URL) --seconds $(LOAD_SECONDS) --rate $(LOAD_RATE)

# Removes every diamond object and keeps the cluster. `minikube delete` removes the cluster.
k8s-delete:
	kubectl delete namespace diamond --ignore-not-found

# Stage 10. Lambda runs the same release image, started by the runtime interface client.
# --provenance=false: Lambda accepts a single image manifest, not the attestation index that
# BuildKit adds by default (AWS "Deploy Python Lambda functions with container images").
LAMBDA_IMAGE ?= diamond-api:lambda-$(RELEASE_TAG)
INFRA_DIR ?= infra
TERRAFORM ?= terraform
.PHONY: lambda-release lambda-check tf-check mlflow-s3
# A second tracking store whose artifacts live in S3. The server uploads and downloads them
# (proxied access, MLflow 3 "tracking server" docs), so only the server needs AWS credentials.
# Train against it with MLFLOW_TRACKING_URI=http://127.0.0.1:5000. Stage 4's store is unchanged.
MLFLOW_S3_DB ?= mlflow-s3.db
MLFLOW_ARTIFACTS_DESTINATION ?=
mlflow-s3:
	@[ -n "$(MLFLOW_ARTIFACTS_DESTINATION)" ] || { echo 'Set MLFLOW_ARTIFACTS_DESTINATION=s3://<bucket>/mlflow (terraform output mlflow_artifact_root).' >&2; exit 2; }
	.venv/bin/mlflow server --backend-store-uri sqlite:///$(MLFLOW_S3_DB) \
		--artifacts-destination $(MLFLOW_ARTIFACTS_DESTINATION) --host 127.0.0.1 --port 5000

lambda-release:
	docker build --platform $(PLATFORM) --provenance=false -f docker/release.Dockerfile \
		--build-arg BASE_IMAGE=$(IMAGE) \
		--build-arg MODEL_VERSION=$$($(PYTHON) -c "import json; print(json.load(open('$(BUNDLE)/model.json'))['model_version'])") \
		-t $(LAMBDA_IMAGE) $(BUNDLE)

# Runs $(LAMBDA_IMAGE) under the Lambda runtime interface emulator, as Lambda would:
# read-only file system, writable /tmp, a user that is not the image's, the same handler.
lambda-check:
	bash scripts/check_lambda_local.sh $(LAMBDA_IMAGE)

# Format, validate, and test the Terraform with a mocked AWS provider. No credentials needed.
tf-check:
	$(TERRAFORM) -chdir=$(INFRA_DIR) fmt -check -recursive
	$(TERRAFORM) -chdir=$(INFRA_DIR) init -input=false -backend=false
	$(TERRAFORM) -chdir=$(INFRA_DIR) validate
	$(TERRAFORM) -chdir=$(INFRA_DIR) test

# Stage 11. Create the bind mount as your own user, before Docker can create it as root.
.PHONY: monitoring-up monitor traffic
monitoring-up:
	mkdir -p monitoring/state
	chmod -R a+rX monitoring/prometheus.yml monitoring/grafana
	docker compose -f docker-compose.yml -f docker-compose.monitoring.yml --profile monitoring up -d

monitor:
	PREFECT_API_URL= DIAMOND_PREDICTION_DB=monitoring/state/predictions.sqlite3 $(PYTHON) -m flows.monitor_flow

TRAFFIC_KIND ?= normal
traffic:
	$(PYTHON) scripts/simulate_traffic.py $(TRAFFIC_KIND)

.PHONY: monitoring-check
monitoring-check:
	$(PYTHON) scripts/check_monitoring.py

# Stage 12. The drill uses an isolated local registry and DVC remote, without AWS.
.PHONY: retraining-check live-error
retraining-check:
	env -u PREFECT_API_URL $(PYTHON) -m scripts.check_retraining

live-error:
	env -u PREFECT_API_URL DIAMOND_PREDICTION_DB=monitoring/state/predictions.sqlite3 $(PYTHON) -m flows.evaluate_live
