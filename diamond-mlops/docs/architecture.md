# Architecture: Diamond Price Prediction

One diagram of the whole system, and one reason for each tool.

The diagram and the table below match the code in this repository. `bash scripts/demo.sh` runs the
system in the order of the diagram and leaves the evidence in `models/demo-evidence/`.

## The system in one picture

GitHub and VS Code render the diagram. To edit it, paste the code block into
[mermaid.live](https://mermaid.live).

```mermaid
flowchart TB
  subgraph build["Build (laptop or GitHub Actions runner)"]
    RAW["Raw data<br/>data/raw/diamonds.csv<br/>DVC pointer in Git"] --> VALIDATE["Validate<br/>pandera schema<br/>src/diamond/validate.py"]
    VALIDATE --> TRAIN["Train and evaluate<br/>scikit-learn, params.yaml<br/>src/diamond/train.py, evaluate.py"]
    TRAIN --> GATE["Quality gate<br/>MAE at most 300, R2 at least 0.98,<br/>MAE no worse than champion<br/>scripts/quality_gate.py"]
    FLOW["Prefect flow<br/>flows/training_flow.py<br/>retries, schedule"] -.runs.-> VALIDATE
  end
  subgraph registry["Registry (MLflow)"]
    RUNS["Runs: params, metrics,<br/>git commit, data md5"] --> CHAMPION["Registered model diamond-price<br/>alias champion<br/>src/diamond/register.py"]
    CHAMPION --> EXPORT["Export: model.joblib + model.json<br/>scripts/export_model.py"]
  end
  subgraph serve["Serve"]
    API["FastAPI service<br/>/health /model-info /predict /predict/batch /metrics<br/>api/app.py"]
    BATCH["Batch job<br/>scripts/batch_score.py"]
    IMAGE["API image (no model)<br/>Dockerfile, docker-compose.yml"]
    RELEASE["Release image = API image + one export<br/>docker/release.Dockerfile"]
    LAMBDA["AWS Lambda function URL<br/>api/lambda_handler.py (Mangum)"]
    K8S["Kubernetes (optional)<br/>k8s/: rolling update, HPA, canary"]
  end
  subgraph delivery["Delivery (GitHub Actions)"]
    CI["Diamond CI: lint, tests,<br/>validate, train, gate<br/>.github/workflows/ci.yml"]
    CD["Diamond CD: build, push to ECR,<br/>deploy by digest, check /health<br/>.github/workflows/cd.yml"]
  end
  subgraph infra["Infrastructure (Terraform, infra/)"]
    S3["S3 bucket<br/>dvc/ mlflow/ releases/"]
    ECR["ECR repository"]
    IAM["IAM role and deploy policy,<br/>CloudWatch log group"]
  end
  subgraph observe["Observe"]
    LOG["Prediction log<br/>SQLite, keyed by prediction_id<br/>src/diamond/prediction_log.py"]
    PROM["Prometheus scrapes /metrics"]
    GRAFANA["Grafana dashboard<br/>monitoring/grafana/dashboards/diamond.json"]
    DRIFT["Drift report (Evidently)<br/>flows/monitor_flow.py"]
    ACTUALS["Actual prices arrive later<br/>scripts/simulate_actuals.py"]
    LIVE["Live error per model version<br/>flows/evaluate_live.py"]
  end
  subgraph decide["Decide (Stage 12)"]
    RETRAIN["Retrain flow: pull recent data,<br/>train a challenger, compare on the<br/>same holdout, promote or reject<br/>flows/retrain_flow.py"]
    ROLLBACK["Rollback: alias back to<br/>previous_champion, restart, verify<br/>scripts/rollback.sh"]
  end

  TRAIN --> RUNS
  GATE -->|pass| CHAMPION
  CHAMPION --> API
  CHAMPION --> BATCH
  EXPORT --> RELEASE
  IMAGE --> RELEASE
  RELEASE --> LAMBDA
  RELEASE --> K8S
  CI -->|green on main| CD
  CD --> ECR --> LAMBDA
  CD -->|fetches export| S3
  IAM -.-> LAMBDA
  RAW -.dvc push/pull.-> S3
  API --> LOG
  API --> PROM --> GRAFANA
  LOG --> DRIFT
  LOG --> LIVE
  ACTUALS --> LOG
  LIVE -->|worse| RETRAIN
  LIVE -->|worse| ROLLBACK
  RETRAIN -->|promote| CHAMPION
  ROLLBACK --> CHAMPION
  DRIFT -->|alert: investigate| LIVE
```

Read it top to bottom. Data is validated, a model is trained and gated, and the winner becomes
`champion` in the registry. The service loads one registry version at start, or one exported
bundle, and never trains. CI repeats the build on every change and blocks a worse model. CD
builds a release image from the tested commit and the champion's export, and points Lambda at
it by digest. The service logs every prediction. Actual prices arrive later and join that log,
so the live error of each model version is measured. A worse live error leads to one of two
actions: retrain a challenger and compare it with the champion, or roll the alias back.

## What runs where

| Place | What runs there | Started by |
|---|---|---|
| Laptop, WSL2 Ubuntu 24.04 | `make install`, `make train`, `make register`, the Prefect flows, `make api`, the Compose stack (`mlflow`, `api`, `prometheus`, `grafana`) | You |
| GitHub Actions | Diamond CI on every push and pull request, and every Monday 06:00 UTC. Diamond CD after a green CI run on `main` | Git events, the schedule |
| AWS, built by `infra/` | S3 (DVC remote, MLflow artifacts, release exports), ECR (images), Lambda (the API behind a function URL), IAM (a logs-only role for the function, a deploy policy for CI), CloudWatch Logs | `terraform apply`, then CD |
| Minikube, optional | `k8s/`: the release image with readiness and liveness probes, a rolling update with zero unavailable pods, an HPA, a canary track | You, Stage 8 |

The registry is local (SQLite, `mlflow.db`) or the `mlflow` Compose service. Nothing in the
cloud reads it: Lambda serves an immutable export (`docs/model-delivery.md`). That is
deliberate. A registry outage cannot take the service down, and a moved alias cannot change what
runs in production without a deploy.

## Each tool, and why

One reason each. The last column is the build stage that adds the tool. The "instead of" column
names the alternative and why it lost here, not in general.

| Tool | What it does here | Why this one | Instead of | Stage |
|---|---|---|---|---|
| Python 3.12, scikit-learn | `HistGradientBoostingRegressor` in a pipeline with ordinal encoding. Trains in about 18 seconds on a laptop and reproduces the notebook's MAE 279.29 | The notebook's winning model. Fast CPU training keeps every check (CI, the flow, the drill) short enough to run on every change | XGBoost, LightGBM: no gain on 54,000 rows, one more dependency | 2 |
| pandera | A schema for the raw and the cleaned frame: types, positive values, allowed categories, at least 50,000 rows. Runs before training and in CI | Schema as Python code next to the model code, pandas-native, lazy reports that list every failing check at once | Great Expectations: also a Python library, with its own data context, expectation suites and checkpoints to maintain. More structure than one 9-column table needs | 3 |
| DVC | Versions `diamonds.csv` outside Git by a pointer file, defines the `validate`, `train`, `evaluate` pipeline in `dvc.yaml`, and pushes data to a local remote (Stage 3) then S3 (Stage 10) | One tool versions the data and the pipeline, and `dvc pull` restores exactly the bytes a model was trained on. The pointer's md5 is logged on every MLflow run | Git LFS: stores files, has no pipeline and no `params diff` | 3 |
| MLflow 3 | Tracking (params, metrics, the git commit, the data md5, the Prefect run) and the model registry. `champion` is an alias; `models:/diamond-price@champion` is what the service loads. SQLite file in Stage 4, a server container from Stage 7 | Tracking and registry in one tool, no server needed on a laptop, and aliases instead of the old stages (an alias moves in one call, which is how the rollback works) | Weights and Biases: a commercial product whose default is a hosted service with an account per user; MLflow is open source and starts from one SQLite file. SageMaker Model Registry: AWS only, named in Stage 10 | 4 |
| Prefect 3 | `flows/training_flow.py` wraps validate, train, evaluate and register-if-better as tasks with retries and a schedule. `flows/retrain_flow.py` pulls recent data with retries, trains a challenger and compares it. `flows/monitor_flow.py` builds the drift report | Plain Python functions become tasks with one decorator. Retries live on the task that needs them (the network pull, not training). A local server and UI run on the laptop | Airflow: a scheduler, a web server and a metadata database for one flow. Alternatives slide and an optional session | 5 |
| FastAPI, Pydantic, uvicorn | `/predict` and `/predict/batch` with typed request models, so a bad diamond gets a 422 and never reaches the model. `/health` is 503 until a model is loaded. OpenAPI docs come free | Validation and documentation from the same type annotations, async server, the same app runs under uvicorn and under Lambda | Flask: validation by hand. BentoML, MLflow `models serve`: less control over readiness and identity | 6 |
| SQLite prediction log | Every prediction with its `prediction_id`, inputs, model version and time. Actual prices join by that ID | One file, no service, enough for one API process and the drill. The ID is the contract; the storage can change | A database server: the right answer for more than one replica, named in Stage 11 | 11 |
| Docker, Docker Compose | A multi-stage image, pinned base image by digest, non-root user, `HEALTHCHECK` on `/health`. Compose runs `api` with `mlflow`, and the monitoring profile adds `prometheus` and `grafana` | The same image runs on the laptop, in CI and on Lambda. The image never contains a model, so one image serves many model versions | Installing on the host: works on one laptop, not on the next | 7 |
| Kubernetes (Minikube), optional | `k8s/`: deployment with probes, rolling update with `maxUnavailable: 0`, service, HPA, a canary deployment parked at zero pods | The standard way to run many replicas with zero-downtime rollouts and a rollback in one command. Built, then left optional: Lambda is the cheaper cloud target for a small project | EKS: about 73 USD a month per cluster before any node (Stage 8 price line) | 8 |
| GitHub Actions | Diamond CI: `check` (lint, tests) then `model` (validate, train on the full holdout, gate). The gate report lands on the pull request. Diamond CD: image build, ECR push, release image, Lambda deploy by digest, `/health` check, behind the `production` environment approval | Runs where the code is, free for public repositories, `workflow_run` chains CD after CI, environments give the manual approval step | GitLab CI, Jenkins: another service to host or learn | 9 |
| Terraform 1.16.5, AWS provider 6.67.0 | `infra/`: S3 bucket (private, encrypted), ECR repository with a lifecycle policy, logs-only IAM role, log group, Lambda function from the release image, function URL, the `diamond-ci-deploy` policy. `infra/tests/` runs against a mocked provider | Declarative and reviewable: `plan` shows the change before it happens, `destroy` removes everything in the state file, the `project` tag finds anything created outside it, and the same files work on every machine | CloudFormation: AWS only. The console: nothing to review, nothing to destroy cleanly | 10 |
| AWS Lambda (container image), S3, ECR, IAM | The API as a function behind a function URL. S3 holds the DVC data, the MLflow artifacts and the release exports. ECR holds the images. IAM gives the function a logs-only role and CI a deploy-only policy | Pay per call and scale to zero: the project costs cents when idle. The same release image runs on Lambda and on Kubernetes | ECS or EC2: a running bill while nobody calls the model | 10 |
| Mangum | Turns the Lambda function URL event into an ASGI request for the FastAPI app, with the lifespan off so the model loads once at init | The app stays one FastAPI app. No second code path for the cloud | A separate Lambda handler with its own validation | 10 |
| prometheus-fastapi-instrumentator, Prometheus, Grafana | `/metrics` with request counts, latency and status codes, plus `diamond_live_mae` per model version and batch. Prometheus scrapes it; the provided dashboard shows requests, latency, errors, rejected inputs and drift share | The standard pull model for service metrics. The dashboard JSON is provisioned, so every user sees the same panels | CloudWatch only: fine on AWS, nothing on the laptop | 11 |
| Evidently | `monitor_flow` compares the recent predictions with the training reference and reports the share of drifted columns. A shifted batch raises the alert; a normal batch does not | A drift report with tests in a few lines, on the same pandas frames the model uses | Writing the statistical tests by hand | 11 |
| skops (through MLflow) | The model file format inside MLflow. Loading names the trusted types | Pickle runs any code in the file. skops loads only the types the loader trusts | joblib pickles | 4 |

## The two paths of a model

1. **Online.** `make api` resolves `champion` to one registry version at start, loads it, runs one
   sample prediction, and only then answers `/health` with 200. The version is pinned for the
   life of the process. A moved alias changes nothing until a restart: that is why
   `scripts/rollback.sh` restarts the API and checks `/model-info` after moving the alias.
2. **Offline.** `scripts/export_model.py` writes `model.joblib` and `model.json` (version, run,
   SHA-256). `DIAMOND_MODEL_BUNDLE` names the folder, the loader checks the checksum, and no
   registry call is made. The release image carries one export. Lambda and Kubernetes run that.

Both paths report the same `model_version` and `run_id` on `/model-info`. The demo checks that
the container and the Lambda emulator serve the same identity as the local API.

## The failure and the recovery the demo shows

- **The failed quality check.** `max_iter: 20` instead of 400 trains a worse model with no
  error anywhere. `make gate` exits 1 and writes the report CI posts on the pull request, and the
  `model` job is a required check, so the merge is blocked. Validation is the other gate: a
  negative carat or an unknown cut fails the pandera schema before training.
- **The recovery.** A planted bad model becomes `champion`; the live MAE on the same evaluation
  stones jumps. `bash scripts/rollback.sh` moves the alias to the version recorded as
  `previous_champion`, restarts the API, verifies `/health` and `/model-info`, and writes a
  decision note. The live MAE on the next batch returns to the healthy value. Old bad
  predictions stay in the log; a rollback does not rewrite history.

## What this system does not do

One operator and one API process: there is no
promotion lock and no shared audit store. The prediction log is one SQLite file. Alerts are
shown in Grafana and in the drift report, not delivered to a phone. The function URL has no
authentication by default (`function_url_auth_type` in `infra/variables.tf`). Retraining is a flow you run, not an automatic
reaction to drift: an alert is evidence for investigation, not an instruction to retrain.

## Sources

Official documentation, checked 2026-10-27: MLflow model registry (aliases, `models:/name@alias`),
Prefect 3 task retries (`retries`, `retry_delay_seconds`), Terraform `test` with `mock_provider`,
AWS Lambda container images and function URLs, FastAPI request validation, pandera
`DataFrameSchema`, DVC pipelines and remotes, Evidently reports, Prometheus and Grafana
provisioning, Kubernetes deployments and probes. Project documents: `docs/problem-framing.md`
(the targets and the gate), `docs/lifecycle.md` (the loop this diagram expands),
`docs/model-delivery.md`, `docs/incident-runbook.md`.
