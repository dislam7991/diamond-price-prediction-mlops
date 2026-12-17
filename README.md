# Diamond Price Prediction: a complete MLOps project

This project predicts the price of a diamond in US dollars. It also contains everything
around the model that a running service needs. MLOps (machine learning operations) is the
set of practices that keep a model reliable after training: repeatable training, automatic
checks, deployment, monitoring, and recovery.

The model is small on purpose. The focus is in the system around it that keeps it operational, reliable, scalable, and resilient.

## What the project does

1. A script checks the data against a set of rules before training starts.
2. A training script fits the model and measures its error on rows of data unseen in training data.
3. A model registry stores each trained model. A registry is a list of model versions, with a label on the approved one.
4. A web API returns a price for one diamond or for a file of diamonds. An API (application programming interface) is a program that answers requests from other programs.
5. A container image packages the API so that it runs the same way on every machine.
6. GitHub Actions tests every change and blocks a model that is worse than the approved one.
7. Terraform files describe the AWS resources, so a person can create and delete them with one command.
8. A monitoring stack records every prediction and reports when the incoming data changes.
9. A retraining flow trains a new model, compares it with the approved one, and promotes it or rejects it. A rollback script returns to the previous model.

## Results

The model is a gradient boosting regressor from scikit-learn (`HistGradientBoostingRegressor`).
The holdout is the set of 10,755 rows that the model never saw during training.

| Metric | Value | Meaning |
|---|---|---|
| MAE | 279.29 USD | The mean absolute error. On average, a prediction is 279 USD from the real price. |
| RMSE | 524.92 USD | The root mean squared error. It gives large mistakes more weight. |
| R2 | 0.9826 | The model explains 98.26% of the price variation. |

Training uses a fixed random seed (42), so every run gives the same numbers. A test fails if
they change by 0.000001 or more.

## The tools, and what each one does

| Tool | Job in this project | Where |
|---|---|---|
| pandera | Checks each data column against rules (type, range, allowed values). | `diamond-mlops/src/diamond/validate.py` |
| DVC (Data Version Control) | Records which exact data file each model used. Git stores a small pointer file, and DVC stores the data. | `diamond-mlops/dvc.yaml` |
| scikit-learn | Trains the model. | `diamond-mlops/src/diamond/train.py` |
| MLflow | Records each training run and holds the model registry. The label `champion` marks the approved model. | `diamond-mlops/src/diamond/tracking.py`, `register.py` |
| Prefect | Runs the training steps in order, on a schedule, and tries a failed step again. | `diamond-mlops/flows/` |
| FastAPI | Serves predictions over HTTP and rejects invalid input. | `diamond-mlops/api/app.py` |
| Docker | Builds the container image. | `diamond-mlops/Dockerfile`, `docker-compose.yml` |
| Kubernetes | Runs several copies of the API and replaces them one at a time during an update. | `diamond-mlops/k8s/` |
| GitHub Actions | Runs the tests, the training, and the quality gate on every change. Then it builds and deploys the image. | `.github/workflows/` |
| Terraform | Describes the AWS resources as code. | `diamond-mlops/infra/` |
| AWS Lambda, S3, ECR, IAM | Lambda runs the API in the cloud. S3 stores data and models. ECR stores images. IAM controls access. | `diamond-mlops/infra/main.tf` |
| Prometheus and Grafana | Prometheus collects request counts and response times. Grafana shows them on a dashboard. | `diamond-mlops/monitoring/` |
| Evidently | Compares new input data with the training data and reports drift. Drift means that the new data looks different from the training data. | `diamond-mlops/src/diamond/monitoring.py` |

`diamond-mlops/docs/architecture.md` has one diagram of the whole system and the reason for each tool.

## Repository layout

```
.github/workflows/     ci.yml (tests, training, quality gate), cd.yml (build and deploy),
                       checks.yml (image build), diamond-numbers.yml (metric check)
diamond-mlops/
  src/diamond/         the Python package: data, validation, training, registry, monitoring
  api/                 the FastAPI service and the AWS Lambda entry point
  flows/               Prefect flows: training, monitoring, retraining
  scripts/             command-line tools: batch scoring, quality gate, deploy, rollback, demo
  tests/               168 automated tests
  Dockerfile, docker/  the API image and the release image (API plus one model)
  docker-compose*.yml  local stack: API, MLflow, Prometheus, Grafana
  k8s/                 Kubernetes files: deployment, service, autoscaler, canary
  infra/               Terraform files and their tests
  monitoring/          Prometheus and Grafana configuration
  data/baseline/       a read-only copy of the public diamonds dataset
  docs/                architecture, problem framing, runbook, postmortem
  notebooks/           the original exploration notebook
  README.md            the detailed guide: commands for every stage
```

## What you need

- Linux, macOS, or Ubuntu in WSL2 on Windows. WSL2 is the Windows feature that runs Linux.
- Python 3.12, Git, and GNU Make.
- Docker, only for the container, Kubernetes, and monitoring steps.
- Terraform 1.16.5, only for the infrastructure checks. `bash scripts/install_terraform.sh` installs it.
- An AWS account, only for the real cloud deployment. Everything else runs on your computer.

## Run it on your computer (free)

Run these commands from the repository root.

```bash
cd diamond-mlops
make install                                  # creates .venv and installs the pinned packages
.venv/bin/python scripts/bootstrap_data.py    # copies the dataset to data/raw/
make train                                    # checks the data, trains, and writes models/metrics.json
make test                                     # runs the automated tests
make register                                 # approves the model: the label "champion" points to it
make api                                      # starts the API at http://127.0.0.1:8000
```

In a second terminal, ask for one price:

```bash
cd diamond-mlops
curl -fsS -H "Content-Type: application/json" --data-binary @examples/diamond.json http://127.0.0.1:8000/predict
```

Open http://127.0.0.1:8000/docs to see every endpoint. Stop the API with Ctrl+C.

### The whole system in one command

`scripts/demo.sh` runs every part in order and saves the evidence in `models/demo-evidence/`.
It needs a fresh clone: no `.venv`, no restored data, and no uncommitted changes.

```bash
cd diamond-mlops
bash -euo pipefail scripts/demo.sh                       # no Docker, no AWS, about 10 minutes
bash -euo pipefail scripts/demo.sh --docker --terraform  # adds the container and the Terraform checks
```

The demo reproduces the metrics, registers the model, and runs the Prefect flow with one retry.
It serves predictions, and it shows the quality gate blocking a worse model.
It measures drift, runs the retraining drill, and rolls back a bad model.
The demo creates no AWS resources.

### More local steps

| Step | Command | Needs |
|---|---|---|
| API and MLflow in containers | `make up` | Docker |
| Dashboards (Grafana at http://127.0.0.1:3000) | `make monitoring-up` | Docker |
| Drift report | `make traffic` and then `make monitor` | Docker |
| Kubernetes on your computer | `make cluster`, `make release`, `make k8s-apply` | Docker, Minikube, kubectl |
| Terraform checks with a simulated AWS | `make tf-check` | Terraform |
| The Lambda image under the AWS emulator | `make lambda-release` and then `make lambda-check` | Docker |
| Retraining and rollback drill | `make retraining-check` | nothing extra |

`diamond-mlops/README.md` explains each step.

## Deploy to AWS (this costs money)

> **Warning.** The steps in this section create real resources in your AWS account, and AWS
> bills you for them. The design keeps the cost low: Lambda bills per request and costs nothing
> when idle, and the project target is 10 USD a month or less. The stored images and files
> still cost a small amount each month until you delete them. Run `terraform destroy` when you finish.

Nothing in this repository creates AWS resources by itself. Only you do, with your own AWS keys.
Use an IAM user (a sign-in with limited rights). Do not use the root user of the account.

```bash
cd diamond-mlops
terraform -chdir=infra init
terraform -chdir=infra plan      # free: shows what Terraform will create
terraform -chdir=infra apply     # COSTS MONEY: creates the S3 bucket, ECR repository, IAM role, log group
make image && make bundle && make lambda-release
bash scripts/push_ecr.sh <repository-uri> diamond-api:lambda-v1    # COSTS MONEY: stores the image in ECR
# Put the printed image address in infra/terraform.tfvars as image_uri. Then:
terraform -chdir=infra apply     # COSTS MONEY: creates the Lambda function and its public URL
terraform -chdir=infra destroy   # deletes everything, including the images and the bucket contents
```

The function URL is public by default, so anyone with the URL can call it. Keep the test short,
or set `function_url_auth_type = "AWS_IAM"` in `infra/terraform.tfvars`.

The automatic deployment in `.github/workflows/cd.yml` stays off until you set the repository
variable `ECR_REPOSITORY` on GitHub. The file header lists the variables and the secrets.
Store AWS keys only as GitHub secrets. Never put keys in a file in Git.

## What the project does not do

- The project assumes one operator and one API process. It has no lock that stops two people from promoting a model at the same time.
- The prediction log is one SQLite file. A service with several copies needs a database server.
- Grafana and the drift report show alerts. Nothing sends them to a phone.
- A person starts the retraining flow. A drift alert is a reason to investigate, and it does not start retraining.
- The Terraform state file stays on one computer. A team keeps it in shared storage.

## How this project was built

The project was built in 12 stages. Code comments name the stage that added each part, for
example "Stage 7" for the container.

The automated checks cover the AWS path without an AWS account: Terraform tests against a
simulated provider, and the Lambda image runs under the AWS emulator. A real deployment
needs the steps in "Deploy to AWS".

## Data

The dataset is the public diamonds dataset that is distributed with
[ggplot2](https://ggplot2.tidyverse.org/reference/diamonds.html). It has 53,940 rows.
Each row has the carat weight, cut, color, clarity, dimensions, and price of one diamond.
