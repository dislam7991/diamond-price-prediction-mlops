# Diamond Price Prediction: the detailed guide

This file is the command reference for each build stage. Read the README in the
repository root first. The original notebook remains here. From Stage 3, DVC tracks
the dataset; see "Stage 3: versioned, validated data". The `src/diamond/` package runs
its selected model without a notebook. Each later stage adds one production practice.

Use Ubuntu in WSL2 on Windows, or a Linux/macOS terminal. Open this folder in
VS Code through Remote-WSL on Windows. Run the commands below inside Linux.

## Install and run the reproducible project (Stage 2)

Install Python 3.12 and GNU Make in your Linux environment first. From Stage 3, first
restore `data/raw/diamonds.csv` with the bootstrap or `dvc pull` (see the Stage 3
section below). Then, from the repository root, run:

```bash
cd diamond-mlops
make install
make train
make evaluate
make test
make lint
```

`make install` creates `.venv`, installs the hash-locked dependencies, then installs
this package in editable mode without downloading extra dependencies or build
tools. `pyproject.toml` declares exact direct pins and requires Python 3.12;
`requirements.txt` locks the notebook, package, development tools, and their
dependencies for Linux and macOS. Keep both files when you clone or export.

`make train` fits on the training rows, saves `models/diamond_pipeline.joblib`,
then evaluates the holdout and writes `models/metrics.json`. `make evaluate`
scores the saved pipeline again. It also trains a linear baseline on the same
training split and reports MAE on holdout diamonds above 10,000 USD with the
number of rows in that group. Those are context measurements; Stage 9 adds
the release quality gate.

With the baseline data and `params.yaml`, expect HistGradientBoosting, seed 42,
10,755 holdout rows, MAE `279.29262903257705`, RMSE `524.9243546483148`, and R2
`0.982563973914643`. A floating-point difference below `1e-6` is acceptable.
Show that two runs are repeatable:

```bash
make train
cp models/metrics.json /tmp/diamond-metrics-first.json
make train
cmp /tmp/diamond-metrics-first.json models/metrics.json
```

`cmp` prints nothing and returns zero when the files match. Stage 3 tracks metrics in Git and models with DVC. With data restored, a fresh clone's fast `make test`
skips the saved-model check until you train. After training, those checks also verify
the saved model name, hyperparameters, seed, and metrics against config. The
tests do not require a model to exceed a quality threshold.

The package layout separates responsibilities:

| File | Responsibility |
|---|---|
| `params.yaml` | Seed, split fraction, model choice and hyperparameters |
| `src/diamond/config.py` | Fixed feature schema, paths, config loading |
| `src/diamond/data.py` | Read the local CSV |
| `src/diamond/preprocess.py` | Clean rows, encode quality order, scale, split |
| `src/diamond/train.py` | Build, fit, save the chosen model |
| `src/diamond/evaluate.py` | Score the holdout and linear baseline |
| `src/diamond/predict.py` | Load the `champion` model (Stage 4) and predict a record |
| `src/diamond/tracking.py` | MLflow store, params, and lineage tags (Stage 4) |
| `src/diamond/register.py` | Gate a run and move the `champion` alias (Stage 4) |
| `tests/test_config_matches_code.py` | Detect config, code and artifact drift |

Change experiments in `params.yaml`, then train and evaluate again. Config is
required; a missing config fails rather than silently using defaults. The
preprocessor is fitted only on training data. The holdout is recreated from
the same cleaned data, split fraction and seed, so keep them unchanged between
training and evaluation. Stage 3 adds validation and data versioning.

To predict one record from the shell:

```bash
.venv/bin/python -m diamond.predict '{"carat":0.23,"cut":"Ideal","color":"E","clarity":"SI2","depth":61.5,"table":55.0,"x":3.95,"y":3.98,"z":2.43}'
```

From Stage 4 this needs a registered `champion` first (`make register`).
The JSON output contains `prediction` in USD. This is a local helper; the HTTP
service comes in Stage 6. Load only model files you trained or trust: joblib
deserialization can execute Python code.

## Code checks and Git hooks

From `diamond-mlops/`, run:

```bash
make format
make lint
make test
make hooks
```

Ruff checks code/imports, Black formats it, and pytest checks behavior. Hooks
use the same locked `.venv` executables as Make, so they do not download another
tool environment. `make hooks` installs the hooks into this Git checkout;
installation is an explicit local step, not a side effect of `make install`.
If a hook edits a file, inspect and stage the fix before committing again.

From the repository root, check all tracked files once:

```bash
diamond-mlops/.venv/bin/pre-commit run --all-files --config diamond-mlops/.pre-commit-config.yaml
```

The config's paths assume that `diamond-mlops/` is one level below the repository root.
`.github/workflows/ci.yml` runs install, lint and fast tests on pushes and
pull requests with a pinned Python version and immutable action commits (Stage 2
started this job in `checks.yml`; Stage 9 moved it next to the quality gate).
`checks.yml` keeps the image build.

## Reference-number check

The separate **Diamond reference numbers** workflow installs the lock, trains, and evaluates on Ubuntu with Python 3.12.14.
It fails if MAE, RMSE, or R2 differ from the reference by `1e-6` or more, or are nonfinite.
It runs for project changes, changes to its workflow, and manual dispatch.
This checks baseline reproducibility. It does not replace the later model-promotion gate.

## Open the original notebook

From the repository root, enter `diamond-mlops/`:

```bash
cd diamond-mlops
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m jupyterlab
```

Open `notebooks/01_diamond_exploration.ipynb` and select the Python 3 kernel.
Run every cell in order. The notebook reads `data/raw/diamonds.csv`, removes
duplicates and zero dimensions, compares models, and evaluates the winner on
10,755 held-out rows. Keep XGBoost out of this environment: the notebook's
optional hook can change the winning model if you install it.

The numerical versions are fixed so the notebook and later modules agree.
`requirements.in` lists direct dependencies; `requirements.txt` locks all
resolved dependencies with hashes and platform markers for Python 3.12 on
Linux and macOS. Model files and executed
notebook outputs are generated locally and ignored by Git.

## Verify setup

Install Docker Desktop with WSL2 integration and AWS CLI v2, and configure your
own IAM user (an AWS sign-in with limited rights). **Never create access
keys for the AWS root user.** Set `AWS_PROFILE` if you use a named profile.

From this folder:

```bash
bash scripts/verify_setup.sh
```

The script reports three checks, attempts all of them, and exits nonzero if any
fails:

1. AWS STS returns an IAM user identity. Root and role identities fail the Stage 0
   requirement. The script prints the result without displaying account details.
2. Docker runs `hello-world`, pinned by its published image digest, and removes
   the container when it finishes.
3. The notebook executes every cell in this folder's Python 3.12 virtual
   environment. It saves an executed copy in `notebooks/executed/` and checks
   MAE `279.29262903257705`, RMSE `524.9243546483148`, and R2
   `0.982563973914643`, using an absolute tolerance of `1e-9` for floating-point
   differences. Seed 42, HistGradientBoosting, and 10,755 holdout rows must match.

AWS STS only reads identity information; this script creates no AWS resources.
For a notebook-only rerun:

```bash
.venv/bin/python scripts/run_notebook.py
```

If AWS fails, check the CLI installation, profile and credential configuration.
If Docker fails, start Docker Desktop and check WSL integration. If the notebook
fails, read its traceback and reinstall the locked requirements in Python 3.12.
Each notebook cell has a 10-minute timeout; CPU parallelism is limited to keep
laptop memory use predictable.

The local notebook kernel may print `Kernel is running over TCP without
encryption`. This warning is expected during verification; use the final
PASS/FAIL result to check whether the notebook succeeded.

## Project docs

- `docs/problem-framing.md`: who uses the prediction, the targets (metric,
  latency, cost), production risks, and the maturity level today (Stage 1).
- `docs/lifecycle.md`: the project's ML lifecycle diagram and how each stage
  maps to a build stage (Stage 1).
- `docs/model-selection.md`: the Stage 4 runs and why the champion was chosen.
- `docs/architecture.md`: the whole system in one diagram, and why each tool was chosen.

## Data and references

The dataset is the public diamonds dataset that is distributed with
[ggplot2](https://ggplot2.tidyverse.org/reference/diamonds.html). It has 53,940 raw rows.
`data/baseline/diamonds.csv` is a read-only copy. `scripts/bootstrap_data.py` copies it to
`data/raw/`, where DVC tracks it.

The code follows the official documentation of each tool:
[scikit-learn 1.7.2](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html),
[Ruff](https://docs.astral.sh/ruff/configuration/),
[pre-commit](https://pre-commit.com/),
[GitHub Python CI](https://docs.github.com/en/actions/tutorials/build-and-test-code/python),
[AWS STS](https://docs.aws.amazon.com/cli/latest/reference/sts/get-caller-identity.html),
[Docker run](https://docs.docker.com/reference/cli/docker/container/run/),
[nbclient](https://nbclient.readthedocs.io/en/latest/client.html), and
[uv dependency compilation](https://docs.astral.sh/uv/pip/compile/).

## Stage 3: versioned, validated data

Stage 3 adds DVC 3.67.1 and pandera 0.33.1. Run commands from `diamond-mlops/`.
Install with `make install`. The current raw CSV is tracked by DVC, rather than Git.

### First local remote

A local remote belongs to your machine. It is not included in a Git clone.
Use an absolute folder outside every checkout. The following copies the baseline dataset from `data/baseline/` and seeds the remote:

```bash
.venv/bin/python scripts/bootstrap_data.py
mkdir -p "$HOME/diamond-dvc-remote"
.venv/bin/dvc remote add --local -d local "$HOME/diamond-dvc-remote"
.venv/bin/dvc repro
.venv/bin/dvc push
```

Run the bootstrap only when the CSV is absent. It checks the bytes against the current DVC pointer.
It refuses to substitute the baseline for another dataset version. An existing CSV is never overwritten.
If the remote is already populated, skip the bootstrap and use `dvc pull`.

### Fresh clone on the same machine

```bash
make install
.venv/bin/dvc remote add --local -d local "$HOME/diamond-dvc-remote"
.venv/bin/dvc pull
.venv/bin/dvc repro
make test
```

Both clones must use the same absolute remote path. A different machine needs its own seeded remote or a copied remote folder.
The model and validation report are cached. `models/metrics.json` stays in Git with `cache: false`.
`.dvc/config.local`, cache directories, and model binaries stay outside Git.

### Pipeline contract

`dvc stage list` lists exactly `validate`, `train`, and `evaluate`.
`dvc dag` also shows the raw-data pointer feeding those stages.
Validation reports row counts and the raw file's SHA-256. Training depends on that report and the raw CSV.
Evaluation depends on the model, CSV, preprocessing, configuration, and scoring code.
Seed, split fraction, and model parameters are tracked explicitly. Reinstall after changing the dependency lock.

The raw schema rejects missing columns, extra columns, wrong types, nulls, nonfinite numbers, invalid categories, and negative dimensions.
It requires positive carat, depth, table, and price. Raw zero dimensions and duplicates retain the Stage 2 cleaning behavior.
The cleaned schema requires positive dimensions and at least 50,000 rows. The baseline retains 53,775 clean rows.
A failed validation removes its previous report and stops `dvc repro` before training.
Old model files can remain after failure. They are not a successful new run.

`make train` also validates before training. `make evaluate` scores an existing artifact; use `dvc repro` for a full validated run.
A second unchanged `dvc repro` skips the stages. Change `model.params.learning_rate` to see training and evaluation rerun.
Use `dvc params diff` and `dvc metrics diff` before committing the changed parameters, lock, and metrics.

Deleting 10% of the rows leaves 48,546 raw rows and fails the 50,000-row requirement.
Treat this as a rejection demonstration, then restore the earlier commit and run `dvc checkout` and `dvc repro`.
For a successful changed-data experiment, optionally remove only 5%.

## Stage 4: tracked experiments and a registered champion

Every `make train` and every `dvc repro` that trains is now an MLflow run.
Training writes to `mlflow.db` in this folder. Model files go to `mlartifacts/`. Git ignores both.
No server is needed to train, so DVC, tests, and CI work offline.

```bash
make train          # one run: params, code and data versions, model, metrics
make mlflow         # UI at http://127.0.0.1:5000 (Ctrl+C stops it)
make register       # gate the run in models/ and move the champion alias
make predict RECORD='{"carat":0.23,"cut":"Ideal","color":"E","clarity":"SI2","depth":61.5,"table":55.0,"x":3.95,"y":3.98,"z":2.43}'
```

Each run records:

| What | Where in the run |
|---|---|
| `params.yaml` values | Params `seed`, `test_size`, `model.name`, `model.params.*` |
| Holdout results | Metrics `mae`, `rmse`, `r2`, `baseline_mae`, `n_test`, `mae_above_10000_usd`, and the `metrics.json` file |
| Code version | Tags `git_commit` and `git_dirty` (`true` means uncommitted changes) |
| Data version | Tag `data_md5`. It equals the MD5 in `data/raw/diamonds.csv.dvc` when `dvc_pointer_matches_data` is `true` |
| The model | Tag `model_uri`, a scikit-learn model with an input signature and example |

`make register` promotes the run that trained `models/`. To promote a run you chose in the UI, run `.venv/bin/python -m diamond.register --run-id <run id>`.
The gate is the offline gate in `docs/problem-framing.md`: MAE 300 or less, R2 0.98 or more, and MAE no worse than the current `champion`.
It refuses to compare runs scored on a different holdout (another seed, split fraction, or dataset).
A promotion adds a model version and tags it with the run ID, commit, data MD5, time, and reason. Then it moves the alias.

`predict.py` loads `models:/diamond-price@champion`. Moving the alias changes the model without a code change.
Set `DIAMOND_MODEL_URI` to load another version, for example `models:/diamond-price/1`.
Aliases replace the old Staging and Production stages, which MLflow deprecated.

`dvc repro` can restore a stage from its cache without running it. Then no new MLflow run appears, because nothing was trained.
DVC can also retrain and then skip evaluation, because the model file did not change. That run has no metrics. Use `make train` for a complete run.
RandomForest runs store 300 to 600 MB each in `mlartifacts/`. Watch your disk space.
To start over in a practice clone, stop `make mlflow`, then delete `mlflow.db` and `mlartifacts/` together.
MLflow 3 saves scikit-learn models with skops. `train.py` lists the tree types we trust, because we trained them ourselves.

## Stage 5: scheduled local training

Prefect 3.8.7 runs the existing pipeline as four ordered tasks.
Use separate terminals in this folder:

```bash
# Terminal one. Keep the local server running.
make prefect
# Terminal two. Run once with a deliberate first-attempt failure.
make flow-retry
# Then serve a deployment every ten minutes. Keep this process running too.
make serve
```

Open http://127.0.0.1:4200. Make sets the local `PREFECT_API_URL` for these commands.
For direct Python commands, export `PREFECT_API_URL=http://127.0.0.1:4200/api` first.
Use `.venv/bin/python -m flows.serve --daily` for 02:00 UTC each day.
Ctrl+C pauses the deployment schedule. Restarting the serve process enables it again.
The wrapper explicitly pauses through the API. Stop the runner before stopping the server.
The laptop, local server, and serve process must all remain running.

Scheduled runs keep the diamond MAE/R2 gate and additionally require strictly lower RMSE before replacing a champion.
Equal scores leave the champion unchanged. A rejected promotion is a successful pipeline outcome.
The four tasks use `NO_CACHE`, so every run validates, trains, evaluates, and checks promotion.
MLflow's `prefect_flow_run_id` tag links each trained model to the flow run.

Use one serve process per checkout. Stop it before manual training or editing shared data and parameters.
`make orchestration-check` verifies bad-data rejection, actual retries, and two scheduled runs in a disposable clone.
It temporarily edits data, restores the bytes, and stops its own local processes.

## Stage 6: serve the registered champion

After `make train` and `make register`, run `make api` and open http://127.0.0.1:8000/docs.
Send `examples/diamond.json` to `/predict`, or a list of diamonds to `/predict/batch`.
Every prediction includes its UUID and the actual loaded registry version.

```bash
curl -fsS -H "Content-Type: application/json" --data-binary @examples/diamond.json http://127.0.0.1:8000/predict
.venv/bin/python scripts/batch_score.py examples/diamonds.csv models/predictions.csv
```

See `docs/model-delivery.md` for fresh startup, offline exports, and 503 readiness behavior.

## Stage 7: the API in a container

Stage 7 packages the Stage 6 API as one image and runs it next to an MLflow server with Docker Compose.
Docker Desktop with WSL2 integration must be running. Run the commands from `diamond-mlops/`, in this order:

```bash
docker compose up -d --wait mlflow                       # the registry service, UI at http://127.0.0.1:5000
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 make train     # host training logs to that service
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 make register
make image                                               # builds diamond-api:local
docker compose up -d --wait api                          # loads the champion from http://mlflow:5000
curl -fsS http://127.0.0.1:8000/model-info
```

The API starts without a model if no champion exists yet. It stays running, answers 503, and logs why.
Register a champion, then `docker compose restart api`. Startup resolves the alias once (Stage 6).

The image holds the virtual environment and the source, nothing else. `.dockerignore` keeps data,
models, and tracking files out. `requirements-api.txt` is a serving-only hash lock (54 packages
instead of 290), constrained to `requirements.txt`, so the container predicts with the training stack.
The `Dockerfile` has two stages: the builder installs the lock, the runtime copies the finished
environment, keeps the source root-owned, runs as user `app`, and reports health from `/health`.
`make image` builds for `linux/amd64` (AWS runs it in Stage 10; Apple Silicon uses emulation) and
labels the image with the commit it was built from. `docker images` shows 559 MB (Docker 29,
checked 2026-10-16); a single-stage build of the same image is 833 MB.

Configuration is given at run time. `MLFLOW_TRACKING_URI` selects the registry; the Compose service
name is the hostname. MLflow 3 rejects unknown `Host` headers, so the server lists `mlflow:*` in
`--allowed-hosts`. `DIAMOND_MODEL_BUNDLE` selects an offline export instead, with no registry call:

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 .venv/bin/python scripts/export_model.py models/offline-champion
docker run --rm -p 127.0.0.1:8001:8000 -e DIAMOND_MODEL_BUNDLE=/bundle \
    -v "$PWD/models/offline-champion:/bundle:ro" diamond-api:local
```

`docker compose down` stops the stack and keeps the `mlflow-data` volume. `make reset-stack` deletes it.
`scripts/push_ecr.sh <repository-uri>` tags `diamond-api:local` with the commit recorded in the
image and pushes it. An ECR URI needs an existing repository and a push policy on your IAM user
(both in the script header); the script logs in through `aws ecr get-login-password`, pushes, and
logs out again. Any other registry is pushed as is. Deploy by the printed digest, not by the tag.

On a network that inspects TLS, pass the CA at build time; it is read during the install step only:
`DOCKER_BUILD_ARGS='--secret id=ca_bundle,src=/path/ca.pem' make image`.

## Stage 8: the API on Kubernetes

Stage 8 runs the Stage 7 image as three pods on a local Minikube cluster, updates them with no failed
requests, rolls back, and tries a new model on one pod. Minikube 1.39.0, kubectl 1.37.1, and Docker
Desktop with WSL2 integration must be installed (`docs/versions.md`). From `diamond-mlops/`:

```bash
make cluster                                   # minikube start with Kubernetes 1.37.1 + metrics-server
make train && make register                    # local registry: version 1 is champion
make bundle RELEASE_TAG=v1                     # export it to models/release-v1
make train && make register                    # a second approved version (tie allowed, Stage 4)
make bundle RELEASE_TAG=v2
make image                                     # diamond-api:local, as in Stage 7
make release RELEASE_TAG=v1                    # diamond-api:v1 = image + export, loaded into the cluster
make release RELEASE_TAG=v2
make k8s-apply                                 # kubectl apply -f k8s/, then wait for the rollout
make k8s-url                                   # the service address; keep it open on WSL2
curl -fsS <address>/model-info
```

A release image (`docker/release.Dockerfile`) is the API image plus one model export at
`/models/champion`. Kubernetes pulls images; it never mounts your disk. The ConfigMap sets
`DIAMOND_MODEL_BUNDLE`, so the pods start in offline mode (Stage 6) and need no registry.
`k8s/` holds one object per file, numbered so `kubectl apply -f k8s/` creates the namespace first:
namespace, ConfigMap, Secret example, stable Deployment (3 replicas, probes, rolling update),
NodePort Service, HPA, and the canary Deployment parked at zero replicas.

Rolling update, rollback, and canary, with the load tester counting failed requests and answers per
model version (`scripts/load_test.py`):

```bash
make k8s-load K8S_URL=<address> &                                       # 60 s at 20 requests/s
kubectl -n diamond set image deployment/diamond-api api=diamond-api:v2
kubectl -n diamond rollout status deployment/diamond-api
kubectl -n diamond rollout undo deployment/diamond-api                  # back to v1, no rebuild
kubectl -n diamond patch hpa diamond-api --type=merge -p '{"spec":{"minReplicas":9}}'
kubectl -n diamond scale deployment/diamond-api-canary --replicas=1     # 9 + 1: about 10% on version 2
make k8s-load K8S_URL=<address> LOAD_SECONDS=30
kubectl -n diamond get hpa                                              # a CPU target after a minute
```

Readiness is `/health` (200 only with a loaded model); liveness is `/live` (the process answers).
A pod stops with a 5-second `preStop` pause, then SIGTERM; uvicorn finishes open requests. With
`maxSurge: 1` and `maxUnavailable: 0`, the update measured zero failed requests. `make k8s-delete` removes the namespace; `minikube delete`
removes the cluster. No AWS resources are used.

## Stage 9: the pipeline runs on GitHub

Stage 9 adds no model code. It adds the automation around it: three workflows at the repository
root (`.github/workflows/`, one level above `diamond-mlops/`) and one script. From `diamond-mlops/`:

```bash
make train && make register          # promote; writes models/champion.json, commit it
make gate                            # the CI gate, locally: exit 0 passes, exit 1 blocks
```

- `ci.yml` (Diamond CI) runs on every push and pull request: job `check` (install, lint, tests),
  then job `model` (validate the data, `make train` on the full holdout, `make gate`). The gate
  report lands in the job summary, in an artifact, and as one comment on the pull request,
  updated on every push. The same workflow runs every Monday at 06:00 UTC and on "Run workflow":
  that is the continuous-training trigger.
- `scripts/quality_gate.py` applies the offline model gate from `docs/problem-framing.md` to a
  fresh `models/metrics.json`: MAE at most 300, R2 at least 0.98 (`params.yaml`, `quality_gate`),
  and MAE no worse than the champion recorded in `models/champion.json`. `make register` writes
  that record on every promotion; a record from another holdout (seed, test size, data) blocks the
  gate until you promote again. Training takes about 18 seconds, so CI trains on all rows.
- `cd.yml` (Diamond CD) starts when a Diamond CI run on `main` completes, and runs only when that
  run succeeded: it checks out the tested commit, builds the image with `make image` and pushes
  it with `scripts/push_ecr.sh`, tagged with the commit. The job runs only when the repository
  variable `ECR_REPOSITORY` is set and only from `main`, and waits for the `production`
  environment, where you add yourself as the required reviewer. The AWS keys are environment
  secrets, never files in Git. Make `model` a required check in a branch ruleset, so a red gate
  blocks the merge and not only the delivery.

`tests/test_quality_gate.py` and `tests/test_workflows.py` check the gate and the three workflow
files without calling GitHub. These tests create no AWS resources.

## Stage 10: the API on AWS Lambda, built by Terraform

Stage 10 adds no model code. It moves the project to AWS: `infra/` (Terraform), a Lambda entry
point for the same API, and a deploy step in `cd.yml`. Only you run `terraform apply`, with your
own AWS keys; nothing in this repository creates AWS resources. From `diamond-mlops/`:

```bash
bash scripts/install_terraform.sh          # Terraform 1.16.5, checksum checked
make tf-check                              # fmt, validate, tests on a mocked provider: no AWS
make image && make lambda-release          # the release image (Stage 8) for Lambda
make lambda-check                          # run it under the Lambda emulator and call it
```

- `infra/` creates an S3 bucket (`dvc/`, `mlflow/`, `releases/`), the ECR repository, a
  logs-only role, the log group, the Lambda function from the release image, a function URL, and
  the `diamond-ci-deploy` policy for GitHub Actions. Every resource carries `project=diamond-mlops`.
  Apply twice: first with no `image_uri` (no function yet), then push the release image and apply
  with `image_uri` set in `infra/terraform.tfvars`. After that, CD chooses the image; Terraform
  ignores it. `terraform destroy` removes all of it, the images and the bucket contents included.
- `api/lambda_handler.py` wraps the same FastAPI app with Mangum. It loads the export in the image
  once, at init, and never reads a registry. The release image now compiles its bytecode, because
  Lambda's file system is read-only. Measured locally at the CPU share of 1,024 MB: init about 7 s instead of about 17 s.
- DVC remote on S3: `.venv/bin/dvc remote add --local -d s3 "$(terraform -chdir=infra output -raw dvc_remote_url)"`,
  then `dvc push`. MLflow artifacts on S3: `make mlflow-s3 MLFLOW_ARTIFACTS_DESTINATION=<mlflow_artifact_root>`
  starts a second store whose server keeps the artifacts in S3.
- `cd.yml` fetches the export of the version in `models/champion.json` from
  `s3://<bucket>/releases/v<N>/` (`scripts/fetch_release.sh`), builds and pushes the release image,
  and points the function at its digest (`scripts/deploy_lambda.sh`). Set the repository variables
  `AWS_REGION`, `MODEL_BUCKET` and `LAMBDA_FUNCTION`; without `LAMBDA_FUNCTION` the job stops after
  the API image, as in Stage 9. A rollback is `bash scripts/deploy_lambda.sh diamond-api <previous image>`;
  the script prints that command before every deploy.

`tests/test_lambda_handler.py`, `tests/test_cloud_scripts.py`, `infra/tests/infra.tftest.hcl`, and
`tests/test_workflows.py` check the handler, the scripts, the plan, and the deploy steps without AWS.

## Stage 11: monitoring

Use `make monitoring-up`, `make traffic TRAFFIC_KIND=normal`, and `make monitor`.
`make monitoring-check` exercises logging, metrics, and measured drift with the registered model.
Prediction logs and reports are local ignored files. No AWS resources are needed.

## Stage 12: feedback, retraining, and recovery

`make retraining-check` runs the offline drill in a disposable local registry.
It exercises delayed labels, both promotion outcomes, and service recovery without AWS.
Run it in a disposable clone; it temporarily configures a local DVC remote.

`make live-error` reports delayed-label coverage and errors for the Stage 11 monitoring database.
`bash scripts/rollback.sh` restores the prior registry version and restarts the Compose API.
Select the same `MLFLOW_TRACKING_URI` used to promote that model.

See [the incident runbook](docs/incident-runbook.md).

## The end-to-end demo

`docs/architecture.md` has one diagram of the whole system and a reason for each tool.
`scripts/demo.sh` runs the whole system, including a failed quality check and a recovery.
From a fresh clone, in `diamond-mlops/`:

```bash
bash -euo pipefail scripts/demo.sh                      # the core path, no Docker, no AWS
bash -euo pipefail scripts/demo.sh --docker --terraform # adds the container, Lambda emulator and Terraform checks
```

The core path installs, restores the data, reproduces the notebook's numbers, registers the
champion and prints its lineage, runs the Prefect flow with a retry, serves one diamond and a CSV,
blocks the planted worse model at the quality gate, measures drift on normal and shifted traffic,
and runs the Stage 12 drill: a rejected challenger, a promoted challenger, a planted bad model,
and the rollback that restores the live error. Evidence lands in `models/demo-evidence/`; the clone stays clean. The Grafana dashboard and
the Compose rollback are the Stage 11 and 12 Docker demos (`make monitoring-up`,
`bash scripts/rollback.sh`); this script shows the same signals through `/metrics` and the
drill's local API.
