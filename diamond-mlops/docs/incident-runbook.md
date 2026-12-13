# Diamond incident runbook

Use the local registry and monitoring Compose stack for this drill.
Lambda uses an immutable export. Moving a registry alias cannot change a deployed Lambda image.

1. **Detect.** Check `/health`, service errors, and `diamond_live_mae` in Grafana.
   Run `make live-error`. Compare the same labeled batch across model versions.
   Check label coverage. Input drift alone does not establish a performance loss.
2. **Preserve evidence.** Save `/model-info`, the live report, and the incoming version's decision note.
   Stop scheduled promotions. Assign one operator to registry changes.
3. **Choose containment.** Inspect the current version's `previous_champion` tag in MLflow.
   Verify the prior version was healthy. Missing labels call for investigation, not automatic retraining.
4. **Roll back.** With the same `MLFLOW_TRACKING_URI` used for promotion, run:
   `bash scripts/rollback.sh`. The command restores the alias, restarts the API, and verifies `/health` and `/model-info`.
   A nonzero exit means recovery is unconfirmed. Inspect the failed decision note and API logs.
5. **Verify performance.** Send the same evaluation stones again and deliver their simulated actuals.
   Run `make live-error`. Compare the new batch's MAE and RMSE with the healthy batch.
   Old bad predictions remain in history; their errors do not disappear after rollback.
6. **Find the cause.** Check label joins, schema, row IDs, split evidence, data hashes, and deployment identity.
   Repair bad data or serving faults before training. Re-evaluate any challenger on both evaluation sets.
7. **Close.** Save the decision notes and write a blameless postmortem.
   Record impact, detection, containment, cause, and one preventive action with an owner.

MLflow stores the current alias, not alias history. Each operation writes a unique JSON note and an MLflow artifact.
An alias write and a process restart are separate operations. Failed recovery requires human investigation.
This project assumes one operator. Production needs a shared promotion lock and durable central audit storage.
