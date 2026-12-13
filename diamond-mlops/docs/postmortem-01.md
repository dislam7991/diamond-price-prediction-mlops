# Simulated Stage 12 incident: unsuitable model loaded

This is a fictional drill. No customers or real market prices were involved.
Run `make retraining-check` to measure it. Keep that run's `result.json` with this note.

**Impact.** The `incident` batch received Ridge predictions from a deliberately installed bad version.
The prediction log retained each request ID and model version.
Use `result.json` to fill the measured request count and MAE before presenting the drill.

**Detection.** Delayed actuals increased measured error for the incident version and batch.
The live report and Grafana series separated those predictions from healthy predictions.
A feature drift alert would not identify this model substitution.

**Containment.** Rollback restored the recorded previous version and restarted the API.
The checker verified its immutable version and sent the same evaluation rows again.
The `recovered` batch had the same MAE as the healthy batch.

**Cause.** Drill setup deliberately bypassed the normal promotion gate.
Changing the alias alone could not repair a process that already loaded the bad version.

**Actions.** The release operator must use the gated flow and verify the loaded version after every restart.
The project maintainer owns the automated rejection and rollback checks in `make retraining-check`.
No person is blamed for the planted failure.
