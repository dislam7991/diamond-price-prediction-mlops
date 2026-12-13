# Model decisions

The retraining flow and rollback command write unique JSON decision notes here by default.
Review and commit the relevant notes for a real decision. Never overwrite a prior note.
Each note is also uploaded to its MLflow run under `decisions/`.

A promotion note records both models' metrics on both evaluation sets, the previous version,
the candidate run and model URI, reasons, result, and time.
The run stores data hashes, source commit, dirty-source status, and every split's row IDs.
A rejection keeps the alias unchanged. A pending or failed operation is not proof of recovery.

`make retraining-check` uses its own disposable registry and writes notes under its printed evidence directory.
It does not modify the Stage 9 committed `models/champion.json` baseline.
