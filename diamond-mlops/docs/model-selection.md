# Model selection (Stage 4)

**Champion:** HistGradientBoosting, `max_iter` 400, `learning_rate` 0.05, `max_depth` none.
These are the `params.yaml` values. The model was registered with `make register`.

Six runs, all on the same holdout: seed 42, `test_size` 0.2, data MD5 `d25dba43d0c7286e246a5e05e8e13605`, 10,755 rows.
Measured on 2026-10-09 with the Stage 4 dependency lock. Model size is the MLflow model folder on disk.

| Run | MAE (USD) | R2 | MAE above 10,000 USD | Model size |
|---|---|---|---|---|
| RandomForest, 200 trees, `max_depth` 20 | 265.11 | 0.98276 | 939.21 | 564 MB |
| RandomForest, 100 trees, `max_depth` none | 265.74 | 0.98273 | 938.08 | 329 MB |
| **HistGradientBoosting, `learning_rate` 0.05** | **279.29** | **0.98256** | **935.51** | **2.1 MB** |
| HistGradientBoosting, `learning_rate` 0.1 | 282.76 | 0.98222 | 950.45 | 1.1 MB |
| Ridge, `alpha` 1.0 | 802.27 | 0.90702 | 2250.26 | 0.2 MB |
| Ridge, `alpha` 10.0 | 803.24 | 0.90701 | 2251.23 | 0.2 MB |

## Why this model

HistGradientBoosting with `learning_rate` 0.05 passes the offline gate in `docs/problem-framing.md`: MAE 279.29 is at most 300 and R2 0.98256 is at least 0.98.
RandomForest has about 14 USD lower MAE, but its model is 150 to 270 times larger, and that cost follows the model into the Stage 7 image and the Stage 10 Lambda function.
It is also slightly worse on diamonds above 10,000 USD, the error that the problem framing asks us to watch.
Ridge fails the gate, and a learning rate of 0.1 made every error measure worse.
We will try RandomForest again only with a size limit, for example fewer and shallower trees.
