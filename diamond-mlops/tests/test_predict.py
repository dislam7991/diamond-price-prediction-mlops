"""predict.py loads the champion by alias and keeps the saved pipeline's checks."""

import pytest
from conftest import save_model
from test_tracking import _metrics

from diamond import evaluate, predict, register
from diamond.config import load_params
from diamond.train import log_training_run


def test_prediction_loads_the_champion_alias(store, tiny_pipeline, records):
    save_model(tiny_pipeline, store)
    log_training_run(tiny_pipeline, load_params(), "LinearRegression", None, records)
    (store / "metrics.json").write_text("{}")
    evaluate.log_evaluation(_metrics(250.0, 0.99))
    assert register.register() == 1

    assert predict.MODEL_URI.endswith("@champion")
    record = records.iloc[0].to_dict()
    assert predict.predict_one(record) == pytest.approx(tiny_pipeline.predict(records.iloc[:1])[0])
    record.pop("carat")
    with pytest.raises(ValueError, match="columns are missing"):
        predict.predict_one(record)
