"""CSV scoring preserves order, identity, and existing output on failure."""

import pandas as pd
import pytest

from diamond.serving import LoadedModel
from scripts.batch_score import score_file


def test_csv_scores_every_row_with_distinct_id(tmp_path, records, tiny_pipeline):
    source, output = tmp_path / "input.csv", tmp_path / "output.csv"
    records.to_csv(source, index=False)
    model = LoadedModel(tiny_pipeline, "diamond-price", "4", "champion", "run-4", "registry")
    assert score_file(source, output, lambda: model) == 2
    result = pd.read_csv(output)
    assert result.prediction.tolist() == pytest.approx([300, 800])
    assert result.prediction_id.nunique() == 2
    assert result.model_version.tolist() == [4, 4]
    assert result.carat.tolist() == records.carat.tolist()


def test_invalid_csv_does_not_load_model_or_replace_output(tmp_path, records):
    source, output = tmp_path / "input.csv", tmp_path / "output.csv"
    records.loc[1, "x"] = 0.0
    records.to_csv(source, index=False)
    output.write_text("previous result\n")
    with pytest.raises(ValueError, match="CSV line 3"):
        score_file(source, output, lambda: pytest.fail("Invalid rows reached model loading"))
    assert output.read_text() == "previous result\n"
    with pytest.raises(ValueError, match="must differ"):
        score_file(source, source)
