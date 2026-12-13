"""Score a feature-only CSV. Reject the entire file before replacing any output."""

import argparse
import os
import tempfile
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from api.schema import Diamond, Prediction
from diamond.serving import load_model


def score_file(source: Path, destination: Path, loader=load_model) -> int:
    if source.resolve() == destination.resolve():
        raise ValueError("Input and output paths must differ")
    frame = pd.read_csv(source)
    if set(frame.columns) != set(Diamond.model_fields):
        raise ValueError("CSV must contain exactly the nine diamond feature columns")
    if frame.empty:
        raise ValueError("CSV must contain at least one diamond")
    records = []
    for number, row in enumerate(frame.to_dict(orient="records"), start=2):
        try:
            records.append(Diamond.model_validate(row).model_dump())
        except ValidationError as error:
            raise ValueError(f"Invalid diamond at CSV line {number}: {error}") from error
    model = loader()
    predictions = []
    for start in range(0, len(records), 1000):
        predictions.extend(
            Prediction.model_validate(value).model_dump(mode="json")
            for value in model.predict(records[start : start + 1000])
        )
    result = pd.concat([frame.reset_index(drop=True), pd.DataFrame(predictions)], axis=1)
    # Write next to the destination, then replace atomically. Failed runs keep old output intact.
    descriptor, name = tempfile.mkstemp(prefix=".diamond-", suffix=".csv", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "w") as output:
            result.to_csv(output, index=False)
        os.replace(name, destination)
    finally:
        Path(name).unlink(missing_ok=True)
    return len(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"Scored {score_file(args.input, args.output)} diamonds into {args.output}")
