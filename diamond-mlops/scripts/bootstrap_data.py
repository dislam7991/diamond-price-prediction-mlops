"""Copy the baseline dataset into data/raw/, where DVC tracks it.

The repository keeps one read-only copy of the public diamonds dataset in
data/baseline/. A fresh clone therefore works without a remote data store.
DVC (Data Version Control) tracks the working copy in data/raw/.
"""

import hashlib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "data/baseline/diamonds.csv"
DATA = ROOT / "data/raw/diamonds.csv"


def main():
    if DATA.exists():
        raise SystemExit("Data already exists. Use dvc pull/checkout to restore a selected version.")
    content = BASELINE.read_bytes()
    pointer = yaml.safe_load(DATA.with_suffix(".csv.dvc").read_text())
    expected = pointer["outs"][0]["md5"]
    if hashlib.md5(content, usedforsecurity=False).hexdigest() != expected:
        raise SystemExit("This pointer is not the baseline dataset. Restore it with dvc pull.")
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_bytes(content)
    print("Restored the baseline dataset from data/baseline/. Run dvc repro, then dvc push.")


if __name__ == "__main__":
    main()
