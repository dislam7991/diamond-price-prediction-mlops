"""Create a trusted offline bundle from the current registered champion."""

import argparse
from pathlib import Path

from diamond.serving import export_bundle

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(export_bundle(args.directory).info())
