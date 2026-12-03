#!/usr/bin/env python3
"""Compare the training features to C++ features on an engine snapshot."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from fit_leaf_classifier import FEATURES, features


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", required=True)
    p.add_argument("--task", required=True, help="Single map@simulator-seed:civilization")
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="aoe-leaf-check-") as tmp:
        out = Path(tmp) / "snapshot.json"
        subprocess.run([args.binary, "leafcheck", "--tasks", args.task, "--out", str(out)], check=True)
        record = json.loads(out.read_text())
    expected = np.asarray(features(record["snapshot"]))
    actual = np.asarray(record["features"])
    if len(actual) != len(FEATURES):
        raise ValueError("Unexpected feature count")
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    print(f"All {len(FEATURES)} leaf features match the snapshot")


if __name__ == "__main__":
    main()
