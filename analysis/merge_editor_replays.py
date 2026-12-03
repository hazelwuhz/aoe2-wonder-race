#!/usr/bin/env python3
"""Replace sparse snapshots with checked full-horizon replays of the same matches."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from editor_provenance import sha256
from fit_leaf_classifier import features


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", required=True)
    p.add_argument("--dense", required=True)
    p.add_argument("--full-vectors", required=True)
    p.add_argument("--dense-vectors", required=True)
    p.add_argument("--provenance", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    original, replays = rows(args.full), rows(args.dense)
    full_vectors = np.atleast_2d(np.loadtxt(args.full_vectors))
    dense_vectors = np.atleast_2d(np.loadtxt(args.dense_vectors))
    if dense_vectors.shape[1:] != full_vectors.shape[1:] or not np.array_equal(
            dense_vectors, full_vectors[:len(dense_vectors)]):
        raise ValueError("replay vectors must match the first full-run vectors in order")
    replacement = {(r["cand"], r["game"]["map"]): r for r in replays}
    if len(replacement) != len(replays):
        raise ValueError("duplicate replay match")
    used = []
    for row in original:
        key = (row["cand"], row["game"]["map"])
        if key not in replacement:
            continue
        replay = replacement[key]
        old, new = row["game"], replay["game"]
        if (row["horizon"] != 7200 or replay["horizon"] != 7200 or
            any(old[k] != new[k] for k in ("wonder", "end_time", "status", "seed", "civ")) or
            old["status"] != "played"):
            raise ValueError(f"replay differs from original match: {key}")
        old_300 = next(s for s in old["snaps"] if s["t"] == 300)
        new_300 = next(s for s in new["snaps"] if s["t"] == 300)
        if not all(math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-5)
                   for a, b in zip(features(old_300), features(new_300))):
            raise ValueError(f"replay features differ at 300 game seconds: {key}")
        old["snaps"] = new["snaps"]
        used.append(key)
    if set(used) != set(replacement):
        raise ValueError("not every replay has an original match")
    output = Path(args.out)
    output.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in original))
    meta_path = Path(args.provenance)
    metadata = json.loads(meta_path.read_text())
    metadata["input_sha256"] = {str(output.resolve()): sha256(output)}
    metadata["parent_input_sha256"] = {str(Path(x).resolve()): sha256(x) for x in (args.full, args.dense)}
    metadata["opening_replays"] = {
        "same_7200_second_horizon": True, "snapshot_interval_game_seconds": 20, "replaced": used,
        "checks": "Wonder, end time, status, seed, civilization and all 15 features at 300 game seconds matched"}
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Replaced snapshot sequences for {len(used)} checked matches")


if __name__ == "__main__":
    main()
