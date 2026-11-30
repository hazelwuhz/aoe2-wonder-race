#!/usr/bin/env python3
"""Fit a conditional completion-time model from completed C++ matches."""
import argparse
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fit_leaf_classifier import FEATURES, features
from editor_provenance import validate_game, validate_inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", action="append", required=True)
    p.add_argument("--train-map", action="append", required=True)
    p.add_argument("--test-map", action="append", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--deadline", type=float, default=7200)
    p.add_argument("--provenance", required=True, help="Run metadata for editor scenarios and match data")
    p.add_argument("--map-cache", required=True, help="Imported Scenario Editor map data used by the run")
    args = p.parse_args()
    train_maps, test_maps = set(args.train_map), set(args.test_map)
    if train_maps & test_maps or not args.deadline > 0:
        p.error("map groups must be disjoint and deadline must be positive")
    rows = {"train": [], "test": []}
    completed_matches = {"train": {m: 0 for m in train_maps}, "test": {m: 0 for m in test_maps}}
    metadata, allowed, hashes = validate_inputs(args.input, args.provenance, args.map_cache)
    if not (train_maps | test_maps) <= allowed:
        p.error("all requested maps must be listed editor scenarios")
    for name in args.input:
        path = Path(name)
        for line in path.read_text().splitlines():
            record = json.loads(line)
            game = record["game"]
            validate_game(game, allowed, record.get("horizon"), args.deadline)
            group = "train" if game["map"] in train_maps else "test" if game["map"] in test_maps else None
            if group is None:
                continue
            if game.get("status", "played") != "played" or record["horizon"] < args.deadline:
                raise ValueError(f"Failed match or short horizon in {name}")
            wonder = game.get("wonder")
            if wonder is None or not 0 < wonder <= args.deadline:
                continue
            completed_matches[group][game["map"]] += 1
            rows[group].extend((features(s), float(wonder), game["map"]) for s in game.get("snaps", [])
                               if 0 <= float(s["t"]) < float(wonder))
    for group, maps in (("train", train_maps), ("test", test_maps)):
        if not rows[group]:
            raise ValueError(f"No completed-match snapshots for {group} maps")
    x = np.array([r[0] for r in rows["train"]])
    y = np.array([r[1] for r in rows["train"]])
    xt = np.array([r[0] for r in rows["test"]])
    yt = np.array([r[1] for r in rows["test"]])
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(x, y)
    scaler, ridge = model.steps[0][1], model.steps[1][1]
    coef = ridge.coef_ / scaler.scale_
    intercept = ridge.intercept_ - np.dot(coef, scaler.mean_)
    predicted = model.predict(xt)
    np.testing.assert_allclose(xt @ coef + intercept, predicted, rtol=1e-10, atol=1e-8)
    out = {"type": "linear_completion_time", "schema": "snapshot_15_v1", "deadline": args.deadline,
           "feature_names": FEATURES, "coefficients": coef.tolist(), "intercept": float(intercept),
           "train_maps": sorted(train_maps), "test_maps": sorted(test_maps), "sources_sha256": hashes,
           "source_engine_sha256": metadata["engine_sha256"], "source_cache_sha256": metadata["cache_sha256"],
           "train_snapshots": len(x), "test_snapshots": len(xt), "sklearn_version": sklearn.__version__,
           "completed_matches_by_map": completed_matches,
           "heldout_mae_seconds": float(mean_absolute_error(yt, predicted)),
           "heldout_rmse_seconds": float(np.sqrt(mean_squared_error(yt, predicted)))}
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
