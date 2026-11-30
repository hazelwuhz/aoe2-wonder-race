#!/usr/bin/env python3
"""Fit a map-held-out logistic completion model for the C++ rollout leaf."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from editor_provenance import validate_game, validate_inputs

FEATURES = [
    "t", "age", "villagers", "log_food_gath", "log_wood_gath", "log_gold_gath",
    "log_stone_gath", "log_stock_total", "explored", "tc_idle", "walked_per_vill",
    "idle_per_vill", "n_techs", "n_farms", "n_tcs",
]


def features(s):
    gathered = s["gathered"]
    stock = s["stock"]
    buildings = s["buildings"]
    return [float(s["t"]), float(s["age"]), float(s["villagers"]),
            *[math.log1p(max(0.0, float(x))) for x in gathered],
            math.log1p(max(0.0, sum(float(x) for x in stock))),
            float(s["explored"]), float(s["tc_idle"]), float(s["walked_per_villager"]),
            float(s["idle_per_villager"]), float(len(s["techs"])),
            float(buildings.get("farm", 0)), float(buildings.get("town_center", 0))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", action="append", required=True, help="Full C++ match JSONL with snapshots")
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
    data = {"train": [], "test": []}
    matches = {"train": {m: {"completed": 0, "unfinished": 0} for m in train_maps},
               "test": {m: {"completed": 0, "unfinished": 0} for m in test_maps}}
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
            label = int(wonder is not None and 0 < wonder <= args.deadline)
            matches[group][game["map"]]["completed" if label else "unfinished"] += 1
            data[group].extend((features(snap), label, game["map"]) for snap in game.get("snaps", [])
                               if 0 <= float(snap["t"]) < args.deadline)
    for name, maps in (("train", train_maps), ("test", test_maps)):
        if not data[name] or {r[2] for r in data[name]} != maps:
            raise ValueError(f"Missing snapshots for requested {name} maps")
        if len({r[1] for r in data[name]}) < 2:
            raise ValueError(f"{name} maps need both completed and unfinished matches")
    x = np.array([r[0] for r in data["train"]])
    y = np.array([r[1] for r in data["train"]])
    xt = np.array([r[0] for r in data["test"]])
    yt = np.array([r[1] for r in data["test"]])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)).fit(x, y)
    scaler, logistic = model.steps[0][1], model.steps[1][1]
    coef = logistic.coef_[0] / scaler.scale_
    intercept = logistic.intercept_[0] - np.dot(coef, scaler.mean_)
    probabilities = model.predict_proba(xt)[:, 1]
    logits = np.clip(xt @ coef + intercept, -700, 700)
    if not np.allclose(1 / (1 + np.exp(-logits)), probabilities, rtol=1e-10, atol=1e-10):
        raise RuntimeError("Exported coefficients do not reproduce fitted probabilities")
    out = {"type": "logistic_completion", "schema": "snapshot_15_v1", "deadline": args.deadline,
           "feature_names": FEATURES, "coefficients": coef.tolist(), "intercept": float(intercept),
           "train_maps": sorted(train_maps), "test_maps": sorted(test_maps), "sources_sha256": hashes,
           "source_engine_sha256": metadata["engine_sha256"], "source_cache_sha256": metadata["cache_sha256"],
           "train_snapshots": len(x), "test_snapshots": len(xt), "sklearn_version": sklearn.__version__,
           "matches_by_map": matches,
           "heldout_brier": float(brier_score_loss(yt, probabilities)),
           "heldout_auc": float(roc_auc_score(yt, probabilities))}
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
