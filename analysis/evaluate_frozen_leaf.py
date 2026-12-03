#!/usr/bin/env python3
"""Evaluate frozen editor-map value models on one early snapshot per match."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score

from editor_provenance import sha256, validate_game, validate_inputs
from fit_leaf_classifier import FEATURES, features


def summarize(records):
    labels = [r["completed"] for r in records]
    probs = [r["completion_probability"] for r in records]
    completed = [r for r in records if r["completed"]]
    return {
        "matches": len(records),
        "completed": sum(labels),
        "completion_rate": float(np.mean(labels)) if records else None,
        "mean_predicted_probability": float(np.mean(probs)) if records else None,
        "brier": float(brier_score_loss(labels, probs)) if records else None,
        "always_predict_zero_brier": float(np.mean(labels)) if records else None,
        "auc": float(roc_auc_score(labels, probs)) if len(set(labels)) == 2 else None,
        "time_mae_seconds": float(mean_absolute_error(
            [r["actual_wonder_seconds"] for r in completed],
            [r["predicted_wonder_seconds"] for r in completed])) if completed else None,
        "time_mae_completed_matches": len(completed),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="C++ match JSONL")
    p.add_argument("--provenance", required=True)
    p.add_argument("--map-cache", required=True)
    p.add_argument("--classifier", required=True)
    p.add_argument("--time-model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--snapshot-seconds", type=float, default=600)
    args = p.parse_args()
    if not math.isfinite(args.snapshot_seconds) or args.snapshot_seconds < 0:
        p.error("snapshot time must be finite and nonnegative")
    metadata, allowed, hashes = validate_inputs([args.input], args.provenance, args.map_cache)
    model_paths = [Path(args.classifier), Path(args.time_model)]
    models = [json.loads(path.read_text()) for path in model_paths]
    for path, model, kind in zip(model_paths, models, ("logistic_completion", "linear_completion_time")):
        if (metadata.get("fit_model_sha256", {}).get(path.name) != sha256(path) or
            model.get("type") != kind or model.get("schema") != "snapshot_15_v1" or
            model.get("map_source") != "scenario_editor" or model.get("feature_names") != FEATURES or
            model.get("source_engine_sha256") != metadata["engine_sha256"] or
            model.get("source_cache_sha256") != metadata["cache_sha256"]):
            raise ValueError(f"model metadata or hash does not match: {path}")
    classifier, time_model = models
    deadline = classifier["deadline"]
    if (not math.isfinite(deadline) or deadline <= args.snapshot_seconds or
        time_model["deadline"] != deadline or classifier["train_maps"] != time_model["train_maps"] or
        classifier["test_maps"] != time_model["test_maps"]):
        raise ValueError("incompatible model deadlines or map splits")
    coefficients = [np.asarray(model["coefficients"], dtype=float) for model in models]
    if any(x.shape != (len(FEATURES),) or not np.all(np.isfinite(x)) for x in coefficients):
        raise ValueError("invalid model coefficients")
    if any(not math.isfinite(model["intercept"]) for model in models):
        raise ValueError("invalid model intercept")
    records, skipped, seen = [], [], set()
    for line in Path(args.input).read_text().splitlines():
        row = json.loads(line)
        game = row["game"]
        validate_game(game, allowed, row.get("horizon"), deadline)
        key = (row["cand"], game["map"], game["seed"], game["civ"])
        if key in seen:
            raise ValueError(f"duplicate match: {key}")
        seen.add(key)
        snaps = [s for s in game.get("snaps", []) if args.snapshot_seconds <= s["t"] < deadline]
        if not snaps:
            skipped.append({"candidate": row["cand"], "map": game["map"], "reason": "no snapshot at or after requested time"})
            continue
        snap = min(snaps, key=lambda s: s["t"])
        x = np.asarray(features(snap), dtype=float)
        if not np.all(np.isfinite(x)):
            raise ValueError(f"invalid snapshot inputs: {key}")
        z = float(x @ coefficients[0] + classifier["intercept"])
        probability = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        raw_time = float(x @ coefficients[1] + time_model["intercept"])
        prediction = max(float(snap["t"]), min(deadline, raw_time))
        wonder = game.get("wonder")
        completed = wonder is not None and wonder <= deadline
        group = ("fitting_maps" if game["map"] in classifier["train_maps"] else
                 "held_out_maps" if game["map"] in classifier["test_maps"] else "other_maps")
        records.append({"candidate": row["cand"], "map": game["map"], "group": group,
                        "snapshot_seconds": snap["t"], "completed": int(completed),
                        "actual_wonder_seconds": wonder if completed else None,
                        "completion_probability": probability,
                        "predicted_wonder_seconds": prediction,
                        "unclipped_prediction_seconds": raw_time})
    output = {
        "description": "One snapshot per match; time error only on completed matches. Development check, not final test.",
        "input_sha256": hashes,
        "model_sha256": {path.name: sha256(path) for path in model_paths},
        "snapshot_requested_seconds": args.snapshot_seconds,
        "overall": summarize(records),
        "by_map_group": {group: summarize([r for r in records if r["group"] == group])
                         for group in ("fitting_maps", "held_out_maps", "other_maps")},
        "skipped": skipped,
        "matches": records,
    }
    Path(args.out).write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
