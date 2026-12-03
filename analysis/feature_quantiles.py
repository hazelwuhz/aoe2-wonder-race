#!/usr/bin/env python3
"""Quantiles of saved observation features by algorithm and map.

Reads rl_train JSON logs (the objects written by `--trace-inputs`) and emits
p1, p5, p10, Q1, median, Q3, p90, p95, and p99 for each feature. The raw logs
are only read. This does not retrain a policy, perturb features, or rerun games.

Each game has total weight 1. Finite observations of a feature inside that game
share the weight equally, so a longer game does not outweigh a shorter one.
Games with no finite value for a feature are left out of that feature's
quantile. A missing entry is a decision row whose value is absent or non-finite,
or one count per feature for a game that saved no decision rows.

Quantiles use the weighted inverse empirical distribution: the smallest
observed value whose cumulative weight reaches the requested probability.
Only the final evaluation checkpoint is used, which is the eval with the
largest episode count. An earlier checkpoint is a different policy.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

QUANTILES = (
    ("p1", 0.01),
    ("p5", 0.05),
    ("p10", 0.10),
    ("Q1", 0.25),
    ("median", 0.50),
    ("Q3", 0.75),
    ("p90", 0.90),
    ("p95", 0.95),
    ("p99", 0.99),
)

WEIGHTING = (
    "Each game has total weight 1. Each finite observation of a feature "
    "inside that game receives equal weight, so a longer game does not "
    "outweigh a shorter one. Games with no finite value for a feature are "
    "left out of that feature's quantile. A missing entry is a decision row "
    "whose value is absent or non-finite, plus one per feature when a game "
    "saved no decision rows. Quantiles use the weighted inverse empirical "
    "distribution: the smallest observed value whose cumulative weight "
    "reaches the requested probability. Only the final evaluation checkpoint "
    "is used (the eval with the most episodes). Raw decision logs are read "
    "and left unchanged."
)


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return value


def weighted_quantile(samples, probability):
    """Smallest value whose cumulative weight reaches probability * total.

    samples is a sequence of (value, weight) pairs. Empty input returns None.
    """
    ordered = sorted(samples, key=lambda item: item[0])
    if not ordered:
        return None
    total = math.fsum(weight for _, weight in ordered)
    if not math.isfinite(total) or total <= 0:
        return None
    if probability <= 0:
        return ordered[0][0]
    if probability >= 1:
        return ordered[-1][0]
    threshold = probability * total
    cumulative = 0.0
    for value, weight in ordered:
        cumulative = math.fsum((cumulative, weight))
        if cumulative >= threshold or math.isclose(
            cumulative, threshold, rel_tol=1e-9, abs_tol=1e-12
        ):
            return value
    return ordered[-1][0]


def _episode_rank(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("-inf")


def _final_checkpoint(log):
    """Return (episodes, games) from the last policy checkpoint in a log."""
    evals = log.get("evals")
    if isinstance(evals, list) and evals:
        chosen = None
        chosen_key = None
        for index, evaluation in enumerate(evals):
            if not isinstance(evaluation, dict):
                continue
            key = (_episode_rank(evaluation.get("episodes")), index)
            if chosen_key is None or key > chosen_key:
                chosen_key = key
                chosen = evaluation
        if chosen is None:
            return None, []
        games = chosen.get("games")
        return chosen.get("episodes"), games if isinstance(games, list) else []
    games = log.get("games")
    if isinstance(games, list):
        return log.get("episodes"), games
    if "decisions" in log or "map" in log:
        return log.get("episodes"), [log]
    return None, []


def _feature_names(log, games):
    declared = log.get("feature_names")
    if isinstance(declared, list) and all(isinstance(name, str) for name in declared):
        return tuple(declared)
    width = 0
    for game in games:
        if not isinstance(game, dict):
            continue
        rows = game.get("decisions")
        if not isinstance(rows, list):
            continue
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("inputs"), list):
                width = max(width, len(row["inputs"]))
    return tuple(f"f{index}" for index in range(width))


def _version(value):
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)


def _decision_rows(game):
    rows = game.get("decisions") if isinstance(game, dict) else None
    if not isinstance(rows, list):
        return []
    return rows


def _row_values(row, width):
    if not isinstance(row, dict) or not isinstance(row.get("inputs"), list):
        return [None] * width
    inputs = row["inputs"]
    values = []
    for index in range(width):
        if index >= len(inputs):
            values.append(None)
        else:
            values.append(finite_number(inputs[index]))
    return values


def _outcome(game, decisions):
    wonder = finite_number(game.get("wonder")) if isinstance(game, dict) else None
    fitness = finite_number(game.get("fitness")) if isinstance(game, dict) else None
    age = game.get("age") if isinstance(game, dict) else None
    if isinstance(age, bool) or not isinstance(age, int):
        age = None
    seed = game.get("seed") if isinstance(game, dict) else None
    civ = game.get("civ") if isinstance(game, dict) else None
    if not isinstance(civ, str):
        civ = None
    return {
        "seed": seed,
        "civ": civ,
        "fitness": fitness,
        "wonder": wonder,
        "age": age,
        "decisions": decisions,
    }


def _blank_cell(algorithm, map_name, version, names):
    return {
        "algorithm": algorithm,
        "map": map_name,
        "observation_version": version,
        "feature_names": names,
        "checkpoints": [],
        "outcomes": [],
        "rows_by_game": [],
        "decisions": 0,
        "games_without_traces": 0,
    }


def _consume_log(log, cells):
    if not isinstance(log, dict):
        raise TypeError("a decision log must be a JSON object")
    algorithm = log.get("algo")
    if not isinstance(algorithm, str) or not algorithm:
        algorithm = "unknown"
    version = _version(log.get("observation_version"))
    episodes, games = _final_checkpoint(log)
    names = _feature_names(log, games)
    noted = set()
    for game in games:
        if not isinstance(game, dict):
            continue
        map_name = game.get("map")
        if not isinstance(map_name, str) or not map_name:
            map_name = "unknown"
        key = (algorithm, map_name, version, names)
        cell = cells.get(key)
        if cell is None:
            cell = _blank_cell(algorithm, map_name, version, names)
            cells[key] = cell
        if key not in noted:
            cell["checkpoints"].append(episodes)
            noted.add(key)
        rows = _decision_rows(game)
        parsed = [_row_values(row, len(names)) for row in rows]
        cell["rows_by_game"].append(parsed)
        cell["decisions"] += len(rows)
        if not rows:
            cell["games_without_traces"] += 1
        cell["outcomes"].append(_outcome(game, len(rows)))


def _games_in_quantile(samples):
    if not samples:
        return 0
    # Each game that contributes a finite value adds total weight 1.
    return int(round(math.fsum(weight for _, weight in samples)))


def _feature_record(cell, index, name):
    samples = []
    missing = cell["games_without_traces"]
    for game_rows in cell["rows_by_game"]:
        observed = [row[index] for row in game_rows if row[index] is not None]
        missing += len(game_rows) - len(observed)
        if not observed:
            continue
        weight = 1.0 / len(observed)
        for value in observed:
            samples.append((value, weight))
    record = {
        "feature": name,
        "index": index,
        "observation_version": cell["observation_version"],
        "games": len(cell["outcomes"]),
        "decisions": cell["decisions"],
        "missing_entries": missing,
        "observed": len(samples),
        "games_in_quantile": _games_in_quantile(samples),
    }
    for label, probability in QUANTILES:
        record[label] = weighted_quantile(samples, probability)
    return record


def feature_quantile_report(logs):
    """Build the algorithm-by-map feature quantile report.

    logs is one rl_train result object, or a sequence of them. A result may
    also be a bare object with a games array, or one game with decision rows.
    """
    if isinstance(logs, dict):
        documents = [logs]
    else:
        documents = list(logs)
    cells = {}
    for document in documents:
        _consume_log(document, cells)
    report_cells = []
    for key in sorted(cells, key=lambda item: (
        item[0],
        item[1],
        "" if item[2] is None else item[2],
        item[3],
    )):
        cell = cells[key]
        features = [
            _feature_record(cell, index, name)
            for index, name in enumerate(cell["feature_names"])
        ]
        report_cells.append({
            "algorithm": cell["algorithm"],
            "map": cell["map"],
            "observation_version": cell["observation_version"],
            "feature_names": list(cell["feature_names"]),
            "checkpoints": list(cell["checkpoints"]),
            "games": len(cell["outcomes"]),
            "decisions": cell["decisions"],
            "games_without_traces": cell["games_without_traces"],
            "outcomes": cell["outcomes"],
            "features": features,
        })
    return {
        "report": "feature-quantiles-1",
        "weighting": WEIGHTING,
        "quantiles": [label for label, _probability in QUANTILES],
        "probabilities": {label: probability for label, probability in QUANTILES},
        "cells": report_cells,
    }


def _load_log(path):
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", help="saved rl_train JSON logs")
    parser.add_argument(
        "--out",
        help="write the report here instead of stdout; never a source log",
    )
    args = parser.parse_args(argv)
    sources = [Path(path).resolve() for path in args.logs]
    destination = Path(args.out).resolve() if args.out else None
    if destination is not None and destination in sources:
        print("refusing to overwrite a decision log", file=sys.stderr)
        return 2
    try:
        documents = [_load_log(path) for path in sources]
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    report = feature_quantile_report(documents)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if destination is None:
        sys.stdout.write(text)
    else:
        destination.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
