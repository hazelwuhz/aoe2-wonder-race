#!/usr/bin/env python3
"""Fixture for algorithm-by-map feature quantiles on a tiny synthetic log."""

import contextlib
import io
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feature_quantiles import feature_quantile_report, main, weighted_quantile


def fail(message):
    print(message)
    return 1


FINAL = {
    "algo": "q_lin",
    "observation_version": "v1",
    "feature_names": ["intercept", "food"],
    "evals": [
        {
            "episodes": 64,
            "games": [
                {
                    "map": "arena",
                    "seed": 1,
                    "civ": "britons",
                    "fitness": 0.1,
                    "wonder": None,
                    "age": 0,
                    "decisions": [
                        {"time": 0, "action": 0, "prior": 0, "legal": [0], "inputs": [0, 999]}
                    ],
                }
            ],
        },
        {
            "episodes": 128,
            "games": [
                {
                    "map": "arena",
                    "seed": 1,
                    "civ": "britons",
                    "fitness": 0.4,
                    "wonder": 3500,
                    "age": 3,
                    "decisions": [
                        {"inputs": [1, 0]},
                        {"inputs": [1, 0]},
                        {"inputs": [1, 0]},
                    ],
                },
                {
                    "map": "arena",
                    "seed": 2,
                    "civ": "franks",
                    "fitness": 0.2,
                    "wonder": None,
                    "age": 1,
                    "decisions": [{"inputs": [1, 100]}],
                },
                {
                    "map": "graupel",
                    "seed": 3,
                    "civ": "aztecs",
                    "fitness": 0.5,
                    "wonder": None,
                    "age": 2,
                    "decisions": [
                        {"inputs": [1, None]},
                        {"inputs": [1]},
                        {"inputs": [1, 4]},
                    ],
                },
            ],
        },
    ],
}

OTHER_VERSION = {
    "algo": "q_lin",
    "observation_version": "v2",
    "feature_names": ["intercept", "food"],
    "evals": [
        {
            "episodes": 10,
            "games": [
                {
                    "map": "arena",
                    "seed": 9,
                    "civ": "mayans",
                    "fitness": 0.9,
                    "wonder": None,
                    "age": 3,
                    "decisions": [{"inputs": [2, 7]}],
                }
            ],
        }
    ],
}

NO_TRACE = {
    "algo": "sarsa_lin",
    "observation_version": "v1",
    "feature_names": ["intercept"],
    "games": [
        {
            "map": "arena",
            "seed": 4,
            "civ": "celts",
            "fitness": 0.0,
            "wonder": None,
            "age": 0,
        }
    ],
}


def feature(cell, name):
    for row in cell["features"]:
        if row["feature"] == name:
            return row
    return None


def check_quantiles():
    # Three zeros from a long game and one 100 from a short game.
    # Equal game weights put Q3 on 100. Equal decision weights would put Q3 on 0.
    samples = [(0, 1.0 / 3.0), (0, 1.0 / 3.0), (0, 1.0 / 3.0), (100, 1.0)]
    if weighted_quantile(samples, 0.75) != 100:
        return fail("equal game weights should put Q3 on the short game")
    if weighted_quantile([(0, 1), (0, 1), (0, 1), (100, 1)], 0.75) != 0:
        return fail("equal decision weights should put Q3 on the long game")
    if weighted_quantile([], 0.5) is not None:
        return fail("empty quantile")
    report = feature_quantile_report([FINAL, OTHER_VERSION, NO_TRACE])
    cells = {(cell["algorithm"], cell["map"], cell["observation_version"]): cell for cell in report["cells"]}
    expect_keys = {
        ("q_lin", "arena", "v1"),
        ("q_lin", "graupel", "v1"),
        ("q_lin", "arena", "v2"),
        ("sarsa_lin", "arena", "v1"),
    }
    if set(cells) != expect_keys:
        return fail(f"cells {sorted(cells)} want {sorted(expect_keys)}")

    arena = cells[("q_lin", "arena", "v1")]
    if arena["checkpoints"] != [128]:
        return fail(f"used an earlier checkpoint {arena['checkpoints']}")
    if arena["games"] != 2 or arena["decisions"] != 4 or arena["games_without_traces"] != 0:
        return fail(f"arena counts {arena['games']} {arena['decisions']} {arena['games_without_traces']}")
    if [row["seed"] for row in arena["outcomes"]] != [1, 2]:
        return fail(f"outcomes {arena['outcomes']}")
    if arena["outcomes"][0]["fitness"] != 0.4 or arena["outcomes"][0]["wonder"] != 3500:
        return fail("early checkpoint outcome leaked into the final matrix")
    food = feature(arena, "food")
    if food["missing_entries"] != 0 or food["observed"] != 4 or food["games"] != 2:
        return fail(f"arena food counts {food}")
    if food["games_in_quantile"] != 2:
        return fail(f"arena food games in quantile {food['games_in_quantile']}")
    if food["observation_version"] != "v1" or food["decisions"] != 4:
        return fail("arena food identity")
    for label in ("p1", "p5", "p10", "Q1", "median"):
        if food[label] != 0:
            return fail(f"arena food {label} {food[label]}")
    for label in ("Q3", "p90", "p95", "p99"):
        if food[label] != 100:
            return fail(f"arena food {label} {food[label]}")
    intercept = feature(arena, "intercept")
    if any(intercept[label] != 1 for label, _ in (
        ("p1", None), ("median", None), ("p99", None)
    )):
        return fail(f"arena intercept {intercept}")
    if json.dumps(report).find("999") != -1:
        return fail("early checkpoint value 999 entered the report")

    graupel = cells[("q_lin", "graupel", "v1")]
    food = feature(graupel, "food")
    if food["missing_entries"] != 2 or food["observed"] != 1 or food["decisions"] != 3:
        return fail(f"graupel food {food}")
    if any(food[label] != 4 for label in ("p1", "Q1", "median", "Q3", "p99")):
        return fail(f"graupel food quantiles {food}")
    if feature(graupel, "intercept")["missing_entries"] != 0:
        return fail("graupel intercept should be present on every row")

    newer = cells[("q_lin", "arena", "v2")]
    if feature(newer, "food")["median"] != 7 or newer["observation_version"] != "v2":
        return fail("v2 arena was pooled with v1")

    silent = cells[("sarsa_lin", "arena", "v1")]
    row = feature(silent, "intercept")
    if silent["games"] != 1 or silent["decisions"] != 0 or silent["games_without_traces"] != 1:
        return fail(f"missing trace counts {silent}")
    if row["missing_entries"] != 1 or row["median"] is not None or row["observed"] != 0:
        return fail(f"missing trace quantile {row}")
    print("feature quantiles")
    return 0


def check_inferred_names():
    log = {
        "algo": "ac",
        "map": "arena",
        "seed": 5,
        "civ": "vikings",
        "fitness": 0.3,
        "wonder": None,
        "age": 1,
        "decisions": [{"inputs": [3, 5]}],
    }
    report = feature_quantile_report(log)
    cell = report["cells"][0]
    if cell["feature_names"] != ["f0", "f1"] or cell["observation_version"] is not None:
        return fail(f"inferred names {cell['feature_names']} {cell['observation_version']}")
    if cell["features"][0]["median"] != 3 or cell["features"][1]["median"] != 5:
        return fail(f"inferred quantiles {cell['features']}")
    print("inferred feature names")
    return 0


def check_nonfinite():
    log = {
        "algo": "q_tab",
        "observation_version": "v1",
        "feature_names": ["food"],
        "games": [
            {
                "map": "arena",
                "seed": 1,
                "civ": "britons",
                "fitness": 0.2,
                "wonder": None,
                "age": 1,
                "decisions": [
                    {"inputs": [4]},
                    {"inputs": [float("nan")]},
                    {"inputs": [float("inf")]},
                    {"inputs": [8]},
                    "bad-row",
                ],
            }
        ],
    }
    report = feature_quantile_report(log)
    food = report["cells"][0]["features"][0]
    if food["observed"] != 2 or food["missing_entries"] != 3 or food["decisions"] != 5:
        return fail(f"nonfinite counts {food}")
    if food["median"] != 4 or food["Q3"] != 8 or food["p1"] != 4:
        return fail(f"nonfinite quantiles {food}")
    print("nonfinite inputs")
    return 0


def check_cli_preserves_log():
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "trace.json")
        destination = os.path.join(directory, "quantiles.json")
        payload = json.dumps(FINAL)
        with open(source, "w", encoding="utf-8") as handle:
            handle.write(payload)
        before = open(source, "rb").read()
        code = main([source, "--out", destination])
        after = open(source, "rb").read()
        if code != 0:
            return fail(f"cli exit {code}")
        if after != before:
            return fail("cli modified the decision log")
        report = json.loads(open(destination, encoding="utf-8").read())
        food = report["cells"][0]["features"][1]
        if food["feature"] != "food" or food["Q3"] != 100 or food["median"] != 0:
            return fail(f"cli report {food}")
        if report["probabilities"]["Q1"] != 0.25 or report["probabilities"]["p99"] != 0.99:
            return fail(f"probabilities {report['probabilities']}")
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            refused = main([source, "--out", source])
        if refused != 2 or "refusing to overwrite" not in errors.getvalue():
            return fail("cli overwrote the decision log")
        if open(source, "rb").read() != before:
            return fail("refused overwrite still changed the log")
    print("cli preserves raw log")
    return 0


def main_test():
    for check in (check_quantiles, check_inferred_names, check_nonfinite, check_cli_preserves_log):
        status = check()
        if status != 0:
            return status
    return 0


if __name__ == "__main__":
    sys.exit(main_test())
