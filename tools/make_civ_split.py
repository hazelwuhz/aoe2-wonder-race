#!/usr/bin/env python3
"""Create an opt-in train/test manifest for paired civilization experiments."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


SCHEMA = "wonder-race-civ-split-1"


def select_civs(value, supported):
    civs = sorted(supported) if value == "all" else [part.strip() for part in value.split(",")]
    if not civs or any(not civ or civ not in supported for civ in civs):
        raise ValueError(f"{value!r} must select IDs from {', '.join(sorted(supported))}")
    if len(civs) != len(set(civs)):
        raise ValueError(f"{value!r} selects a civilization more than once")
    return civs


def layout_keys(split, name):
    keys = []
    tasks = split.get(name)
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"source split needs a nonempty {name!r} task list")
    for task in tasks:
        if not isinstance(task, dict):
            raise ValueError(f"invalid {name} task: {task!r}")
        map_id = task.get("map")
        seed = task.get("seed")
        if (not isinstance(map_id, str) or not re.fullmatch(r"[a-z0-9_]+(?:#[0-9]+)?", map_id)
                or type(seed) is not int or not -(2**31) <= seed < 2**31):
            raise ValueError(f"invalid {name} map/seed: {task!r}")
        keys.append((map_id, seed))
    if len(keys) != len(set(keys)):
        raise ValueError(f"{name} repeats a map/seed. Use a source split with one row per start")
    return keys


def expand(keys, civs):
    return [{"map": map_id, "seed": seed, "civ": civ} for map_id, seed in keys for civ in civs]


def make_split(source, train_civs, test_civs, legacy, source_hash, engine_hash):
    if not isinstance(source, dict):
        raise ValueError("source split must be a JSON object")
    train = layout_keys(source, "train")
    test = layout_keys(source, "test")
    overlap = set(train) & set(test)
    if overlap:
        raise ValueError(f"train/test overlap in map/seed starts: {sorted(overlap)!r}")
    result = {
        "protocol": {
            "schema": SCHEMA,
            "source_sha256": source_hash,
            "engine_sha256": engine_hash,
            "civ_rules": "legacy" if legacy else "v10",
            "train_civs": train_civs,
            "test_civs": test_civs,
        },
        "train": expand(train, train_civs),
        "test": expand(test, test_civs),
    }
    if "screen" in source:
        screen = layout_keys(source, "screen")
        if not set(screen) <= set(train):
            raise ValueError("screen contains starts outside the training split")
        result["screen"] = expand(screen, train_civs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path, help="built aoe2sim with civ-list support")
    parser.add_argument("--split", required=True, type=Path, help="source JSON with train/test starts")
    parser.add_argument("--train-civs", required=True, help="comma-separated supported IDs, or all")
    parser.add_argument("--test-civs", help="comma-separated supported IDs, or all; defaults to --train-civs")
    parser.add_argument("--legacy", action="store_true", help="select supported IDs for AOE_CIV_LEGACY=1")
    parser.add_argument("--out", required=True, type=Path, help="path for a new JSON manifest")
    args = parser.parse_args()
    try:
        engine = args.engine.resolve()
        ids = subprocess.check_output(
            [str(engine), "civ-list", "--legacy", str(int(args.legacy))], text=True,
        )
        supported = set(ids.splitlines())
        if not supported:
            raise ValueError("the simulator reported no supported civilization IDs")
        train_civs = select_civs(args.train_civs, supported)
        test_civs = select_civs(args.test_civs, supported) if args.test_civs is not None else train_civs
        source = args.split.read_bytes()
        result = make_split(
            json.loads(source), train_civs, test_civs, args.legacy,
            hashlib.sha256(source).hexdigest(), hashlib.sha256(engine.read_bytes()).hexdigest(),
        )
        with args.out.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2)
            output.write("\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
