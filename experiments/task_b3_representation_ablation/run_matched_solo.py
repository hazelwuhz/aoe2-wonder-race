#!/usr/bin/env python3
"""Train two policy representations through the same C++ macro environment."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from run_b3_ablation import _init_worker, _rollout_macro_episode, objective_loss_minutes

VARIANTS = ("build_vector", "macro_overrides")
OPTIMIZERS = ("cem", "spsa")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_splits(manifest, cache, horizon):
    """Reject repeat layouts and hold out map families across every stage."""
    tables = json.loads(cache.read_text(encoding="utf-8"))
    layouts = tables["1"]
    assigned_frames, assigned_families = set(), set()
    splits = {}
    for stage in ("train", "validation", "evaluation"):
        tasks = manifest[stage]
        if not tasks:
            raise ValueError(f"{stage} requires at least one editor map")
        frames, families = set(), set()
        splits[stage] = []
        for task in tasks:
            key = task["map"]
            if not re.fullmatch(r"[a-z0-9_]+#[0-9]+", key) or key not in layouts:
                raise ValueError(f"{stage}: missing exact solo editor layout {key}")
            frame = hashlib.sha256(json.dumps(layouts[key], sort_keys=True).encode()).hexdigest()
            family = key.split("#")[0]
            if frame in assigned_frames or family in assigned_families:
                raise ValueError(f"{stage}: {key} overlaps an earlier split")
            families.add(family)
            frames.add(frame)
            splits[stage].append({**task, "horizon_s": horizon, "layout_sha256": frame})
        assigned_frames.update(frames)
        assigned_families.update(families)
    filtered = {task["map"]: layouts[task["map"]] for tasks in splits.values() for task in tasks}
    return splits, {"1": filtered}


def simulate(pool, tasks, variants, seed, trace=False):
    games = []
    for spec in variants:
        jobs = [(task, spec, seed + i, trace, True) for i, task in enumerate(tasks)]
        runs = pool.map(_rollout_macro_episode, jobs)
        for game, task in zip(runs, tasks):
            if not game["completed"] and game["end_time_s"] < task["horizon_s"] - 0.5:
                raise RuntimeError(f"{task['map']} ended before its Wonder or game deadline")
            if trace:
                decisions = [int(decision[3]) for decision in game["traj"]]
                game["action_sha256"] = hashlib.sha256(json.dumps(decisions).encode()).hexdigest()
            game.pop("traj")
        games.extend(runs)
    return games


def specification(variant, unit, limits, n_actions, n_features):
    low, high, integer = limits
    if variant == "build_vector":
        values = low + unit * (high - low)
        values[integer] = np.rint(values[integer])
        return {"kind": "prior", "build_vector": values, "shared_base": True}
    weights = (2 * unit - 1).reshape((n_actions, n_features))
    return {"kind": "softmax_linear", "W": weights, "prior_bonus": 0.1, "shared_base": True}


def fit(method, initial, train_loss, validation_loss, seed, rounds):
    """Use the same candidate counts and update rule in both representations."""
    rng = np.random.default_rng(seed)
    center = initial.copy()
    best, score = initial.copy(), validation_loss(initial)
    sigma = 0.12
    for _ in range(rounds):
        if method == "cem":
            candidates = np.clip(center + sigma * rng.normal(size=(4, center.size)), 0.0, 1.0)
            ranked = sorted(((train_loss(x), i) for i, x in enumerate(candidates)))
            center = np.mean([candidates[i] for _, i in ranked[:2]], axis=0)
            proposal = candidates[ranked[0][1]]
        else:
            signs = rng.choice((-1, 1), size=center.size)
            pairs = (np.clip(center + sigma * signs, 0, 1), np.clip(center - sigma * signs, 0, 1))
            first, second = map(train_loss, pairs)
            center = np.clip(center - 0.0005 * (first - second) * signs / (2 * sigma), 0, 1)
            proposal = center
        measured = validation_loss(proposal)
        if measured < score:
            best, score = proposal.copy(), measured
    return best, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("engine", "library", "cache", "manifest", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=7200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    args = parser.parse_args()
    if args.workers < 1 or args.horizon < 1800 or args.rounds < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("require positive workers and rounds, distinct training seeds, and at least 1800 game seconds")
    splits, selected_layouts = load_splits(json.loads(args.manifest.read_text()), args.cache, args.horizon)
    tool = str(args.engine.resolve())
    schema = json.loads(subprocess.check_output([tool, "policy_bounds"], text=True))
    base = np.fromstring(subprocess.check_output([tool, "startvec"], text=True), sep=" ")
    limits = tuple(np.asarray(schema[key], dtype=bool if key == "integer" else float)
                   for key in ("lo", "hi", "integer"))
    low, high, _ = limits
    if base.size != 119 or np.any(high <= low):
        raise ValueError("the archived B3 live interface expects 119 bounded build coordinates")
    init = {"build_vector": (base - low) / (high - low), "macro_overrides": np.full(59 * 27, 0.5)}
    args.output.mkdir(parents=True, exist_ok=False)
    selected_cache = args.output / "selected-editor-layouts.json"
    selected_cache.write_text(json.dumps(selected_layouts, separators=(",", ":")))
    os.environ["AOE_REAL_MAP_CACHE"] = str(selected_cache.resolve())
    manifest = {"inputs": {key: digest(getattr(args, key)) for key in ("engine", "library", "cache", "manifest")},
                "selected_cache_sha256": digest(selected_cache),
                "splits": splits, "starting_build_vector": base.tolist(),
                "seeds": args.seeds, "candidate_rounds": args.rounds, "horizon_game_s": args.horizon}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with mp.Pool(args.workers, initializer=_init_worker,
                 initargs=(str(args.library.resolve()), base.tolist())) as pool:
        def jobs(stage, variant, unit, seed, trace=False):
            return simulate(pool, splits[stage], [specification(variant, unit, limits, 59, 27)], seed, trace)

        build, macro = (jobs("validation", variant, init[variant], 17, trace=True) for variant in VARIANTS)
        if build != macro:
            raise RuntimeError("initial policies disagree on validation action sequences or game summaries")
        (args.output / "starting-policy-check.json").write_text(json.dumps(build, indent=2) + "\n")
        print(f"Starting policy parity passed on {len(build)} validation maps", flush=True)
        frozen = []
        for method in OPTIMIZERS:
            for seed in args.seeds:
                for variant in VARIANTS:
                    def score(stage, unit):
                        matches = jobs(stage, variant, unit, seed)
                        return float(np.mean([objective_loss_minutes(m, args.horizon) for m in matches]))
                    unit, validation = fit(method, init[variant], lambda x: score("train", x),
                                           lambda x: score("validation", x), seed, args.rounds)
                    frozen.append({"method": method, "seed": seed, "representation": variant,
                                   "unit": unit.tolist(), "validation_loss": validation})
                    print(method, seed, variant, "frozen", flush=True)
        (args.output / "frozen-policies.json").write_text(json.dumps(frozen, indent=2) + "\n")
        with (args.output / "evaluation.jsonl").open("w", encoding="utf-8") as out:
            for policy in frozen:
                for result in jobs("evaluation", policy["representation"], np.asarray(policy["unit"]), policy["seed"]):
                    out.write(json.dumps({**{key: policy[key] for key in ("method", "seed", "representation")},
                                          "match": result}) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
