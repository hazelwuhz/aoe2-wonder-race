#!/usr/bin/env python3
"""Train approximate best responses to a growing pool using C++ 1v1 matches."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import tempfile
import time

import numpy as np

from policy_bounds import PolicyBounds


def cpu_time():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def read_vector(path, space):
    vector = np.loadtxt(path)
    if vector.shape != (space.N,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{path}: expected {space.N} finite values")
    if np.any(vector < space.LO) or np.any(vector > space.HI):
        raise ValueError(f"{path}: vector outside policy bounds")
    return vector


def add_distinct_opponent(opponents, vector):
    """Keep each exactly equal parameter vector once, with equal pool weight."""
    if any(np.array_equal(existing, vector) for existing in opponents):
        return False
    opponents.append(vector.copy())
    return True


def score_candidates(binary, candidates, opponents, tasks, horizon, wall_limit, seed, round_number, output):
    games = []
    scores = np.zeros(len(candidates))
    counts = np.zeros(len(candidates), dtype=int)
    cpu_before = cpu_time()
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="aoe-response-") as tmp:
        root = Path(tmp)
        candidate_paths, opponent_paths = [], []
        for label, vectors, paths in (("candidate", candidates, candidate_paths),
                                      ("opponent", opponents, opponent_paths)):
            for i, vector in enumerate(vectors):
                path = root / f"{label}-{i}.vec"
                np.savetxt(path, vector.reshape(1, -1), fmt="%.17g")
                paths.append(path)
        for ci, candidate in enumerate(candidate_paths):
            for oi, opponent in enumerate(opponent_paths):
                for ti, task in enumerate(tasks):
                    for side in (1, 2):
                        rng = seed + oi * 100003 + ti * 101 + side
                        p1, p2 = (candidate, opponent) if side == 1 else (opponent, candidate)
                        cmd = [binary, "duel", "--map", task["map"], "--seed", str(task["seed"]),
                               "--civ", task["civ"], "--players", "2", "--seconds", str(horizon),
                               "--rng", str(rng), "--p1-type", "vec", "--p1-path", str(p1),
                               "--p2-type", "vec", "--p2-path", str(p2)]
                        match_start = time.monotonic()
                        try:
                            result = subprocess.run(cmd, capture_output=True, text=True, timeout=wall_limit)
                        except subprocess.TimeoutExpired as error:
                            output.write(json.dumps({"status": "wall_timeout", "round": round_number, "candidate": ci,
                                "opponent": oi, "task": task, "side": side, "rng": rng}) + "\n")
                            output.flush()
                            raise RuntimeError("Match exceeded the computer time limit") from error
                        if result.returncode:
                            output.write(json.dumps({"status": "engine_error", "round": round_number, "candidate": ci,
                                "opponent": oi, "task": task, "side": side, "rng": rng,
                                "returncode": result.returncode, "stderr": result.stderr[-1000:]}) + "\n")
                            output.flush()
                            raise RuntimeError("C++ duel failed; see the match log")
                        match = json.loads(result.stdout)
                        if (match.get("failed") or match.get("winner") not in (0, 1, 2) or
                            match.get("map") != task["map"] or match.get("seed") != task["seed"] or
                            match.get("civ") != task["civ"] or match.get("players") != 2 or
                            match.get("horizon") != horizon):
                            raise ValueError("C++ duel returned inconsistent match metadata")
                        winner = match["winner"]
                        score = 0.5 if winner == 0 else float(winner == side)
                        record = {"status": "played", "round": round_number, "candidate": ci, "opponent": oi, "task": task,
                                  "side": side, "rng": rng, "score": score,
                                  "wall_s": time.monotonic() - match_start, "match": match}
                        output.write(json.dumps(record) + "\n")
                        output.flush()
                        games.append(record)
                        scores[ci] += score
                        counts[ci] += 1
    return scores / counts, games, time.monotonic() - start, cpu_time() - cpu_before


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", required=True, help="C++ simulator with the duel command")
    p.add_argument("--tasks", required=True, help="JSON array of training maps, seeds and civilizations")
    p.add_argument("--start-vector", required=True)
    p.add_argument("--opponent-vector", action="append", required=True, help="Frozen initial opponent")
    p.add_argument("--out-dir", required=True, help="New directory for this experiment")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--candidates", type=int, default=4, help="Perturbations per round, plus incumbent")
    p.add_argument("--step", type=float, default=0.08)
    p.add_argument("--seconds", type=int, default=7200)
    p.add_argument("--wall-limit", type=float, default=480)
    p.add_argument("--seed", type=int, default=5)
    args = p.parse_args()
    try:
        space = PolicyBounds(args.binary)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as e:
        p.error(f"could not read policy bounds from --binary (requires policy_bounds command): {e}")
    if args.rounds < 1 or args.candidates < 1 or args.seconds < 1 or not 0 < args.step < math.inf or not 0 < args.wall_limit < math.inf:
        p.error("rounds, candidates, step, match horizon and wall limit must be positive")
    tasks = json.loads(Path(args.tasks).read_text())
    if not tasks or not isinstance(tasks, list):
        p.error("tasks must be a nonempty JSON array")
    start = read_vector(args.start_vector, space)
    initial_opponents = [read_vector(path, space) for path in args.opponent_vector]
    opponents = []
    for opponent in initial_opponents:
        add_distinct_opponent(opponents, opponent)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    config = vars(args) | {"engine_sha256": hashlib.sha256(Path(args.binary).read_bytes()).hexdigest(),
                           "policy_bounds": space.data,
                           "tasks": tasks, "start_vector_values": start.tolist(),
                           "opponent_vector_values": [v.tolist() for v in initial_opponents],
                           "opponent_weighting": "equal_per_distinct_exact_vector",
                           "initial_distinct_opponents": len(opponents),
                           "initial_duplicates_skipped": len(initial_opponents) - len(opponents)}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    rng = np.random.default_rng(args.seed)
    incumbent = start.copy()
    summary = []
    with (out / "matches.jsonl").open("w") as log:
        for round_index in range(args.rounds):
            base = space.to_unit(incumbent)
            samples = [incumbent.copy()]
            samples.extend(space.from_unit(base + rng.normal(0, args.step, space.N))
                           for _ in range(args.candidates))
            np.savetxt(out / f"round-{round_index + 1}-candidates.txt", samples, fmt="%.17g")
            scores, _, wall, cpu = score_candidates(args.binary, samples, opponents, tasks,
                                                     args.seconds, args.wall_limit,
                                                     args.seed + round_index * 1000003, round_index + 1, log)
            best = float(np.max(scores))
            tied = np.flatnonzero(scores == best)
            chosen = 0 if 0 in tied else int(rng.choice(tied))
            incumbent = samples[chosen].copy()
            opponents_before = len(opponents)
            added = add_distinct_opponent(opponents, incumbent)
            summary.append({"round": round_index + 1, "scores": scores.tolist(),
                            "ties": tied.tolist(), "selected": chosen,
                            "tie_rule": "keep_incumbent_else_seeded_random",
                            "opponents": opponents_before, "opponent_added": added,
                            "opponents_after": len(opponents), "wall_s": wall, "cpu_s": cpu,
                            "policy": incumbent.tolist()})
            (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savetxt(out / "final.vec", incumbent.reshape(1, -1), fmt="%.17g")


if __name__ == "__main__":
    main()
