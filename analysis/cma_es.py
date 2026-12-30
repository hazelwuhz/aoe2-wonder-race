#!/usr/bin/env python3
"""CMA-ES policy search with matches evaluated by the headless C++ engine.

The optimizer works in the policy vector's normalized [0, 1] coordinates.
Each candidate is clipped to the valid box before evaluation; the unrounded
normalized proposal is used in the CMA update. The engine applies its normal
integer and categorical conversions. All candidates in a generation play the
same training tasks, and the selected incumbent is scored on held-out tasks
only after training. Candidates are compared by the Wonder Race rule
(analysis/wonder_score.py rank_key), lexicographically: Wonders finished, then
censored median, then censored mean Wonder time. The update uses the candidates'
ranks within the generation. The old fitness
score is not used (22 Dec 2026).
"""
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

import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wonder_score as ws  # noqa: E402

class PolicyBounds:
    """Bounds reported by the executable that evaluates the policy vectors."""

    def __init__(self, binary):
        result = subprocess.run([binary, "policy_bounds"], capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        self.LO = np.asarray(data["lo"], dtype=float)
        self.HI = np.asarray(data["hi"], dtype=float)
        self.ISINT = np.asarray(data["integer"], dtype=float)
        self.N = data["n"]
        if (type(self.N) is not int or self.N < 1 or
            self.LO.shape != (self.N,) or self.HI.shape != (self.N,) or
            self.ISINT.shape != (self.N,) or not np.all(np.isfinite(self.LO)) or
            not np.all(np.isfinite(self.HI)) or np.any(self.HI <= self.LO) or
            not np.all(np.isfinite(self.ISINT)) or
            np.any((self.ISINT != 0) & (self.ISINT != 1))):
            raise ValueError("invalid policy bounds returned by simulator")
        self.data = data

    def to_unit(self, x):
        return (x - self.LO) / (self.HI - self.LO)

    def from_unit(self, x):
        return self.LO + np.clip(x, 0, 1) * (self.HI - self.LO)


class CMAES:
    """Full-covariance, positive-weight CMA-ES with cumulative step-size control."""

    def __init__(self, mean: np.ndarray, sigma: float, population: int, rng: np.random.Generator):
        self.mean = np.asarray(mean, dtype=float).copy()
        self.n = len(mean)
        self.sigma = sigma
        self.population = population
        self.rng = rng
        self.mu = population // 2
        self.weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights /= self.weights.sum()
        self.mueff = 1 / np.dot(self.weights, self.weights)
        n, m = self.n, self.mueff
        self.cc = (4 + m / n) / (n + 4 + 2 * m / n)
        self.cs = (m + 2) / (n + m + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + m)
        self.cmu = min(1 - self.c1, 2 * (m - 2 + 1 / m) / ((n + 2) ** 2 + m))
        self.ds = 1 + 2 * max(0, math.sqrt((m - 1) / (n + 1)) - 1) + self.cs
        self.chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.cov = np.eye(n)
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.generation = 0

    def ask(self):
        eigenvalues, basis = np.linalg.eigh(self.cov)
        if np.min(eigenvalues) <= 0 or not np.all(np.isfinite(eigenvalues)):
            raise ArithmeticError("CMA covariance is not positive definite")
        scales = np.sqrt(eigenvalues)
        transform = basis * scales
        inverse = (basis / scales) @ basis.T
        steps = self.rng.standard_normal((self.population, self.n)) @ transform.T
        return self.mean + self.sigma * steps, steps, inverse

    def tell(self, steps, inverse, scores):
        if len(scores) != self.population or not np.all(np.isfinite(scores)):
            raise ValueError("CMA needs one finite score per candidate")
        # Averaging the recombination weights across ties prevents input order
        # from manufacturing a preferred direction.
        order = np.argsort(-np.asarray(scores), kind="stable")
        ranked_weights = np.zeros(self.population)
        ranked_weights[:self.mu] = self.weights
        sorted_scores = np.asarray(scores)[order]
        i = 0
        while i < self.population:
            j = i + 1
            while j < self.population and sorted_scores[j] == sorted_scores[i]:
                j += 1
            ranked_weights[i:j] = ranked_weights[i:j].mean()
            i = j
        weights = np.zeros(self.population)
        weights[order] = ranked_weights
        y = weights @ steps
        self.generation += 1
        self.mean = self.mean + self.sigma * y
        self.ps = ((1 - self.cs) * self.ps +
                   math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (inverse @ y))
        ps_norm = np.linalg.norm(self.ps)
        correction = math.sqrt(1 - (1 - self.cs) ** (2 * self.generation))
        hsig = float(ps_norm / correction / self.chi < 1.4 + 2 / (self.n + 1))
        self.pc = ((1 - self.cc) * self.pc +
                   hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * y)
        rank_mu = (steps.T * weights) @ steps
        self.cov = ((1 - self.c1 - self.cmu +
                     self.c1 * (1 - hsig) * self.cc * (2 - self.cc)) * self.cov +
                    self.c1 * np.outer(self.pc, self.pc) + self.cmu * rank_mu)
        self.cov = (self.cov + self.cov.T) * 0.5
        self.sigma *= math.exp((self.cs / self.ds) * (ps_norm / self.chi - 1))


class IsotropicES:
    """Fixed isotropic Gaussian with antithetic, rank-weighted mean updates."""

    def __init__(self, mean, sigma, population, rng, learning_rate):
        self.mean = np.asarray(mean, dtype=float).copy()
        self.sigma = sigma
        self.population = population
        self.rng = rng
        self.learning_rate = learning_rate

    def ask(self):
        noise = self.rng.standard_normal((self.population // 2, self.mean.size))
        steps = np.vstack((noise, -noise))
        return self.mean + self.sigma * steps, steps, None

    def tell(self, steps, inverse, scores):
        if len(scores) != self.population or not np.all(np.isfinite(scores)):
            raise ValueError("ES needs one finite score per candidate")
        order = np.argsort(-np.asarray(scores), kind="stable")
        raw = np.maximum(0, np.log(self.population / 2 + 1) - np.log(np.arange(1, self.population + 1)))
        raw = raw / raw.sum() - 1 / self.population
        sorted_scores = np.asarray(scores)[order]
        i = 0
        while i < self.population:
            j = i + 1
            while j < self.population and sorted_scores[j] == sorted_scores[i]:
                j += 1
            raw[i:j] = raw[i:j].mean()
            i = j
        weights = np.zeros(self.population)
        weights[order] = raw
        self.mean = np.clip(self.mean + self.learning_rate * (weights @ steps) / self.sigma, 0, 1)


def evaluate(binary, vectors, tasks, seconds, threads):
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="aoe-cma-") as tmp:
        vector_path = Path(tmp) / "vectors.txt"
        output_path = Path(tmp) / "matches.jsonl"
        np.savetxt(vector_path, vectors, fmt="%.17g")
        spec = ",".join(f"{t['map']}@{t['seed']}:{t['civ']}" for t in tasks)
        subprocess.run([binary, "evalvecs", "--vectors", str(vector_path), "--tasks", spec,
                        "--seconds", str(seconds), "--threads", str(threads), "--reach", "fixed",
                        "--out", str(output_path)], check=True)
        games = [[None for _ in tasks] for _ in vectors]
        for line in output_path.read_text().splitlines():
            row = json.loads(line)
            c, t, game = row["cand"], row["task"], row["game"]
            if not (0 <= c < len(vectors) and 0 <= t < len(tasks)) or games[c][t] is not None:
                raise ValueError("Engine returned an unexpected or duplicate match")
            expected = tasks[t]
            if (game["map"], game["seed"], game["civ"]) != (expected["map"], expected["seed"], expected["civ"]):
                raise ValueError("Engine returned a different map, seed, or civilization")
            if game.get("status") != "played" or not math.isfinite(float(game.get("end_time", float("nan")))):
                raise ValueError("Engine returned a failed or incomplete match")
            games[c][t] = game
        if any(game is None for row in games for game in row):
            raise ValueError("Engine omitted a requested match")
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return games, time.monotonic() - started, (after.ru_utime + after.ru_stime -
                                                before.ru_utime - before.ru_stime)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, help="Path to the C++ aoe2sim binary")
    parser.add_argument("--split", required=True, help="JSON with train and test task arrays")
    parser.add_argument("--start-vector", required=True, help="Initial vector in engine units")
    parser.add_argument("--out", required=True)
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--sigma", type=float, default=0.16, help="Initial spread in normalized units")
    parser.add_argument("--method", choices=["cma_es", "isotropic_es"], default="cma_es")
    parser.add_argument("--learning-rate", type=float, default=0.02,
                        help="Mean update rate for isotropic ES")
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--eval-seconds", type=int, default=7200)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()
    try:
        space = PolicyBounds(args.binary)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as e:
        parser.error(f"could not read policy bounds from --binary (requires policy_bounds command): {e}")
    if args.population < 2 or args.generations < 1 or args.threads < 1 or args.seconds < 1 or args.eval_seconds < 1 or not 0 < args.sigma < math.inf:
        parser.error("population must be at least two, and generations, times, threads and sigma must be positive")
    if args.method == "isotropic_es" and (args.population % 2 or not 0 < args.learning_rate < math.inf):
        parser.error("isotropic ES requires an even population and a positive finite learning rate")
    split = json.loads(Path(args.split).read_text())
    train, test = split["train"], split["test"]
    if not train or not test:
        parser.error("train and test task lists must both be nonempty")
    def layout_key(task):
        # Simulator seeds select distinct generated maps only for `gen`.
        return (task["map"], task["seed"] if task["map"] == "gen" else None)

    if {layout_key(t) for t in train} & {layout_key(t) for t in test}:
        parser.error("training and test maps overlap")
    start = np.loadtxt(args.start_vector)
    if start.shape != (space.N,) or not np.all(np.isfinite(start)) or np.any(start < space.LO) or np.any(start > space.HI):
        parser.error(f"start vector must contain {space.N} finite in-range values")
    rng = np.random.default_rng(args.seed)
    optimizer = (CMAES(space.to_unit(start), args.sigma, args.population, rng)
                 if args.method == "cma_es" else
                 IsotropicES(space.to_unit(start), args.sigma, args.population, rng, args.learning_rate))
    start_games, wall, cpu = evaluate(args.binary, [start], train, args.seconds, args.threads)
    best, best_key = start.copy(), ws.rank_key(start_games[0], args.seconds)
    train_best_games = start_games[0]
    history = []
    train_wall, train_cpu = wall, cpu
    for generation in range(args.generations):
        proposed, steps, inverse = optimizer.ask()
        decoded = np.array([space.from_unit(x) for x in proposed])
        games, wall, cpu = evaluate(args.binary, decoded, train, args.seconds, args.threads)
        keys = [ws.rank_key(row, args.seconds) for row in games]
        scores = np.array(ws.rank_scores(games, args.seconds))
        winner = int(np.argmax(scores))
        if keys[winner] > best_key:
            best, best_key = decoded[winner].copy(), keys[winner]
            train_best_games = games[winner]
        optimizer.tell(steps, inverse, scores)
        train_wall += wall
        train_cpu += cpu
        history.append({"generation": generation + 1, "vectors": decoded.tolist(),
                        "ranks": scores.tolist(), "keys": [list(k) for k in keys], "games": games,
                        "incumbent_key": list(best_key), "sigma": optimizer.sigma,
                        "wall_s": wall, "cpu_s": cpu})
    heldout, test_wall, test_cpu = evaluate(args.binary, [start, best], test, args.eval_seconds, args.threads)
    out = {"algorithm": args.method, "learning_rate": args.learning_rate if args.method == "isotropic_es" else None,
           "engine_sha256": hashlib.sha256(Path(args.binary).read_bytes()).hexdigest(),
           "policy_bounds": space.data,
           "split": split, "seed": args.seed, "sigma_initial": args.sigma, "population": args.population,
           "generations": args.generations, "train_seconds": args.seconds, "test_seconds": args.eval_seconds,
           "start_vector": start.tolist(), "best_vector": best.tolist(), "train_key": list(best_key),
           "train_best": ws.summary(train_best_games, args.seconds) if train_best_games else None,
           "train_wall_s": train_wall, "train_cpu_s": train_cpu, "history": history,
           "test_start": heldout[0], "test_best": heldout[1], "test_wall_s": test_wall, "test_cpu_s": test_cpu}
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
