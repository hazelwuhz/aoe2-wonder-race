#!/usr/bin/env python3
"""Parameter-search experiments on engine v11 (17 Nov 2026).

Protocol (split_v11.json, written by `split`): maps are split by map, so no test map is seen in training.
  train: 8 named maps (land 3, water 2, nomad 2, mixed 1) x 1 seed + 4 generator seeds = 12 games
  test : the other 12 named maps x 2 seeds + 6 generator seeds = 30 games, all of them (no "fast" subset)
  civilizations drawn at random from all 10 (Huns and Khmer included), in train and in test.
Every game is a 1-hour Wonder race played by `aoe2sim evalvecs` (C++). Fitness F as in main.cpp.

Commands
  split                 write results_v11/split_v11.json
  bench                 start vector and all-fixes vector on train + test (+ every civ on the generator test seeds)
  rank                  one coordinate at a time, +/- delta (fraction of range), on the 6-game screen subset of the
                        training games; records every metric (fitness, age times, Wonder, gathered, explored, idle,
                        refusals) per move -> results_v11/rank_v11.json
  hill                  (1+lambda) hill climbing on B coordinates per step; --select topk|weighted|thompson|uniform|all
                        topk     : cycle through the top coordinates of rank_v11 in blocks of B
                        weighted : draw B coordinates with probability proportional to rank_v11 sensitivity
                        thompson : per coordinate Beta(1 + successes, 1 + failures) with a prior from the sensitivity;
                                   draw theta for each, take the B largest; a step that is kept is a success for each
                                   of its coordinates, a rejected step a failure
                        uniform  : B coordinates uniformly at random;  all: every coordinate
                        pool     : B coordinates uniformly at random from the top --pool K of rank_v11 only (17 Nov 2026)
                        The incumbent is re-scored on the same minibatch as its challengers (common random numbers).
                        --step-schedule fixed|exp|hooke_jeeves|rechenberg selects step-size adaptation.
  random | cem | spsa   random search, cross-entropy method, SPSA on all coordinates (or --select / --block)
  any search takes --random-start K: start from a uniform random point of the box (seed K) instead of the start vector.
Budget = training games played (--budget). Test games are scored at checkpoints and at the end; they never steer.
Writes results_v11/search/<name>.json (curve, final vector, test results).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import resource
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("AOE_BIN", os.path.join(ROOT, "build_v11", "aoe2sim"))
sys.path.insert(0, HERE)
import search_driver as sd  # noqa: E402  (box, names, unit transforms; parse_space reads the header next to AOE_BIN)

BIN = os.environ["AOE_BIN"]
OUT = os.path.join(ROOT, "results_v11")
SPLIT = os.environ.get("AOE_SPLIT", os.path.join(OUT, "split_v11.json"))
VEC_FILE = os.path.join(ROOT, "results_v10", "v8_vectors.txt")
N = sd.N
LO, HI, ISINT, NAMES = sd.LO, sd.HI, sd.ISINT, sd.NAMES
CLASSES = {"land": ["salt_marsh", "alpine_lakes", "socotra", "border_dispute", "chaos_pit", "enclosed", "crater"],
           "water": ["migration", "pacific_islands", "bog_islands", "crater_lake", "shipwreck"],
           "nomad": ["pilgrims", "nomad", "mired", "graupel", "water_nomad"],
           "mixed": ["city_of_lakes", "dorothea_quarry", "volcanic_island"]}
CIVS = ["generic", "britons", "franks", "mongols", "chinese", "celts", "goths", "aztecs", "huns", "khmer"]


def spec(tasks):
    return ",".join(f"{t['map']}@{t['seed']}:{t['civ']}" for t in tasks)


def vectors():
    if os.path.exists(VEC_FILE):
        lines = [l.split() for l in open(VEC_FILE) if l.strip()]
        return np.array([float(v) for v in lines[0]]), np.array([float(v) for v in lines[1]])
    vdir = os.path.join(OUT, "vectors")
    s_vals = open(os.path.join(vdir, "start.vec")).read().split()
    f_vals = open(os.path.join(vdir, "all_fixes.vec")).read().split()
    return np.array([float(v) for v in s_vals]), np.array([float(v) for v in f_vals])


def child_cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


class Engine:
    def __init__(self, run_dir, threads, surrogate=None, eval_seconds=3600):
        self.dir, self.threads = run_dir, threads
        os.makedirs(run_dir, exist_ok=True)
        self.calls, self.train_games, self.cpu = 0, 0, 0.0
        # Budget (17 Nov 2026, for --reward surrogate:T): training cost in full-game equivalents, 1 per full game and
        # T/3600 per game stopped at T, so a surrogate search gets the same simulated time as a full-game search.
        # With --reward full it equals train_games, so earlier runs are unchanged. Simulated and CPU seconds are kept too.
        self.train_cost, self.train_sim, self.train_cpu = 0.0, 0.0, 0.0
        self.train_process_cpu = 0.0
        self.sur = surrogate
        self.eval_seconds = eval_seconds
        self.log = open(os.path.join(run_dir, "games.jsonl"), "a")

    def play(self, vecs, tasks, tag, train=True):
        self.calls += 1
        vf = os.path.join(self.dir, f"vec_{self.calls}.txt")
        of = os.path.join(self.dir, f"out_{self.calls}.jsonl")
        with open(vf, "w") as f:
            for v in vecs:
                f.write(" ".join(repr(float(a)) for a in v) + "\n")
        cut = train and self.sur is not None
        # T + 1 lets the engine capture the snapshot at T inside the game loop.
        secs = str(self.sur.T + 1 if cut else 3600 if train else self.eval_seconds)
        cmd = [BIN, "evalvecs", "--vectors", vf, "--tasks", spec(tasks), "--seconds", secs, "--threads", str(self.threads),
               "--snap-every", "600", "--reach", "fixed", "--out", of]
        if train:
            before = child_cpu_seconds()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if train:
            self.train_process_cpu += child_cpu_seconds() - before
        games = [[None] * len(tasks) for _ in vecs]
        for line in open(of):
            r = json.loads(line)
            g = r["game"]
            if cut:
                g["fitness_at_cut"] = g["fitness"]
                g["fitness"] = self.sur.fitness(g, tasks[r["task"]])
            games[r["cand"]][r["task"]] = g
            self.cpu += g["wall"]
            if train:
                self.train_games += 1
                self.train_cost += self.sur.T / 3600.0 if cut else 1.0
                self.train_sim += g.get("end_time", 3600.0)
                self.train_cpu += g["wall"]
            slim = {k: g.get(k) for k in ("map", "seed", "civ", "fitness", "feudal", "castle", "imperial", "wonder", "age", "gathered", "wall",
                                          "end_time", "fitness_at_cut")}
            self.log.write(json.dumps({"tag": tag, "cand": r["cand"], **slim}) + "\n")
        self.log.flush()
        os.remove(vf)
        os.remove(of)
        return games


def fit_matrix(games):
    return np.array([[g["fitness"] for g in row] for row in games])


def summarize(games_row):
    f = [g["fitness"] for g in games_row]
    w = [g["wonder"] for g in games_row if g.get("wonder") is not None]
    return {"fitness": float(np.mean(f)), "wonders": len(w), "games": len(f), "wonder_time_mean": float(np.mean(w)) if w else None,
            "castle": sum(g.get("castle") is not None for g in games_row), "imperial": sum(g.get("imperial") is not None for g in games_row)}


def load_split():
    return json.load(open(SPLIT))


# ------------------------------------------------------------------------------------------------ split / bench
def cmd_split(a):
    rng = random.Random(1117)
    train_maps, test_maps = [], []
    for cls, maps in CLASSES.items():
        k = {"land": 3, "water": 2, "nomad": 2, "mixed": 1}[cls]
        m = maps[:]
        rng.shuffle(m)
        train_maps += m[:k]
        test_maps += m[k:]
    civ = lambda: rng.choice(CIVS)  # noqa: E731
    train = [{"map": m, "seed": 7100, "civ": civ()} for m in train_maps] + [{"map": "gen", "seed": s, "civ": civ()} for s in range(7100, 7104)]
    test = [{"map": m, "seed": s, "civ": civ()} for m in test_maps for s in (7200, 7201)] + [{"map": "gen", "seed": s, "civ": civ()} for s in range(7200, 7206)]
    # 6-game screen subset of train for the rank run: one map per class + 2 generator seeds
    screen = []
    for cls in CLASSES:
        screen.append(next(t for t in train if t["map"] in CLASSES[cls]))
    screen += [t for t in train if t["map"] == "gen"][:2]
    json.dump({"train": train, "test": test, "screen": screen, "train_maps": train_maps, "test_maps": test_maps}, open(SPLIT, "w"), indent=1)
    print("train", spec(train))
    print("test ", spec(test))
    print("screen", spec(screen))


def cmd_bench(a):
    s = load_split()
    eng = Engine(os.path.join(OUT, "search", "bench"), a.threads)
    x0, xf = vectors()
    out = {}
    for name, part in (("train", s["train"]), ("test", s["test"])):
        g = eng.play([x0, xf], part, "bench:" + name, train=False)
        out[name] = {"start": summarize(g[0]), "all_fixes": summarize(g[1]),
                     "per_game": [{**{k: t[k] for k in ("map", "seed", "civ")}, "start": g[0][i]["fitness"], "all_fixes": g[1][i]["fitness"],
                                   "start_wonder": g[0][i].get("wonder"), "all_fixes_wonder": g[1][i].get("wonder")} for i, t in enumerate(part)]}
    civ_tasks = [{"map": "gen", "seed": t["seed"], "civ": c} for t in s["test"] if t["map"] == "gen" for c in CIVS]
    g = eng.play([x0, xf], civ_tasks, "bench:civ", train=False)
    per = {}
    for i, t in enumerate(civ_tasks):
        for j, v in enumerate(("start", "all_fixes")):
            per.setdefault(t["civ"], {}).setdefault(v, []).append(g[j][i])
    out["civ"] = {c: {v: summarize(rows) for v, rows in d.items()} for c, d in per.items()}
    out["cpu_s"] = eng.cpu
    json.dump(out, open(os.path.join(OUT, "search", "bench.json"), "w"), indent=1)
    for name in ("train", "test"):
        print(name, {k: (round(v["fitness"], 3), v["wonders"], v["games"]) for k, v in out[name].items() if k != "per_game"})
    for c, d in out["civ"].items():
        print("civ", c, {v: (round(r["fitness"], 3), r["wonders"]) for v, r in d.items()})


# ------------------------------------------------------------------------------------------------ rank (all metrics)
METRICS = ("fitness", "wonder_done", "wonder_s", "feudal_s", "castle_s", "imperial_s", "food", "wood", "gold", "stone", "explored", "idle_per_villager", "refused")


def game_metrics(g):
    fin = g.get("final") or {}
    sent = sum(v[0] for v in g.get("commands", {}).values()) or 1
    acc = sum(v[1] for v in g.get("commands", {}).values())
    big = 3600 * 1.25  # unfinished stages count as 4,500 s (time metrics are lower = better)
    return {"fitness": g["fitness"], "wonder_done": float(g.get("wonder") is not None),
            "wonder_s": g["wonder"] if g.get("wonder") is not None else big,
            "feudal_s": g["feudal"] if g.get("feudal") is not None else big,
            "castle_s": g["castle"] if g.get("castle") is not None else big,
            "imperial_s": g["imperial"] if g.get("imperial") is not None else big,
            "food": g["gathered"][0], "wood": g["gathered"][1], "gold": g["gathered"][2], "stone": g["gathered"][3],
            "explored": fin.get("explored", float("nan")), "idle_per_villager": fin.get("idle_per_villager", float("nan")),
            "refused": 1 - acc / sent}


def cmd_rank(a):
    s = load_split()
    tasks = s["screen"]
    eng = Engine(os.path.join(OUT, "search", "rank"), a.threads)
    x0, _ = vectors()
    u0 = sd.to_unit(x0)
    vecs, meta = [x0], [(-1, 0, 0.0)]
    for i in range(N):
        d = max(a.delta, (1.0 / (HI[i] - LO[i])) if ISINT[i] else 0.0)
        for sgn in (+1, -1):
            u = u0.copy()
            u[i] = np.clip(u0[i] + sgn * d, 0, 1)
            x = sd.from_unit(u)
            if np.allclose(sd.effective(x), sd.effective(x0)):
                continue
            vecs.append(x)
            meta.append((i, sgn, d))
    print(f"rank: {len(vecs)} vectors x {len(tasks)} games", flush=True)
    games = []
    for k in range(0, len(vecs), a.chunk):
        games += eng.play(vecs[k:k + a.chunk], tasks, "rank", train=False)
        print(f"  {len(games)}/{len(vecs)} cpu {eng.cpu:.0f}s", flush=True)
    base = {m: float(np.nanmean([game_metrics(g)[m] for g in games[0]])) for m in METRICS}
    coords = {}
    for (i, sgn, d), row in zip(meta[1:], games[1:]):
        mm = {m: float(np.nanmean([game_metrics(g)[m] for g in row])) for m in METRICS}
        c = coords.setdefault(str(i), {"name": NAMES[i], "delta": d, "start": float(x0[i])})
        c["up" if sgn > 0 else "down"] = mm
    for c in coords.values():
        for m in METRICS:
            vals = [c[side][m] - base[m] for side in ("up", "down") if side in c]
            c["effect_" + m] = max(vals, key=abs) if vals else 0.0
        c["sensitivity"] = max(abs(c["effect_fitness"]), 0.0)
    json.dump({"tasks": tasks, "base": base, "coords": coords, "cpu_s": eng.cpu}, open(os.path.join(OUT, "rank_v11.json"), "w"), indent=1)
    print("wrote rank_v11.json", f"cpu {eng.cpu:.0f}s")


def sensitivities():
    p = os.path.join(OUT, "rank_v11.json")
    if not os.path.exists(p):
        p = None
    sens = np.zeros(N)
    if p:
        r = json.load(open(p))
        for k, c in r["coords"].items():
            sens[int(k)] = c.get("sensitivity", 0.0)
    else:  # fall back to the v5 ranking (103 coordinates)
        r = json.load(open(os.path.join(ROOT, "results_v5", "rank.json")))
        for k, c in r["coords"].items():
            if int(k) < N:
                sens[int(k)] = c.get("sensitivity", 0.0)
    return sens


# ------------------------------------------------------------------------------------------------ coordinate selection
class Selector:
    def __init__(self, mode, block, rng):
        self.mode, self.block, self.rng = mode, block, rng
        self.sens = sensitivities()
        order = list(np.argsort(-self.sens))
        self.order = [i for i in order if self.sens[i] > 1e-9] + [i for i in order if self.sens[i] <= 1e-9]
        self.cursor = 0
        prior = 4.0 * self.sens / max(self.sens.max(), 1e-12)
        self.succ, self.fail = 1.0 + prior, np.ones(N)

    def pick(self):
        B = min(self.block, N)
        if self.mode == "all" or B >= N:
            return list(range(N))
        if self.mode == "uniform":
            return list(self.rng.choice(N, B, replace=False))
        if self.mode == "topk":
            k = len([i for i in self.order if self.sens[i] > 1e-9]) or N
            pool = self.order[:max(B, k)]
            out = [pool[(self.cursor + j) % len(pool)] for j in range(B)]
            self.cursor = (self.cursor + B) % len(pool)
            return out
        if self.mode == "pool":  # uniform over the K most sensitive coordinates only
            pool = self.order[:max(B, getattr(self, "pool", 0) or B)]
            return [int(i) for i in self.rng.choice(pool, B, replace=False)]
        if self.mode == "weighted":
            w = self.sens + 1e-3 * max(self.sens.max(), 1e-9)
            return list(self.rng.choice(N, B, replace=False, p=w / w.sum()))
        if self.mode == "thompson":
            theta = self.rng.beta(self.succ, self.fail)
            return list(np.argsort(-theta)[:B])
        raise ValueError(self.mode)

    def feedback(self, coords, ok):
        if self.mode != "thompson":
            return
        for i in coords:
            if ok:
                self.succ[i] += 1
            else:
                self.fail[i] += 1


# ------------------------------------------------------------------------------------------------ searches
def start_point(a, rng):
    if a.start_vector:
        v = np.loadtxt(a.start_vector)
        if v.shape != (N,) or not np.all(np.isfinite(v)) or np.any(v < LO) or np.any(v > HI):
            raise ValueError(f"--start-vector requires {N} finite values within the search bounds")
        return sd.to_unit(v)
    x0, x_fixes = vectors()
    if a.random_start is None:
        # --start-from fixes (17 Nov 2026): begin at the all-fixes vector (the start vector with the five stall fixes on).
        return sd.to_unit(x_fixes if getattr(a, "start_from", "start") == "fixes" else x0)
    r = np.random.default_rng(1000 + a.random_start)
    return r.random(N)


def minibatch(train, m, rng):
    if m <= 0 or m >= len(train):
        return list(train)
    idx = rng.choice(len(train), m, replace=False)
    return [train[i] for i in idx]


def checkpoint(eng, s, u, label, curve, extra=None):
    g = eng.play([sd.from_unit(u)], s["test"], "test:" + label, train=False)[0]
    tr = eng.play([sd.from_unit(u)], s["train"], "trainfull:" + label, train=False)[0]
    pt = {"label": label, "train_games": eng.train_games, "train_cost_fge": eng.train_cost, "train_sim_s": eng.train_sim, "train_cpu_s": eng.train_cpu,
          "cpu_s": eng.cpu, "train": summarize(tr), "test": summarize(g), **(extra or {})}
    curve.append(pt)
    print(f"[{label}] games {eng.train_games} train {pt['train']['fitness']:.3f} test {pt['test']['fitness']:.3f} W {pt['test']['wonders']}/{pt['test']['games']}", flush=True)
    return pt


def scheduled_hill_move(a, eng, u, coords, step, tasks, rng, tag):
    """Compare distinct decoded challengers with the incumbent on the same maps."""
    span = HI[coords] - LO[coords]
    floors = np.divide(1.0, span, out=np.zeros_like(span, dtype=float), where=span > 0)
    scales = np.maximum(step, np.where(ISINT[coords], floors, a.step_min))
    incumbent = sd.from_unit(u)

    def effective_key(vector):
        key = vector.copy()
        values = key[ISINT]
        key[ISINT] = np.copysign(np.floor(np.abs(values) + 0.5), values)
        return tuple(key)

    incumbent_key = effective_key(incumbent)
    seen = {incumbent_key}
    candidates = []
    decoded = []
    noops = 0

    def add(candidate):
        nonlocal noops
        vector = sd.from_unit(candidate)
        key = effective_key(vector)
        if key == incumbent_key:
            noops += 1
        if key not in seen:
            seen.add(key)
            candidates.append(candidate)
            decoded.append(vector)

    if a.step_schedule == "hooke_jeeves":
        for coord, distance in zip(coords, scales):
            for direction in (-1, 1):
                v = u.copy()
                v[coord] = np.clip(u[coord] + direction * distance, 0, 1)
                add(v)
    else:
        for _ in range(8 * a.lam):
            if len(candidates) >= a.lam:
                break
            v = u.copy()
            v[coords] = np.clip(u[coords] + rng.normal(0, scales), 0, 1)
            add(v)

    scores = fit_matrix(eng.play([incumbent, *decoded], tasks, tag)).mean(axis=1)
    margin = max(1e-12, a.accept_margin)
    if not candidates:
        return u, False, noops
    winner = int(np.argmax(scores[1:]))
    if scores[winner + 1] <= scores[0] + margin:
        return u, False, noops
    moved = candidates[winner]
    if a.step_schedule == "hooke_jeeves" and a.hj_pattern:
        pattern = np.clip(2 * moved - u, 0, 1)
        count = len(candidates)
        add(pattern)
        if len(candidates) > count:
            score = fit_matrix(eng.play([decoded[-1]], tasks, tag + ":pattern")).mean()
            if score > scores[winner + 1] + margin:
                moved = pattern
    return moved, True, noops


def run_search(a):
    s = load_split()
    rng = np.random.default_rng(a.seed)
    name = a.name or f"{a.cmd}_{a.select}_b{a.block}" + (f"_rs{a.random_start}" if a.random_start is not None else "")
    scheduled = a.cmd == "hill" and a.step_schedule != "fixed"
    if scheduled and not a.name:
        name += "_" + a.step_schedule
    sur = None
    if a.reward.startswith("surrogate:"):
        # Surrogate reward (17 Nov 2026, Q6): training games stop at T and are scored by the value model of
        # surrogate_v11.py (fitted on full v11 games of the same 12 training games). Test games are always full.
        import surrogate_v11
        sur = surrogate_v11.Surrogate(int(a.reward.split(":")[1]))
    eng = Engine(os.path.join(OUT, "search", name), a.threads, sur, a.eval_seconds)
    u = start_point(a, rng)
    sel = Selector(a.select, a.block, rng)
    sel.pool = a.pool
    if a.select == "thompson" and a.ts_prior is not None:
        # Informative prior (17 Nov 2026, --ts-prior S): Beta(1 + S*s, 1 + S*(1 - s)), s = sensitivity / max sensitivity, so an
        # unimportant coordinate starts with S prior failures. The default Beta(1 + 4s, 1) gave every coordinate a flat or rising
        # density, and the top 4 of 119 draws were close to uniform (34 different coordinates moved in 10 steps).
        s01 = sel.sens / max(sel.sens.max(), 1e-12)
        sel.succ, sel.fail = 1.0 + a.ts_prior * s01, 1.0 + a.ts_prior * (1.0 - s01)
    # Early stopping (17 Nov 2026, --val K): hold out K of the 12 training games (every 12/K-th) as a validation set that
    # minibatches never use; after each kept move the incumbent is played on it, and the best-on-validation vector is the one
    # reported and saved. Validation games count toward the training budget. --val 0 (default) leaves the search unchanged.
    train_pool, val_games = list(s["train"]), []
    if a.val > 0:
        idx = list(range(0, len(train_pool), max(1, len(train_pool) // a.val)))[:a.val]
        val_games = [train_pool[i] for i in idx]
        train_pool = [g for i, g in enumerate(train_pool) if i not in idx]

    def val_score(uu):
        return float(fit_matrix(eng.play([sd.from_unit(uu)], val_games, f"{name}:val")).mean())

    best_u = u.copy()
    best_val = val_score(u) if val_games else None

    def deployed():
        return best_u if val_games else u

    curve = []
    checkpoint(eng, s, deployed(), "start", curve)
    def budget_used():
        return eng.train_cost if a.train_cpu_budget is None else eng.train_process_cpu

    budget = a.budget if a.train_cpu_budget is None else a.train_cpu_budget
    marks = [budget * fraction for fraction in (0.25, 0.5, 0.75)]
    if a.train_cpu_budget is None:
        marks = [int(mark) for mark in marks]
    step = a.step
    mu, sigma = u.copy(), np.full(N, a.step * 2.5)  # CEM state
    gen = 0
    accepted = 0
    step_history = []
    rejected_in_a_row = 0
    while budget_used() < budget - 1e-9:
        gen += 1
        mb = minibatch(train_pool, a.minibatch, rng)
        C = sel.pick() if a.cmd != "cem" or a.select != "all" else list(range(N))
        if a.cmd == "hill":
            if scheduled:
                if a.step_schedule == "exp":
                    step = max(a.step_min, a.step * a.step_decay ** (gen - 1))
                u, ok, noops = scheduled_hill_move(a, eng, u, C, step, mb, rng, f"{name}:g{gen}")
                recent = [entry["accepted"] for entry in step_history[-a.rec_window:]] + [ok]
                recent = recent[-a.rec_window:]
                rate = sum(recent) / len(recent)
                step_history.append({"generation": gen, "step": step, "accepted": ok,
                                     "rolling_acceptance": rate, "noop_candidates_skipped": noops})
                if a.step_schedule == "hooke_jeeves":
                    rejected_in_a_row = 0 if ok else rejected_in_a_row + 1
                    if rejected_in_a_row >= a.hj_patience:
                        step = max(a.step_min, step * a.hj_shrink)
                        rejected_in_a_row = 0
                elif a.step_schedule == "rechenberg" and len(recent) == a.rec_window:
                    if rate > 0.20:
                        step = min(a.step_max, step * a.rec_grow)
                    elif rate < 0.20:
                        step = max(a.step_min, step * a.rec_shrink)
            else:
                cands = []
                for _ in range(a.lam):
                    v = u.copy()
                    v[C] = np.clip(v[C] + rng.normal(0, step, len(C)), 0, 1)
                    cands.append(v)
                F = fit_matrix(eng.play([sd.from_unit(u)] + [sd.from_unit(v) for v in cands], mb, f"{name}:g{gen}")).mean(axis=1)
                j = int(np.argmax(F[1:]))
                ok = F[1 + j] > F[0] + max(1e-12, a.accept_margin)  # --accept-margin (17 Nov 2026): keep only clear wins
                if ok:
                    u = cands[j]
            if ok:
                accepted += 1
                if val_games:
                    vs = val_score(u)
                    if vs > best_val + 1e-12:
                        best_u, best_val = u.copy(), vs
            sel.feedback(C, ok)
        elif a.cmd == "random":
            cands = []
            for _ in range(a.lam):
                v = u.copy() if a.random_start is None else u.copy()
                v[C] = np.clip(v[C] + rng.normal(0, step * 3, len(C)), 0, 1)
                cands.append(v)
            F = fit_matrix(eng.play([sd.from_unit(u)] + [sd.from_unit(v) for v in cands], mb, f"{name}:g{gen}")).mean(axis=1)
            j = int(np.argmax(F[1:]))
            if F[1 + j] > F[0] + 1e-12:
                u = cands[j]
                accepted += 1
        elif a.cmd == "cem":
            pop = [np.clip(mu + rng.normal(0, 1, N) * sigma * np.isin(np.arange(N), C), 0, 1) for _ in range(a.lam)]
            if a.cem_elitist:
                # Elitist CEM (17 Nov 2026, --cem-elitist): the incumbent is played on the same minibatch and competes with the
                # population, so a generation whose candidates are all worse leaves the incumbent (and the mean) in place.
                pop = [u.copy()] + pop
            F = fit_matrix(eng.play([sd.from_unit(v) for v in pop], mb, f"{name}:g{gen}")).mean(axis=1)
            elite = np.argsort(-F)[:max(2, a.lam // 4)]
            E = np.array([pop[i] for i in elite])
            mu = 0.7 * E.mean(axis=0) + 0.3 * mu
            sigma = np.maximum(0.01, 0.7 * E.std(axis=0) + 0.3 * sigma)
            if a.cem_elitist and elite[0] != 0:
                accepted += 1
            u = pop[elite[0]]
        elif a.cmd == "spsa":
            delta = np.zeros(N)
            delta[C] = rng.choice([-1.0, 1.0], len(C))
            c = a.step
            plus, minus = np.clip(u + c * delta, 0, 1), np.clip(u - c * delta, 0, 1)
            F = fit_matrix(eng.play([sd.from_unit(plus), sd.from_unit(minus)], mb, f"{name}:g{gen}")).mean(axis=1)
            g_hat = (F[0] - F[1]) / (2 * c) * delta
            lr = 0.1 * a.lr / (1 + gen) ** 0.602
            u = np.clip(u + np.clip(lr * g_hat, -0.03, 0.03), 0, 1)  # at most 3% of a range per step
        elif a.cmd == "sgd":
            hs = []
            vecs = []
            for i in C:
                h = max(a.step, (1.0 / (HI[i] - LO[i])) if ISINT[i] else 0.0)
                hs.append(h)
                for sgn in (+1, -1):
                    v = u.copy()
                    v[i] = np.clip(u[i] + sgn * h, 0, 1)
                    vecs.append(sd.from_unit(v))
            F = fit_matrix(eng.play(vecs, mb, f"{name}:g{gen}")).mean(axis=1)
            g = np.array([(F[2 * j] - F[2 * j + 1]) / (2 * hs[j]) for j in range(len(C))])
            nrm = np.linalg.norm(g)
            if nrm > 1e-12:
                u[C] = np.clip(u[C] + a.lr * (0.93 ** gen) * g / nrm, 0, 1)
            sel.feedback(C, nrm > 1e-12)
        else:
            raise ValueError(a.cmd)
        progress = budget_used()
        if a.train_cpu_budget is not None and marks and progress >= marks[0] - 1e-9:
            marks = [mark for mark in marks if mark > progress + 1e-9]
            if progress < budget - 1e-9:
                extra = {"generation": gen, "accepted": accepted, "train_process_cpu_s": progress}
                if val_games:
                    extra["best_val"] = best_val
                checkpoint(eng, s, deployed(), f"{eng.train_games} games", curve, extra)
        while a.train_cpu_budget is None and marks and progress >= marks[0] - 1e-9:
            marks.pop(0)
            extra = {"generation": gen, "accepted": accepted, **({"best_val": best_val} if val_games else {})}
            checkpoint(eng, s, deployed(), f"{eng.train_games} games", curve, extra)
    checkpoint(eng, s, deployed(), "final", curve, {"generation": gen, "accepted": accepted, **({"best_val": best_val} if val_games else {})})
    out = {"method": a.cmd, "select": a.select, "pool": a.pool, "block": a.block, "lam": a.lam, "minibatch": a.minibatch, "step": a.step,
           "random_start": a.random_start, "budget_train_games": a.budget, "curve": curve, "final_vector": sd.from_unit(deployed()).tolist(),
           "cpu_s": eng.cpu, "generations": gen, "accepted": accepted, "accept_margin": a.accept_margin,
           "val_games": [(t["map"], t["seed"]) for t in val_games], "reward": a.reward, "train_games": eng.train_games,
           "train_cost_fge": eng.train_cost, "train_sim_s": eng.train_sim, "train_cpu_s": eng.train_cpu}
    if a.train_cpu_budget is not None:
        out["train_cpu_budget_s"] = a.train_cpu_budget
        out["train_process_cpu_s"] = eng.train_process_cpu
        out.pop("budget_train_games")
    if a.eval_seconds != 3600:
        out["eval_seconds"] = a.eval_seconds
    if a.start_vector:
        out["start_vector_file"] = a.start_vector
    if scheduled:
        out["step_schedule"] = a.step_schedule
        out["step_settings"] = {key: getattr(a, key) for key in (
            "step_min", "step_max", "step_decay", "hj_shrink", "hj_patience",
            "hj_pattern", "rec_window", "rec_grow", "rec_shrink")}
        out["step_history"] = step_history
        out["noop_candidates_skipped"] = sum(row["noop_candidates_skipped"] for row in step_history)
    if a.select == "thompson":
        out["thompson_posterior_mean"] = (sel.succ / (sel.succ + sel.fail)).tolist()
    json.dump(out, open(os.path.join(OUT, "search", name + ".json"), "w"), indent=1)


MICRO = [6, 7, 19, 20, 35, 36, 37, 38, 39, 40, 41, 42, 44, 54, 55, 56, 81, 82, 83, 84, 85, 86, 87, 88, 89, 92, 93, 94, 95, 96, 97]


def run_phase(a):
    """HRL-lite (17 Nov 2026): importance-weighted hill climbing on villager-behaviour (micro) parameters only.
    --phase-sets 1: one set of the 31 micro parameters for the whole game (the usual vector).
    --phase-sets 4: one set per age (Dark = the vector's own, then Feudal, Castle, Imperial appended as 93 extra numbers,
    switched by the engine at each age-up; needs build_v12). Equal budget, same seed, same selection rule."""
    s = load_split()
    rng = np.random.default_rng(a.seed)
    sets = a.phase_sets
    name = a.name or f"phase{sets}_weighted_b{a.block}"
    eng = Engine(os.path.join(OUT, "search", name), a.threads)
    x0, _ = vectors()
    u0 = sd.to_unit(x0)
    ext_lo = np.array([LO[MICRO[j % 31]] for j in range(93)])
    ext_hi = np.array([HI[MICRO[j % 31]] for j in range(93)])
    ext0 = np.array([(x0[MICRO[j % 31]] - ext_lo[j]) / (ext_hi[j] - ext_lo[j]) for j in range(93)])
    u = np.concatenate([u0, ext0])
    coords = list(MICRO) + (list(range(N, N + 93)) if sets == 4 else [])
    sens = sensitivities()
    w = np.array([sens[MICRO[(c - N) % 31]] if c >= N else sens[c] for c in coords]) + 1e-3 * max(sens.max(), 1e-9)

    def vec(uu):
        base = sd.from_unit(uu[:N])
        if sets == 1:
            return base
        ext = ext_lo + np.clip(uu[N:], 0, 1) * (ext_hi - ext_lo)
        return np.concatenate([base, ext])

    curve = []

    def check(label, extra=None):
        g = eng.play([vec(u)], s["test"], "test:" + label, train=False)[0]
        tr = eng.play([vec(u)], s["train"], "trainfull:" + label, train=False)[0]
        pt = {"label": label, "train_games": eng.train_games, "train_cost_fge": eng.train_cost, "train_sim_s": eng.train_sim, "train_cpu_s": eng.train_cpu,
          "cpu_s": eng.cpu, "train": summarize(tr), "test": summarize(g), **(extra or {})}
        curve.append(pt)
        print(f"[{label}] games {eng.train_games} train {pt['train']['fitness']:.3f} test {pt['test']['fitness']:.3f} W {pt['test']['wonders']}/{pt['test']['games']}", flush=True)

    check("start")
    marks = [int(a.budget * f) for f in (0.5,)]
    gen = accepted = 0
    while eng.train_cost < a.budget - 1e-9:
        gen += 1
        mb = minibatch(s["train"], a.minibatch, rng)
        C = list(rng.choice(coords, min(a.block, len(coords)), replace=False, p=w / w.sum()))
        cands = []
        for _ in range(a.lam):
            v = u.copy()
            v[C] = np.clip(v[C] + rng.normal(0, a.step, len(C)), 0, 1)
            cands.append(v)
        F = fit_matrix(eng.play([vec(u)] + [vec(v) for v in cands], mb, f"{name}:g{gen}")).mean(axis=1)
        j = int(np.argmax(F[1:]))
        if F[1 + j] > F[0] + 1e-12:
            u = cands[j]
            accepted += 1
        while marks and eng.train_cost >= marks[0] - 1e-9:
            marks.pop(0)
            check(f"{eng.train_games} games", {"generation": gen, "accepted": accepted})
    check("final", {"generation": gen, "accepted": accepted})
    json.dump({"method": "hill_phase", "phase_sets": sets, "block": a.block, "budget_train_games": a.budget, "curve": curve,
               "final_vector": vec(u).tolist(), "cpu_s": eng.cpu, "generations": gen, "accepted": accepted},
              open(os.path.join(OUT, "search", name + ".json"), "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["split", "bench", "rank", "hill", "random", "cem", "spsa", "sgd", "phase"])
    p.add_argument("--phase-sets", dest="phase_sets", type=int, default=1, choices=[1, 4])
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--delta", type=float, default=0.1)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--select", default="uniform")
    p.add_argument("--block", type=int, default=4)
    p.add_argument("--lam", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=6)
    p.add_argument("--step", type=float, default=0.08)
    p.add_argument("--step-schedule", choices=["fixed", "exp", "hooke_jeeves", "rechenberg"], default="fixed")
    p.add_argument("--step-min", type=float, default=0.005)
    p.add_argument("--step-max", type=float, default=0.35)
    p.add_argument("--step-decay", type=float, default=0.92)
    p.add_argument("--hj-shrink", type=float, default=0.5)
    p.add_argument("--hj-patience", type=int, default=1)
    p.add_argument("--hj-pattern", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--rec-window", type=int, default=5)
    p.add_argument("--rec-grow", type=float, default=1.2)
    p.add_argument("--rec-shrink", type=float, default=0.82)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--budget", type=int, default=360, help="training games")
    p.add_argument("--eval-seconds", type=int, default=3600, help="game seconds for checkpoint evaluation")
    p.add_argument("--train-cpu-budget", type=float,
                   help="simulator CPU seconds for training; finish the current generation before stopping")
    p.add_argument("--random-start", dest="random_start", type=int, default=None)
    p.add_argument("--pool", type=int, default=0, help="--select pool: size K of the top-ranked pool")
    p.add_argument("--accept-margin", dest="accept_margin", type=float, default=0.0, help="hill: keep a move only if it wins by this much")
    p.add_argument("--val", type=int, default=0, help="hill: hold out this many training games for early stopping")
    p.add_argument("--ts-prior", dest="ts_prior", type=float, default=None, help="thompson: informative prior strength S")
    p.add_argument("--cem-elitist", dest="cem_elitist", action="store_true", help="cem: the incumbent competes with each generation")
    p.add_argument("--start-vector", help="path to a single policy vector in engine units")
    p.add_argument("--start-from", dest="start_from", default="start", choices=["start", "fixes"], help="starting vector")
    p.add_argument("--reward", default="full", help="full | surrogate:T (training games stop at T s, scored by surrogate_v11's model)")
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--name", default="")
    a = p.parse_args()
    if a.eval_seconds <= 0:
        p.error("--eval-seconds must be positive")
    if a.train_cpu_budget is not None and (a.cmd != "hill" or not 0 < a.train_cpu_budget < math.inf):
        p.error("--train-cpu-budget requires hill and a positive finite time")
    if a.start_vector and a.random_start is not None:
        p.error("--start-vector and --random-start are mutually exclusive")
    if a.step_schedule != "fixed":
        if a.cmd != "hill":
            p.error("--step-schedule applies to hill")
        if not 0 < a.step_min <= a.step <= a.step_max <= 1:
            p.error("require 0 < step-min <= step <= step-max <= 1")
        if not all(0 < value < 1 for value in (a.step_decay, a.hj_shrink, a.rec_shrink)):
            p.error("step-decay, hj-shrink, and rec-shrink must be between 0 and 1")
        if a.hj_patience < 1 or a.rec_window < 1 or a.lam < 1 or not 1 < a.rec_grow < math.inf:
            p.error("patience, window, and lam must be positive and rec-grow must be finite and greater than 1")
    os.makedirs(os.path.join(OUT, "search"), exist_ok=True)
    {"split": cmd_split, "bench": cmd_bench, "rank": cmd_rank, "phase": run_phase}.get(a.cmd, run_search)(a)


if __name__ == "__main__":
    main()
