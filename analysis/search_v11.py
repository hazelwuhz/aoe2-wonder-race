#!/usr/bin/env python3
"""Parameter-search experiments on engine v11 (17 Nov 2026).

Protocol (split_v11.json, written by `split`): maps are split by map, so no test map is seen in training.
  train: 8 named maps (land 3, water 2, nomad 2, mixed 1) x 1 seed + 4 generator seeds = 12 games
  test : the other 12 named maps x 2 seeds + 6 generator seeds = 30 games, all of them (no "fast" subset)
  civilizations drawn at random from all 10 (Huns and Khmer included), in train and in test.
Every game is a 1-hour Wonder race played by `aoe2sim evalvecs` (C++). Since 22 Dec 2026 every search climbs on
Wonder time saved, (3600 - t) / 3600 for a Wonder at t and 0 for none, averaged over the minibatch (analysis/
wonder_score.py), and reports Wonders finished and censored median Wonder time. The old fitness score F is not used;
check out an earlier commit to reproduce runs made with it. rank_v11.json files written before then hold
sensitivities measured in F.

Commands
  split                 write results_v11/split_v11.json
  bench                 start vector and all-fixes vector on train + test (+ every civ on the generator test seeds)
  rank                  one coordinate at a time, +/- delta (fraction of range), on the 6-game screen subset of the
                        training games; records every metric (Wonder time saved, age times, Wonder, gathered, explored, idle,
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
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("AOE_BIN", os.path.join(ROOT, "build_v11", "aoe2sim"))
sys.path.insert(0, HERE)
import search_driver as sd  # noqa: E402  (box, names, unit transforms; parse_space reads the header next to AOE_BIN)
import wonder_score as ws  # noqa: E402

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


class Engine:
    def __init__(self, run_dir, threads, surrogate=None):
        self.dir, self.threads = run_dir, threads
        os.makedirs(run_dir, exist_ok=True)
        self.calls, self.train_games, self.cpu = 0, 0, 0.0
        # Budget (17 Nov 2026, for --reward surrogate:T): training cost in full-game equivalents, 1 per full game and
        # T/3600 per game stopped at T, so a surrogate search gets the same simulated time as a full-game search.
        # With --reward full it equals train_games, so earlier runs are unchanged. Simulated and CPU seconds are kept too.
        self.train_cost, self.train_sim, self.train_cpu = 0.0, 0.0, 0.0
        self.sur = surrogate
        self.log = open(os.path.join(run_dir, "games.jsonl"), "a")

    def play(self, vecs, tasks, tag, train=True):
        self.calls += 1
        vf = os.path.join(self.dir, f"vec_{self.calls}.txt")
        of = os.path.join(self.dir, f"out_{self.calls}.jsonl")
        with open(vf, "w") as f:
            for v in vecs:
                f.write(" ".join(repr(float(a)) for a in v) + "\n")
        cut = train and self.sur is not None
        secs = str(self.sur.T + 1) if cut else "3600"  # T + 1: the snapshot at T is taken inside the game loop
        cmd = [BIN, "evalvecs", "--vectors", vf, "--tasks", spec(tasks), "--seconds", secs, "--threads", str(self.threads),
               "--snap-every", "600", "--reach", "fixed", "--out", of]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        games = [[None] * len(tasks) for _ in vecs]
        for line in open(of):
            r = json.loads(line)
            g = r["game"]
            g["value"] = ws.time_saved(g, 3600.0)
            if cut:
                g["value_at_cut"] = g["value"]
                g["value"] = self.sur.value(g, tasks[r["task"]])
            games[r["cand"]][r["task"]] = g
            self.cpu += g["wall"]
            if train:
                self.train_games += 1
                self.train_cost += self.sur.T / 3600.0 if cut else 1.0
                self.train_sim += g.get("end_time", 3600.0)
                self.train_cpu += g["wall"]
            slim = {k: g.get(k) for k in ("map", "seed", "civ", "value", "feudal", "castle", "imperial", "wonder", "age", "gathered", "wall",
                                          "end_time", "value_at_cut")}
            self.log.write(json.dumps({"tag": tag, "cand": r["cand"], **slim}) + "\n")
        self.log.flush()
        os.remove(vf)
        os.remove(of)
        return games


def fit_matrix(games):
    """Wonder time saved per game (the surrogate's estimate for games stopped at T)."""
    return np.array([[g["value"] for g in row] for row in games])


def summarize(games_row):
    s = ws.summary(games_row, 3600.0)
    s["time_saved"] = float(np.mean([ws.time_saved(g, 3600.0) for g in games_row]))
    s["castle"] = sum(g.get("castle") is not None for g in games_row)
    s["imperial"] = sum(g.get("imperial") is not None for g in games_row)
    return s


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
                     "per_game": [{**{k: t[k] for k in ("map", "seed", "civ")}, "start_wonder": g[0][i].get("wonder"), "all_fixes_wonder": g[1][i].get("wonder")} for i, t in enumerate(part)]}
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
        print(name, {k: ws.label(v) for k, v in out[name].items() if k != "per_game"})
    for c, d in out["civ"].items():
        print("civ", c, {v: ws.label(r) for v, r in d.items()})


# ------------------------------------------------------------------------------------------------ rank (all metrics)
METRICS = ("time_saved", "wonder_done", "wonder_s", "feudal_s", "castle_s", "imperial_s", "food", "wood", "gold", "stone", "explored", "idle_per_villager", "refused")


def game_metrics(g):
    fin = g.get("final") or {}
    sent = sum(v[0] for v in g.get("commands", {}).values()) or 1
    acc = sum(v[1] for v in g.get("commands", {}).values())
    big = 3600 * 1.25  # unfinished stages count as 4,500 s (time metrics are lower = better)
    return {"time_saved": ws.time_saved(g, 3600.0), "wonder_done": float(ws.wonder_done(g, 3600.0)),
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
        c["sensitivity"] = max(abs(c["effect_time_saved"]), 0.0)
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
    print(f"[{label}] games {eng.train_games} train {ws.label(pt['train'])} test {ws.label(pt['test'])}", flush=True)
    return pt


def run_search(a):
    s = load_split()
    rng = np.random.default_rng(a.seed)
    schedule_sfx = f"_{a.step_schedule}" if getattr(a, "step_schedule", "fixed") != "fixed" else ""
    name = a.name or f"{a.cmd}_{a.select}_b{a.block}" + (f"_rs{a.random_start}" if a.random_start is not None else "") + schedule_sfx
    sur = None
    if a.reward.startswith("surrogate:"):
        # Surrogate reward (17 Nov 2026, Q6): training games stop at T and are scored by the value model of
        # surrogate_v11.py (fitted on full v11 games of the same 12 training games). Test games are always full.
        import surrogate_v11
        sur = surrogate_v11.Surrogate(int(a.reward.split(":")[1]))
    eng = Engine(os.path.join(OUT, "search", name), a.threads, sur)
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
    marks = [int(a.budget * f) for f in (0.25, 0.5, 0.75)]
    step = a.step
    mu, sigma = u.copy(), np.full(N, a.step * 2.5)  # CEM state
    gen = 0
    accepted = 0
    # Step-schedule state (issue #113)
    step_history: list = []        # step value recorded each hill generation
    noop_skipped_total = 0         # integer-coordinate no-op retries across all generations
    rec_window_data: list = []     # Rechenberg: rolling acceptance window
    hj_failed_gens = 0             # Hooke-Jeeves: consecutive-failure count
    while eng.train_cost < a.budget - 1e-9:
        gen += 1
        mb = minibatch(train_pool, a.minibatch, rng)
        C = sel.pick() if a.cmd != "cem" or a.select != "all" else list(range(N))
        if a.cmd == "hill":
            # Per-coordinate step floor: for integer coords ensure step >= 1 unit in raw space
            # (issue #113: prevents Gaussian perturbations from rounding back to the same integer
            # value and wasting a full simulation budget on a zero-effect no-op candidate).
            sc = np.array([max(step, (1.0 / (HI[i] - LO[i])) if ISINT[i] else 0.0) for i in C])
            cands = []
            for _ in range(a.lam):
                for _retry in range(6):  # re-sample up to 5 times to avoid integer no-ops
                    v = u.copy()
                    v[C] = np.clip(v[C] + rng.normal(0, 1, len(C)) * sc, 0, 1)
                    if not np.allclose(sd.effective(sd.from_unit(v)), sd.effective(sd.from_unit(u))):
                        break
                    noop_skipped_total += 1
                cands.append(v)
            F = fit_matrix(eng.play([sd.from_unit(u)] + [sd.from_unit(v) for v in cands], mb, f"{name}:g{gen}")).mean(axis=1)
            j = int(np.argmax(F[1:]))
            ok = F[1 + j] > F[0] + max(1e-12, a.accept_margin)
            if ok:
                u_save = u.copy()   # for Hooke-Jeeves pattern move
                u = cands[j]
                accepted += 1
                if val_games:
                    vs = val_score(u)
                    if vs > best_val + 1e-12:
                        best_u, best_val = u.copy(), vs
                # Hooke-Jeeves pattern move: probe the extrapolation u + (u_new - u_old)
                # (Kochenderfer §10.2 Alg. 10.2); uses the same minibatch as the exploratory step.
                if a.step_schedule == "hooke_jeeves":
                    hj_failed_gens = 0
                    u_pat = np.clip(u + (u - u_save), 0, 1)
                    if not np.allclose(sd.effective(sd.from_unit(u_pat)), sd.effective(sd.from_unit(u))):
                        F_pat = fit_matrix(eng.play([sd.from_unit(u_pat)], mb, f"{name}:g{gen}p")).mean(axis=1)
                        if F_pat[0] > F[1 + j]:
                            u = u_pat
            else:
                # Hooke-Jeeves: shrink step after hj_patience consecutive rejected generations
                if a.step_schedule == "hooke_jeeves":
                    hj_failed_gens += 1
                    if hj_failed_gens >= a.hj_patience:
                        step = max(a.step_min, step * a.hj_shrink)
                        hj_failed_gens = 0
            sel.feedback(C, ok)
            step_history.append(step)
            # Step-size schedule update (issue #113)
            if a.step_schedule == "exp":
                step = max(a.step_min, step * a.step_decay)
            elif a.step_schedule == "rechenberg":
                # Rechenberg 1/5th success rule: grow step when acceptance rate > 0.2, shrink otherwise
                rec_window_data.append(1 if ok else 0)
                if len(rec_window_data) > a.rec_window:
                    rec_window_data.pop(0)
                if len(rec_window_data) >= a.rec_window:
                    p_acc = sum(rec_window_data) / len(rec_window_data)
                    if p_acc > 0.2:
                        step = min(a.step_max, step * a.rec_grow)
                    elif p_acc < 0.2:
                        step = max(a.step_min, step * a.rec_shrink)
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
        while marks and eng.train_cost >= marks[0] - 1e-9:
            marks.pop(0)
            extra = {"generation": gen, "accepted": accepted, **({"best_val": best_val} if val_games else {})}
            checkpoint(eng, s, deployed(), f"{eng.train_games} games", curve, extra)
    checkpoint(eng, s, deployed(), "final", curve, {"generation": gen, "accepted": accepted, **({"best_val": best_val} if val_games else {})})
    out = {"method": a.cmd, "select": a.select, "pool": a.pool, "block": a.block, "lam": a.lam, "minibatch": a.minibatch, "step": a.step,
           "random_start": a.random_start, "budget_train_games": a.budget, "curve": curve, "final_vector": sd.from_unit(deployed()).tolist(),
           "cpu_s": eng.cpu, "generations": gen, "accepted": accepted, "accept_margin": a.accept_margin,
           "val_games": [(t["map"], t["seed"]) for t in val_games], "reward": a.reward, "train_games": eng.train_games,
           "train_cost_fge": eng.train_cost, "train_sim_s": eng.train_sim, "train_cpu_s": eng.train_cpu,
           "step_schedule": getattr(a, "step_schedule", "fixed"),
           "step_history": step_history, "noop_candidates_skipped": noop_skipped_total}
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
        print(f"[{label}] games {eng.train_games} train {ws.label(pt['train'])} test {ws.label(pt['test'])}", flush=True)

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
    p.add_argument("--step-schedule", dest="step_schedule", default="fixed",
                   choices=["fixed", "exp", "hooke_jeeves", "rechenberg"],
                   help="hill: step-size adaptation (fixed=constant, exp=exponential decay, "
                        "hooke_jeeves=shrink-on-failure + pattern move, rechenberg=1/5th success rule)")
    p.add_argument("--step-decay", dest="step_decay", type=float, default=0.92,
                   help="hill --step-schedule exp: multiplicative decay per generation")
    p.add_argument("--step-min", dest="step_min", type=float, default=0.005,
                   help="hill --step-schedule exp/hooke_jeeves/rechenberg: floor on step size")
    p.add_argument("--step-max", dest="step_max", type=float, default=0.35,
                   help="hill --step-schedule rechenberg: ceiling on step size")
    p.add_argument("--hj-shrink", dest="hj_shrink", type=float, default=0.5,
                   help="hill --step-schedule hooke_jeeves: factor to shrink step on failure")
    p.add_argument("--hj-patience", dest="hj_patience", type=int, default=1,
                   help="hill --step-schedule hooke_jeeves: rejected generations before shrinking")
    p.add_argument("--rec-window", dest="rec_window", type=int, default=5,
                   help="hill --step-schedule rechenberg: rolling window length for acceptance rate")
    p.add_argument("--rec-grow", dest="rec_grow", type=float, default=1.2,
                   help="hill --step-schedule rechenberg: grow factor when acceptance rate > 0.2")
    p.add_argument("--rec-shrink", dest="rec_shrink", type=float, default=0.82,
                   help="hill --step-schedule rechenberg: shrink factor when acceptance rate < 0.2")
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--budget", type=int, default=360, help="training games")
    p.add_argument("--random-start", dest="random_start", type=int, default=None)
    p.add_argument("--pool", type=int, default=0, help="--select pool: size K of the top-ranked pool")
    p.add_argument("--accept-margin", dest="accept_margin", type=float, default=0.0, help="hill: keep a move only if it wins by this much")
    p.add_argument("--val", type=int, default=0, help="hill: hold out this many training games for early stopping")
    p.add_argument("--ts-prior", dest="ts_prior", type=float, default=None, help="thompson: informative prior strength S")
    p.add_argument("--cem-elitist", dest="cem_elitist", action="store_true", help="cem: the incumbent competes with each generation")
    p.add_argument("--start-from", dest="start_from", default="start", choices=["start", "fixes"], help="starting vector")
    p.add_argument("--reward", default="full", help="full | surrogate:T (training games stop at T s, scored by surrogate_v11's "
                   "prediction of Wonder time saved)")
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--name", default="")
    a = p.parse_args()
    os.makedirs(os.path.join(OUT, "search"), exist_ok=True)
    {"split": cmd_split, "bench": cmd_bench, "rank": cmd_rank, "phase": run_phase}.get(a.cmd, run_search)(a)


if __name__ == "__main__":
    main()
