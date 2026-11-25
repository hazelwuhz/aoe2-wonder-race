#!/usr/bin/env python3
"""Surrogate reward on engine v11 (17 Nov 2026), for Q6: does the surrogate reward help each search method?

A surrogate reward stops each training game at T seconds and replaces its fitness with a model's prediction of the
full-hour fitness F from the game's state at T. It saves simulated time (a game to T = 2,400 s costs 2/3 of a full
game), so at equal compute a search can play more training games; the price is a noisier, possibly biased score.

Commands
  data   Plays about 140 vectors on the 12 training games of split_v11 for the full hour, snapshots every 600 s:
         the start vector; one-step moves like the searches make (8 coordinates drawn uniformly or by importance,
         moved by N(0, 0.08) like hill climbing or N(0, 0.24) like random search); random walks of 2-10 such
         steps; and the final vectors of the earlier v11 searches, plus one-step moves around the five best of them.
         -> results_v11/surrogate/games.jsonl (resumable)
  fit    For each cut-off T: features of the snapshot at T (+ which training game) -> full-hour F, by gradient
         boosting and by a random forest, 5-fold cross-validation grouped by vector (a vector's 12 games are never
         split across folds). Scored by what a search needs:
           - rank correlation (Spearman) of predicted and true F across vectors within each training game;
           - Spearman of the 12-game means (the "candidate mean");
           - agreement of the keep/reject decision of a one-step move against the start vector, on 4,000 random
             6-game minibatches (the hill-climbing decision), overall and when the true gap is at least 0.02.
         Baseline without a model: the partial-credit F of the snapshot at T itself.
         A game that finished its Wonder before T keeps its true F (the search knows it). T* = the earliest T whose
         candidate-mean Spearman is at least 0.8 (the v5 rule). Saves surrogate_T{T}.pkl for every T.
         -> results_v11/surrogate/report.json
Engine: AOE_BIN (default build_v11x, the engine of the v11 method grid).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pickle
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("AOE_BIN", os.path.join(ROOT, "build_v11x", "aoe2sim"))
sys.path.insert(0, HERE)
import search_v11 as sv  # noqa: E402
import search_driver as sd  # noqa: E402

N = sv.N
DIR = os.path.join(sv.OUT, "surrogate")
GAMES = os.path.join(DIR, "games.jsonl")
TS = (600, 1200, 1800, 2400, 3000)
EXTRA = ("crowd_per_villager", "stuck_per_villager", "wonder_builders")


def task_key(t):
    return f"{t['map']}@{t['seed']}:{t['civ']}"


# ------------------------------------------------------------------------------------------------ data
def make_vectors(seed=2026):
    rng = np.random.default_rng(seed)
    u0 = sd.to_unit(sv.vectors()[0])
    sens = sv.sensitivities()
    w = sens + 1e-3 * max(sens.max(), 1e-9)
    w = w / w.sum()

    def move(u, step, weighted):
        C = rng.choice(N, 8, replace=False, p=w if weighted else None)
        v = u.copy()
        v[C] = np.clip(v[C] + rng.normal(0, step, 8), 0, 1)
        return v

    out = [("start", u0)]
    out += [("hill_u", move(u0, 0.08, False)) for _ in range(30)]
    out += [("hill_w", move(u0, 0.08, True)) for _ in range(20)]
    out += [("random_u", move(u0, 0.24, False)) for _ in range(15)]
    for i in range(20):
        v, k = u0.copy(), int(rng.integers(2, 11))
        for _ in range(k):
            v = move(v, 0.08, i % 2 == 1)
        out.append((f"walk{k}", v))
    finals, seen = [], set()
    for f in sorted(glob.glob(os.path.join(sv.OUT, "search", "*.json"))):
        d = json.load(open(f))
        fv = d.get("final_vector")
        if not fv or len(fv) != N:
            continue
        key = tuple(np.round(fv, 6))
        if key in seen:
            continue
        seen.add(key)
        finals.append((d["curve"][-1]["test"]["fitness"], os.path.basename(f)[:-5], sd.to_unit(np.array(fv, dtype=float))))
    out += [("final:" + name, u) for _, name, u in finals]
    for _, name, u in sorted(finals, key=lambda r: -r[0])[:5]:
        out += [("near:" + name, move(u, 0.08, False)) for _ in range(3)]
    return out


def cmd_data(a):
    os.makedirs(DIR, exist_ok=True)
    s = sv.load_split()
    train = s["train"]
    vecs = make_vectors()
    done = {}
    if os.path.exists(GAMES):
        for line in open(GAMES):
            r = json.loads(line)
            done[r["vid"]] = done.get(r["vid"], 0) + 1
    todo = [i for i in range(len(vecs)) if done.get(i, 0) < len(train)]
    print(f"{len(vecs)} vectors, {len(todo)} to play", flush=True)
    log = open(GAMES, "a")
    for c0 in range(0, len(todo), a.chunk):
        ids = todo[c0:c0 + a.chunk]
        vf, of = os.path.join(DIR, "vec.txt"), os.path.join(DIR, "out.jsonl")
        with open(vf, "w") as f:
            for i in ids:
                f.write(" ".join(repr(float(x)) for x in sd.from_unit(vecs[i][1])) + "\n")
        cmd = [sv.BIN, "evalvecs", "--vectors", vf, "--tasks", sv.spec(train), "--seconds", "3600", "--threads", str(a.threads),
               "--snap-every", "600", "--reach", "fixed", "--out", of]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for line in open(of):
            r = json.loads(line)
            g = r["game"]
            vid = ids[r["cand"]]
            rec = {"vid": vid, "kind": vecs[vid][0], "vector": [float(x) for x in sd.from_unit(vecs[vid][1])], "task": train[r["task"]],
                   **{k: g.get(k) for k in ("fitness", "wonder", "end_time", "age", "feudal", "castle", "imperial", "wall")},
                   "snaps": g.get("snaps", []), "final": g.get("final")}
            log.write(json.dumps(rec) + "\n")
        log.flush()
        os.remove(vf)
        os.remove(of)
        print(f"played {min(c0 + a.chunk, len(todo))}/{len(todo)} vectors", flush=True)


# ------------------------------------------------------------------------------------------------ features
def snap_features(s):
    f = sd.snap_features(s)
    for k in EXTRA:
        f[k] = float(s.get(k, 0.0))
    return f


def features(snap, task, keys, cols):
    f = snap_features(snap)
    tk = task_key(task)
    for k in keys:
        f["task_" + k] = float(tk == k)
    return [float(f.get(c, 0.0)) for c in cols]


def partial_credit(s):
    """F of main.cpp evaluated on a snapshot (the score the game would get if it ended at the snapshot)."""
    stage = int(s["age"])
    st = s["stock"]
    if stage == 0:
        frac = min(st[0], 500) / 500.0
    elif stage == 1:
        frac = (min(st[0], 800) + min(st[2], 200)) / 1000.0
    elif stage == 2:
        frac = (min(st[0], 1000) + min(st[2], 800)) / 1800.0
    else:
        frac = 0.5 * (min(st[1], 1000) + min(st[2], 1000) + min(st[3], 1000)) / 3000.0 + 0.5 * float(s.get("wonder", 0.0))
    return 0.999 * (stage + frac) / 4.0


def snap_at(g, T):
    for s in g.get("snaps", []):
        if abs(s["t"] - T) < 1.0:
            return s
    return None


def finished_before(g, T):
    return g.get("wonder") is not None and g["wonder"] >= 0 and g["wonder"] < T


# ------------------------------------------------------------------------------------------------ fit
def load_games():
    rows = [json.loads(l) for l in open(GAMES)]
    keys = sorted({task_key(r["task"]) for r in rows})
    return rows, keys


def decision_agreement(pred_by, true_by, keys, moves, start, rng, n=4000, m=6, gap=0.02):
    """Hill-climbing decision: keep the move iff its minibatch mean beats the start vector's. Agreement with the
    decision made on true full-hour F, over random 6-game minibatches."""
    agree = tot = agree_big = tot_big = 0
    for _ in range(n):
        v = moves[rng.integers(len(moves))]
        mb = rng.choice(len(keys), m, replace=False)
        dp = np.mean([pred_by[(v, keys[j])] - pred_by[(start, keys[j])] for j in mb])
        dt = np.mean([true_by[(v, keys[j])] - true_by[(start, keys[j])] for j in mb])
        if abs(dt) < 1e-9:
            continue
        ok = (dp > 1e-12) == (dt > 0)
        tot += 1
        agree += ok
        if abs(dt) >= gap:
            tot_big += 1
            agree_big += ok
    return {"agreement": agree / max(tot, 1), "pairs": tot, "agreement_gap_002": agree_big / max(tot_big, 1), "pairs_gap_002": tot_big}


def score(pred_by, true_by, keys, vids, moves, start):
    from scipy.stats import spearmanr
    within = []
    for k in keys:
        p = [pred_by[(v, k)] for v in vids]
        t = [true_by[(v, k)] for v in vids]
        if np.std(t) > 1e-9 and np.std(p) > 1e-12:
            within.append(spearmanr(p, t).correlation)
    pm = [np.mean([pred_by[(v, k)] for k in keys]) for v in vids]
    tm = [np.mean([true_by[(v, k)] for k in keys]) for v in vids]
    out = {"spearman_within_game_mean": float(np.mean(within)), "spearman_candidate_mean": float(spearmanr(pm, tm).correlation)}
    out.update(decision_agreement(pred_by, true_by, keys, moves, start, np.random.default_rng(7)))
    return out


def cmd_fit(a):
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.model_selection import GroupKFold
    rows, keys = load_games()
    by = {}
    for r in rows:
        by[(r["vid"], task_key(r["task"]))] = r
    vids = sorted({v for v, k in by if all((v, kk) in by for kk in keys)})
    kind = {r["vid"]: r["kind"] for r in rows}
    start = [v for v in vids if kind[v] == "start"][0]
    moves = [v for v in vids if kind[v] in ("hill_u", "hill_w", "random_u")]
    true_by = {(v, k): by[(v, k)]["fitness"] for v in vids for k in keys}
    report = {"games": len(rows), "vectors": len(vids), "one_step_moves": len(moves), "tasks": keys, "by_T": {}}
    makers = {"gbr": lambda: GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0),
              "random_forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=4, random_state=0)}
    print(f"games {len(rows)}, vectors {len(vids)}, one-step moves {len(moves)}", flush=True)
    for T in TS:
        live = [(v, k) for v in vids for k in keys if not finished_before(by[(v, k)], T) and snap_at(by[(v, k)], T) is not None]
        fin = {(v, k): true_by[(v, k)] for v in vids for k in keys if finished_before(by[(v, k)], T)}
        cols = sorted({c for vk in live for c in snap_features(snap_at(by[vk], T))}) + ["task_" + k for k in keys]
        X = np.array([features(snap_at(by[vk], T), by[vk]["task"], keys, cols) for vk in live])
        y = np.array([true_by[vk] for vk in live])
        groups = np.array([vk[0] for vk in live])
        res = {"rows": len(live), "finished_before_T": len(fin)}
        base = dict(fin)
        for vk in live:
            base[vk] = partial_credit(snap_at(by[vk], T))
        res["no_model_partial_credit"] = score(base, true_by, keys, vids, moves, start)
        for name, make in makers.items():
            pred = np.zeros(len(y))
            for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
                pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
            pb = dict(fin)
            for i, vk in enumerate(live):
                pb[vk] = float(pred[i])
            res[name] = {"mae": float(np.mean(np.abs(pred - y))), "r2": float(1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2)),
                         **score(pb, true_by, keys, vids, moves, start)}
        print(f"T={T}: " + "; ".join(f"{n} cand-rho {res[n]['spearman_candidate_mean']:.3f} within {res[n]['spearman_within_game_mean']:.3f} "
                                       f"decision {res[n]['agreement']:.3f} ({res[n]['agreement_gap_002']:.3f} gap>=0.02)"
                                       for n in ("no_model_partial_credit", "gbr", "random_forest")), flush=True)
        report["by_T"][str(T)] = res
        best = makers["gbr"]().fit(X, y)
        pickle.dump({"model": best, "cols": cols, "T": T, "tasks": keys}, open(os.path.join(DIR, f"surrogate_T{T}.pkl"), "wb"))
    ok = [T for T in TS if max(report["by_T"][str(T)][n]["spearman_candidate_mean"] for n in makers) >= 0.8]
    report["T_star"] = ok[0] if ok else None
    report["rule"] = "earliest T with candidate-mean Spearman >= 0.8 (cross-validated by vector)"
    json.dump(report, open(os.path.join(DIR, "report.json"), "w"), indent=1)
    print("T* =", report["T_star"], flush=True)


class Surrogate:
    """Used by search_v11.py --reward surrogate:T. The game is played to T + 1 s so that the snapshot at T is taken
    inside the game loop, exactly as in the full games the model was fitted on (checked: identical on 2 games; the
    end-of-game snapshot differs in the workers counts because the policy has not re-tasked idle villagers yet)."""

    def __init__(self, T):
        d = pickle.load(open(os.path.join(DIR, f"surrogate_T{T}.pkl"), "rb"))
        self.model, self.cols, self.T, self.keys = d["model"], d["cols"], d["T"], d["tasks"]

    def fitness(self, g, task):
        if g.get("wonder") is not None and g["wonder"] >= 0:
            return 1.0 + (3600.0 - g["wonder"]) / 3600.0  # finished before T: the true full-hour F
        s = snap_at(g, self.T) or g["final"]
        return float(self.model.predict(np.array([features(s, task, self.keys, self.cols)]))[0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["data", "fit"])
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--chunk", type=int, default=10)
    a = p.parse_args()
    {"data": cmd_data, "fit": cmd_fit}[a.cmd](a)


if __name__ == "__main__":
    main()
