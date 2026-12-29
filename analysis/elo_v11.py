#!/usr/bin/env python3
"""1v1 round robin with Elo ratings (18 Nov 2026), from games already played.

A Wonder race between two vectors on one map, seed and civilization: both play the same game (the engine is deterministic and
the two sides do not interact in the Wonder race simulation, so playing them side by side changes nothing). The winner is the
side whose Wonder finishes first; a finished Wonder beats an unfinished one; if neither finishes, the side that reached the
higher age wins, then the side that reached that age first; equal results are a draw. (Until 22 Dec 2026 the no-Wonder
tie-break was the old fitness score F, age plus resources in stock; results_v11/elo_v11.json from before then used it.) Every pair of vectors meets on all 30 held-out test games.

Players are the final vectors of every search run on the same engine (pools: build_v11x, engine v15, engine v16b), plus the
starting vectors. Ratings come from a Bradley-Terry model fitted by maximum likelihood (minorize-maximize iterations, draws count
half a win each), on the Elo scale (400 points = 10:1 odds), anchored at 1000 for the start vector. 90% intervals come from 400
bootstrap resamples of the 30 test games. Writes results_v11/elo_v11.json.
"""
import json
import os
import random

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(os.path.dirname(HERE), "results_v11")


def games(name, tag):
    out = {}
    p = os.path.join(R, "search", name, "games.jsonl")
    if os.path.exists(p):
        for line in open(p):
            d = json.loads(line)
            if d["tag"] == tag:
                out[(d["map"], d["seed"])] = d
    return out


def engine(name):
    if "v18" in name:
        return "v18"
    if "v16b" in name:
        return "v16b"
    if "v15" in name:
        return "v15"
    if name.startswith("phase"):
        return "v12x"
    return "v11x"


def outcome(a, b):
    """1 if a wins, 0 if b wins, 0.5 for a draw."""
    wa = a.get("wonder") is not None and a["wonder"] >= 0
    wb = b.get("wonder") is not None and b["wonder"] >= 0
    if wa and wb:
        return 0.5 if abs(a["wonder"] - b["wonder"]) < 1e-6 else (1.0 if a["wonder"] < b["wonder"] else 0.0)
    if wa != wb:
        return 1.0 if wa else 0.0
    ka, kb = age_key(a), age_key(b)
    if ka == kb:
        return 0.5
    return 1.0 if ka > kb else 0.0


AGES = ("dark", "feudal", "castle", "imperial")


def age_key(g):
    """Higher age first, then an earlier time of reaching it."""
    age = g.get("age", 0)
    idx = AGES.index(age) if isinstance(age, str) and age in AGES else int(age or 0)
    t = g.get(AGES[idx]) if idx > 0 else 0.0
    return (idx, -(t if t is not None else 1e9))


def fit_bt(W, iters=5000, tol=1e-10):
    """W[i, j] = wins of i over j (draws as 0.5). Bradley-Terry strengths by the MM algorithm (Hunter 2004), with a weak prior
    (half a win and half a loss against a virtual player of strength 1) so that unbeaten or winless players stay finite."""
    n = W.shape[0]
    N = W + W.T
    wins = W.sum(1) + 0.5
    p = np.ones(n)
    for _ in range(iters):
        den = (N / (p[:, None] + p[None, :])).sum(1) + 1.0 / (p + 1.0)
        new = wins / den
        new /= np.exp(np.log(new).mean())
        if np.max(np.abs(new - p)) < tol:
            p = new
            break
        p = new
    return p


def outcome_matrix(players, keys):
    """O[g, i, j] = result of player i against player j on game g."""
    n = len(players)
    O = np.zeros((len(keys), n, n))
    for g, k in enumerate(keys):
        for i in range(n):
            for j in range(i + 1, n):
                o = outcome(players[i][1][k], players[j][1][k])
                O[g, i, j], O[g, j, i] = o, 1 - o
    return O


def ratings(O, idx, anchor):
    W = O[idx].sum(0)
    p = fit_bt(W)
    elo = 1000 + 400 * np.log10(p / p[anchor])
    score = W.sum(1) / (len(idx) * (W.shape[0] - 1))
    return elo, score


def pool(names_tags, anchor, boot=400, seed=1):
    players = []
    for label, name, tag in names_tags:
        g = games(name, tag)
        if len(g) == 30:
            players.append((label, g))
    keys = sorted(set.intersection(*[set(g) for _, g in players]))
    O = outcome_matrix(players, keys)
    a = next(i for i, (nm, _) in enumerate(players) if nm == anchor)
    elo, score = ratings(O, np.arange(len(keys)), a)
    rng = random.Random(seed)
    samples = [[] for _ in players]
    for _ in range(boot):
        e, _ = ratings(O, np.array([rng.randrange(len(keys)) for _ in keys]), a)
        for i, x in enumerate(e):
            samples[i].append(float(x))
    rows = []
    for i, (label, g) in enumerate(players):
        s = sorted(samples[i])
        won = [v for v in g.values() if v.get("wonder") is not None and v["wonder"] >= 0]
        rows.append({"player": label, "elo": float(elo[i]), "lo": s[int(0.05 * boot)], "hi": s[int(0.95 * boot) - 1], "score": float(score[i]),
                     "wonders": len(won), "mean_wonder_min": (sum(v["wonder"] for v in won) / len(won) / 60) if won else None})
    rows.sort(key=lambda r: -r["elo"])
    return {"games": len(keys), "players": len(players), "rows": rows}


def main():
    runs = sorted(d for d in os.listdir(os.path.join(R, "search")) if os.path.exists(os.path.join(R, "search", d, "games.jsonl")))
    out = {}
    v11 = [("start", "hill_weighted_b4", "test:start")] + [(n, n, "test:final") for n in runs if engine(n) == "v11x" and games(n, "test:final")]
    out["v11x"] = pool(v11, "start")
    v15 = [("start", "hill_pool8_b4_v15", "test:start"), ("all fixes", "hill_pool8_b4_v15_fixes_s5", "test:start")] + \
          [(n, n, "test:final") for n in runs if engine(n) == "v15" and games(n, "test:final")]
    out["v15"] = pool(v15, "start")
    v16 = [("all fixes", "hill_pool8_b4_v16b_fixes_s5", "test:start")] + [(n, n, "test:final") for n in runs if engine(n) == "v16b" and games(n, "test:final")]
    out["v16b"] = pool(v16, "all fixes")
    json.dump(out, open(os.path.join(R, "elo_v11.json"), "w"), indent=1)
    for k, v in out.items():
        print(f"== {k}: {v['players']} players x {v['games']} games")
        for r in v["rows"]:
            mw = "-" if r["mean_wonder_min"] is None else f"{r['mean_wonder_min']:.1f}"
            print(f"  {r['player']:34s} Elo {r['elo']:7.0f}  [{r['lo']:6.0f}, {r['hi']:6.0f}]  score {r['score']:.2f}  W {r['wonders']:2d}  mean Wonder min {mw}")


if __name__ == "__main__":
    main()
