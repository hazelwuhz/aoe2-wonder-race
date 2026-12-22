#!/usr/bin/env python3
"""Paired test-set comparisons of search runs (17 Nov 2026).

Every run in results_v11/search/<name>/games.jsonl plays the same 30 held-out test games at each checkpoint, and the engine is
deterministic (the start vector's 30 test games are identical across runs), so two vectors can be compared game by game.

For each run, its final vector ("test:final") is paired with a reference on the same 30 games:
  * runs that begin at the start vector: the run's own "test:start" (for build_v11x runs this is the same start vector everywhere;
    the per-age runs use build_v12x and are paired with their own v12x start);
  * random-start runs (*_rs1): the start vector on the same engine (from hill_weighted_b4), and also their own random starting point.
Reported (since 22 Dec 2026; earlier files used the old fitness score F): mean difference in censored Wonder time in
seconds (a game with no Wonder counts as 3,600 s; negative = faster), standard error (sd of the 30 per-game differences / sqrt(30)), 95% interval (mean ± 1.96 SE),
games better / worse, and Wonders gained / lost with an exact two-sided sign test on the games whose Wonder outcome changed.
These intervals cover only which test games were drawn, not the randomness of the search (one run per setting unless seeds are listed).
Also compares chosen pairs of runs directly (final vs final). Writes results_v11/paired_v11.json.
"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = os.path.join(ROOT, "results_v11")
sys.path.insert(0, HERE)
import wonder_score as ws  # noqa: E402

H = 3600.0


EXPECTED_TEST_GAMES = 30


def games(name, tag):
    out = {}
    p = os.path.join(R, "search", name, "games.jsonl")
    if not os.path.exists(p):
        return out
    with open(p) as stream:
        for line in stream:
            d = json.loads(line)
            if d["tag"] != tag:
                continue
            key = (d["map"], d["seed"])
            if key in out:
                raise ValueError(f"{p} repeats {tag} game {key}")
            out[key] = d
    return out


def sign_test(k, n):
    if n == 0:
        return 1.0
    m = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n)


def paired(new, ref):
    if len(new) != EXPECTED_TEST_GAMES or len(ref) != EXPECTED_TEST_GAMES or new.keys() != ref.keys():
        raise ValueError(
            f"Expected the same {EXPECTED_TEST_GAMES} held-out games in both runs. "
            f"Comparison has {len(new)}, reference has {len(ref)}, "
            f"and {len(new.keys() & ref.keys())} overlap."
        )
    keys = sorted(new)
    d = [ws.censored_time(new[k], H) - ws.censored_time(ref[k], H) for k in keys]
    n = len(d)
    mean = sum(d) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1)) / math.sqrt(n)
    wb = [(ref[k]["wonder"] is not None, new[k]["wonder"] is not None) for k in keys]
    gained = sum(1 for a, b in wb if b and not a)
    lost = sum(1 for a, b in wb if a and not b)
    return {"n": n, "unit": "censored Wonder time, s (negative = faster)", "mean_diff": mean, "se": se, "ci95": [mean - 1.96 * se, mean + 1.96 * se],
            "better": sum(x < -1e-9 for x in d), "worse": sum(x > 1e-9 for x in d),
            "wonders": sum(b for _, b in wb), "wonders_ref": sum(a for a, _ in wb), "wonders_gained": gained, "wonders_lost": lost,
            "sign_p": sign_test(gained, gained + lost)}


def line(name, r):
    return (f"{name:28s} dT {r['mean_diff']:+.0f}s ± {r['se']:.0f} (95% {r['ci95'][0]:+.0f}..{r['ci95'][1]:+.0f}) better {r['better']:2d} "
            f"worse {r['worse']:2d} W {r['wonders_ref']}→{r['wonders']} (+{r['wonders_gained']} −{r['wonders_lost']}, p={r['sign_p']:.3f})")


def main():
    start_v11 = games("hill_weighted_b4", "test:start")
    res = {"vs_start": {}, "vs_own_start": {}, "pairs": {}}
    for p in sorted(glob.glob(os.path.join(R, "search", "*", "games.jsonl"))):
        name = os.path.basename(os.path.dirname(p))
        fin = games(name, "test:final")
        if not fin or name in ("bench", "rank"):
            continue
        own = games(name, "test:start")
        if name.endswith("_rs1"):
            r = paired(fin, start_v11)
            res["vs_own_start"][name] = paired(fin, own)
        else:
            r = paired(fin, own)
        if r:
            res["vs_start"][name] = r
            print(line(name, r))
    for a, b in [("hill_weighted_b4", "hill_uniform_b4"), ("hill_weighted_b4", "hill_topk_b4"), ("hill_topk_b4", "hill_uniform_b4"),
                 ("phase4_weighted_b4", "phase1_weighted_b4"), ("hill_weighted_b4_long", "hill_weighted_b4"),
                 ("hill_pool8_b4", "hill_pool32_b4"), ("hill_pool8_b4", "hill_weighted_b4"), ("hill_pool8_b4", "hill_uniform_b4"),
                 ("hill_weighted_b4_m02_600", "hill_weighted_b4_long"), ("hill_weighted_b4_val4_600", "hill_weighted_b4_long"),
                 ("hill_thompson_b4_p2", "hill_thompson_b4"), ("hill_thompson_b4_p2", "hill_weighted_b4")] + [
                 # Q6 (17 Nov 2026 night): surrogate reward (games stopped at T* = 1,800 s) vs full games, same method, selection,
                 # seed and simulated budget; and every coordinate vs 8 per step, full games.
                 (f"{m}_{s}_b8_sur1800", f"{m}_{s}_b8") for m in ("hill", "random", "cem", "spsa") for s in ("uniform", "weighted")] + [
                 ("random_all", "random_uniform_b8"), ("cem_all", "cem_uniform_b8"), ("spsa_all", "spsa_uniform_b8"),
                 ("hill_uniform_b119", "hill_uniform_b8")]:
        fa, fb = games(a, "test:final"), games(b, "test:final")
        r = paired(fa, fb) if fa and fb else None
        if r:
            res["pairs"][f"{a} vs {b}"] = r
            print(line(f"{a} vs {b}"[:28], r), "|", a, "vs", b)
    json.dump(res, open(os.path.join(R, "paired_v11.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
