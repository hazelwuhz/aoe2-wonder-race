#!/usr/bin/env python3
"""Do the search results survive engine v13? (17 Nov 2026)

The searches ran on build_v11x, where a deleted farm kept its food and making room deleted ~29 buildings a game. This replays the start
vector and the final vectors of the main search runs on the same 30 held-out test games with build_v13 (all four rules on), and compares
each with the start vector game by game on v13, next to the same comparison on v11x (from results_v11/paired_v11.json).
Writes results_v11/search/v13_replay/games.jsonl and results_v11/v13_vectors.json. Usage: python3 analysis/v13_vectors.py [threads]
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ["AOE_BIN"] = os.path.join(ROOT, "build_v13", "aoe2sim")
THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
sys.argv = sys.argv[:1]
sys.path.insert(0, HERE)


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S = load("search_v11")
PV = load("paired_v11")
import numpy as np  # noqa: E402

RUNS = ["hill_weighted_b4", "hill_weighted_b8", "hill_pool8_b4", "hill_weighted_b16", "hill_topk_b4", "hill_uniform_b4", "hill_weighted_b4_long"]


def main():
    x0, _ = S.vectors()
    vecs = [("start", np.array(x0))]
    for n in RUNS:
        p = os.path.join(ROOT, "results_v11", "search", n + ".json")
        if os.path.exists(p):
            vecs.append((n, np.array(json.load(open(p))["final_vector"])))
    run_dir = os.path.join(ROOT, "results_v11", "search", "v13_replay")
    eng = S.Engine(run_dir, THREADS)
    s = S.load_split()
    games = eng.play([v for _, v in vecs], s["test"], "test:v13", train=False)
    base = {(g["map"], g["seed"]): g for g in games[0]}
    v11 = (json.load(open(os.path.join(ROOT, "results_v11", "paired_v11.json"))) or {}).get("vs_start", {})
    out = {"start": {"fitness": float(np.mean([g["fitness"] for g in games[0]])), "wonders": sum(g["wonder"] is not None for g in games[0])}, "runs": {}}
    for (n, _), gs in list(zip(vecs, games))[1:]:
        mine = {(g["map"], g["seed"]): g for g in gs}
        r = PV.paired(mine, base)
        out["runs"][n] = {"v13": r, "v13_fitness": float(np.mean([g["fitness"] for g in gs])), "v11": v11.get(n)}
        print(f"{n:24s} v13 {PV.line('', r)}  | v11x dF {v11[n]['mean_diff']:+.3f}" if v11.get(n) else n)
    print("start vector on v13:", out["start"])
    json.dump(out, open(os.path.join(ROOT, "results_v11", "v13_vectors.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
