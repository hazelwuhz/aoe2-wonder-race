#!/usr/bin/env python3
"""Ablation of the importance-weighted run's changes (17 Nov 2026).

hill_weighted_b4 (engine build_v11x) changed 11 parameters, 8 macro and 3 villager-behaviour (micro). This plays two vectors on the
30 test games: the start vector with only the run's macro changes, and the start vector with only its micro changes. Analysis only:
it explains a vector that was already chosen without test games; nothing is selected with these results.
Writes results_v11/search/ablate_weighted_b4/games.jsonl (tags test:macro_only, test:micro_only) and results_v11/ablate_v11.json
(paired against the start vector's and the full final vector's test games).
Usage: python3 analysis/ablate_v11.py [threads]
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ["AOE_BIN"] = os.path.join(ROOT, "build_v11x", "aoe2sim")
THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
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


def main():
    x0, _ = S.vectors()
    xf = np.array(json.load(open(os.path.join(ROOT, "results_v11", "search", "hill_weighted_b4.json")))["final_vector"])
    micro = np.zeros(S.N, bool)
    micro[S.MICRO] = True
    run_dir = os.path.join(ROOT, "results_v11", "search", "ablate_weighted_b4")
    eng = S.Engine(run_dir, THREADS)
    s = S.load_split()
    eng.play([np.where(micro, x0, xf)], s["test"], "test:macro_only", train=False)
    eng.play([np.where(micro, xf, x0)], s["test"], "test:micro_only", train=False)
    start = PV.games("hill_weighted_b4", "test:start")
    full = PV.games("hill_weighted_b4", "test:final")
    out = {}
    for tag in ("macro_only", "micro_only"):
        g = PV.games("ablate_weighted_b4", "test:" + tag)
        out[tag] = {"vs_start": PV.paired(g, start), "vs_full": PV.paired(g, full),
                    "fitness": float(np.mean([v["fitness"] for v in g.values()])), "wonders": sum(v["wonder"] is not None for v in g.values())}
        print(PV.line(tag + " vs start", out[tag]["vs_start"]))
        print(PV.line(tag + " vs full", out[tag]["vs_full"]))
    json.dump(out, open(os.path.join(ROOT, "results_v11", "ablate_v11.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
