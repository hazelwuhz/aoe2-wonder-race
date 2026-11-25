#!/usr/bin/env python3
"""Which parameters each search run changed (17 Nov 2026).

For each results_v11/search/<run>.json, compares the final vector with the start vector coordinate by coordinate, on the values the
engine actually uses: whole-number parameters are rounded the way search_space.hpp does (std::lround), so a move from 1 to 1.3 that
the engine reads as 1 is not counted. For per-age runs (phase4_*), the 93 extra numbers (Feudal, Castle, Imperial copies of the
31 villager-behaviour parameters) are compared with the start vector's value of the same parameter and tagged with their age.
Writes results_v11/moved_v11.json: run -> changes sorted by size (share of the parameter's range).
Usage: python3 analysis/moved_v11.py
"""
import glob
import importlib.util
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("AOE_BIN", os.path.join(ROOT, "build_v11x", "aoe2sim"))
sys.path.insert(0, HERE)
sys.argv = sys.argv[:1]
spec = importlib.util.spec_from_file_location("search_v11", os.path.join(HERE, "search_v11.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
import param_guide as pg  # noqa: E402

GUIDE = {n: (g, d) for n, g, d in pg.P}
AGES = ("feudal", "castle", "imperial")


def lround(x):
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def eff(i, v):
    v = min(max(v, S.LO[i]), S.HI[i])
    return lround(v) if S.ISINT[i] else v


def main():
    x0, _ = S.vectors()
    out = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "results_v11", "search", "*.json"))):
        run = os.path.basename(p)[:-5]
        r = json.load(open(p))
        v = r.get("final_vector")
        if not v:
            continue
        rows = []
        slots = [(i, i, None) for i in range(S.N)]
        if len(v) > S.N:
            slots += [(S.N + j, S.MICRO[j % 31], AGES[j // 31]) for j in range(len(v) - S.N)]
        for k, i, age in slots:
            a, b = eff(i, x0[i]), eff(i, v[k])
            if abs(a - b) < 1e-9:
                continue
            name = S.NAMES[i]
            g, d = GUIDE.get(name, ("", ""))
            rows.append({"i": int(i), "name": name, "group": g, "desc": d, "age": age, "start": a, "final": b,
                         "pct_range": 100.0 * (b - a) / (S.HI[i] - S.LO[i]), "micro": i in S.MICRO, "int": bool(S.ISINT[i])})
        rows.sort(key=lambda t: -abs(t["pct_range"]))
        out[run] = rows
        print(f"{run:24s} {len(rows):3d} changed ({sum(t['micro'] for t in rows)} micro)")
    json.dump(out, open(os.path.join(ROOT, "results_v11", "moved_v11.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
