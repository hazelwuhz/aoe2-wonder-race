#!/usr/bin/env python3
"""Engine v13 rule-by-rule comparison (17 Nov 2026).

All runs: the 50 benchmark games (25 maps x 2 seeds, results_v11/tasks50.txt), start and all-fixes vectors (results_v10/v8_vectors.txt),
1 hour, fixed reach. Baseline: v12 (results_v11/v12b_50.jsonl). Each variant is compared with v12 game by game (same game, same vector):
mean difference in censored Wonder time in seconds (no Wonder = 3,600 s; negative = faster; before 22 Dec 2026 the old
fitness score F), its standard error over the 50 games, Wonders gained/lost, refusals. Also counts the buildings deleted to make
room (v13 logs them as probes "delete_for_site:<deleted>-><placed>"; the parity run logs v12's own deletions).
Writes results_v11/v13_ab.json. Usage: python3 analysis/v13_ab.py
"""
import collections
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(os.path.dirname(HERE), "results_v11")
sys.path.insert(0, HERE)
import wonder_score as ws  # noqa: E402


def T(g):
    """Censored Wonder time of a 1-hour game (3,600 s when no Wonder); lower is better."""
    return ws.censored_time(g, 3600.0)


def same_game(a, b):
    return all(a.get(k) == b.get(k) for k in ("wonder", "end_time", "age", "gathered"))
VARIANTS = [
    ("v13_parity_50.jsonl", "all four rules off (parity check)"),
    ("v13a_site_50.jsonl", "Wonder site only"),
    ("v13_dropoff_only_50.jsonl", "keep drop-offs only"),
    ("v13b_site_dropoff_50.jsonl", "Wonder site + keep drop-offs"),
    ("v13_farmdel_only_50.jsonl", "deleted farms lose their food, only"),
    ("v13c_crosswater_50.jsonl", "all four rules, first version (wider sites could be on another island)"),
    ("v13_nokeep_50.jsonl", "all but keep drop-offs"),
    ("v13_50.jsonl", "all four rules (v13)"),
]


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return None
    out = {}
    for line in open(p):
        r = json.loads(line)
        out[(r["cand"], r["task"])] = r["game"]
    return out


def refused(games):
    rej = sum(sum(g.get("rejects", {}).values()) for g in games)
    cmd = sum(sum(v[0] for v in g.get("commands", {}).values()) for g in games)
    return rej / max(1, cmd)


def deletions(games):
    c = collections.Counter()
    for g in games:
        for k, v in g.get("probes", {}).items():
            if k.startswith("delete_for_site:"):
                c[k.split(":", 1)[1]] += v
    return c


def main():
    base = load("v12b_50.jsonl")
    out = {"variants": []}
    for fname, label in VARIANTS:
        b = load(fname)
        if not b:
            continue
        row = {"file": fname, "label": label, "identical": sum(same_game(base[k], b[k]) for k in base)}
        for c, vec in ((0, "start"), (1, "fixes")):
            ks = sorted(k for k in base if k[0] == c)
            d = [T(b[k]) - T(base[k]) for k in ks]
            m = sum(d) / len(d)
            se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1)) / math.sqrt(len(d))
            row[vec] = {"T": sum(T(b[k]) for k in ks) / len(ks), "dT": m, "se": se,
                        "W": sum(b[k]["wonder"] is not None for k in ks), "W_v12": sum(base[k]["wonder"] is not None for k in ks),
                        "imperial": sum(b[k]["imperial"] is not None for k in ks),
                        "gained": [f"{base[k]['map']} {base[k]['seed']}" for k in ks if b[k]["wonder"] and not base[k]["wonder"]],
                        "lost": [f"{base[k]['map']} {base[k]['seed']}" for k in ks if base[k]["wonder"] and not b[k]["wonder"]],
                        "refused": refused([b[k] for k in ks]),
                        "deleted": dict(deletions([b[k] for k in ks]).most_common(8)),
                        "deleted_total": sum(deletions([b[k] for k in ks]).values()),
                        "wall_mean": sum(b[k]["wall"] for k in ks) / len(ks)}
        out["variants"].append(row)
        s, f = row["start"], row["fixes"]
        print(f"{label:38s} same {row['identical']:3d}/100 | start {s['T']:.0f}s ({s['dT']:+.0f}±{s['se']:.0f}) W {s['W_v12']}->{s['W']} "
              f"| fixes {f['T']:.0f}s ({f['dT']:+.0f}±{f['se']:.0f}) W {f['W_v12']}->{f['W']} +{f['gained']} -{f['lost']} | deleted/game "
              f"{(s['deleted_total'] + f['deleted_total']) / 100:.1f}")
    out["v12"] = {vec: {"T": sum(T(base[k]) for k in base if k[0] == c) / 50, "W": sum(base[k]["wonder"] is not None for k in base if k[0] == c)}
                  for c, vec in ((0, "start"), (1, "fixes"))}
    json.dump(out, open(os.path.join(R, "v13_ab.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
