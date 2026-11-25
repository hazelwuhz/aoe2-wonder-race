#!/usr/bin/env python3
"""Walking collisions, jiggle, shallows and the two-hour horizon, game by game (18 Nov 2026).

Reads the files written by results_v11/run_v17w.sh, run_v17j.sh, run_v18.sh and run_queue_18nov.sh (part 1):
  - v17w: walking collisions (AOE_V17_WALK=1) on engine v16b, against v16b itself (v16s_on_50 / v16s_best_on_42);
          parity check: collisions off must replay v16b game for game (v17w_off_50 vs v16s_on_50);
  - v17j: collisions + jiggle (AOE_V17_JIGGLE=1: a villager with 4+ others within one tile steps 0.3-0.5 tiles to a free
          spot in one of 8 directions), against collisions alone (v17w_*) and against no collisions (v16s_*);
  - v18:  v16b rules on map cache v13 (ordinary shallows walkable and buildable, never farmed) against v16b on cache v12;
  - two-hour: 8 vectors x 30 test games at 7,200 s on build_v11x and build_v16: Wonders by 60 and by 120 minutes.
Wonders and Wonder minutes come first; the mean change of F (+/- SE over games) is kept as a secondary column.
Writes results_v11/v17_v18_ab.json.
"""
import json
import os
import statistics

from v16_ab import compare, identical, load

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(os.path.dirname(HERE), "results_v11")


def won(g):
    return g.get("wonder") is not None and g["wonder"] >= 0


def mech(games, cand=None, test_only=None):
    """Mean per-villager movement statistics and jiggle counts over the games of one candidate."""
    rows = [g for (c, t), g in games.items() if (cand is None or c == cand) and (test_only is None or t < test_only)]
    f = lambda k: statistics.mean(g["final"].get(k, 0) for g in rows)
    return {"games": len(rows), "walked": f("walked_per_villager"), "idle": f("idle_per_villager"), "crowd": f("crowd_per_villager"),
            "stuck": f("stuck_per_villager"), "jiggles": statistics.mean(g.get("probes", {}).get("v17_jiggle", 0) for g in rows),
            "wonder_min": (statistics.median(g["wonder"] / 60 for g in rows if won(g)) if any(won(g) for g in rows) else None)}


def block(base, new, pairs, test_only=None):
    out = {}
    for c, nm in pairs:
        out[nm] = compare(base, new, c, test_only=test_only)
        out[nm]["mech_before"] = mech(base, c, test_only)
        out[nm]["mech_after"] = mech(new, c, test_only)
    return out


def ab(base50, new50, base42, new42):
    o = {}
    if base50 and new50:
        o["bench50"] = block(base50, new50, ((0, "start"), (1, "fixes")))
        o["bench50_identical"] = identical(base50, new50)
    if base42 and new42:
        o["best42_test"] = block(base42, new42, ((0, "s5"), (1, "s6")), test_only=30)
        o["best42_all"] = block(base42, new42, ((0, "s5"), (1, "s6")))
    return o


def twohour(path, names):
    g = load(path)
    if not g:
        return None
    out = []
    for c, nm in enumerate(names):
        rows = [v for (cc, t), v in sorted(g.items()) if cc == c]
        if not rows:
            continue
        w60 = [r for r in rows if won(r) and r["wonder"] <= 3600]
        w120 = [r for r in rows if won(r)]
        late = [f"{r['map']} {r['seed']} ({r['wonder'] / 60:.0f} min)" for r in rows if won(r) and r["wonder"] > 3600]
        never = [f"{r['map']} {r['seed']} ({r.get('age', '?')})" for r in rows if not won(r)]
        out.append({"vector": nm, "games": len(rows), "W60": len(w60), "W120": len(w120),
                    "median_min_120": statistics.median(r["wonder"] / 60 for r in w120) if w120 else None,
                    "second_hour": late, "never": never})
    return out


def main():
    v16b50, v16b42 = load("v16s_on_50.jsonl"), load("v16s_best_on_42.jsonl")
    w_off, w_on, w_b = load("v17w_off_50.jsonl"), load("v17w_on_50.jsonl"), load("v17w_best_on_42.jsonl")
    j50, j42 = load("v17j_jiggle_50.jsonl"), load("v17j_best_jiggle_42.jsonl")
    s50, s42 = load("v18_50.jsonl"), load("v18_best_42.jsonl")
    out = {"collisions": ab(v16b50, w_on, v16b42, w_b),
           "jiggle_vs_collisions": ab(w_on, j50, w_b, j42),
           "jiggle_vs_none": ab(v16b50, j50, v16b42, j42),
           "shallows": ab(v16b50, s50, v16b42, s42)}
    if w_off and v16b50:
        out["collisions"]["parity_identical"] = identical(v16b50, w_off)
    names = json.load(open(os.path.join(R, "vectors", "twohour_vectors.json")))
    out["twohour"] = {b: twohour(f"twohour_{b}.jsonl", names) for b in ("build_v11x", "build_v16")}
    json.dump(out, open(os.path.join(R, "v17_v18_ab.json"), "w"), indent=1)

    def show(tag, o):
        for part in ("bench50", "best42_test", "best42_all"):
            for nm, r in o.get(part, {}).items():
                mb, ma = r["mech_before"], r["mech_after"]
                dt = f"{r['wonder_dt'] / 60:+.1f} min on {r['wonder_n']}" if r["wonder_dt"] is not None else "-"
                print(f"{tag:22s} {part:11s} {nm:5s} W {r['W_before']:2d}->{r['W_after']:2d} (+{len(r['gained'])}/-{len(r['lost'])})  "
                      f"Wonder {dt:16s} dF {r['dF']:+.3f}±{r['se']:.3f}  crowd {mb['crowd']:.1f}->{ma['crowd']:.1f} "
                      f"stuck {mb['stuck']:.2f}->{ma['stuck']:.2f} jiggles {ma['jiggles']:.0f}  gained {r['gained']} lost {r['lost']}")
    for k in ("collisions", "jiggle_vs_collisions", "jiggle_vs_none", "shallows"):
        show(k, out[k])
    print("parity (collisions off == v16b):", out["collisions"].get("parity_identical"))
    for b, rows in out["twohour"].items():
        if rows:
            for r in rows:
                print(f"2h {b:10s} {r['vector']:20s} W60 {r['W60']:2d}  W120 {r['W120']:2d}  median {r['median_min_120']}  second hour {r['second_hour']}")


if __name__ == "__main__":
    main()
