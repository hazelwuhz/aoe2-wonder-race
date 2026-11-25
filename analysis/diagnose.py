"""Why a game does not finish the Wonder: one diagnosis per game from its 5-minute snapshots
(v5, 16 Nov 2026).

Input: dataset files written with --keep-snaps --snap-every 300 (playtasks or macroeval), at the
2-hour horizon. For each game the script finds the furthest stage reached (Dark, Feudal, Castle,
Imperial, Wonder placed, Wonder done), the time of each, and what blocked the next stage over
the last stretch of the game, using the rules below (first that applies):

  pop_capped        population at the cap for > 50% of the time since the last stage
  no_known_wood     no tree known (fog) while villagers sit idle
  idle_villagers    > 25% of villagers idle on average since the last stage
  starved_<res>     the next stage's cost in <res> is not in stock and that resource's income
                    over the last 10 minutes would take > 20 minutes to cover the gap
  few_villagers     fewer than 25 villagers at the end
  builders_short    Wonder placed but fewer than 10 builders on it on average
  slow_build        Wonder placed, builders present, but progress per minute too low to finish
  other             none of the above

Also reports whether the 2-hour horizon finished games the 1-hour horizon did not.
Usage: python3 analysis/diagnose.py FILE.jsonl [...] --out results_v5/diagnosis.json
"""
from __future__ import annotations

import argparse
import json

COST = {  # what the next stage needs (mechanics.json; Wonder 1000 wood / 1000 gold / 1000 stone)
    1: {"food": 500},
    2: {"food": 800, "gold": 200},
    3: {"food": 1000, "gold": 800},
    4: {"wood": 1000, "gold": 1000, "stone": 1000},
}
RES = ["food", "wood", "gold", "stone"]
STAGE = ["Dark", "Feudal", "Castle", "Imperial", "Wonder placed", "Wonder done"]


def stage_of(s):
    st = s["age"]
    if st == 3 and s.get("wonder", 0) > 0:
        st = 4
    return st


def diagnose(g):
    snaps = g["snaps"]
    if not snaps:
        return {"reason": "no_snapshots"}
    fin = g["wonder"] is not None and g["wonder"] >= 0
    stage_t = {}
    for s in snaps:
        st = stage_of(s)
        for k in range(1, st + 1):
            stage_t.setdefault(k, s["t"])
    last = snaps[-1]
    st = 5 if fin else stage_of(last)
    out = {"map": g["map"], "civ": g["civ"], "finished": fin, "wonder_time": g["wonder"] if fin else None,
           "stage": STAGE[st], "stage_times": {STAGE[k]: t for k, t in sorted(stage_t.items())},
           "villagers_end": last["villagers"], "idle_end": last.get("workers", [0] * 7)[5],
           "stock_end": [round(x) for x in last["stock"]], "gathered_end": [round(x) for x in last["gathered"]],
           "explored": round(last["explored"], 3), "known_left": [round(x) for x in last.get("known_left", [0] * 4)]}
    if fin:
        out["reason"] = "finished"
        return out
    since = stage_t.get(max(stage_t), 0) if stage_t else 0
    window = [s for s in snaps if s["t"] >= since] or snaps[-1:]
    first, end = window[0], window[-1]
    span = max(1.0, end["t"] - first["t"])
    capped = (end["pop_capped"] - first["pop_capped"]) / span
    idle_share = sum(s.get("workers", [0] * 7)[5] / max(1, s["villagers"]) for s in window) / len(window)
    tail = [s for s in snaps if s["t"] >= last["t"] - 600] or snaps[-1:]
    rate = {r: (tail[-1]["gathered"][i] - tail[0]["gathered"][i]) / max(1.0, tail[-1]["t"] - tail[0]["t"]) for i, r in enumerate(RES)}
    need = COST.get(min(st + 1, 4), {})
    # Net change in stock over the last 10 minutes: income minus what was spent (farms, houses,
    # villagers, market). A gap the stock is not closing is a starved resource even when it is
    # being gathered quickly.
    net = {r: (tail[-1]["stock"][i] - tail[0]["stock"][i]) / max(1.0, tail[-1]["t"] - tail[0]["t"]) for i, r in enumerate(RES)}
    starved = []
    for r, amt in need.items():
        gap = amt - last["stock"][RES.index(r)]
        if gap > 0 and (net[r] <= 1e-9 or gap / net[r] > 1200):
            starved.append(r)
    out["net_per_min_last10"] = {r: round(v * 60) for r, v in net.items()}
    out.update({"pop_capped_share": round(capped, 2), "idle_share": round(idle_share, 2),
                "income_per_min_last10": {r: round(v * 60) for r, v in rate.items()}, "next_needs": need})
    if st == 4:
        prog = [s.get("wonder", 0) for s in window]
        builders = sum(s.get("wonder_builders", 0) for s in window) / len(window)
        per_min = (prog[-1] - prog[0]) / span * 60
        out.update({"wonder_progress": round(prog[-1], 3), "wonder_builders_mean": round(builders, 1), "progress_per_min": round(per_min, 4)})
        out["reason"] = "builders_short" if builders < 10 else "slow_build"
        return out
    missing = missing_age_buildings(st, last["buildings"])
    out["missing_age_buildings"] = missing
    known = last.get("known_left", [1, 1, 1, 1])
    work = last.get("workers", [0] * 7)
    if capped > 0.5:
        out["reason"] = "pop_capped"
    elif known[1] <= 0 and idle_share > 0.1:
        out["reason"] = "no_known_wood"
    elif idle_share > 0.25:
        out["reason"] = "idle_villagers"
    elif starved:
        r = starved[0]
        i = RES.index(r)
        if rate[r] * 60 >= 20 and net[r] <= 1e-9:
            why = f"gathered {rate[r] * 60:.0f}/min, all spent"
        elif known[i] <= 0:
            why = "none known"
        elif work[i] == 0:
            why = "nobody on it"
        else:
            why = f"{work[i]} on it, too slow"
        out["reason"] = f"starved_{r} ({why})"
    elif missing:
        out["reason"] = "age_buildings_missing (" + ", ".join(missing) + ")"
    elif last["villagers"] < 25:
        out["reason"] = "few_villagers"
    else:
        out["reason"] = "other"
    return out


_REQ = None


def missing_age_buildings(stage, blds):
    """Buildings the next age still needs (mechanics.json age_requirements), or [] if met."""
    global _REQ
    if _REQ is None:
        import os
        here = os.path.dirname(os.path.abspath(__file__))
        _REQ = json.load(open(os.path.join(here, "..", "..", "aoe2_revised", "data", "mechanics.json")))["age_requirements"]
    nxt = {0: "feudal_age", 1: "castle_age", 2: "imperial_age"}.get(stage)
    if not nxt:
        return []
    req = _REQ[nxt]
    have = {k for k, n in blds.items() if n > 0}
    two = req.get("any_two_of", [])
    if sum(1 for b in two if b in have) >= 2:
        return []
    if any(b in have for b in req.get("or_any_of", [])):
        return []
    return ["2 of " + "/".join(two)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    report = {}
    for f in a.files:
        rows = [json.loads(l) for l in open(f) if l.strip()]
        res = [diagnose(g) for g in rows]
        report[f] = res
        print(f"== {f}")
        for r in res:
            wt = f"Wonder {r['wonder_time']:.0f}s" if r.get("finished") else r["stage"]
            print(f"  {r['map']:16s} {wt:18s} {r['reason']:22s} vil {r['villagers_end']:3d} idle {r['idle_end']:3d} stock {r['stock_end']} "
                  f"income/min {r.get('income_per_min_last10', '')}")
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
