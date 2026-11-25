"""Command (action) breakdown and APM per method, C++ engine (15 Nov 2026). Writes results_v4/commands_report.json.

A command is a call the agent makes into the engine: assign a villager to a node, place or help
build a building, queue a unit or technology, a market click, move sheep, send the scout, board or
unload a ship, retreat or attack. The engine's own automatic re-tasking (a villager walking back to
its node after a drop-off, or to the next tree when one is cut down) is not counted.
Each command is logged as {calls, accepted}:
  APM  = calls per game minute (every attempt, including ones the engine rejected)
  eAPM = accepted calls per game minute (the engine carried it out)
Games: each method's evaluated policy on the held-out test maps of split rand:1.
"""
from __future__ import annotations

import collections
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results_v4")


def category(key: str) -> str:
    head = key.split(":")[0]
    tail = key.split(":")[1] if ":" in key else ""
    if head == "gather":
        t = tail.replace("nearest_", "")
        return {"wood": "gather wood", "gold": "gather gold", "stone": "gather stone", "farm": "gather farm",
                "fish": "gather fish", "deep_fish": "gather fish"}.get(t, "gather hunt/berries")
    return {"build": "build", "build_assist": "help build", "train": "train unit", "research": "research",
            "market": "market", "sheep": "herd sheep", "scout": "scout", "unit_move": "scout/hunt move",
            "transport": "ship board/unload", "retreat": "flee/fight", "attack": "flee/fight", "garrison": "flee/fight",
            "ungarrison": "flee/fight", "delete_building": "build"}.get(head, "other")


def games_by_method():
    out = {}
    for p in glob.glob(os.path.join(R, "start_rand_1.json")):
        out["start vector"] = json.load(open(p))["games"]
    for p in sorted(glob.glob(os.path.join(R, "rand_1_*_*_*.json"))):
        try:
            d = json.load(open(p))
        except json.JSONDecodeError:
            continue
        name = os.path.basename(p)[:-5].replace("rand_1_", "").replace("_mean", "")
        out[name] = d["test"]["best"]
    for p in glob.glob(os.path.join(R, "macro*_rand_1.json")):
        try:
            d = json.load(open(p))
        except json.JSONDecodeError:
            continue
        for algo, v in d["algos"].items():
            out[algo + ("+micro" if d.get("micro") else "") + " (macro)"] = v["games"]
    # keep the start vector on the same test tasks as the searches
    keys = None
    for k, g in out.items():
        if k != "start vector" and "(macro)" not in k:
            keys = {(x["map"], x["seed"], x.get("civ")) for x in g}
            break
    if keys and "start vector" in out:
        out["start vector"] = [x for x in out["start vector"] if (x["map"], x["seed"], x.get("civ")) in keys]
    return out


def main():
    report = {}
    for name, games in games_by_method().items():
        minutes = sum(g["end_time"] for g in games if g.get("end_time")) / 60.0
        if minutes <= 0:
            continue
        calls, ok = collections.Counter(), collections.Counter()
        cat_c, cat_o = collections.Counter(), collections.Counter()
        for g in games:
            for k, (c, a) in g.get("commands", {}).items():
                calls[k] += c
                ok[k] += a
                cat_c[category(k)] += c
                cat_o[category(k)] += a
        tc, to = sum(calls.values()), sum(ok.values())
        report[name] = {
            "games": len(games), "game_minutes": minutes, "apm": tc / minutes, "eapm": to / minutes,
            "accept_rate": to / tc if tc else None,
            "by_category": {c: {"apm": cat_c[c] / minutes, "eapm": cat_o[c] / minutes, "share_of_calls": cat_c[c] / tc,
                                "share_of_accepted": (cat_o[c] / to) if to else 0} for c in cat_c},
            "top": [{"command": k, "apm": v / minutes, "eapm": ok[k] / minutes, "accept": ok[k] / v} for k, v in calls.most_common(15)],
        }
        print(f"{name:34s} games {len(games):3d}  APM {tc / minutes:7.1f}  eAPM {to / minutes:6.1f}  accepted {100 * to / max(tc, 1):4.1f}%")
    json.dump(report, open(os.path.join(R, "commands_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
