"""Objectives per method on held-out test maps, C++ engine (15 Nov 2026). Writes results_v4/report.json.

Methods: the start vector, every parameter search (transfer runs), and the macro-action
algorithms (macroeval). All numbers are on TEST tasks only. Objectives:
  wonder_rate      share of test games that completed a Wonder (the main objective)
  wonder_time      mean completion time over games that finished (s)
  norm_score       mean over test maps of best_known_time / time (0 if unfinished); equal weight per map
  feudal/castle/imperial: reach rate and mean time over games that reached it
  J_age            mean over the three ages of (H - t)/H, 0 for an age not reached (age-time utility)
  gathered         total food+wood+gold+stone gathered
  game_score       in-game score rules (score.py wiki_score): 0.1 x held + 0.2 x cost of villagers and
                   finished buildings + 0.2 x cost of researched techs + 1000 x explored fraction
  fitness          graded search fitness (finished Wonder 1 + (H - t)/H; otherwise progress < 1)
  apm / eapm       agent commands per game minute, attempted / accepted
  paired_delta     mean fitness change vs the start vector on the same test task
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results_v4")
MECH = json.load(open(os.path.join(HERE, "..", "..", "aoe2_revised", "data", "mechanics.json")))


def cost_sum(c):
    return sum(float(v) for v in (c or {}).values() if isinstance(v, (int, float)))


def game_score(final):
    if not final:
        return None
    held = sum(final["stock"])
    vill = cost_sum(MECH["villager"]["cost"]) * final["villagers"]
    blds = 0.0
    for k, n in final["buildings"].items():
        if k in ("wonder", "castle"):
            continue
        spec = MECH["buildings"].get(k, {})
        blds += cost_sum(spec.get("cost")) * n
    tech = sum(cost_sum(MECH.get("research", {}).get(t, {}).get("cost")) for t in final["techs"])
    return 0.1 * held + 0.2 * (vill + blds) + 0.2 * tech + 1000.0 * final["explored"]


def load_lines(path):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def key(g):
    return (g["map"], g["seed"], g.get("civ"))


def objectives(games, H=3600.0):
    n = len(games)
    if not n:
        return None
    fin = [g for g in games if g.get("wonder") not in (None, -1) and g["wonder"] >= 0]
    o = {"n": n, "wonder_rate": len(fin) / n, "wonder_time": st.mean(g["wonder"] for g in fin) if fin else None,
         "fitness": st.mean(g["fitness"] for g in games)}
    js = []
    for age in ("feudal", "castle", "imperial"):
        r = [g[age] for g in games if g.get(age) is not None and g[age] >= 0]
        o[age + "_rate"] = len(r) / n
        o[age + "_time"] = st.mean(r) if r else None
    for g in games:
        js.append(sum(((H - g[a]) / H) if g.get(a) is not None and g[a] >= 0 else 0.0 for a in ("feudal", "castle", "imperial")) / 3)
    o["J_age"] = st.mean(js)
    o["gathered"] = st.mean(sum(g["gathered"]) for g in games if g.get("gathered"))
    sc = [g["game_score"] for g in games if g.get("game_score") is not None]
    o["game_score"] = st.mean(sc) if sc else None
    mins = [g["end_time"] / 60 for g in games if g.get("end_time")]
    calls = [sum(v[0] for v in g.get("commands", {}).values()) for g in games if g.get("end_time")]
    oks = [sum(v[1] for v in g.get("commands", {}).values()) for g in games if g.get("end_time")]
    if mins and sum(mins) > 0:
        o["apm"] = sum(calls) / sum(mins)
        o["eapm"] = sum(oks) / sum(mins)
    return o


def main():
    methods = {}
    # start vector per split
    for p in glob.glob(os.path.join(R, "start_rand_*.json")):
        split = "rand:" + os.path.basename(p)[len("start_rand_"):-5]
        lines = {key(l): l for l in load_lines(os.path.join(R, "datasets", f"start_rand_{split[5:]}.jsonl"))}
        games = []
        for g in json.load(open(p))["games"]:
            l = lines.get(key(g))
            g = dict(g)
            g["game_score"] = game_score(l["final"]) if l else None
            games.append(g)
        methods[f"start vector [{split}]"] = {"split": split, "kind": "start", "games_all": games}
    # parameter searches
    for p in sorted(glob.glob(os.path.join(R, "rand_*_*_*_*.json"))):
        name = os.path.basename(p)[:-5]
        try:
            d = json.load(open(p))
        except json.JSONDecodeError:
            continue
        split = "rand:" + name.split("_")[1]
        lines = load_lines(os.path.join(R, "datasets", name + ".jsonl"))
        bv = d["best_vector"]
        by = {}
        for l in lines:
            if all(abs(a - b) < 1e-6 for a, b in zip(l["vector"], bv)):
                by[key(l)] = l
        games = []
        for g in d["test"]["best"]:
            l = by.get(key(g))
            g = dict(g)
            g["game_score"] = game_score(l["final"]) if l else None
            games.append(g)
        civ = defaultdict(list)
        for g in d.get("civ_eval", {}).get("best", []):
            civ[g["civ"]].append(g)
        methods[name] = {"split": split, "kind": "search", "method": d["method"], "coords": d["coords"], "agg": d.get("agg"),
                         "budget": d["budget_candidates"], "wall_s": d["wall_s"], "curve": d["curve"], "games": games,
                         "train_start": st.mean(g["fitness"] for g in d["train"]["start"]),
                         "train_best": st.mean(g["fitness"] for g in d["train"]["best"]),
                         "civ": {c: objectives(v) for c, v in civ.items()}, "best_vector": bv}
    # macro algorithms
    for p in glob.glob(os.path.join(R, "macro*_rand_*.json")):
        try:
            d = json.load(open(p))
        except json.JSONDecodeError:
            continue
        tag = os.path.basename(p)[:-5]
        lines = load_lines(os.path.join(R, "datasets", tag + ".jsonl"))
        for algo, v in d["algos"].items():
            lab = algo + ("+micro" if d.get("micro") else "")
            by = {key(l): l for l in lines if l.get("algo") == lab}
            games = []
            for g in v["games"]:
                l = by.get(key(g))
                g = dict(g)
                g["game_score"] = game_score(l["final"]) if l else None
                games.append(g)
            methods[f"{lab} [{d['split']}]"] = {"split": d["split"], "kind": "macro", "games": games, "wall_s": v["wall_s"],
                                                "ac_curve": d.get("ac_curve"), "micro": d.get("micro")}
    # restrict each start vector to the test tasks of its split, and record keys for pairing
    test_keys = {}
    for m in methods.values():
        if m["kind"] == "search":
            test_keys.setdefault(m["split"], [key(g) for g in m["games"]])
    for name, m in methods.items():
        if m["kind"] == "start":
            ks = set(test_keys.get(m["split"], []))
            m["games"] = [g for g in m.pop("games_all") if key(g) in ks] if ks else m.pop("games_all")
    start_by = {m["split"]: {key(g): g for g in m["games"]} for m in methods.values() if m["kind"] == "start"}
    best = {}
    for m in methods.values():
        for g in m["games"]:
            if g.get("wonder") is not None and g["wonder"] >= 0:
                k = (g["map"], g["seed"])
                best[k] = min(best.get(k, 1e9), g["wonder"])
    report = {"methods": {}}
    for name, m in methods.items():
        o = objectives(m["games"])
        if o is None:
            continue
        ns = [best[(g["map"], g["seed"])] / g["wonder"] if g.get("wonder") is not None and g["wonder"] >= 0 else 0.0 for g in m["games"]]
        o["norm_score"] = st.mean(ns)
        base = start_by.get(m["split"], {})
        d = [g["fitness"] - base[key(g)]["fitness"] for g in m["games"] if key(g) in base]
        o["paired_delta"] = st.mean(d) if d else None
        o["paired_better"] = sum(x > 1e-9 for x in d)
        o["paired_worse"] = sum(x < -1e-9 for x in d)
        byc = defaultdict(list)
        for g in m["games"]:
            byc[g["class"]].append(g)
        o["by_class"] = {c: objectives(v) for c, v in byc.items()}
        entry = {k: v for k, v in m.items() if k not in ("games",)}
        entry["objectives"] = o
        entry["games"] = [{k: g.get(k) for k in ("map", "seed", "class", "civ", "fitness", "wonder", "feudal", "castle", "imperial", "age", "gathered", "game_score")}
                          for g in m["games"]]
        if m["kind"] == "search":
            civ_w = [v["wonder_time"] for v in m["civ"].values() if v and v["wonder_time"]]
            entry["civ_wonder_sd"] = st.pstdev(civ_w) if len(civ_w) > 1 else None
            entry["civ_wonder_range"] = (max(civ_w) - min(civ_w)) if civ_w else None
        report["methods"][name] = entry
    json.dump(report, open(os.path.join(R, "report.json"), "w"), indent=1)
    f = lambda x, d=3: "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))
    print(f"{'method':38s} {'n':>3s} {'W%':>5s} {'Wt':>6s} {'norm':>5s} {'fit':>5s} {'J':>5s} {'Fe%':>4s} {'Ca%':>4s} {'Im%':>4s} {'gath':>6s} {'score':>6s} {'apm':>5s} {'eapm':>5s} {'delta':>6s}")
    for name, e in sorted(report["methods"].items()):
        o = e["objectives"]
        print(f"{name:38s} {o['n']:3d} {100*o['wonder_rate']:5.0f} {f(o['wonder_time'],0):>6s} {f(o['norm_score'])} {f(o['fitness'])} {f(o['J_age'])} "
              f"{100*o['feudal_rate']:4.0f} {100*o['castle_rate']:4.0f} {100*o['imperial_rate']:4.0f} {f(o['gathered'],0):>6s} {f(o['game_score'],0):>6s} "
              f"{f(o.get('apm'),0):>5s} {f(o.get('eapm'),0):>5s} {f(o['paired_delta']):>6s}")


if __name__ == "__main__":
    main()
