"""Summarize transfer / micro benchmark JSON (C++ engine) into one JSON for the report.

Since 22 Dec 2026 the numbers are censored median Wonder times in seconds (a game with no Wonder counts at the
horizon; lower is better) and Wonders finished, not the old fitness score.
"""
import glob
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "analysis"))
import wonder_score as ws  # noqa: E402


def classes(games):
    out = {}
    for g in games:
        out.setdefault(g["class"], []).append(g)
    return out


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def summarize_run(path):
    d = json.load(open(path))
    tr, te = d["train"], d["test"]
    H = float(d.get("horizon", 3600))
    med = lambda games: ws.summary(games, H)["censored_median_s"] if games else None  # noqa: E731
    T = lambda g: ws.censored_time(g, H)  # noqa: E731
    row = {
        "file": os.path.basename(path),
        "method": d["method"],
        "coords": d["coords"],
        "budget": d["budget_candidates"],
        "wall_s": d["wall_s"],
        "curve": d["curve"],
        "horizon": H,
        "train_start": med(tr["start"]),
        "train_best": med(tr["best"]),
        "test_start": med(te["start"]),
        "test_best": med(te["best"]),
        "test_by_class": {},
        "test_games": [],
        "wonders_test_start": sum(g["wonder"] is not None for g in te["start"]),
        "wonders_test_best": sum(g["wonder"] is not None for g in te["best"]),
        "wonders_train_start": sum(g["wonder"] is not None for g in tr["start"]),
        "wonders_train_best": sum(g["wonder"] is not None for g in tr["best"]),
    }
    cs, cb = classes(te["start"]), classes(te["best"])
    for c in cs:
        row["test_by_class"][c] = {
            "n": len(cs[c]),
            "start": med(cs[c]),
            "best": med(cb[c]),
            "better": sum(T(b) < T(a) - 1e-9 for a, b in zip(cs[c], cb[c])),
            "worse": sum(T(b) > T(a) + 1e-9 for a, b in zip(cs[c], cb[c])),
        }
    for a, b in zip(te["start"], te["best"]):
        row["test_games"].append({"map": a["map"], "seed": a["seed"], "class": a["class"],
                                  "start": T(a), "best": T(b),
                                  "start_wonder": a["wonder"], "best_wonder": b["wonder"],
                                  "start_age": a["age"], "best_age": b["age"]})
    tg = []
    for a, b in zip(tr["start"], tr["best"]):
        tg.append({"map": a["map"], "seed": a["seed"], "class": a["class"], "start": T(a), "best": T(b),
                   "start_wonder": a["wonder"], "best_wonder": b["wonder"]})
    row["train_games"] = tg
    row["best_vector"] = d["best_vector"]
    return row


def main():
    runs = {}
    for p in sorted(glob.glob(os.path.join(HERE, "*_*_*.json"))):
        name = os.path.basename(p)[:-5]
        parts = name.split("_")
        if len(parts) != 3 or parts[0] not in ("A", "B"):
            continue
        r = summarize_run(p)
        r["split"] = parts[0]
        runs[name] = r
    out = {"runs": runs}
    for extra in ("start_vector_original", "start_vector_basepack"):
        p = os.path.join(HERE, extra + ".json")
        if os.path.exists(p):
            out[extra] = json.load(open(p))["games"]
    civ = {}
    for p in glob.glob(os.path.join(HERE, "civ_*.json")):
        c = os.path.basename(p)[4:-5]
        gs = json.load(open(p))["games"]
        civ[c] = {"wonder": [g["wonder"] for g in gs], "feudal": [g["feudal"] for g in gs], "castle": [g["castle"] for g in gs],
                  "imperial": [g["imperial"] for g in gs]}
    out["civ"] = civ
    json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
    for k, r in runs.items():
        print(f"{k:22s} median Wonder s: train {r['train_start']:.0f}->{r['train_best']:.0f}  test {r['test_start']:.0f}->{r['test_best']:.0f}  "
              f"wonders test {r['wonders_test_start']}->{r['wonders_test_best']}  wall {r['wall_s']:.0f}s")
        for c, v in sorted(r["test_by_class"].items()):
            print(f"     {c:6s} n={v['n']:2d} {v['start']:.0f}s->{v['best']:.0f}s  better {v['better']} worse {v['worse']}")


if __name__ == "__main__":
    main()
