"""Summarize transfer / micro benchmark JSON (C++ engine) into one JSON for the report."""
import glob
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))


def classes(games):
    out = {}
    for g in games:
        out.setdefault(g["class"], []).append(g)
    return out


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def censored_wonder_time(game, horizon):
    wonder = game.get("wonder")
    if game.get("status") == "failed" or wonder is None:
        return float(horizon)
    finish = float(wonder)
    if finish < 0 or finish > float(horizon):
        return float(horizon)
    return finish


def horizon_of(games, fallback=7200):
    ends = [float(game["end_time"]) for game in games if game.get("end_time") is not None]
    return max(ends) if ends else float(fallback)


def summarize_run(path):
    d = json.load(open(path))
    tr, te = d["train"], d["test"]
    horizon = horizon_of((te.get("best") or []) + (te.get("start") or []) + (tr.get("best") or []) + (tr.get("start") or []))
    row = {
        "file": os.path.basename(path),
        "method": d["method"],
        "coords": d["coords"],
        "budget": d["budget_candidates"],
        "wall_s": d["wall_s"],
        "curve": d["curve"],
        "train_start": mean([censored_wonder_time(g, horizon) for g in tr["start"]]),
        "train_best": mean([censored_wonder_time(g, horizon) for g in tr["best"]]),
        "test_start": mean([censored_wonder_time(g, horizon) for g in te["start"]]),
        "test_best": mean([censored_wonder_time(g, horizon) for g in te["best"]]),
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
            "start": mean([censored_wonder_time(g, horizon) for g in cs[c]]),
            "best": mean([censored_wonder_time(g, horizon) for g in cb[c]]),
            "better": sum(censored_wonder_time(b, horizon) + 1e-9 < censored_wonder_time(a, horizon) for a, b in zip(cs[c], cb[c])),
            "worse": sum(censored_wonder_time(b, horizon) > censored_wonder_time(a, horizon) + 1e-9 for a, b in zip(cs[c], cb[c])),
        }
    for a, b in zip(te["start"], te["best"]):
        row["test_games"].append({"map": a["map"], "seed": a["seed"], "class": a["class"],
                                  "start": censored_wonder_time(a, horizon), "best": censored_wonder_time(b, horizon),
                                  "start_wonder": a["wonder"], "best_wonder": b["wonder"],
                                  "start_age": a["age"], "best_age": b["age"]})
    tg = []
    for a, b in zip(tr["start"], tr["best"]):
        tg.append({"map": a["map"], "seed": a["seed"], "class": a["class"],
                   "start": censored_wonder_time(a, horizon), "best": censored_wonder_time(b, horizon),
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
        print(f"{k:22s} train {r['train_start']:.3f}->{r['train_best']:.3f}  test {r['test_start']:.3f}->{r['test_best']:.3f}  "
              f"wonders test {r['wonders_test_start']}->{r['wonders_test_best']}  wall {r['wall_s']:.0f}s")
        for c, v in sorted(r["test_by_class"].items()):
            print(f"     {c:6s} n={v['n']:2d} {v['start']:.3f}->{v['best']:.3f}  better {v['better']} worse {v['worse']}")


if __name__ == "__main__":
    main()
