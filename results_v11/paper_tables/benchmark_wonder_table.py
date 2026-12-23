#!/usr/bin/env python3
"""Table 2 of PAPER_TABLES.md in Wonder Race terms (22 Dec 2026), replacing the old fitness column.

v2 block: recomputed game by game from results_v11/rl_benchmark_v2/<algo>.json (the last evaluation in each file,
65 test games, 1-hour games; the 3,600 s horizon is confirmed by the old fitness values of finished games,
F = 2 - t / H). Ranked by the Wonder Race rule: Wonders finished, then censored median Wonder time (no Wonder = 3,600 s),
then censored mean, then the share of games reaching the Imperial Age.

Real-split block: the per-game files are not in the repository, so only the Wonder rate kept in
benchmark_results_fitness_era.csv can be shown (Wonders = rate x 48 games); no time can be given for it.
Writes benchmark_results.csv next to this file and prints the Markdown table.
"""
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import wonder_score as ws  # noqa: E402

H = 3600.0


def v2_rows():
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "results_v11", "rl_benchmark_v2", "*.json"))):
        d = json.load(open(path))
        if not d.get("evals"):
            continue  # transfer_reinforce: no games recorded
        games = d["evals"][-1]["games"]
        for g in games:  # the horizon check
            if g["wonder"] is not None and abs(g["wonder"] / (2 - g["fitness"]) - H) > 1e-3:
                raise SystemExit(f"{path}: game is not a {H:.0f} s game")
        s = ws.summary(games, H)
        rows.append({"benchmark": "v2 (65 test games, 128 episodes)", "algorithm": d["algo"], "wonders": s["wonders"],
                     "games": s["games"], "wonder_rate": s["wonder_rate"],
                     "censored_median_min": s["censored_median_s"] / 60, "censored_mean_s": s["censored_mean_s"],
                     "finished_mean_min": (s["wonder_time_mean_finished_s"] / 60) if s["wonders"] else None,
                     "imperial_rate": s["imperial_rate"]})
    rows.sort(key=lambda r: (-r["wonders"], r["censored_median_min"], r["censored_mean_s"], -r["imperial_rate"]))
    return rows


def real_rows():
    rows = []
    for r in csv.DictReader(open(os.path.join(HERE, "benchmark_results_fitness_era.csv"))):
        if not r["benchmark"].startswith("real split") or not r["games"] or int(r["games"]) == 0:
            continue
        n = int(r["games"])
        rate = float(r["wonder_rate"])
        rows.append({"benchmark": "real split (48 test games, 256 episodes)", "algorithm": r["algorithm"],
                     "wonders": round(rate * n), "games": n, "wonder_rate": rate, "censored_median_min": None,
                     "censored_mean_s": None, "finished_mean_min": None, "imperial_rate": None})
    rows.sort(key=lambda r: -r["wonders"])
    return rows


def fmt(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def main():
    rows = v2_rows() + real_rows()
    cols = list(rows[0])
    with open(os.path.join(HERE, "benchmark_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("| Benchmark | Algorithm | Wonders | Wonder rate | Mean Wonder time, finished games (min) | Censored mean (s) | Reached Imperial |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        bench = r["benchmark"].split(" (")[0]
        imp = "n/a" if r["imperial_rate"] is None else f"{100 * r['imperial_rate']:.1f}%"
        print(f"| {bench} | {r['algorithm']} | {r['wonders']}/{r['games']} | {100 * r['wonder_rate']:.1f}% | "
              f"{fmt(r['finished_mean_min'])} | {fmt(r['censored_mean_s'], 0)} | {imp} |")


if __name__ == "__main__":
    main()
