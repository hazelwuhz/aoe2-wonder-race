#!/usr/bin/env python3
"""Rebuild the "solo Wonder time vs. multiplayer rating" scatterplots from
committed result JSONs, and print the correlation statistics.

This script was written on 2026-12-11 to replace the plotting scripts that
produced the committed figures, which were never committed. It reads only
committed summary files; it does not rerun any games.

x axis (both figures): each algorithm's median 2-hour Wonder completion time
in minutes from the 32-algorithm full factorial (30 maps x 10 civilizations,
seed-0 maps; field `by_algorithm[].med_min`), solved games only.
FACTORIAL_32_ANOVA_FULL.json and FACTORIAL_32_ANOVA_28CLEAN.json carry the
same medians for every algorithm, so the choice between them does not change
the x values.

Subcommands
-----------
ffa8   y = Glicko-1 rating from an 8-player free-for-all file (default:
       overnight_variance_reduction/FFA8_FINAL_360_GLICKO.json, 346 valid of
       360 scheduled matches; field `standings[].glicko`). All 32 algorithms.
       The title's match counts are read from the chosen file's
       `valid_matches` and `total_matches` fields.

ratings
       y = ratings from a JSON file you supply, mapping algorithm key to
       rating, e.g. {"ps_cem": 1792.0, ...}. Use this for the 1v1 Elo figure
       once the per-algorithm 1v1 Elo values (or the raw 1v1 match file they
       were computed from) are committed. No committed file holds those
       values today: SUITE3_TRANSFER_ANALYSIS.json has win rates and medians
       per algorithm but no Elo.

Correlations: Pearson r and Spearman rho, two-sided p-values from scipy when
it is installed. Matplotlib is needed only to draw the figure; pass
--no-plot to print the statistics without it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FACTORIAL_FULL = HERE / "suite1_factorial_30x10x24" / "FACTORIAL_32_ANOVA_FULL.json"
FFA8_360 = HERE / "overnight_variance_reduction" / "FFA8_FINAL_360_GLICKO.json"


def load_solo_medians(path: Path) -> dict[str, dict]:
    rows = json.loads(path.read_text())["by_algorithm"]
    return {r["algo"]: r for r in rows}


def load_ffa8(path: Path) -> dict[str, float]:
    return {r["algo"]: float(r["glicko"]) for r in json.loads(path.read_text())["standings"]}


def ffa8_match_counts(path: Path) -> dict:
    """Scheduled and valid match counts as recorded in a free-for-all file.

    Older files record only `valid_matches`; the scheduled count is then None.
    """
    d = json.loads(path.read_text())
    return {"total_matches": d.get("total_matches"), "valid_matches": d.get("valid_matches")}


def ffa8_caption(counts: dict) -> str:
    total, valid = counts.get("total_matches"), counts.get("valid_matches")
    if total is not None and valid is not None:
        return f"{valid} valid of {total} scheduled matches"
    if valid is not None:
        return f"{valid} valid matches; scheduled count not recorded"
    if total is not None:
        return f"{total} scheduled matches; valid count not recorded"
    return "match counts not recorded"


def _ranks(a: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), as used by Spearman's rho."""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def correlations(x: np.ndarray, y: np.ndarray) -> dict:
    r = float(np.corrcoef(x, y)[0, 1])
    rho = float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])
    out = {"n": int(len(x)), "pearson_r": r, "spearman_rho": rho,
           "pearson_p": None, "spearman_p": None}
    try:
        from scipy import stats
        out["pearson_p"] = float(stats.pearsonr(x, y)[1])
        out["spearman_p"] = float(stats.spearmanr(x, y)[1])
    except ImportError:
        pass
    return out


def pair_up(solo: dict[str, dict], ratings: dict[str, float]):
    missing_solo = sorted(set(ratings) - set(solo))
    if missing_solo:
        raise SystemExit(f"rated algorithms with no factorial median: {missing_solo}")
    keys = sorted(ratings)
    x = np.array([solo[k]["med_min"] for k in keys], dtype=float)
    y = np.array([ratings[k] for k in keys], dtype=float)
    return keys, x, y


def plot(keys, x, y, solo, stats, title, ylabel, out: Path, labels=None) -> None:
    labels = labels or {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 8))
    families: dict[str, str] = {}
    for k, xi, yi in zip(keys, x, y):
        fam, col = solo[k].get("family", "?"), solo[k].get("color", "#666666")
        ax.scatter(xi, yi, s=110, color=col, edgecolor="black", linewidth=0.8, zorder=3,
                   label=fam if fam not in families else None)
        families[fam] = col
        ax.annotate(labels.get(k) or solo[k].get("name", k), (xi, yi), xytext=(6, 4), textcoords="offset points",
                    fontsize=8)
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min() - 2, x.max() + 2, 50)
    ax.plot(xs, slope * xs + intercept, "--", color="#555555", zorder=2)
    fmt_p = lambda p: "n/a (scipy missing)" if p is None else f"{p:.2e}"
    ax.text(0.98, 0.98,
            f"Pearson r = {stats['pearson_r']:.3f} (p = {fmt_p(stats['pearson_p'])})\n"
            f"Spearman rho = {stats['spearman_rho']:.3f} (p = {fmt_p(stats['spearman_p'])})\n"
            f"Algorithms plotted: n = {stats['n']}",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))
    ax.set_xlabel("Solo median 2-hour Wonder time, minutes (32-algorithm factorial, 30 maps x 10 civs; lower is faster)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--factorial", type=Path, default=FACTORIAL_FULL)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--json-out", type=Path, help="write the statistics and paired values as JSON")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("ffa8")
    f.add_argument("--ffa8", type=Path, default=FFA8_360)
    r = sub.add_parser("ratings")
    r.add_argument("ratings_json", type=Path)
    r.add_argument("--ylabel", default="1-versus-1 Elo rating")
    r.add_argument("--title", default="Solo Wonder time vs. 1-versus-1 Elo")
    args = ap.parse_args(argv)

    solo = load_solo_medians(args.factorial)
    labels: dict[str, str] = {}
    match_counts: dict | None = None
    if args.cmd == "ffa8":
        ratings = load_ffa8(args.ffa8)
        labels = {r["algo"]: r.get("label", r["algo"]) for r in json.loads(args.ffa8.read_text())["standings"]}
        match_counts = ffa8_match_counts(args.ffa8)
        title = f"Solo Wonder time vs. 8-player FFA Glicko-1 rating ({ffa8_caption(match_counts)})"
        ylabel = "8-player FFA Glicko-1 rating"
        if args.ffa8.resolve() == FFA8_360.resolve():
            default_out = HERE / "rebuilt_scatter_solo_time_vs_ffa8_glicko_360.png"
        else:
            default_out = HERE / f"rebuilt_scatter_solo_time_vs_{args.ffa8.stem.lower()}.png"
    else:
        ratings = {k: float(v) for k, v in json.loads(args.ratings_json.read_text()).items()}
        title, ylabel = args.title, args.ylabel
        default_out = HERE / "rebuilt_scatter_solo_time_vs_ratings.png"

    keys, x, y = pair_up(solo, ratings)
    stats = correlations(x, y)
    print(json.dumps(stats, indent=2))
    if args.json_out:
        args.json_out.write_text(json.dumps({
            "sources": {"factorial": str(args.factorial.relative_to(HERE) if args.factorial.is_relative_to(HERE) else args.factorial),
                        "ratings": str(args.ffa8.name if args.cmd == "ffa8" else args.ratings_json)},
            "stats": stats,
            "ffa8_match_counts": match_counts,
            "points": [{"algo": k, "solo_med_min": float(a), "rating": float(b)} for k, a, b in zip(keys, x, y)],
        }, indent=2) + "\n")
    if not args.no_plot:
        plot(keys, x, y, solo, stats, title, ylabel, args.out or default_out, labels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
