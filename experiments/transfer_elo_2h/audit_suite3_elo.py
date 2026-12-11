#!/usr/bin/env python3
"""Check the "solo time vs 1v1 Elo" figure against the committed Suite 3 summaries.

The figure (``experiments/redesigned_suite/scatter_solo_time_vs_1v1_elo.png`` on
branch ``wip/transfer-1v1-duel-and-handoff``) reports Pearson r = -0.677 and
Spearman rho = -0.568 over 18 algorithms. Its plotting script was never
committed. Suite 3 has no games between entrants: every trained policy played
the same fixed opponent (the Round 1 starting vector of the 24-algorithm
tournament), so any per-algorithm "Elo" can only be a transform of that
algorithm's match points against one opponent.

This script, given the committed JSON files, reports:

* the Spearman correlation between factorial solo median Wonder time and each
  algorithm's mean 1v1 match points (solo-trained and 1v1-trained versions
  averaged). Any rating that is a monotone function of those points has the
  same Spearman value;
* a logistic "performance rating" 1500 + 400*log10(p/(1-p)) recentred to a
  field mean of 1500, and how its Pearson r depends on the clamp needed for an
  algorithm with zero points.

Usage:
    python audit_suite3_elo.py SUITE3_TRANSFER_ANALYSIS.json FACTORIAL_32_ANOVA_FULL.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from transfer_scoring import common_entrant_correlation


def mean_points(analysis: dict) -> dict[str, float]:
    return {r["algo"]: (r["solo_to_1v1_win_pct"] + r["1v1_to_1v1_win_pct"]) / 200.0
            for r in analysis["by_algorithm"]}


def logistic_rating(points: dict[str, float], clamp: float) -> dict[str, float]:
    raw = {}
    for algo, p in points.items():
        q = min(1.0 - clamp, max(clamp, p))
        raw[algo] = 400.0 * math.log10(q / (1.0 - q))
    shift = 1500.0 - sum(raw.values()) / len(raw)
    return {a: round(v + shift, 1) for a, v in raw.items()}


def audit(analysis: dict, factorial: dict, clamps: tuple[float, ...]) -> dict:
    solo_minutes = {r["algo"]: r["med_min"] for r in factorial["by_algorithm"]}
    points = mean_points(analysis)
    return {
        "points_vs_solo_time": common_entrant_correlation(solo_minutes, points),
        "logistic_rating_by_clamp": {
            str(c): {**common_entrant_correlation(solo_minutes, logistic_rating(points, c)),
                     "ratings": logistic_rating(points, c)}
            for c in clamps
        },
        "algorithms_with_zero_points": sorted(a for a, p in points.items() if p == 0.0),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("suite3_analysis", type=Path)
    ap.add_argument("factorial", type=Path)
    ap.add_argument("--clamps", type=float, nargs="*", default=[0.001, 0.005, 0.01, 0.02, 0.05])
    args = ap.parse_args(argv)
    result = audit(json.loads(args.suite3_analysis.read_text()), json.loads(args.factorial.read_text()),
                   tuple(args.clamps))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
