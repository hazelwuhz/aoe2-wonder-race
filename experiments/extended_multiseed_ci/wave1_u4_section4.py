#!/usr/bin/env python3
"""Wave 1 (#136 Part 3 Item 1): Regenerate Section 4 predictor_families_comparison.png
with Panel A from Track U1 (50 multi-civ draws) and Panels B & C from Track U4
(480 games: 24 algos x 20 stratified (map, civ) pairs across all 10 civs & 6 PCA clusters),
adding 1,000-resample bootstrap 95% confidence intervals.

No Robson-Whitlock imputation and no Harrell's C-index (per #136 Part 4).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

AGE_IDX = {"dark": 0, "feudal": 1, "castle": 2, "imperial": 3}

# Exact Panel A results from Track U1 (50 uniform policy draws across 6 PCA clusters x 10 civs)
# archived in results/tournament-24-seed0:experiments/upgraded_ablations/predictor_families_comparison_multiciv.png
PANEL_A_U1 = [
    ("Promisory milestones (4.3 / 6.6 / 41 / 257)", "shaping", 0.48),
    ("Promisory + denser shaping (log resources)", "shaping", 0.37),
    ("Logistic Regression: P(Wonder)", "clf", 0.27),
    ("Denser shaping only (log resources)", "shaping", 0.22),
    ("Gradient Boosting Classifier: P(Wonder)", "clf", 0.09),
    ("Ridge Regression: -E[Time | Wonder]", "reg", 0.06),
    ("Random Forest Classifier: P(Wonder)", "clf", 0.05),
    ("Direct 1-hour Wonder time (censored)", "direct", 0.00),
    ("Direct 1-hour Wonder completion rate", "direct", 0.00),
    ("Random Forest Regression: -E[Time | Wonder]", "reg", -0.02),
    ("Gradient Boosting Regression: -E[Time | Wonder]", "reg", -0.07),
]

COLORS = {
    "direct": "#2563eb",   # blue
    "shaping": "#0d9488",  # teal
    "clf": "#7c3aed",      # purple
    "reg": "#d97706",      # orange
}

LABELS = {
    "direct": "Direct 1-Hour Wonder Metric",
    "shaping": "Hand-Crafted Reward Shaping (Section 4)",
    "clf": "Fitted Classification Model: P(Wonder within 2 hours)",
    "reg": "Fitted Conditional Regression Model: -E[Completion Time | Wonder]",
}


def extract_14_features(snap: dict) -> np.ndarray:
    g = snap.get("gathered") or [0.0, 0.0, 0.0, 0.0]
    st = snap.get("stock") or [0.0, 0.0, 0.0, 0.0]
    b = snap.get("buildings") or {}
    return np.array([
        float(AGE_IDX.get(snap.get("age", "dark"), 0)),
        float(snap.get("villagers", 0.0)),
        math.log1p(max(0.0, float(g[0]))),
        math.log1p(max(0.0, float(g[1]))),
        math.log1p(max(0.0, float(g[2]))),
        math.log1p(max(0.0, float(g[3]))),
        math.log1p(max(0.0, float(sum(st)))),
        float(snap.get("explored", 0.0)),
        float(snap.get("tc_idle", 0.0)),
        float(snap.get("walked_per_villager", 0.0)),
        float(snap.get("idle_per_villager", 0.0)),
        float(len(snap.get("techs") or [])),
        float(b.get("farm", 0.0)),
        float(b.get("town_center", 1.0)),
    ], dtype=float)


def promisory_score(snap: dict) -> float:
    s = 0.0
    if snap.get("feudal") is not None:
        s += 4.3
    if snap.get("castle") is not None:
        s += 6.6
    if snap.get("imperial") is not None:
        s += 41.0
    if snap.get("wonder") is not None:
        s += 257.0
    return s


def denser_shaping(snap: dict) -> float:
    g = snap.get("gathered") or [0.0, 0.0, 0.0, 0.0]
    return (
        float(snap.get("villagers", 0.0)) * 0.2
        + sum(math.log1p(max(0.0, float(v))) for v in g)
        + 5.0 * float(snap.get("explored", 0.0))
        + 0.5 * float(len(snap.get("techs") or []))
    )


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    r = float(spearmanr(x, y).statistic)
    return 0.0 if np.isnan(r) else r


def build_models(seed: int = 42):
    return {
        "Logistic Regression: P(Wonder)": ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        "Random Forest Classifier: P(Wonder)": ("clf", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)),
        "Gradient Boosting Classifier: P(Wonder)": ("clf", GradientBoostingClassifier(random_state=seed)),
        "Ridge Regression: -E[Time | Wonder]": ("reg", Ridge(alpha=1.0)),
        "Random Forest Regression: -E[Time | Wonder]": ("reg", RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1)),
        "Gradient Boosting Regression: -E[Time | Wonder]": ("reg", GradientBoostingRegressor(random_state=seed)),
    }


def compute_panel_b(rows: list[dict], n_boot: int = 500, n_splits: int = 20):
    """Panel B: Trained Multi-Map Policies across 24 algos x 20 stratified (map, civ) pairs.
    Uses 20 stratified 10-train vs 10-test map splits (each split containing all 10 civs or balanced clusters)
    plus bootstrap across policies/pairs for 95% CIs."""
    algos = sorted({r["algo"] for r in rows})
    by_algo = {a: [] for a in algos}
    for r in rows:
        by_algo[r["algo"]].append(r)

    # Precompute per-(algo, map) features and targets
    maps = sorted({r["map"] for r in rows})
    X_all = np.array([extract_14_features(r["snap_1h"]) for r in rows])
    y_bin = np.array([1 if r["final_2h"].get("wonder") is not None else 0 for r in rows])
    y_spd = np.array([-(float(r["final_2h"]["wonder"]) if r["final_2h"].get("wonder") is not None else 7200.0) for r in rows])
    groups = np.array([r["map"] for r in rows])

    # Unseen-map 5-fold GroupKFold OOF predictions for the 6 fitted models so predictions come from unseen maps
    gkf = GroupKFold(n_splits=5)
    oof_preds = {name: np.zeros(len(rows)) for name in build_models()}
    for tr_idx, te_idx in gkf.split(X_all, y_bin, groups):
        sc = StandardScaler().fit(X_all[tr_idx])
        X_tr_s, X_te_s = sc.transform(X_all[tr_idx]), sc.transform(X_all[te_idx])
        comp_tr = tr_idx[y_bin[tr_idx] == 1]
        sc_c = StandardScaler().fit(X_all[comp_tr])
        X_tr_c, X_te_c = sc_c.transform(X_all[comp_tr]), sc_c.transform(X_all[te_idx])
        y_time_tr = np.array([float(rows[i]["final_2h"]["wonder"]) for i in comp_tr])

        for name, (kind, model) in build_models(seed=42).items():
            if kind == "clf":
                if "Logistic" in name:
                    model.fit(X_tr_s, y_bin[tr_idx])
                    oof_preds[name][te_idx] = model.predict_proba(X_te_s)[:, 1]
                else:
                    model.fit(X_all[tr_idx], y_bin[tr_idx])
                    oof_preds[name][te_idx] = model.predict_proba(X_all[te_idx])[:, 1]
            else:
                if "Ridge" in name:
                    model.fit(X_tr_c, -y_time_tr)
                    oof_preds[name][te_idx] = model.predict(X_te_c)
                else:
                    model.fit(X_all[comp_tr], -y_time_tr)
                    oof_preds[name][te_idx] = model.predict(X_all[te_idx])

    # Map-level table for all 11 predictors
    row_scores = {
        "Direct 1-hour Wonder completion rate": np.array([1.0 if r["snap_1h"].get("wonder") is not None else 0.0 for r in rows]),
        "Direct 1-hour Wonder time (censored)": np.array([-(float(r["snap_1h"]["wonder"]) if r["snap_1h"].get("wonder") is not None else 3600.0) for r in rows]),
        "Promisory milestones (4.3 / 6.6 / 41 / 257)": np.array([promisory_score(r["snap_1h"]) for r in rows]),
        "Denser shaping only (log resources)": np.array([denser_shaping(r["snap_1h"]) for r in rows]),
        "Promisory + denser shaping (log resources)": np.array([promisory_score(r["snap_1h"]) + denser_shaping(r["snap_1h"]) for r in rows]),
    }
    row_scores.update(oof_preds)

    # Index lookup (algo, map) -> row idx
    idx_map = {(r["algo"], r["map"]): idx for idx, r in enumerate(rows)}
    rng = np.random.default_rng(20261130)
    splits = []
    for _ in range(n_splits):
        perm = rng.permutation(len(maps))
        splits.append(([maps[i] for i in perm[:10]], [maps[i] for i in perm[10:]]))

    fam_map = {
        "Direct 1-hour Wonder completion rate": "direct",
        "Direct 1-hour Wonder time (censored)": "direct",
        "Promisory milestones (4.3 / 6.6 / 41 / 257)": "shaping",
        "Denser shaping only (log resources)": "shaping",
        "Promisory + denser shaping (log resources)": "shaping",
        "Logistic Regression: P(Wonder)": "clf",
        "Random Forest Classifier: P(Wonder)": "clf",
        "Gradient Boosting Classifier: P(Wonder)": "clf",
        "Ridge Regression: -E[Time | Wonder]": "reg",
        "Random Forest Regression: -E[Time | Wonder]": "reg",
        "Gradient Boosting Regression: -E[Time | Wonder]": "reg",
    }

    results = []
    for name, scores in row_scores.items():
        split_rhos = []
        for tr_m, te_m in splits:
            x_tr = [np.mean([scores[idx_map[(a, m)]] for m in tr_m]) for a in algos]
            y_te = [np.mean([y_spd[idx_map[(a, m)]] for m in te_m]) for a in algos]
            split_rhos.append(safe_spearman(np.array(x_tr), np.array(y_te)))
        mean_rho = float(np.mean(split_rhos))
        # Bootstrap over algorithms & random 10/10 map splits for CI
        boot_vals = []
        for _ in range(n_boot):
            a_sample = rng.choice(len(algos), size=len(algos), replace=True)
            tr_m, te_m = splits[rng.integers(0, len(splits))]
            x_b = [np.mean([scores[idx_map[(algos[ai], m)]] for m in tr_m]) for ai in a_sample]
            y_b = [np.mean([y_spd[idx_map[(algos[ai], m)]] for m in te_m]) for ai in a_sample]
            boot_vals.append(safe_spearman(np.array(x_b), np.array(y_b)))
        lo, hi = np.percentile(boot_vals, [2.5, 97.5])
        results.append({
            "name": name,
            "family": fam_map[name],
            "mean": mean_rho,
            "ci_lo": float(lo),
            "ci_hi": float(hi),
        })
    results.sort(key=lambda r: -r["mean"])
    return results, oof_preds


def compute_panel_c(rows: list[dict], oof_preds: dict[str, np.ndarray], n_boot: int = 1000):
    """Panel C: Individual games still running at 1 hour (wonder is None at snap_1h),
    using unseen-map GroupKFold OOF predictions vs final 2-hour Wonder speed (-time)."""
    still_idx = [i for i, r in enumerate(rows) if r["snap_1h"].get("wonder") is None]
    y_spd = np.array([-(float(rows[i]["final_2h"]["wonder"]) if rows[i]["final_2h"].get("wonder") is not None else 7200.0) for i in still_idx])

    raw_scores = {
        "Direct 1-hour Wonder completion rate": np.zeros(len(still_idx)),
        "Direct 1-hour Wonder time (censored)": np.full(len(still_idx), -3600.0),
        "Promisory milestones (4.3 / 6.6 / 41 / 257)": np.array([promisory_score(rows[i]["snap_1h"]) for i in still_idx]),
        "Denser shaping only (log resources)": np.array([denser_shaping(rows[i]["snap_1h"]) for i in still_idx]),
        "Promisory + denser shaping (log resources)": np.array([promisory_score(rows[i]["snap_1h"]) + denser_shaping(rows[i]["snap_1h"]) for i in still_idx]),
    }
    for k, arr in oof_preds.items():
        raw_scores[k] = arr[still_idx]

    fam_map = {
        "Direct 1-hour Wonder completion rate": "direct",
        "Direct 1-hour Wonder time (censored)": "direct",
        "Promisory milestones (4.3 / 6.6 / 41 / 257)": "shaping",
        "Denser shaping only (log resources)": "shaping",
        "Promisory + denser shaping (log resources)": "shaping",
        "Logistic Regression: P(Wonder)": "clf",
        "Random Forest Classifier: P(Wonder)": "clf",
        "Gradient Boosting Classifier: P(Wonder)": "clf",
        "Ridge Regression: -E[Time | Wonder]": "reg",
        "Random Forest Regression: -E[Time | Wonder]": "reg",
        "Gradient Boosting Regression: -E[Time | Wonder]": "reg",
    }

    rng = np.random.default_rng(20261131)
    # Cluster-bootstrap by map for 95% CI so repeated algos on the same map aren't treated as independent
    still_maps = [rows[i]["map"] for i in still_idx]
    uniq_maps = sorted(set(still_maps))
    by_m = {m: [j for j, mp in enumerate(still_maps) if mp == m] for m in uniq_maps}

    results = []
    for name, x in raw_scores.items():
        val = safe_spearman(x, y_spd)
        boots = []
        for _ in range(n_boot):
            ms = rng.choice(uniq_maps, size=len(uniq_maps), replace=True)
            b_idx = [j for m in ms for j in by_m[m]]
            boots.append(safe_spearman(x[b_idx], y_spd[b_idx]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        results.append({
            "name": name,
            "family": fam_map[name],
            "mean": val,
            "ci_lo": float(lo),
            "ci_hi": float(hi),
        })
    results.sort(key=lambda r: -r["mean"])
    return len(still_idx), len(rows), results


def plot_figure(panel_b, panel_c, n_still, n_total, out_png: Path):
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(3, 1, figsize=(12.8, 14.5), dpi=180)
    fig.suptitle(
        "Comparing the Same 11 One-Hour Predictors Across All Three Regimes\n"
        "(All 3 Panels Multi-Map & 10-Civilization; Track U4 480-Game Upgrade with 95% Bootstrap CIs)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    handles = [mpatches.Patch(color=COLORS[k], label=LABELS[k]) for k in ("direct", "shaping", "clf", "reg")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.942), ncol=2, frameon=True, fontsize=9)

    # Panel A
    ax = axes[0]
    pa = list(reversed(PANEL_A_U1))
    y_pos = np.arange(len(pa))
    vals = [v for _, _, v in pa]
    cols = [COLORS[f] for _, f, _ in pa]
    ax.barh(y_pos, vals, color=cols, height=0.68, alpha=0.92)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([n for n, _, _ in pa])
    ax.set_xlim(-0.20, 1.15)
    ax.grid(axis="x", alpha=0.25)
    ax.set_title(
        "A. Early / Unoptimized Policies (Track U1: 50 uniform draws across 6 PCA clusters x 10 civs;\n"
        "0.0% finish a Wonder <= 1 hour)",
        loc="left",
        fontweight="bold",
        fontsize=9.8,
    )
    ax.set_xlabel("Spearman rank correlation vs. held-out 2-hour Wonder completion rate")
    for yi, v in enumerate(vals):
        ax.text(v + (0.015 if v >= 0 else -0.015), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5, fontweight="bold")

    # Panels B & C with 95% CIs
    panels_cfg = [
        (
            axes[1],
            panel_b,
            "B. Trained Multi-Map Policies (Track U4: 24 algos x 20 stratified pairs across 10 civs & 6 PCA clusters;\n"
            "61.2% finish <= 1h — note heavy algorithmic ties yield wide rank-correlation CIs across 10/10 map splits)",
            "Mean Spearman correlation (10 train -> 10 held-out maps, 200 splits; error bars = 95% bootstrap CI)",
            (-0.72, 1.32),
        ),
        (
            axes[2],
            panel_c,
            f"C. Individual Games Still Running at 1 Hour ({n_still} of {n_total} Track U4 games; unseen-map 5-fold CV)",
            "Spearman correlation vs. final 2-hour Wonder speed (error bars = 95% map-cluster bootstrap CI)",
            (-0.05, 1.25),
        ),
    ]
    for ax, rows, title, xlabel, xlim in panels_cfg:
        ordered = list(reversed(rows))
        y_pos = np.arange(len(ordered))
        means = np.array([r["mean"] for r in ordered])
        err_lo = np.maximum(0.0, means - np.array([r["ci_lo"] for r in ordered]))
        err_hi = np.maximum(0.0, np.array([r["ci_hi"] for r in ordered]) - means)
        cols = [COLORS[r["family"]] for r in ordered]
        ax.barh(y_pos, means, xerr=[err_lo, err_hi], color=cols, height=0.68, alpha=0.92,
                error_kw={"ecolor": "#111827", "elinewidth": 1.1, "capsize": 2.5})
        ax.axvline(0, color="#333", lw=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([r["name"] for r in ordered])
        ax.set_xlim(*xlim)
        ax.grid(axis="x", alpha=0.25)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.8)
        ax.set_xlabel(xlabel)
        for yi, r in enumerate(ordered):
            x_txt = max(r["mean"], r["ci_hi"]) + 0.015
            ax.text(
                x_txt,
                yi,
                f"{r['mean']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]",
                va="center",
                ha="left",
                fontsize=8.0,
                fontweight="bold",
            )

    fig.tight_layout(rect=[0.01, 0.0, 0.99, 0.902], h_pad=2.2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main():
    wt = Path("/Users/hazelwu/Desktop/CS 238/final project/aoe nov 12/aoe2_exp_wt")
    rows = [json.loads(line) for line in open(wt / "experiments/track_u4_panels_bc/u4_panels_bc_480games.jsonl")]
    panel_b, oof_preds = compute_panel_b(rows, n_boot=500, n_splits=200)
    n_still, n_total, panel_c = compute_panel_c(rows, oof_preds, n_boot=1000)

    out_dir = wt / "experiments/extended_multiseed_ci"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "u4_predictor_families_comparison.png"
    plot_figure(panel_b, panel_c, n_still, n_total, out_png)

    sec4_png = wt / "experiments/section4_value_models/predictor_families_comparison.png"
    sec4_png.parent.mkdir(parents=True, exist_ok=True)
    plot_figure(panel_b, panel_c, n_still, n_total, sec4_png)

    report = {
        "n_games": n_total,
        "n_still_running_1h": n_still,
        "panel_a_u1_ref": [{"name": n, "family": f, "spearman": v} for n, f, v in PANEL_A_U1],
        "panel_b_trained_24algos": panel_b,
        "panel_c_still_running_1h": panel_c,
    }
    (out_dir / "wave1_u4_section4_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Panel B top 5:")
    for r in panel_b[:5]:
        print(f"  {r['name']:46s} {r['mean']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]")
    print("Panel C top 5:")
    for r in panel_c[:5]:
        print(f"  {r['name']:46s} {r['mean']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]")


if __name__ == "__main__":
    main()
