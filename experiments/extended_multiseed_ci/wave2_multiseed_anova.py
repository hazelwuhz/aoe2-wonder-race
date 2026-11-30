#!/usr/bin/env python3
"""Wave 2 (#136 Part 3 Item 3.1): Extended Multi-Seed 3-Way Map x Civilization x Policy ANOVA.

Evaluates 4 policies across all 6 PCA-cluster maps x all 10 built-in civilizations x 6 seeds
(= 1,440 full 2-hour simulations), resolving the #125 Civ x Map confound with tight 95% CIs.
Checkpoints incrementally after each seed batch and builds publication figures with 95% bootstrap CIs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/hazelwu/Desktop/CS 238/final project/aoe nov 12/aoe2_exp_wt")
BIN = ROOT / "build-exp/aoe2sim"
OUT_DIR = ROOT / "experiments/extended_multiseed_ci"
T24_BRANCH = "origin/results/tournament-24-seed0"

CIVS_10 = [
    "aztecs", "britons", "celts", "chinese", "franks",
    "generic", "goths", "huns", "khmer", "mongols",
]

# Longest-running maps first (LPT scheduling) so all 8 worker threads finish together cleanly.
CLUSTER_MAPS = [
    ("mired", 5, "C5: Hard Wetland"),
    ("ctr_monsoon", 2, "C2: Monsoon"),
    ("mountain_pass", 0, "C0: Mountain/Hybrid"),
    ("ctr_random", 1, "C1: Open/Nomad"),
    ("oasis", 3, "C3: Standard Oasis"),
    ("fortress", 4, "C4: Fortified"),
]

# 6 seeds = 3 distinct editor layouts (#0, #1, #2) x 2 simulator RNG streams each
SEED_SCHEDULE = [
    (0, 7100),
    (1, 7101),
    (2, 7102),
    (0, 7103),
    (1, 7104),
    (2, 7105),
]

POLICY_NAMES = [
    "t24_ps_cem",
    "v16b_hill_s5",
    "hill_weighted_b4",
    "all_fixes",
]

POLICY_LABELS = {
    "t24_ps_cem": "Tournament CEM Champion (#125)",
    "v16b_hill_s5": "v16b Hill Pool-8 (Seed 5)",
    "hill_weighted_b4": "Weighted Hill B=4 (v11)",
    "all_fixes": "Baseline (All Fixes)",
}

POLICY_COLORS = {
    "t24_ps_cem": "#1d4ed8",
    "v16b_hill_s5": "#059669",
    "hill_weighted_b4": "#d97706",
    "all_fixes": "#6b7280",
}


def build_vectors_file(vec_file: Path):
    raw_t24 = subprocess.check_output(
        ["git", "-C", str(ROOT), "show", f"{T24_BRANCH}:experiments/tournament_24_seed0/TOURNAMENT_24_SUMMARY.json"],
        text=True,
    )
    t24 = json.loads(raw_t24)
    cem_vec = t24["final_global_selection"]["selected_global_vec"]
    v16_s5 = [float(x) for x in (ROOT / "results_v11/vectors/best_v16b_search_s5_s6.txt").read_text().splitlines()[0].split()]
    hill_w = [float(x) for x in (ROOT / "results_v11/vectors/hill_weighted_b4.vec").read_text().split()]
    all_fx = [float(x) for x in (ROOT / "results_v11/vectors/all_fixes.vec").read_text().split()]
    lines = [" ".join(repr(x) for x in v) for v in (cem_vec, v16_s5, hill_w, all_fx)]
    vec_file.write_text("\n".join(lines) + "\n")


def bootstrap_ci(vals: np.ndarray, fn=np.mean, n_boot: int = 1000, seed: int = 42):
    if len(vals) == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    est = float(fn(vals))
    if len(vals) == 1:
        return est, est, est
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boots = np.array([fn(vals[row]) for row in idx], dtype=float)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, float(lo), float(hi)


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return p, max(0.0, float(center - half)), min(1.0, float(center + half))


def summarize_and_plot(records: list[dict], out_dir: Path, n_seeds_done: int):
    # Compute summary stats + 95% CIs by policy, by civ (across all maps/policies/seeds), by map, and policy x civ
    summary = {
        "n_games": len(records),
        "n_seeds_completed": n_seeds_done,
        "policies": {},
        "civilizations": {},
        "clusters": {},
        "policy_x_civ": {},
        "anova_variance_explained": {},
    }

    # Metrics per record: wonder_min (censored at 120.0), completed_2h (0/1), completed_1h (0/1), fitness
    def metrics(sub: list[dict]):
        n = len(sub)
        w2 = sum(1 for r in sub if r["wonder"] is not None)
        w1 = sum(1 for r in sub if r["wonder"] is not None and r["wonder"] <= 3600.0)
        p2, lo2, hi2 = wilson_ci(w2, n)
        p1, lo1, hi1 = wilson_ci(w1, n)
        cens_m = np.array([(r["wonder"] / 60.0 if r["wonder"] is not None else 120.0) for r in sub])
        fit = np.array([r["fitness"] for r in sub])
        cm, c_lo, c_hi = bootstrap_ci(cens_m, np.mean)
        fm, f_lo, f_hi = bootstrap_ci(fit, np.mean)
        comp_m = np.array([r["wonder"] / 60.0 for r in sub if r["wonder"] is not None])
        wm, w_lo, w_hi = bootstrap_ci(comp_m, np.mean) if len(comp_m) else (None, None, None)
        return {
            "n": n,
            "w2h_count": w2,
            "w2h_rate": round(p2, 4),
            "w2h_ci95": [round(lo2, 4), round(hi2, 4)],
            "w1h_rate": round(p1, 4),
            "w1h_ci95": [round(lo1, 4), round(hi1, 4)],
            "cens_mean_min": round(cm, 2),
            "cens_ci95": [round(c_lo, 2), round(c_hi, 2)],
            "comp_mean_min": round(wm, 2) if wm is not None else None,
            "comp_ci95": [round(w_lo, 2), round(w_hi, 2)] if wm is not None else None,
            "fitness_mean": round(fm, 4),
            "fitness_ci95": [round(f_lo, 4), round(f_hi, 4)],
        }

    for p in POLICY_NAMES:
        summary["policies"][p] = metrics([r for r in records if r["policy"] == p])
    for c in CIVS_10:
        summary["civilizations"][c] = metrics([r for r in records if r["civ"] == c])
    for stem, cid, label in CLUSTER_MAPS:
        summary["clusters"][stem] = {"cluster_id": cid, "label": label, **metrics([r for r in records if r["map_stem"] == stem])}
    for p in POLICY_NAMES:
        summary["policy_x_civ"][p] = {c: metrics([r for r in records if r["policy"] == p and r["civ"] == c]) for c in CIVS_10}

    # Exact Type-I balanced ANOVA sum-of-squares decomposition on fitness & censored Wonder time
    y_fit = np.array([r["fitness"] for r in records])
    y_cen = np.array([(r["wonder"] / 60.0 if r["wonder"] is not None else 120.0) for r in records])
    for name, y in [("fitness", y_fit), ("censored_min", y_cen)]:
        mu = float(np.mean(y))
        sst = float(np.sum((y - mu) ** 2))
        if sst > 1e-12:
            ss_pol = sum(len(sub) * (float(np.mean(sub)) - mu) ** 2 for p in POLICY_NAMES for sub in [y[[i for i, r in enumerate(records) if r["policy"] == p]]])
            ss_map = sum(len(sub) * (float(np.mean(sub)) - mu) ** 2 for s, _, _ in CLUSTER_MAPS for sub in [y[[i for i, r in enumerate(records) if r["map_stem"] == s]]])
            ss_civ = sum(len(sub) * (float(np.mean(sub)) - mu) ** 2 for c in CIVS_10 for sub in [y[[i for i, r in enumerate(records) if r["civ"] == c]]])
            summary["anova_variance_explained"][name] = {
                "policy_eta2": round(ss_pol / sst, 4),
                "map_eta2": round(ss_map / sst, 4),
                "civ_eta2": round(ss_civ / sst, 4),
                "residual_plus_interaction": round(max(0.0, 1.0 - (ss_pol + ss_map + ss_civ) / sst), 4),
            }

    (out_dir / "wave2_anova_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Build 4-panel publication plot with 95% CIs
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=180)
    seed_lbl = "Random Seed" if n_seeds_done == 1 else "Random Seeds"
    fig.suptitle(
        f"Wave 2: Extended Multi-Seed 3-Way ANOVA (Policy x Map Cluster x Civilization)\n"
        f"({len(records)} Full 2h Games across 6 PCA Clusters x 10 Civs x {n_seeds_done} {seed_lbl}; 95% Confidence Intervals)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Policy comparison (2h completion rate + censored time CI)
    ax = axes[0, 0]
    p_ord = sorted(POLICY_NAMES, key=lambda x: -summary["policies"][x]["fitness_mean"])
    y_pos = np.arange(len(p_ord))
    vals = np.array([summary["policies"][p]["w2h_rate"] * 100 for p in p_ord])
    elo = np.array([vals[i] - summary["policies"][p]["w2h_ci95"][0] * 100 for i, p in enumerate(p_ord)])
    ehi = np.array([summary["policies"][p]["w2h_ci95"][1] * 100 - vals[i] for i, p in enumerate(p_ord)])
    ax.barh(y_pos, vals, xerr=[elo, ehi], color=[POLICY_COLORS[p] for p in p_ord], height=0.58, capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([POLICY_LABELS[p] for p in p_ord])
    ax.invert_yaxis()
    ax.set_xlim(0, 120)
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("A. Overall Policy 2-Hour Wonder Rate (95% Wilson CI)", loc="left", fontweight="bold")
    ax.set_xlabel("2-Hour Wonder Completion Rate (%)")
    for i, p in enumerate(p_ord):
        d = summary["policies"][p]
        ax.text(d["w2h_ci95"][1] * 100 + 1.5, i, f"{vals[i]:.1f}% | {d['cens_mean_min']:.1f}m", va="center", fontsize=8.5, fontweight="bold")

    # Panel B: Deconfounded Civilization Effect across IDENTICAL maps & seeds (all 10 civs)
    ax = axes[0, 1]
    c_ord = sorted(CIVS_10, key=lambda c: summary["civilizations"][c]["cens_mean_min"])
    y_pos = np.arange(len(c_ord))
    cm = np.array([summary["civilizations"][c]["cens_mean_min"] for c in c_ord])
    clo = np.maximum(0.0, cm - np.array([summary["civilizations"][c]["cens_ci95"][0] for c in c_ord]))
    chi = np.maximum(0.0, np.array([summary["civilizations"][c]["cens_ci95"][1] for c in c_ord]) - cm)
    ax.barh(y_pos, cm, xerr=[clo, chi], color="#0f766e", height=0.62, capsize=2.5, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c.title() for c in c_ord])
    ax.invert_yaxis()
    ax.set_xlim(40, 118)
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("B. Deconfounded Civilization Speed\n(Matched Maps x Seeds, 95% CI)", loc="left", fontweight="bold")
    ax.set_xlabel("Mean Censored 2-Hour Wonder Time (minutes; lower = faster)")
    for i, c in enumerate(c_ord):
        d = summary["civilizations"][c]
        ax.text(d["cens_ci95"][1] + 1.0, i, f"{cm[i]:.1f}m ({d['w2h_rate']*100:.0f}%)", va="center", fontsize=8.2)

    # Panel C: Policy x Cluster Map Profile (mean censored min +/- 95% CI)
    ax = axes[1, 0]
    m_ord = [s for s, _, _ in CLUSTER_MAPS]
    short_labels = {
        "mired": "C5: Wetland\n(mired)",
        "ctr_monsoon": "C2: Monsoon\n(ctr_monsoon)",
        "mountain_pass": "C0: Mountain\n(mountain_pass)",
        "ctr_random": "C1: Open/Nomad\n(ctr_random)",
        "oasis": "C3: Oasis\n(oasis)",
        "fortress": "C4: Fortified\n(fortress)",
    }
    x = np.arange(len(m_ord))
    for p in POLICY_NAMES:
        ys, ylo, yhi = [], [], []
        for s in m_ord:
            sub = [r["wonder"] / 60.0 if r["wonder"] is not None else 120.0 for r in records if r["policy"] == p and r["map_stem"] == s]
            m, lo, hi = bootstrap_ci(np.array(sub), np.mean)
            ys.append(m)
            ylo.append(max(0.0, m - lo))
            yhi.append(max(0.0, hi - m))
        ax.errorbar(x, ys, yerr=[ylo, yhi], marker="o", lw=1.8, capsize=3, color=POLICY_COLORS[p], label=POLICY_LABELS[p])
    ax.axhline(120.0, color="#9ca3af", ls="--", lw=1.0, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([short_labels[s] for s in m_ord], fontsize=7.8)
    ax.set_yticks([40, 60, 80, 100, 120])
    ax.set_ylim(30, 148)
    ax.grid(alpha=0.25)
    ax.set_title("C. Policy Performance Across All 6 PCA Map Clusters (95% CI)", loc="left", fontweight="bold")
    ax.set_ylabel("Mean Censored 2h Wonder Time (min)")
    ax.legend(fontsize=7.6, loc="upper right", ncol=2, framealpha=0.94)

    # Panel D: CI Shrinkage vs Number of Random Seeds (1..n_seeds_done) + Variance Explained
    ax = axes[1, 1]
    seed_counts = list(range(1, n_seeds_done + 1))
    for p in POLICY_NAMES:
        half_widths = []
        for k in seed_counts:
            sub = np.array([r["wonder"] / 60.0 if r["wonder"] is not None else 120.0 for r in records if r["policy"] == p and r["seed_idx"] < k])
            _, lo, hi = bootstrap_ci(sub, np.mean, n_boot=600)
            half_widths.append(0.5 * (hi - lo))
        ax.plot(seed_counts, half_widths, marker="s", lw=2.0, color=POLICY_COLORS[p], label=POLICY_LABELS[p])
    ax.set_xticks(seed_counts)
    ax.set_xlabel("Number of Random Seeds Included (x 60 Map-Civ Pairs)")
    ax.set_ylabel("95% Bootstrap CI Half-Width (minutes)")
    eta = summary["anova_variance_explained"].get("censored_min", {})
    ax.set_title(
        f"D. CI Narrowing Across Seeds (ANOVA $\\eta^2$)\n"
        f"(Map={eta.get('map_eta2',0):.2f}, Policy={eta.get('policy_eta2',0):.2f}, Civ={eta.get('civ_eta2',0):.3f})",
        loc="left",
        fontweight="bold",
        fontsize=9.5,
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "wave2_anova_multiseed_ci.png", dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=6)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vec_file = OUT_DIR / "wave2_policies.vecs"
    build_vectors_file(vec_file)
    jsonl_path = OUT_DIR / "wave2_anova_games.jsonl"

    # Resume cleanly from completed seed_idx if interrupted
    existing = []
    done_seeds = set()
    if jsonl_path.exists():
        for line in open(jsonl_path):
            if line.strip():
                r = json.loads(line)
                existing.append(r)
                done_seeds.add(r["seed_idx"])

    records = list(existing)
    if args.plot_only:
        if records:
            summarize_and_plot(records, OUT_DIR, len(done_seeds))
        return
    for seed_idx, (ed_seed, sim_seed) in enumerate(SEED_SCHEDULE[:args.n_seeds]):
        if seed_idx in done_seeds:
            print(f"[Wave 2] Skipping seed_idx={seed_idx} (already checkpointed)", flush=True)
            continue

        tasks = []
        task_meta = []
        for stem, cid, _ in CLUSTER_MAPS:
            for civ in CIVS_10:
                tasks.append(f"{stem}#{ed_seed}@{sim_seed}:{civ}")
                task_meta.append((stem, cid, civ, ed_seed, sim_seed))

        tmp_out = OUT_DIR / f"_tmp_wave2_s{seed_idx}.jsonl"
        cmd = [
            str(BIN), "evalvecs",
            "--vectors", str(vec_file),
            "--tasks", ",".join(tasks),
            "--seconds", "7200",
            "--threads", str(args.threads),
            "--snap-every", "3600",
            "--out", str(tmp_out),
        ]
        t0 = time.time()
        print(f"[Wave 2] Running seed_idx={seed_idx} (editor=#{ed_seed}, sim={sim_seed}, {len(tasks)*len(POLICY_NAMES)} games)...", flush=True)
        subprocess.run(cmd, check=True)
        wall = time.time() - t0

        new_rows = []
        for line in open(tmp_out):
            rec = json.loads(line)
            c_idx = rec["cand"]
            t_idx = rec["task"]
            stem, cid, civ, es, ss = task_meta[t_idx]
            g = rec["game"]
            row = {
                "seed_idx": seed_idx,
                "editor_seed": es,
                "sim_seed": ss,
                "policy": POLICY_NAMES[c_idx],
                "map_stem": stem,
                "map": g["map"],
                "cluster_id": cid,
                "civ": civ,
                "age": g["age"],
                "feudal": g.get("feudal"),
                "castle": g.get("castle"),
                "imperial": g.get("imperial"),
                "wonder": g.get("wonder"),
                "villagers": g.get("villagers"),
                "fitness": g["fitness"],
                "gathered": g.get("gathered"),
                "explored": g.get("explored"),
            }
            new_rows.append(row)
        tmp_out.unlink(missing_ok=True)
        with open(jsonl_path, "a") as f:
            for row in new_rows:
                f.write(json.dumps(row) + "\n")
        records.extend(new_rows)
        n_done = len({r["seed_idx"] for r in records})
        summarize_and_plot(records, OUT_DIR, n_done)
        print(f"[Wave 2] Completed seed_idx={seed_idx} in {wall:.1f}s (total games={len(records)})", flush=True)


if __name__ == "__main__":
    main()
