#!/usr/bin/env python3
"""Wave 4A: Extended Multi-Seed Optimizer Iteration Scaling & Out-of-Distribution Generalization.

Compares 4 parameter-space optimizers in `aoe2sim transfer`:
  - cem       (Cross-Entropy Method: m=8 samples/iter, m_elite=2)
  - hill      ((1+8) Gaussian Evolution / Hill Climbing)
  - spsa      (Simultaneous Perturbation Stochastic Approximation, 4 antithetic pairs/iter)
  - reinforce (Policy Gradient in Parameter Space / PGPE-NES)

Each optimizer starts from `results_v11/vectors/all_fixes.vec` and runs `--budget 64`
(8 solver iterations x 8 candidates/iter = 64 evaluations per seed) across `--n-seeds 4`
independent random seeds (`101..104`) on `{mountain_pass#0:mongols, mired#0:goths}`.
Discovered `best_vector` policies (plus baselines all_fixes, v16b_hill_s5, t24_ps_cem)
are then evaluated cleanly via `evalvecs` across ALL 6 PCA clusters x 3 editor layouts
(`#0, #1, #2` = 18 balanced tasks, of which 16 are unseen map/layout pairs) for 95% CIs.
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
RUNS_DIR = OUT_DIR / "wave4a_runs"
ALL_FIXES = ROOT / "results_v11/vectors/all_fixes.vec"
V16_PATH = OUT_DIR / "v16b_hill_s5.vec"
CEM_PATH = OUT_DIR / "t24_cem_global.vec"

METHODS = ["cem", "hill", "spsa", "reinforce"]
METHOD_LABELS = {
    "cem": "CEM (m=8, elite=2)",
    "hill": "Hill Search (1+8)",
    "spsa": "SPSA (4 pairs/step)",
    "reinforce": "REINFORCE / PGPE",
}
METHOD_COLORS = {
    "cem": "#2563eb",
    "hill": "#059669",
    "spsa": "#d97706",
    "reinforce": "#7c3aed",
}

SEEDS = [101, 102, 103, 104]
TRAIN_TASKS = "mountain_pass#0@7300:mongols,mired#0@7300:goths"

# Full 18-task benchmark: all 6 PCA clusters x 3 editor layouts (#0, #1, #2)
CLUSTER_PAIRS = [
    ("mountain_pass", 0, "mongols", "C0: Mountain"),
    ("ctr_random", 1, "celts", "C1: Open/Nomad"),
    ("ctr_monsoon", 2, "generic", "C2: Monsoon"),
    ("oasis", 3, "franks", "C3: Oasis"),
    ("fortress", 4, "chinese", "C4: Fortified"),
    ("mired", 5, "goths", "C5: Wetland"),
]
EVAL_LAYOUTS = [(0, 7310), (1, 7311), (2, 7312)]


def bootstrap_ci(vals: np.ndarray, fn=np.mean, n_boot: int = 1000, seed: int = 42):
    if len(vals) == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    est = float(fn(vals))
    if len(vals) == 1:
        return est, est, est
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boots = np.array([fn(vals[r]) for r in idx], dtype=float)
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


def run_single_transfer(method: str, seed: int, budget: int, threads: int) -> dict:
    out_json = RUNS_DIR / f"{method}_s{seed}.json"
    if out_json.exists():
        return json.loads(out_json.read_text())

    cmd = [
        str(BIN), "transfer",
        "--method", method,
        "--coords", "all",
        "--init", str(ALL_FIXES),
        "--train", TRAIN_TASKS,
        "--test", "oasis#1@7301:franks",
        "--skip-start-test",
        "--seconds", "7200",
        "--budget", str(budget),
        "--rng", str(seed),
        "--threads", str(threads),
        "--out", str(out_json),
    ]
    t0 = time.time()
    print(f"[Wave 4A] Running transfer method={method} seed={seed} budget={budget}...", flush=True)
    subprocess.run(cmd, check=True)
    d = json.loads(out_json.read_text())
    print(f"[Wave 4A]   Done {method} s{seed}: wall={time.time()-t0:.1f}s curve[0]={d['curve'][0]:.4f} -> curve[-1]={d['curve'][-1]:.4f}", flush=True)
    return d


def evaluate_all_vectors(runs: list[dict], threads: int) -> tuple[list[dict], list[dict]]:
    # Build ordered vector list: baselines + all completed run best_vectors
    baselines = [
        ("all_fixes", "baseline", 0, [float(x) for x in ALL_FIXES.read_text().split()]),
        ("v16b_hill_s5", "baseline", 0, [float(x) for x in V16_PATH.read_text().split()]),
        ("t24_ps_cem", "baseline", 0, [float(x) for x in CEM_PATH.read_text().split()]),
    ]
    entries = list(baselines)
    for r in runs:
        entries.append((f"{r['method']}_s{r['rng']}", r["method"], r["rng"], r["best_vector"]))

    vec_file = OUT_DIR / "_tmp_wave4a_eval.vecs"
    with vec_file.open("w") as f:
        for _, _, _, vec in entries:
            f.write(" ".join(repr(float(x)) for x in vec) + "\n")

    tasks = []
    task_meta = []
    for ed, sim in EVAL_LAYOUTS:
        for stem, cid, civ, clabel in CLUSTER_PAIRS:
            tasks.append(f"{stem}#{ed}@{sim}:{civ}")
            is_train_pair = (ed == 0 and stem in ("mountain_pass", "mired"))
            task_meta.append({
                "map_stem": stem, "cluster_id": cid, "civ": civ, "cluster_label": clabel,
                "editor_seed": ed, "sim_seed": sim, "unseen": not is_train_pair,
            })

    tmp_out = OUT_DIR / "_tmp_wave4a_eval.jsonl"
    cmd = [
        str(BIN), "evalvecs",
        "--vectors", str(vec_file),
        "--tasks", ",".join(tasks),
        "--seconds", "7200",
        "--threads", str(threads),
        "--out", str(tmp_out),
    ]
    t0 = time.time()
    print(f"[Wave 4A] Evaluating {len(entries)} policies x {len(tasks)} tasks ({len(entries)*len(tasks)} games)...", flush=True)
    subprocess.run(cmd, check=True)
    print(f"[Wave 4A] Eval complete in {time.time()-t0:.1f}s", flush=True)

    rows = []
    for line in open(tmp_out):
        if not line.strip():
            continue
        rec = json.loads(line)
        name, method, rng_seed, _ = entries[rec["cand"]]
        tm = task_meta[rec["task"]]
        g = rec["game"]
        rows.append({
            "policy_name": name,
            "method": method,
            "seed": rng_seed,
            **tm,
            "wonder": g.get("wonder"),
            "fitness": g["fitness"],
            "age": g["age"],
            "wall": g.get("wall"),
        })
    vec_file.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    return entries, rows


def summarize_and_plot(runs: list[dict], entries: list[dict], eval_rows: list[dict], out_dir: Path):
    summary = {
        "n_opt_runs": len(runs),
        "n_eval_games": len(eval_rows),
        "learning_curves": {},
        "unseen_generalization": {},
        "all_18_generalization": {},
        "per_run_best": [],
    }

    # 1) Learning curves (mean +/- 95% CI vs evaluation count)
    for m in METHODS:
        m_runs = [r for r in runs if r["method"] == m]
        if not m_runs:
            continue
        L = min(len(r["curve"]) for r in m_runs)
        xs = [i * 8 for i in range(L)]
        means, lo, hi = [], [], []
        for i in range(L):
            vals = np.array([r["curve"][i] for r in m_runs], dtype=float)
            est, l, h = bootstrap_ci(vals, np.mean)
            means.append(round(est, 4)); lo.append(round(l, 4)); hi.append(round(h, 4))
        summary["learning_curves"][m] = {"evals": xs, "mean": means, "ci95_lo": lo, "ci95_hi": hi}

    def summarize_group(sub: list[dict]) -> dict:
        n = len(sub)
        w2 = sum(1 for r in sub if r["wonder"] is not None)
        p2, lo2, hi2 = wilson_ci(w2, n)
        cen = np.array([(r["wonder"] / 60.0 if r["wonder"] is not None else 120.0) for r in sub])
        fit = np.array([r["fitness"] for r in sub])
        cm, c_lo, c_hi = bootstrap_ci(cen, np.mean)
        fm, f_lo, f_hi = bootstrap_ci(fit, np.mean)
        return {
            "n": n,
            "w2h_rate": round(p2, 4),
            "w2h_ci95": [round(lo2, 4), round(hi2, 4)],
            "cens_mean_min": round(cm, 2),
            "cens_ci95": [round(c_lo, 2), round(c_hi, 2)],
            "fitness_mean": round(fm, 4),
            "fitness_ci95": [round(f_lo, 4), round(f_hi, 4)],
        }

    groups = [("all_fixes", "all_fixes"), ("v16b_hill_s5", "v16b_hill_s5"), ("t24_ps_cem", "t24_ps_cem")]
    for m in METHODS:
        if any(r["method"] == m for r in runs):
            groups.append((m, m))

    for key, tag in groups:
        sub_unseen = [r for r in eval_rows if (r["policy_name"] == tag if key in ("all_fixes", "v16b_hill_s5", "t24_ps_cem") else r["method"] == tag) and r["unseen"]]
        sub_all = [r for r in eval_rows if (r["policy_name"] == tag if key in ("all_fixes", "v16b_hill_s5", "t24_ps_cem") else r["method"] == tag)]
        if sub_unseen:
            summary["unseen_generalization"][key] = summarize_group(sub_unseen)
        if sub_all:
            summary["all_18_generalization"][key] = summarize_group(sub_all)

    # Best individual run on unseen 16-task generalization (to feed into Wave 4B champion slot)
    best_opt_score = -1.0
    best_opt_name = None
    best_opt_vec = None
    for r in runs:
        pname = f"{r['method']}_s{r['rng']}"
        sub_u = [x for x in eval_rows if x["policy_name"] == pname and x["unseen"]]
        st = summarize_group(sub_u) if sub_u else {}
        summary["per_run_best"].append({
            "policy_name": pname,
            "method": r["method"],
            "seed": r["rng"],
            "train_init": round(r["curve"][0], 4),
            "train_final": round(r["curve"][-1], 4),
            "unseen_stats": st,
        })
        if st and st["fitness_mean"] > best_opt_score:
            best_opt_score = st["fitness_mean"]
            best_opt_name = pname
            best_opt_vec = r["best_vector"]

    summary["best_wave4a_champion"] = {"name": best_opt_name, "unseen_fitness": best_opt_score}
    if best_opt_vec is not None:
        (out_dir / "w4a_champion.vec").write_text(" ".join(repr(float(x)) for x in best_opt_vec) + "\n")

    (out_dir / "wave4a_optimizer_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # 4-panel plot
    plt.rcParams.update({"font.size": 9.3, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.4), dpi=180)
    n_seeds_done = len({r["rng"] for r in runs})
    fig.suptitle(
        f"Wave 4A: Multi-Seed Policy-Search Iteration Scaling & Generalization\n"
        f"({len(runs)} Optimization Runs x 64 Candidates/Seed + {len(eval_rows)} Balanced 2h Evaluation Games; 95% CIs)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Training Learning Curves
    ax = axes[0, 0]
    for m in METHODS:
        c = summary["learning_curves"].get(m)
        if not c:
            continue
        xs = np.array(c["evals"])
        ys = np.array(c["mean"])
        lo = np.array(c["ci95_lo"])
        hi = np.array(c["ci95_hi"])
        ax.plot(xs, ys, marker="o", lw=2.0, color=METHOD_COLORS[m], label=METHOD_LABELS[m])
        ax.fill_between(xs, lo, hi, color=METHOD_COLORS[m], alpha=0.14)
    ax.set_xlabel("Candidate Vector Evaluations on Training Maps")
    ax.set_ylabel("Best-so-Far Mean Train Fitness")
    seed_word = "Seed" if n_seeds_done == 1 else "Seeds"
    ax.set_title(f"A. Solver Iteration Learning Curves ({n_seeds_done} {seed_word}, 95% CI)", loc="left", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.92)

    # Panel B: Unseen 16-Task Generalization (Mean Censored Min + 95% CI)
    ax = axes[0, 1]
    order_keys = sorted(summary["unseen_generalization"].keys(), key=lambda k: summary["unseen_generalization"][k]["cens_mean_min"])
    label_map = {**METHOD_LABELS, "all_fixes": "Baseline (All Fixes)", "v16b_hill_s5": "v16b Hill-s5 (Wave 2 #1)", "t24_ps_cem": "Tournament CEM (#125)"}
    color_map = {**METHOD_COLORS, "all_fixes": "#6b7280", "v16b_hill_s5": "#0f766e", "t24_ps_cem": "#dc2626"}
    y_pos = np.arange(len(order_keys))
    cm = np.array([summary["unseen_generalization"][k]["cens_mean_min"] for k in order_keys])
    clo = np.maximum(0.0, cm - np.array([summary["unseen_generalization"][k]["cens_ci95"][0] for k in order_keys]))
    chi = np.maximum(0.0, np.array([summary["unseen_generalization"][k]["cens_ci95"][1] for k in order_keys]) - cm)
    ax.barh(y_pos, cm, xerr=[clo, chi], color=[color_map[k] for k in order_keys], height=0.58, capsize=3, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([label_map[k] for k in order_keys])
    ax.invert_yaxis()
    ax.set_xlim(40, 122)
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("B. Held-Out 16-Task Generalization (Unseen Layouts/Clusters)", loc="left", fontweight="bold")
    ax.set_xlabel("Mean Censored 2h Wonder Time (min; lower = faster)")
    for i, k in enumerate(order_keys):
        d = summary["unseen_generalization"][k]
        ax.text(d["cens_ci95"][1] + 1.0, i, f"{cm[i]:.1f}m ({d['w2h_rate']*100:.0f}%)", va="center", fontsize=8.3, fontweight="bold")

    # Panel C: Train vs Unseen Test Fitness Scatter across individual seeds
    ax = axes[1, 0]
    for m in METHODS:
        pts = [x for x in summary["per_run_best"] if x["method"] == m]
        if not pts:
            continue
        ax.scatter(
            [p["train_final"] for p in pts],
            [p["unseen_stats"]["fitness_mean"] for p in pts],
            s=65, color=METHOD_COLORS[m], label=METHOD_LABELS[m], alpha=0.88, edgecolors="white", lw=0.8,
        )
    if "all_fixes" in summary["unseen_generalization"] and summary["per_run_best"]:
        ax.axhline(summary["unseen_generalization"]["all_fixes"]["fitness_mean"], color="#6b7280", ls="--", lw=1.4, label="All Fixes Held-Out Baseline")
        ax.axvline(summary["per_run_best"][0]["train_init"], color="#6b7280", ls=":", lw=1.2)
    ax.set_xlabel("Final Training Fitness (2 Train Maps)")
    ax.set_ylabel("Held-Out Fitness (16 Unseen Cluster/Layout Tasks)")
    ax.set_title("C. Training Gain vs. Held-Out Generalization by Seed", loc="left", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower right", framealpha=0.92)

    # Panel D: Per-Cluster Speed Across All 6 PCA Clusters (95% CI)
    ax = axes[1, 1]
    x = np.arange(len(CLUSTER_PAIRS))
    compare_arms = [
        ("all_fixes", "Baseline (All Fixes)", "#6b7280", True),
        ("v16b_hill_s5", "v16b Hill-s5 (Wave 2 #1)", "#0f766e", True),
    ]
    for m in ("cem", "hill", "spsa"):
        if any(r["method"] == m for r in runs):
            compare_arms.append((m, METHOD_LABELS[m], METHOD_COLORS[m], False))
    for key, lbl, col, is_pol in compare_arms:
        ys, ylo, yhi = [], [], []
        for stem, _, _, _ in CLUSTER_PAIRS:
            sub = [
                (r["wonder"] / 60.0 if r["wonder"] is not None else 120.0)
                for r in eval_rows
                if (r["policy_name"] == key if is_pol else r["method"] == key) and r["map_stem"] == stem
            ]
            m_val, l_val, h_val = bootstrap_ci(np.array(sub), np.mean)
            ys.append(m_val); ylo.append(max(0.0, m_val - l_val)); yhi.append(max(0.0, h_val - m_val))
        ax.errorbar(x, ys, yerr=[ylo, yhi], marker="o", lw=1.7, capsize=2.8, color=col, label=lbl)
    ax.axhline(120.0, color="#9ca3af", ls="--", lw=1.0, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{cl}\n({st})" for st, _, _, cl in CLUSTER_PAIRS], fontsize=7.6)
    ax.set_yticks([40, 60, 80, 100, 120])
    ax.set_ylim(35, 146)
    ax.grid(alpha=0.25)
    ax.set_title("D. Optimized Policies Across All 6 PCA Map Clusters (95% CI)", loc="left", fontweight="bold")
    ax.set_ylabel("Mean Censored 2h Wonder Time (min)")
    ax.legend(fontsize=7.3, loc="upper right", ncol=2, framealpha=0.94)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "wave4a_optimizer_iterations_ci.png", dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    runs = []
    if args.plot_only:
        for m in METHODS:
            for s in SEEDS[:args.n_seeds]:
                p = RUNS_DIR / f"{m}_s{s}.json"
                if p.exists():
                    runs.append(json.loads(p.read_text()))
        ev_path = OUT_DIR / "wave4a_eval_games.jsonl"
        if runs and ev_path.exists():
            eval_rows = [json.loads(l) for l in open(ev_path) if l.strip()]
            summarize_and_plot(runs, [], eval_rows, OUT_DIR)
        return
    if args.eval_only:
        for m in METHODS:
            for s in SEEDS[:args.n_seeds]:
                p = RUNS_DIR / f"{m}_s{s}.json"
                if p.exists():
                    runs.append(json.loads(p.read_text()))
        if runs:
            entries, eval_rows = evaluate_all_vectors(runs, args.threads)
            (OUT_DIR / "wave4a_eval_games.jsonl").write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n")
            summarize_and_plot(runs, entries, eval_rows, OUT_DIR)
        return

    for s in SEEDS[:args.n_seeds]:
        for m in METHODS:
            runs.append(run_single_transfer(m, s, args.budget, args.threads))
        # Checkpoint balanced evaluation after every completed seed round!
        entries, eval_rows = evaluate_all_vectors(runs, args.threads)
        (OUT_DIR / "wave4a_eval_games.jsonl").write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n")
        summarize_and_plot(runs, entries, eval_rows, OUT_DIR)


if __name__ == "__main__":
    main()
