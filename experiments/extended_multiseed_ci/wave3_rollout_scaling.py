#!/usr/bin/env python3
"""Wave 3: Extended Rollout-Iteration Scaling & Multi-Seed Confidence Intervals
for Online / POMDP Tree-Search Planners (standard UCT, PW, DPW, POMCP).

Experiments per random seed (across 6 PCA-cluster-stratified (map, civ) pairs):
  1) 0-sim Checklist Prior controls: default micro, Tournament CEM Champion, v16b Hill-s5 (18 games)
  2) Rollout-iteration scaling (default micro prior):
     - MCTS-DPW & POMCP: sims in [1, 4, 8, 16] (48 games)
     - Standard UCT: sims in [1, 4, 8] (18 games)
     - Progressive Widening (PW): sims in [4, 8] (12 games)
  3) Base-prior amplification at sims=4: {t24_cem, v16b_hill_s5} x {DPW, POMCP} (24 games)
Total = 120 games per random seed (360 games across 3 seeds / editor layouts #0, #1, #2).
DESPOT empirical timeout probes (sims=2/4/8) are archived separately in wave3_despot_timeouts.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/hazelwu/Desktop/CS 238/final project/aoe nov 12/aoe2_exp_wt")
BIN = ROOT / "build-exp/aoe2sim"
OUT_DIR = ROOT / "experiments/extended_multiseed_ci"

STRATIFIED_6 = [
    ("ctr_monsoon", 2, "generic", "C2", 0),
    ("mired", 5, "goths", "C5", 1),
    ("ctr_random", 1, "celts", "C1", 2),
    ("mountain_pass", 0, "mongols", "C0", 3),
    ("fortress", 4, "chinese", "C4", 4),
    ("oasis", 3, "franks", "C3", 5),
]

SEEDS = [
    (0, 7200),
    (1, 7201),
    (2, 7202),
    (0, 7203),
    (1, 7204),
]

VARIANTS = ["standard", "pw", "dpw", "pomcp"]
VARIANT_STYLES = {
    "standard": ("o", "-", 0.96),
    "pw": ("s", "--", 0.985),
    "dpw": ("^", "-.", 1.015),
    "pomcp": ("D", ":", 1.04),
}
VARIANT_LABELS = {
    "prior": "Checklist Prior (0 sims)",
    "standard": "Standard UCT MCTS",
    "pw": "Progressive Widening MCTS",
    "dpw": "Double Prog. Widening (MCTS-DPW)",
    "pomcp": "POMCP (Particle Belief)",
}
VARIANT_COLORS = {
    "prior": "#4b5563",
    "standard": "#2563eb",
    "pw": "#0d9488",
    "dpw": "#059669",
    "pomcp": "#7c3aed",
}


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


def ensure_micro_vecs() -> dict[str, str]:
    cem_p = OUT_DIR / "t24_cem_global.vec"
    if not cem_p.exists():
        raw = subprocess.check_output(
            ["git", "-C", str(ROOT), "show", "origin/results/tournament-24-seed0:experiments/tournament_24_seed0/TOURNAMENT_24_SUMMARY.json"],
            text=True,
        )
        vec = json.loads(raw)["final_global_selection"]["selected_global_vec"]
        cem_p.write_text(" ".join(repr(x) for x in vec) + "\n")

    v16_p = OUT_DIR / "v16b_hill_s5.vec"
    if not v16_p.exists():
        line0 = (ROOT / "results_v11/vectors/best_v16b_search_s5_s6.txt").read_text().splitlines()[0]
        v16_p.write_text(line0.strip() + "\n")

    return {"default": "", "cem": str(cem_p), "v16b": str(v16_p)}


def run_one(job: dict, timeout_s: int = 600) -> dict:
    map_key = f"{job['map_stem']}#{job['editor_seed']}"
    cmd = [
        str(BIN), "duel",
        "--map", map_key,
        "--seed", str(job["sim_seed"]),
        "--civ", job["civ"],
        "--players", "1",
        "--seconds", "7200",
        "--rng", str(job["sim_seed"]),
    ]
    if job["variant"] == "prior":
        cmd += ["--p1-type", "prior"]
    else:
        cmd += [
            "--p1-type", "mcts",
            "--p1-variant", job["variant"],
            "--p1-sims", str(job["sims"]),
            "--p1-depth", "3",
            "--p1-lookahead", "60",
            "--p1-interval", "60",
            "--p1-particles", "4",
        ]
    if job["micro_path"]:
        cmd += ["--p1-micro", job["micro_path"]]

    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        wall = time.time() - t0
        if proc.returncode != 0:
            return {**job, "failed": True, "timeout": False, "wall_s": round(wall, 2), "wonder": None, "fitness": 0.0, "age": "dark"}
        d = json.loads(proc.stdout)
        p1 = d["p1"]
        return {
            **job,
            "failed": False,
            "timeout": False,
            "wall_s": round(wall, 2),
            "sim_wall_s": round(float(d.get("wall_s", wall)), 2),
            "age": p1["age"],
            "feudal": p1.get("feudal"),
            "castle": p1.get("castle"),
            "imperial": p1.get("imperial"),
            "wonder": p1.get("wonder"),
            "villagers": p1.get("villagers"),
            "fitness": p1["fitness"],
            "explored": p1.get("explored"),
        }
    except subprocess.TimeoutExpired:
        return {**job, "failed": True, "timeout": True, "wall_s": float(timeout_s), "wonder": None, "fitness": 0.0, "age": "timeout"}


def summarize_and_plot(records: list[dict], out_dir: Path):
    summary = {"n_games": len(records), "n_seeds": len({r["seed_idx"] for r in records}), "cells": []}
    grouped: dict[tuple[str, str, int], list[dict]] = {}
    for r in records:
        grouped.setdefault((r["micro_tag"], r["variant"], r["sims"]), []).append(r)

    for (mtag, var, sims), sub in sorted(grouped.items()):
        n = len(sub)
        w2 = sum(1 for r in sub if r.get("wonder") is not None)
        w1 = sum(1 for r in sub if r.get("wonder") is not None and r["wonder"] <= 3600.0)
        to = sum(1 for r in sub if r.get("timeout"))
        p2, lo2, hi2 = wilson_ci(w2, n)
        p1, _, _ = wilson_ci(w1, n)
        cen = np.array([(r["wonder"] / 60.0 if r.get("wonder") is not None else 120.0) for r in sub])
        fit = np.array([r.get("fitness", 0.0) for r in sub])
        wal = np.array([r.get("wall_s", 0.0) for r in sub])
        cm, c_lo, c_hi = bootstrap_ci(cen, np.mean)
        fm, f_lo, f_hi = bootstrap_ci(fit, np.mean)
        wm, w_lo, w_hi = bootstrap_ci(wal, np.mean)
        summary["cells"].append({
            "micro": mtag,
            "variant": var,
            "sims": sims,
            "n": n,
            "n_seeds": len({r["seed_idx"] for r in sub}),
            "timeouts": to,
            "w2h_rate": round(p2, 4),
            "w2h_ci95": [round(lo2, 4), round(hi2, 4)],
            "w1h_rate": round(p1, 4),
            "cens_mean_min": round(cm, 2),
            "cens_ci95": [round(c_lo, 2), round(c_hi, 2)],
            "fitness_mean": round(fm, 4),
            "fitness_ci95": [round(f_lo, 4), round(f_hi, 4)],
            "wall_mean_s": round(wm, 2),
            "wall_ci95": [round(w_lo, 2), round(w_hi, 2)],
        })

    (out_dir / "wave3_rollout_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    plt.rcParams.update({"font.size": 9.3, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.4), dpi=180)
    n_seeds_done = summary["n_seeds"]
    seed_word = "Seed" if n_seeds_done == 1 else "Seeds"
    fig.suptitle(
        f"Wave 3: Planner Rollout-Iteration Scaling & Micro-Prior Amplification\n"
        f"({len(records)} Full 2h Games across 6 PCA Clusters x {n_seeds_done} Random {seed_word}; 95% Wilson / Bootstrap CIs)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    def get_curve(micro, var):
        pts = [c for c in summary["cells"] if c["micro"] == micro and c["variant"] == var]
        pts.sort(key=lambda c: c["sims"])
        return pts

    # Panel A: 2h Completion Rate vs sims (default micro)
    ax = axes[0, 0]
    prior_pts = get_curve("default", "prior")
    if prior_pts:
        pr = prior_pts[0]
        ax.axhline(pr["w2h_rate"] * 100, color=VARIANT_COLORS["prior"], ls="--", lw=1.6,
                   label=f"Checklist Prior (0 sims: {pr['w2h_rate']*100:.1f}%)")
    for var in VARIANTS:
        pts = get_curve("default", var)
        if not pts:
            continue
        mk, ls, dj = VARIANT_STYLES[var]
        xs = [p["sims"] * dj for p in pts]
        ys = np.array([p["w2h_rate"] * 100 for p in pts])
        lo = np.maximum(0.0, ys - np.array([p["w2h_ci95"][0] * 100 for p in pts]))
        hi = np.maximum(0.0, np.array([p["w2h_ci95"][1] * 100 for p in pts]) - ys)
        ax.errorbar(xs, ys, yerr=[lo, hi], marker=mk, ls=ls, lw=1.8, ms=5.5, capsize=3, color=VARIANT_COLORS[var], label=VARIANT_LABELS[var])
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 16])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(-5, 114)
    ax.grid(alpha=0.25)
    ax.set_title("A. 2-Hour Wonder Completion vs. Rollout Iterations", loc="left", fontweight="bold")
    ax.set_xlabel("Rollout Iterations per Decision (--p1-sims)")
    ax.set_ylabel("2-Hour Wonder Completion (%)")
    ax.legend(fontsize=7.6, loc="lower left", framealpha=0.92)

    # Panel B: Mean Censored Wonder Time vs sims
    ax = axes[0, 1]
    ax.axhline(120.0, color="#9ca3af", ls=":", lw=1.0, alpha=0.85)
    if prior_pts:
        pr = prior_pts[0]
        ax.axhline(pr["cens_mean_min"], color=VARIANT_COLORS["prior"], ls="--", lw=1.6,
                   label=f"Checklist Prior (0 sims: {pr['cens_mean_min']:.1f}m)")
    for var in VARIANTS:
        pts = get_curve("default", var)
        if not pts:
            continue
        mk, ls, dj = VARIANT_STYLES[var]
        xs = [p["sims"] * dj for p in pts]
        ys = np.array([p["cens_mean_min"] for p in pts])
        lo = np.maximum(0.0, ys - np.array([p["cens_ci95"][0] for p in pts]))
        hi = np.maximum(0.0, np.array([p["cens_ci95"][1] for p in pts]) - ys)
        ax.errorbar(xs, ys, yerr=[lo, hi], marker=mk, ls=ls, lw=1.8, ms=5.5, capsize=3, color=VARIANT_COLORS[var], label=VARIANT_LABELS[var])
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 16])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_yticks([50, 70, 90, 110, 120])
    ax.set_ylim(45, 134)
    ax.grid(alpha=0.25)
    ax.set_title("B. Mean Censored 2-Hour Wonder Time vs. Rollout Iterations", loc="left", fontweight="bold")
    ax.set_xlabel("Rollout Iterations per Decision (--p1-sims)")
    ax.set_ylabel("Mean Censored Time (min; lower = faster)")
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.92)

    # Panel C: Per-Game Wall Cost vs sims
    ax = axes[1, 0]
    if prior_pts:
        pr = prior_pts[0]
        ax.axhline(pr["wall_mean_s"], color=VARIANT_COLORS["prior"], ls="--", lw=1.4,
                   label=f"Checklist Prior (0 sims: {pr['wall_mean_s']:.1f}s)")
    for var in VARIANTS:
        pts = get_curve("default", var)
        if not pts:
            continue
        mk, ls, dj = VARIANT_STYLES[var]
        xs = [p["sims"] * dj for p in pts]
        ys = np.array([p["wall_mean_s"] for p in pts])
        lo = np.maximum(0.0, ys - np.array([p["wall_ci95"][0] for p in pts]))
        hi = np.maximum(0.0, np.array([p["wall_ci95"][1] for p in pts]) - ys)
        ax.errorbar(xs, ys, yerr=[lo, hi], marker=mk, ls=ls, lw=1.8, ms=5.5, capsize=3, color=VARIANT_COLORS[var], label=VARIANT_LABELS[var])
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 16])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(alpha=0.25)
    ax.set_title("C. Compute Wall Time per 2h Game (DESPOT >150s–240s Timeout Excluded)", loc="left", fontweight="bold", fontsize=9.8)
    ax.set_xlabel("Rollout Iterations per Decision (--p1-sims)")
    ax.set_ylabel("Mean Wall Seconds per 2h Game")
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.92)

    # Panel D: Micro-Prior Amplification (Default vs CEM vs v16b Hill-s5) at 0 sims vs 4 sims
    ax = axes[1, 1]
    micro_groups = [("default", "Default Micro Prior"), ("cem", "Tournament CEM Prior"), ("v16b", "v16b Hill-s5 (Wave 2 Best)")]
    arms = [
        ("prior", 0, "0-sim Checklist Prior", "#4b5563"),
        ("dpw", 4, "MCTS-DPW (4 sims)", "#059669"),
        ("pomcp", 4, "POMCP (4 sims)", "#7c3aed"),
    ]
    gx = np.arange(len(micro_groups))
    width = 0.24
    for j, (var, sims, albl, col) in enumerate(arms):
        means, lo, hi = [], [], []
        for mtag, _ in micro_groups:
            pts = [c for c in summary["cells"] if c["micro"] == mtag and c["variant"] == var and c["sims"] == sims]
            if pts:
                c = pts[0]
                means.append(c["cens_mean_min"])
                lo.append(max(0.0, c["cens_mean_min"] - c["cens_ci95"][0]))
                hi.append(max(0.0, c["cens_ci95"][1] - c["cens_mean_min"]))
            else:
                means.append(0.0); lo.append(0.0); hi.append(0.0)
        bars = ax.bar(gx + (j - 1) * width, means, width, yerr=[lo, hi], capsize=3, color=col, alpha=0.88, label=albl)
        for bx, val, hi_err in zip(gx + (j - 1) * width, means, hi):
            if val > 0:
                ax.text(bx, val + hi_err + 1.5, f"{val:.1f}m", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(120.0, color="#9ca3af", ls=":", lw=1.0, alpha=0.85)
    ax.set_xticks(gx)
    ax.set_xticklabels([lbl for _, lbl in micro_groups], fontsize=8.8)
    ax.set_yticks([0, 30, 60, 90, 120])
    ax.set_ylim(0, 148)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("D. Micro-Prior Amplification: Does Online Search Help Strong Priors?", loc="left", fontweight="bold", fontsize=9.8)
    ax.set_ylabel("Mean Censored 2h Time (min; lower = faster)")
    ax.legend(fontsize=7.6, loc="upper right", ncol=2, framealpha=0.94)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "wave3_rollout_scaling_ci.png", dpi=180)
    plt.close(fig)


def build_jobs_for_seed(seed_idx: int, ed_seed: int, sim_seed: int, vecs: dict[str, str]) -> list[dict]:
    jobs = []
    for stem, cid, civ, clabel, map_rank in STRATIFIED_6:
        # 1) 0-sim prior baselines across all 3 micro vectors
        for mtag in ("default", "cem", "v16b"):
            jobs.append({
                "seed_idx": seed_idx, "editor_seed": ed_seed, "sim_seed": sim_seed,
                "map_stem": stem, "cluster_id": cid, "civ": civ, "cluster_label": clabel, "map_rank": map_rank,
                "micro_tag": mtag, "micro_path": vecs[mtag], "variant": "prior", "sims": 0,
            })
        # 2) Default-micro scaling curves
        plan = {
            "dpw": [1, 4, 8, 16],
            "pomcp": [1, 4, 8, 16],
            "standard": [1, 4, 8],
            "pw": [4, 8],
        }
        for var, slist in plan.items():
            for sims in slist:
                jobs.append({
                    "seed_idx": seed_idx, "editor_seed": ed_seed, "sim_seed": sim_seed,
                    "map_stem": stem, "cluster_id": cid, "civ": civ, "cluster_label": clabel, "map_rank": map_rank,
                    "micro_tag": "default", "micro_path": "", "variant": var, "sims": sims,
                })
        # 3) Micro-prior amplification test at sims=4
        for mtag in ("cem", "v16b"):
            for var in ("dpw", "pomcp"):
                jobs.append({
                    "seed_idx": seed_idx, "editor_seed": ed_seed, "sim_seed": sim_seed,
                    "map_stem": stem, "cluster_id": cid, "civ": civ, "cluster_label": clabel, "map_rank": map_rank,
                    "micro_tag": mtag, "micro_path": vecs[mtag], "variant": var, "sims": 4,
                })
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vecs = ensure_micro_vecs()
    jsonl_path = OUT_DIR / "wave3_rollout_games.jsonl"

    done_keys = set()
    records = []
    if jsonl_path.exists():
        pruned_timeout = 0
        for line in open(jsonl_path):
            if line.strip():
                r = json.loads(line)
                if r.get("timeout"):
                    pruned_timeout += 1
                    continue
                records.append(r)
                done_keys.add((r["micro_tag"], r["variant"], r["sims"], r["map_stem"], r["seed_idx"]))
        if pruned_timeout and not args.plot_only:
            with open(jsonl_path, "w") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
            print(f"[Wave 3] Pruned {pruned_timeout} prior timeout rows for retry", flush=True)

    if args.plot_only:
        if records:
            summarize_and_plot(records, OUT_DIR)
        return

    for seed_idx, (ed_seed, sim_seed) in enumerate(SEEDS[:args.n_seeds]):
        jobs = build_jobs_for_seed(seed_idx, ed_seed, sim_seed, vecs)
        todo = [j for j in jobs if (j["micro_tag"], j["variant"], j["sims"], j["map_stem"], j["seed_idx"]) not in done_keys]
        if not todo:
            print(f"[Wave 3] Skipping seed_idx={seed_idx} (already complete)", flush=True)
            continue

        # LPT scheduling: highest sims first, slowest clusters first
        todo.sort(key=lambda j: (-j["sims"], j["map_rank"]))
        t0 = time.time()
        print(f"[Wave 3] Running seed_idx={seed_idx} (editor=#{ed_seed}, sim={sim_seed}, {len(todo)} games on {args.workers} workers, timeout={args.timeout}s)...", flush=True)
        done_batch = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex, open(jsonl_path, "a") as f:
            futs = [ex.submit(run_one, j, args.timeout) for j in todo]
            for fut in as_completed(futs):
                row = fut.result()
                f.write(json.dumps(row) + "\n")
                f.flush()
                records.append(row)
                done_keys.add((row["micro_tag"], row["variant"], row["sims"], row["map_stem"], row["seed_idx"]))
                done_batch += 1
                if done_batch % 12 == 0 or done_batch == len(todo):
                    print(f"[Wave 3]   seed_idx={seed_idx}: {done_batch}/{len(todo)} games ({time.time() - t0:.1f}s)", flush=True)

        summarize_and_plot(records, OUT_DIR)
        print(f"[Wave 3] Completed seed_idx={seed_idx} in {time.time() - t0:.1f}s (total games={len(records)})", flush=True)


if __name__ == "__main__":
    main()
