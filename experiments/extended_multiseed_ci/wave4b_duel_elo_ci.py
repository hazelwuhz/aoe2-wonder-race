#!/usr/bin/env python3
"""Wave 4B: Extended Multi-Seed Side-Swapped 1v1 Head-to-Head Elo Tournament & Solo-vs-1v1 Correlation.

Runs a complete side-swapped 8-policy 1v1 Round-Robin using `aoe2sim evalvecs --players 2`:
  1. v16b_hill_s5      (Wave 2 Champion)
  2. w4a_champion      (Wave 4A Multi-Seed Best Policy)
  3. all_fixes         (Baseline All-Fixes Vector)
  4. t24_ps_cem        (#125 Tournament CEM Champion)
  5. v15_fixes_s5      (v15 Search Seed 5/6)
  6. v15_hill_pool8    (v15 Hill Pool-8)
  7. hill_topk_b4      (v11 Hill Top-K B=4)
  8. hill_weighted_b4  (v11 Weighted Hill B=4)

Across all 6 PCA cluster maps x `--n-layouts` editor layouts (`#0, #1` -> 12 matched tasks = 24
side-swapped duels per pair = 672 directional inter-policy duels + 96 clone seat-symmetry duels),
plus matching Solo (`--players 1`) evaluation on the identical task grid.
Computes MLE Bradley-Terry Elo ratings with 1,000-sample paired bootstrap 95% CIs and
Spearman rank correlation against Solo performance.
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
from scipy.optimize import minimize
from scipy.stats import spearmanr

ROOT = Path("/Users/hazelwu/Desktop/CS 238/final project/aoe nov 12/aoe2_exp_wt")
BIN = ROOT / "build-exp/aoe2sim"
OUT_DIR = ROOT / "experiments/extended_multiseed_ci"
VDIR = ROOT / "results_v11/vectors"

STRATIFIED_6 = [
    ("mountain_pass", 0, "mongols", "C0: Mountain"),
    ("ctr_random", 1, "celts", "C1: Open/Nomad"),
    ("ctr_monsoon", 2, "generic", "C2: Monsoon"),
    ("oasis", 3, "franks", "C3: Oasis"),
    ("fortress", 4, "chinese", "C4: Fortified"),
    ("mired", 5, "goths", "C5: Wetland"),
]

LAYOUT_SEEDS = [
    (0, 7400),
    (1, 7401),
    (2, 7402),
]

POLICY_SPECS = [
    ("v16b_hill_s5", "v16b Hill-s5 (Wave 2 #1)", "#059669", VDIR / "best_v16b_search_s5_s6.txt"),
    ("w4a_champion", "Wave 4A Opt Champion", "#dc2626", OUT_DIR / "w4a_champion.vec"),
    ("all_fixes", "Baseline (All Fixes)", "#6b7280", VDIR / "all_fixes.vec"),
    ("t24_ps_cem", "Tournament CEM (#125)", "#2563eb", OUT_DIR / "t24_cem_global.vec"),
    ("v15_fixes_s5", "v15 Fixes Search s5", "#0d9488", VDIR / "best_v15_fixes_s5_s6.txt"),
    ("v15_hill_pool8", "v15 Hill Pool-8", "#0891b2", VDIR / "best_v15_hill_pool8.txt"),
    ("hill_topk_b4", "Hill Top-K B=4 (v11)", "#7c3aed", VDIR / "hill_topk_b4.vec"),
    ("hill_weighted_b4", "Weighted Hill B=4 (v11)", "#d97706", VDIR / "hill_weighted_b4.vec"),
]


def load_vec_119(path: Path) -> list[float]:
    lines = [l.strip() for l in path.read_text().splitlines() if l.strip()]
    vals = [float(x) for x in lines[0].split()]
    if len(vals) != 119:
        raise ValueError(f"{path} expected 119 dims, got {len(vals)}")
    return vals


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


def fit_bradley_terry_elo(n_players: int, pair_wins: np.ndarray, reg: float = 1e-3) -> np.ndarray:
    """Fit regularized Bradley-Terry log-strengths (theta) from directional win matrix W[i,j] (fractional wins of i over j)."""
    def loss(theta: np.ndarray) -> float:
        # zero-sum gauge via weak quadratic prior
        val = 0.5 * reg * float(np.sum(theta * theta))
        diff = theta[:, None] - theta[None, :]
        # log(1 + exp(-diff)) = logaddexp(0, -diff)
        log_p = -np.logaddexp(0.0, -diff)
        off = ~np.eye(n_players, dtype=bool)
        val -= float(np.sum(pair_wins[off] * log_p[off]))
        return val

    res = minimize(loss, np.zeros(n_players), method="BFGS")
    theta = res.x - np.mean(res.x)
    # Convert natural-log strengths to base-10 Elo scale (1500 + 400 / ln(10) * theta)
    return 1500.0 + (400.0 / np.log(10.0)) * theta


def run_duel_batch_for_opp(
    all_vecs_file: Path,
    names: list[str],
    opp_idx: int,
    opp_vec: list[float],
    tasks_spec: str,
    task_meta: list[dict],
    threads: int,
) -> list[dict]:
    opp_file = OUT_DIR / f"_tmp_opp_{opp_idx}.vec"
    tmp_out = OUT_DIR / f"_tmp_wave4b_opp_{opp_idx}.jsonl"
    opp_file.write_text(" ".join(repr(x) for x in opp_vec) + "\n")
    cmd = [
        str(BIN), "evalvecs",
        "--vectors", str(all_vecs_file),
        "--tasks", tasks_spec,
        "--seconds", "7200",
        "--threads", str(threads),
        "--players", "2",
        "--player-side", "1",
        "--opponent-vector", str(opp_file),
        "--out", str(tmp_out),
    ]
    t0 = time.time()
    print(f"[Wave 4B] Running 1v1 round opp={names[opp_idx]} ({len(names)*len(task_meta)} duels)...", flush=True)
    subprocess.run(cmd, check=True)

    rows = []
    opp_name = names[opp_idx]
    for line in open(tmp_out):
        if not line.strip():
            continue
        rec = json.loads(line)
        p1_idx = rec["cand"]
        p1_name = names[p1_idx]
        tm = task_meta[rec["task"]]
        g = rec["game"]
        w1 = g.get("wonder")
        et = float(g.get("end_time", 7200.0))
        if w1 is not None:
            winner = 1
            score_p1 = 1.0
        elif et < 7199.0:
            winner = 2
            score_p1 = 0.0
        else:
            winner = 0
            score_p1 = 0.5
        rows.append({
            "p1": p1_name,
            "p2": opp_name,
            "p1_idx": p1_idx,
            "p2_idx": opp_idx,
            "self_play": (p1_idx == opp_idx),
            "winner": winner,
            "score_p1": score_p1,
            "p1_wonder": w1,
            "end_time": et,
            "p1_fitness": g["fitness"],
            "p1_age": g["age"],
            **tm,
        })
    opp_file.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    print(f"[Wave 4B]   Done opp={opp_name} in {time.time()-t0:.1f}s", flush=True)
    return rows


def run_solo_eval(all_vecs_file: Path, names: list[str], tasks_spec: str, task_meta: list[dict], threads: int) -> list[dict]:
    tmp_out = OUT_DIR / "_tmp_wave4b_solo.jsonl"
    cmd = [
        str(BIN), "evalvecs",
        "--vectors", str(all_vecs_file),
        "--tasks", tasks_spec,
        "--seconds", "7200",
        "--threads", str(threads),
        "--players", "1",
        "--out", str(tmp_out),
    ]
    t0 = time.time()
    print(f"[Wave 4B] Running matched Solo evaluation ({len(names)*len(task_meta)} games)...", flush=True)
    subprocess.run(cmd, check=True)
    rows = []
    for line in open(tmp_out):
        if not line.strip():
            continue
        rec = json.loads(line)
        tm = task_meta[rec["task"]]
        g = rec["game"]
        rows.append({
            "policy": names[rec["cand"]],
            "wonder": g.get("wonder"),
            "fitness": g["fitness"],
            "age": g["age"],
            **tm,
        })
    tmp_out.unlink(missing_ok=True)
    print(f"[Wave 4B]   Done Solo eval in {time.time()-t0:.1f}s", flush=True)
    return rows


def summarize_and_plot(duel_rows: list[dict], solo_rows: list[dict], active_specs: list[tuple], out_dir: Path):
    names = [s[0] for s in active_specs]
    labels = {s[0]: s[1] for s in active_specs}
    colors = {s[0]: s[2] for s in active_specs}
    idx_map = {nm: i for i, nm in enumerate(names)}
    N = len(names)

    inter = [r for r in duel_rows if not r["self_play"]]
    self_rows = [r for r in duel_rows if r["self_play"]]

    # Pairwise fractional wins W[i, j]
    W = np.zeros((N, N), dtype=float)
    G = np.zeros((N, N), dtype=float)
    for r in inter:
        i, j = idx_map[r["p1"]], idx_map[r["p2"]]
        sp1 = float(r["score_p1"])
        W[i, j] += sp1
        W[j, i] += (1.0 - sp1)
        G[i, j] += 1.0
        G[j, i] += 1.0

    elo_est = fit_bradley_terry_elo(N, W)

    # Paired bootstrap over (unordered pair, task) units so P1/P2 seat swaps resample symmetrically
    paired_units: dict[tuple[int, int, str, int], list[dict]] = {}
    for r in inter:
        i, j = idx_map[r["p1"]], idx_map[r["p2"]]
        a, b = (i, j) if i < j else (j, i)
        paired_units.setdefault((a, b, r["map_stem"], r["editor_seed"]), []).append(r)
    unit_list = list(paired_units.values())

    rng = np.random.default_rng(42)
    n_boot = 800
    boot_elos = np.zeros((n_boot, N), dtype=float)
    for b_i in range(n_boot):
        Wb = np.zeros((N, N), dtype=float)
        picks = rng.integers(0, len(unit_list), size=len(unit_list))
        for pi in picks:
            for r in unit_list[pi]:
                i, j = idx_map[r["p1"]], idx_map[r["p2"]]
                sp1 = float(r["score_p1"])
                Wb[i, j] += sp1
                Wb[j, i] += (1.0 - sp1)
        boot_elos[b_i] = fit_bradley_terry_elo(N, Wb)

    elo_lo = np.percentile(boot_elos, 2.5, axis=0)
    elo_hi = np.percentile(boot_elos, 97.5, axis=0)

    # Solo metrics
    solo_stats = {}
    for nm in names:
        sub = [r for r in solo_rows if r["policy"] == nm]
        cen = np.array([(r["wonder"] / 60.0 if r["wonder"] is not None else 120.0) for r in sub])
        fit = np.array([r["fitness"] for r in sub])
        w2 = sum(1 for r in sub if r["wonder"] is not None)
        cm, c_lo, c_hi = bootstrap_ci(cen, np.mean)
        fm, f_lo, f_hi = bootstrap_ci(fit, np.mean)
        solo_stats[nm] = {
            "n": len(sub),
            "w2h_rate": round(w2 / len(sub), 4) if sub else 0.0,
            "cens_mean_min": round(cm, 2) if cm is not None else None,
            "cens_ci95": [round(c_lo, 2), round(c_hi, 2)] if cm is not None else None,
            "fitness_mean": round(fm, 4) if fm is not None else None,
            "fitness_ci95": [round(f_lo, 4), round(f_hi, 4)] if fm is not None else None,
        }

    # Seat symmetry check across self-play & inter-policy matches
    p1_inter_score = float(np.mean([r["score_p1"] for r in inter])) if inter else 0.5
    p1_self_score = float(np.mean([r["score_p1"] for r in self_rows])) if self_rows else 0.5

    # Spearman rho between Solo fitness and 1v1 Elo (and bootstrap CI)
    solo_fits = np.array([solo_stats[nm]["fitness_mean"] for nm in names])
    solo_cens = np.array([solo_stats[nm]["cens_mean_min"] for nm in names])
    rho_fit, p_fit = spearmanr(solo_fits, elo_est)
    rho_time, p_time = spearmanr(-solo_cens, elo_est)

    summary = {
        "n_inter_duels": len(inter),
        "n_self_duels": len(self_rows),
        "n_solo_games": len(solo_rows),
        "seat_symmetry": {
            "inter_p1_mean_score": round(p1_inter_score, 4),
            "clone_p1_mean_score": round(p1_self_score, 4),
        },
        "spearman_solo_fitness_vs_elo": {"rho": round(float(rho_fit), 4), "p": round(float(p_fit), 4)},
        "spearman_solo_speed_vs_elo": {"rho": round(float(rho_time), 4), "p": round(float(p_time), 4)},
        "rankings": [],
        "pairwise_win_pct": {},
    }
    for i, nm in enumerate(names):
        tot_w = float(np.sum(W[i]))
        tot_g = float(np.sum(G[i]))
        summary["rankings"].append({
            "policy": nm,
            "label": labels[nm],
            "elo": round(float(elo_est[i]), 1),
            "elo_ci95": [round(float(elo_lo[i]), 1), round(float(elo_hi[i]), 1)],
            "duel_score_pct": round(100.0 * tot_w / max(1.0, tot_g), 2),
            "duel_games": int(tot_g),
            "solo": solo_stats[nm],
        })
        summary["pairwise_win_pct"][nm] = {
            names[j]: (round(100.0 * W[i, j] / G[i, j], 1) if G[i, j] > 0 else None)
            for j in range(N)
        }
    summary["rankings"].sort(key=lambda d: -d["elo"])
    (out_dir / "wave4b_duel_elo_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Build 4-panel plot
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6), dpi=180)
    n_layouts = len({r["editor_seed"] for r in duel_rows})
    fig.suptitle(
        f"Wave 4B: Side-Swapped 1v1 Head-to-Head Elo Tournament & Solo-to-1v1 Transfer\n"
        f"({len(inter)} Inter-Policy 1v1 Duels + {len(self_rows)} Clone Checks + {len(solo_rows)} Solo Games; 6 PCA Clusters x {n_layouts} Layouts, 95% CIs)",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )

    ord_ranks = summary["rankings"]
    ord_names = [d["policy"] for d in ord_ranks]

    # Panel A: 1v1 Bradley-Terry Elo Ranking with 95% Paired Bootstrap CI
    ax = axes[0, 0]
    y = np.arange(len(ord_ranks))
    elos = np.array([d["elo"] for d in ord_ranks])
    elo_l = np.maximum(0.0, elos - np.array([d["elo_ci95"][0] for d in ord_ranks]))
    elo_h = np.maximum(0.0, np.array([d["elo_ci95"][1] for d in ord_ranks]) - elos)
    ax.axvline(1500.0, color="#9ca3af", ls="--", lw=1.0)
    ax.barh(y, elos, xerr=[elo_l, elo_h], color=[colors[d["policy"]] for d in ord_ranks], height=0.6, capsize=3, alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels([d["label"] for d in ord_ranks])
    ax.invert_yaxis()
    xmin = min(1300.0, float(min(d["elo_ci95"][0] for d in ord_ranks)) - 30.0)
    xmax = max(1720.0, float(max(d["elo_ci95"][1] for d in ord_ranks)) + 115.0)
    ax.set_xlim(xmin, xmax)
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("A. 1v1 Bradley-Terry Elo (Paired Cluster Bootstrap 95% CI)", loc="left", fontweight="bold")
    ax.set_xlabel("1v1 Head-to-Head Elo Rating (Centered at 1500)")
    for i, d in enumerate(ord_ranks):
        ax.text(d["elo_ci95"][1] + 8.0, i, f"{d['elo']:.0f} ({d['duel_score_pct']:.1f}%)", va="center", fontsize=8.3, fontweight="bold")

    # Panel B: Pairwise 1v1 Win-Rate Matrix (sorted by Elo)
    ax = axes[0, 1]
    mat = np.full((N, N), np.nan)
    for r_i, na in enumerate(ord_names):
        for c_j, nb in enumerate(ord_names):
            if r_i != c_j:
                mat[r_i, c_j] = summary["pairwise_win_pct"][na][nb]
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(N))
    ax.set_yticks(np.arange(N))
    short_n = [labels[nm].split(" (")[0] for nm in ord_names]
    ax.set_xticklabels(short_n, rotation=32, ha="right", fontsize=7.8)
    ax.set_yticklabels(short_n, fontsize=7.8)
    for r_i in range(N):
        for c_j in range(N):
            if r_i == c_j:
                ax.text(c_j, r_i, "—", ha="center", va="center", color="#6b7280", fontsize=9)
            else:
                v = mat[r_i, c_j]
                if not np.isnan(v):
                    ax.text(c_j, r_i, f"{v:.0f}%", ha="center", va="center", color="black" if 25 < v < 75 else "white", fontsize=7.6, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03, label="Row Win Score (%)")
    ax.set_title("B. Pairwise Side-Swapped 1v1 Score Matrix", loc="left", fontweight="bold")

    # Panel C: Solo Speed vs 1v1 Elo Correlation
    ax = axes[1, 0]
    label_offsets = {
        "v16b_hill_s5": (6, 4),
        "v15_fixes_s5": (-18, 7),
        "w4a_champion": (-120, 6),
        "t24_ps_cem": (-98, 5),
        "all_fixes": (6, 5),
        "v15_hill_pool8": (-95, 5),
        "hill_topk_b4": (-95, -11),
        "hill_weighted_b4": (6, 4),
    }
    for d in ord_ranks:
        nm = d["policy"]
        sc = d["solo"]["cens_mean_min"]
        sc_lo, sc_hi = d["solo"]["cens_ci95"]
        el = d["elo"]
        el_lo, el_hi = d["elo_ci95"]
        ax.errorbar(
            sc, el,
            xerr=[[max(0.0, sc - sc_lo)], [max(0.0, sc_hi - sc)]],
            yerr=[[max(0.0, el - el_lo)], [max(0.0, el_hi - el)]],
            fmt="o", ms=7, capsize=2.8, color=colors[nm], label=labels[nm],
        )
        dx, dy = label_offsets.get(nm, (5, 4))
        ax.annotate(labels[nm].split(" (")[0], (sc, el), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, fontweight="bold")
    ax.invert_xaxis()
    ax.grid(alpha=0.25)
    ax.set_xlabel("Solo Mean Censored 2h Wonder Time (min; right = faster)")
    ax.set_ylabel("1v1 Head-to-Head Elo Rating")
    ax.set_title(
        f"C. Solo Speed vs. 1v1 Elo (Spearman rho = {rho_time:+.3f}, p = {p_time:.3f})",
        loc="left", fontweight="bold",
    )

    # Panel D: Seat Fairness & Cluster 1v1 Decisiveness (Win vs Draw vs P1/P2 balance)
    ax = axes[1, 1]
    c_labels = [cl for _, _, _, cl in STRATIFIED_6]
    p1_wr, p2_wr, dr_r = [], [], []
    for stem, _, _, _ in STRATIFIED_6:
        sub = [r for r in inter if r["map_stem"] == stem]
        n = max(1, len(sub))
        p1_wr.append(100.0 * sum(1 for r in sub if r["winner"] == 1) / n)
        p2_wr.append(100.0 * sum(1 for r in sub if r["winner"] == 2) / n)
        dr_r.append(100.0 * sum(1 for r in sub if r["winner"] == 0) / n)
    cx = np.arange(len(STRATIFIED_6))
    ax.bar(cx, p1_wr, width=0.58, color="#2563eb", label="Player 1 Wins")
    ax.bar(cx, p2_wr, bottom=p1_wr, width=0.58, color="#dc2626", label="Player 2 Wins")
    ax.bar(cx, dr_r, bottom=np.array(p1_wr) + np.array(p2_wr), width=0.58, color="#9ca3af", label="2h Timeout Draw")
    ax.set_xticks(cx)
    ax.set_xticklabels([f"{cl}\n({st})" for st, _, _, cl in STRATIFIED_6], fontsize=7.6)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylabel("Outcome Share (%)")
    ax.set_title(
        f"D. 1v1 Outcomes by Cluster & Seat Symmetry (P1 Score={p1_inter_score*100:.1f}%, Clone={p1_self_score*100:.1f}%)",
        loc="left", fontweight="bold", fontsize=9.2,
    )
    ax.legend(fontsize=7.8, loc="upper right", ncol=3, framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "wave4b_duel_elo_ci.png", dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-layouts", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    active_specs = [(nm, lbl, col, p) for (nm, lbl, col, p) in POLICY_SPECS if p.exists()]
    names = [s[0] for s in active_specs]
    vecs = [load_vec_119(s[3]) for s in active_specs]

    all_vecs_file = OUT_DIR / "_tmp_wave4b_all.vecs"
    all_vecs_file.write_text("\n".join(" ".join(repr(x) for x in v) for v in vecs) + "\n")

    tasks = []
    task_meta = []
    for ed, sim in LAYOUT_SEEDS[:args.n_layouts]:
        for stem, cid, civ, clabel in STRATIFIED_6:
            tasks.append(f"{stem}#{ed}@{sim}:{civ}")
            task_meta.append({"map_stem": stem, "cluster_id": cid, "civ": civ, "cluster_label": clabel, "editor_seed": ed, "sim_seed": sim})
    tasks_spec = ",".join(tasks)

    duels_jsonl = OUT_DIR / "wave4b_duel_matches.jsonl"
    solo_jsonl = OUT_DIR / "wave4b_solo_matches.jsonl"

    duel_rows = []
    done_opps = set()
    if duels_jsonl.exists():
        for line in open(duels_jsonl):
            if line.strip():
                r = json.loads(line)
                duel_rows.append(r)
                done_opps.add(r["p2"])

    solo_rows = []
    if solo_jsonl.exists():
        for line in open(solo_jsonl):
            if line.strip():
                solo_rows.append(json.loads(line))

    if args.plot_only:
        all_vecs_file.unlink(missing_ok=True)
        if duel_rows and solo_rows:
            summarize_and_plot(duel_rows, solo_rows, active_specs, OUT_DIR)
        return

    if len(solo_rows) < len(names) * len(tasks):
        solo_rows = run_solo_eval(all_vecs_file, names, tasks_spec, task_meta, args.threads)
        solo_jsonl.write_text("\n".join(json.dumps(r) for r in solo_rows) + "\n")

    for opp_idx, opp_name in enumerate(names):
        if opp_name in done_opps and sum(1 for r in duel_rows if r["p2"] == opp_name) >= len(names) * len(tasks):
            print(f"[Wave 4B] Skipping opp={opp_name} (already checkpointed)", flush=True)
            continue
        new_rows = run_duel_batch_for_opp(all_vecs_file, names, opp_idx, vecs[opp_idx], tasks_spec, task_meta, args.threads)
        with open(duels_jsonl, "a") as f:
            for r in new_rows:
                f.write(json.dumps(r) + "\n")
        duel_rows.extend(new_rows)
        summarize_and_plot(duel_rows, solo_rows, active_specs, OUT_DIR)

    all_vecs_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
