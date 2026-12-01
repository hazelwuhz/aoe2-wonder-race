#!/usr/bin/env python3
"""Master Sequential Experiment Queue Runner (Ordered Strictly by Increasing Expected Wall-Clock Time).
Waits for 8-Way FFA Pilot (`FFA8_SUMMARY.json`), then runs all remaining 2-hour upgrades, 3-Way ANOVA,
3-seed replications, extra Transfer-of-Learning carried-Elo rounds, and 2-hour 24-Algorithm Solo
Tournament reruns strictly one-at-a-time at a RAM-safe core cap (default 10 of 14 cores, live via cores.txt).

Every single stage writes incremental JSONL checkpoints and is 100% resumable.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
import numpy as np

BASE = Path("/home/w/academics/CGOE/AA228/final project/experiment visuals/wonder-v3/mini-script-priors/followup/equal_budget_arms")
UP_DIR = BASE / "upgraded_ablations"
T24_DIR = BASE / "tournament_24"
TE_DIR = BASE / "transfer_elo"
MQ_DIR = BASE / "master_queue"
MQ_DIR.mkdir(parents=True, exist_ok=True)
STATUS_JSON = MQ_DIR / "MASTER_QUEUE_STATUS.json"

for p in (BASE, UP_DIR, TE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common_upgraded as cu  # noqa: E402
import tournament_24_algos as t24  # noqa: E402
import u3_upgraded_arms as u3  # noqa: E402
import transfer_elo_runner as te  # noqa: E402


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_status() -> dict:
    if STATUS_JSON.exists():
        return json.loads(STATUS_JSON.read_text())
    return {"started_at": now_iso(), "steps": {}}


def save_status(st: dict):
    STATUS_JSON.write_text(json.dumps(st, indent=2))


def live_cores(cap: int = 10) -> int:
    cf = UP_DIR / "cores.txt"
    if cf.exists():
        try:
            v = int(cf.read_text().strip())
            if 1 <= v <= 12:
                return min(v, cap)
        except Exception:
            pass
    return cap


# ----------------------------------------------------------------------
# STEP 1: Track U1 Part A (2-Hour Upgrade: 10 civs x 6 clusters x 2 probes)
# ----------------------------------------------------------------------
def step_01_u1_part_a_2h(cores_cap: int):
    out_dir = MQ_DIR / "step01_u1_part_a_2h"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "U1_PART_A_2H_SUMMARY.json"
    if sum_p.exists():
        return
    sp = cu.build_stratified_ablation_split()
    maps_6 = sp["eval_10"][:6]  # 1 representative map per PCA cluster
    rng = np.random.default_rng(2026101)
    probes = [t24.from_unit(rng.uniform(0.0, 1.0, size=119)) for _ in range(2)]
    tasks = [(m["map"], 7500 + mi, c) for mi, m in enumerate(maps_6) for c in cu.CIVS_10]
    res, wall, _ = t24.eval_vectors_tasks(probes, tasks, seconds=7200, threads=live_cores(cores_cap), tag="u1a2h")
    rows = []
    for pi in range(2):
        for ti, (mp, sd, cv) in enumerate(tasks):
            g = res[pi][ti]
            w = g.get("wonder")
            rows.append({"probe": pi, "map": mp, "civ": cv, "wonder": w, "age": g.get("age"), "fitness": g.get("fitness")})
    (out_dir / "u1_part_a_2h_games.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    by_map = {m["map"]: float(np.mean([1.0 if (r["wonder"] and r["wonder"] > 0) else 0.0 for r in rows if r["map"] == m["map"]])) for m in maps_6}
    by_civ = {c: float(np.mean([1.0 if (r["wonder"] and r["wonder"] > 0) else 0.0 for r in rows if r["civ"] == c])) for c in cu.CIVS_10}
    sum_p.write_text(json.dumps({
        "n_games": len(rows), "wall_s": round(wall, 1),
        "var_w2h_across_maps": round(float(np.var(list(by_map.values()))), 6),
        "var_w2h_across_civs": round(float(np.var(list(by_civ.values()))), 6),
        "by_map": by_map, "by_civ": by_civ,
    }, indent=2))


# ----------------------------------------------------------------------
# STEP 2: 3-Way Map x Civilization x Algorithm ANOVA (Top-6 x 10 civs x 6 clusters = 360 games)
# ----------------------------------------------------------------------
def step_02_three_way_anova(cores_cap: int):
    out_dir = MQ_DIR / "step02_three_way_anova"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "THREE_WAY_ANOVA_SUMMARY.json"
    if sum_p.exists():
        return
    sp = cu.build_stratified_ablation_split()
    maps_6 = [m["map"] for m in sp["eval_10"][:6]]
    t24_sum = json.loads((T24_DIR / "TOURNAMENT_24_SUMMARY.json").read_text())
    r4_init = np.array(json.loads((T24_DIR / "round_4/init_vector.json").read_text())["best_vec"], dtype=float)
    init_vp = out_dir / "r4_init.vec"
    init_vp.write_text(" ".join(f"{float(x):.6f}" for x in r4_init) + "\n")

    # Top-6 finalists from Seed 0 Tournament
    cem_vp = out_dir / "ps_cem.vec"
    cem_vp.write_text(" ".join(f"{float(x):.6f}" for x in t24_sum["final_global_selection"]["selected_global_vec"]) + "\n")
    spsa_vp = out_dir / "ps_spsa.vec"
    spsa_vp.write_text(" ".join(f"{float(x):.6f}" for x in json.loads((T24_DIR / "round_5/ps_spsa.json").read_text())["best_vec"]) + "\n")
    ga_vp = out_dir / "ps_genetic.vec"
    ga_vp.write_text(" ".join(f"{float(x):.6f}" for x in json.loads((T24_DIR / "round_3/ps_genetic.json").read_text())["best_vec"]) + "\n")
    qtab_ckpt = json.loads((T24_DIR / "round_4/rl_q_tab.json").read_text())["best_ckpt_path"]

    agents = {
        "ps_cem":        {"type": "vec", "path": str(cem_vp)},
        "ps_spsa":       {"type": "vec", "path": str(spsa_vp)},
        "rl_q_tab":      {"type": "rl",  "path": str(qtab_ckpt)},
        "plan_pomcp":    {"type": "mcts", "variant": "pomcp", "micro": str(init_vp), "sims": 4, "depth": 2, "lookahead": 60, "interval": 60, "particles": 4},
        "plan_mcts_dpw": {"type": "mcts", "variant": "mcts_dpw", "micro": str(init_vp), "sims": 4, "depth": 2, "lookahead": 60, "interval": 60, "particles": 4},
        "ps_genetic":    {"type": "vec", "path": str(ga_vp)},
    }

    jl = out_dir / "anova_360_games.jsonl"
    done = {}
    if jl.exists():
        for line in jl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["algo"], r["map"], r["civ"])] = r

    jobs = [(a, mp, cv) for a in agents for mp in maps_6 for cv in cu.CIVS_10 if (a, mp, cv) not in done]

    def _run_cell(it):
        a, mp, cv = it
        res = te.run_duel_match(mp, 0, cv, 1, agents[a], None, horizon=7200, rng_seed=8800)
        p1 = res.get("p1", {})
        return {"algo": a, "map": mp, "civ": cv, "wonder": p1.get("wonder"), "age": p1.get("age"), "villagers": p1.get("villagers"), "fitness": p1.get("fitness"), "wall_s": res.get("wall_s", 0.0)}

    if jobs:
        with ThreadPoolExecutor(max_workers=live_cores(cores_cap)) as ex:
            for fut in as_completed([ex.submit(_run_cell, j) for j in jobs]):
                rec = fut.result()
                done[(rec["algo"], rec["map"], rec["civ"])] = rec
                with jl.open("a") as f:
                    f.write(json.dumps(rec) + "\n")

    all_r = list(done.values())
    by_algo = {a: round(float(np.mean([1.0 if (r["wonder"] and r["wonder"] > 0) else 0.0 for r in all_r if r["algo"] == a])), 4) for a in agents}
    by_civ  = {c: round(float(np.mean([1.0 if (r["wonder"] and r["wonder"] > 0) else 0.0 for r in all_r if r["civ"] == c])), 4) for c in cu.CIVS_10}
    by_map  = {m: round(float(np.mean([1.0 if (r["wonder"] and r["wonder"] > 0) else 0.0 for r in all_r if r["map"] == m])), 4) for m in maps_6}
    sum_p.write_text(json.dumps({"n_games": len(all_r), "by_algo_w2h": by_algo, "by_civ_w2h": by_civ, "by_map_w2h": by_map}, indent=2))


# ----------------------------------------------------------------------
# STEP 2B: Expanded Hyperparameter Sensitivity Sweep (for algorithms with n_trials=1 in Round 1)
# ----------------------------------------------------------------------
def step_02b_expanded_hp_sweep(cores_cap: int):
    """Run expanded multi-trial hyperparameter sweeps for algorithms that only had budget for 1 trial
    in Round 1 (ps_cem, ps_genetic, ps_hooke_jeeves, plan_pomcp, plan_mcts_dpw, plan_mcts, plan_mcts_pw)."""
    out_dir = MQ_DIR / "step02b_expanded_hp_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "EXPANDED_HP_SWEEP_SUMMARY.json"
    if sum_p.exists():
        return
    sp = cu.build_stratified_ablation_split()
    train_6 = cu.to_task_tuples(sp["train_6"])
    eval_10 = cu.to_task_tuples(sp["eval_10"])
    r1_init = np.array(json.loads((T24_DIR / "round_1/init_vector.json").read_text())["best_vec"], dtype=float)
    init_vp = out_dir / "r1_init.vec"
    init_vp.write_text(" ".join(f"{float(x):.6f}" for x in r1_init) + "\n")

    grids = {
        "ps_cem": [
            {"m_cands": 4, "m_elite": 2, "sigma0": 0.08},
            {"m_cands": 6, "m_elite": 2, "sigma0": 0.12},
            {"m_cands": 8, "m_elite": 3, "sigma0": 0.16},
            {"m_cands": 6, "m_elite": 2, "sigma0": 0.22},
        ],
        "ps_genetic": [
            {"m_cands": 4, "mut_std": 0.06},
            {"m_cands": 6, "mut_std": 0.10},
            {"m_cands": 8, "mut_std": 0.15},
            {"m_cands": 6, "mut_std": 0.20},
        ],
        "ps_hooke_jeeves": [
            {"step": 0.06, "decay": 0.80, "block": 2},
            {"step": 0.12, "decay": 0.85, "block": 2},
            {"step": 0.18, "decay": 0.85, "block": 3},
            {"step": 0.12, "decay": 0.70, "block": 4},
        ],
        "plan_pomcp": [
            {"sims": 2, "depth": 2, "particles": 2},
            {"sims": 4, "depth": 2, "particles": 4},
            {"sims": 6, "depth": 3, "particles": 6},
        ],
        "plan_mcts_dpw": [
            {"sims": 2, "depth": 2},
            {"sims": 4, "depth": 2},
            {"sims": 6, "depth": 3},
        ],
        "plan_mcts": [
            {"sims": 2, "depth": 2},
            {"sims": 4, "depth": 2},
            {"sims": 6, "depth": 3},
        ],
        "plan_mcts_pw": [
            {"sims": 2, "depth": 2},
            {"sims": 4, "depth": 2},
            {"sims": 6, "depth": 3},
        ],
    }

    jl = out_dir / "expanded_hp_results.jsonl"
    done = {}
    if jl.exists():
        for line in jl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["algo"], r["trial_idx"])] = r

    for algo, cfgs in grids.items():
        for ti, hp in enumerate(cfgs):
            if (algo, ti) in done:
                continue
            t0 = time.time()
            if algo.startswith("ps_"):
                vec, meta = te.train_ps_mode(algo, hp, r1_init, train_6, players=1, player_side=1, opp_vec_path=None, seed=3300 + ti * 17)
                res_ev, _, _ = t24.eval_vectors_tasks([vec], eval_10, seconds=7200, threads=live_cores(cores_cap), tag=f"hp_{algo}_{ti}")
                sm = t24.summarize_games(res_ev[0], H=7200.0)
                rec = {"algo": algo, "trial_idx": ti, "hp": hp, "w_2h_rate": sm["w_2h_rate"], "w_1h_rate": sm["w_1h_rate"], "wonder_median_s": sm["wonder_median_s"], "wall_s": round(time.time() - t0, 1)}
            else:
                vmap = {"plan_pomcp": "pomcp", "plan_mcts_dpw": "mcts_dpw", "plan_mcts": "mcts", "plan_mcts_pw": "mcts_pw"}
                spec = {"type": "mcts", "variant": vmap[algo], "micro": str(init_vp), "sims": hp["sims"], "depth": hp["depth"], "lookahead": 60, "interval": 60, "particles": hp.get("particles", 4)}
                with ThreadPoolExecutor(max_workers=live_cores(cores_cap)) as ex:
                    futs = [ex.submit(te.run_duel_match, mp, sd, cv, 1, spec, None, 7200, 9900 + ti) for mp, sd, cv in eval_10]
                    gs = [f.result().get("p1", {}) for f in as_completed(futs)]
                ws = [g["wonder"] for g in gs if g.get("wonder") is not None and g["wonder"] > 0]
                rec = {"algo": algo, "trial_idx": ti, "hp": hp, "w_2h_rate": round(len(ws) / len(gs), 4), "w_1h_rate": round(sum(1 for w in ws if w <= 3600) / len(gs), 4), "wonder_median_s": round(float(np.median(ws)), 1) if ws else None, "wall_s": round(time.time() - t0, 1)}
            done[(algo, ti)] = rec
            with jl.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    by_algo = {}
    for algo in grids:
        rs = [done[(algo, i)] for i in range(len(grids[algo])) if (algo, i) in done]
        rates = [r["w_2h_rate"] for r in rs]
        meds = [r["wonder_median_s"] / 60.0 for r in rs if r["wonder_median_s"] is not None]
        by_algo[algo] = {
            "n_trials": len(rs),
            "w2h_min": min(rates) if rates else 0.0,
            "w2h_max": max(rates) if rates else 0.0,
            "w2h_spread": round(max(rates) - min(rates), 4) if len(rates) >= 2 else 0.0,
            "med_min_range": [round(min(meds), 1), round(max(meds), 1)] if meds else None,
        }
    sum_p.write_text(json.dumps({"by_algo": by_algo}, indent=2))


# ----------------------------------------------------------------------
# STEPS 3-7: 2-Hour Training Reruns of Track U3 Arms (1, 2, 4, 6, 8)
# ----------------------------------------------------------------------
def run_arm_2h(arm_tag: str, seed_shift: int = 0):
    sp = cu.build_stratified_ablation_split()
    eval_10 = cu.to_task_tuples(sp["eval_10"])
    train_12 = cu.to_task_tuples(sp["train_12_easy_to_hard"])
    train_6 = cu.to_task_tuples(sp["train_6"])
    train_2 = cu.to_task_tuples(sp["train_2"])
    rng_shuf = np.random.default_rng(2026777 + seed_shift)
    train_12_flat = list(train_12)
    rng_shuf.shuffle(train_12_flat)
    train_12_inv = list(reversed(train_12))

    jobs = []
    if arm_tag.startswith("arm1_2h"):
        for ai, algo in enumerate(cu.TRAINABLE_18_ALGOS):
            jobs.append({"arm": arm_tag, "algo": algo, "cond": "2_maps_x6", "train_tasks": train_2 * 6, "eval_tasks": eval_10, "horizon": 7200, "eval_horizon": 7200, "k_per_step": 2, "seed": 1100 + seed_shift + ai})
            jobs.append({"arm": arm_tag, "algo": algo, "cond": "6_maps_x2", "train_tasks": train_6 * 2, "eval_tasks": eval_10, "horizon": 7200, "eval_horizon": 7200, "k_per_step": 2, "seed": 1100 + seed_shift + ai})
    elif arm_tag.startswith("arm2_2h"):
        for ai, algo in enumerate(cu.TRAINABLE_18_ALGOS):
            jobs.append({"arm": arm_tag, "algo": algo, "cond": "single_1x12",    "train_tasks": train_12, "eval_tasks": eval_10, "horizon": 7200, "eval_horizon": 7200, "k_per_step": 2, "restarts": 1, "seed": 1200 + seed_shift + ai})
            jobs.append({"arm": arm_tag, "algo": algo, "cond": "multistart_3x4", "train_tasks": train_12, "eval_tasks": eval_10, "horizon": 7200, "eval_horizon": 7200, "k_per_step": 2, "restarts": 3, "seed": 1200 + seed_shift + ai})
    elif arm_tag.startswith("arm4_2h"):
        for ai, algo in enumerate(cu.TRAINABLE_18_ALGOS):
            jobs.append({"arm": arm_tag, "algo": algo, "cond": "easy_to_hard",  "train_tasks": train_12,      "eval_tasks": eval_10, "horizon": 7200, "eval_horizon": 7200, "k_per_step": 2, "seed": 1400 + seed_shift + ai})
            jobs.append({"arm": arm_tag, "algo": algo, "cond": "flat_shuffled", "train_tasks": train_12_flat, "eval_tasks": eval_10, "horizon": 7200, "eval_horizon": 7200, "k_per_step": 2, "seed": 1400 + seed_shift + ai})
            jobs.append({"arm": arm_tag, "algo": algo, "cond": "hard_to_easy",  "train_tasks": train_12_inv,  "eval_tasks": eval_10, "horizon": 7200, "eval_horizon": 7200, "k_per_step": 2, "seed": 1400 + seed_shift + ai})
    elif arm_tag.startswith("arm6_2h"):
        for ai, algo in enumerate(cu.PS_6_ALGOS):
            for sel in ("uniform", "sensitivity", "thompson", "ucb", "exp3", "block_round_robin"):
                jobs.append({"arm": arm_tag, "algo": algo, "cond": sel, "train_tasks": train_12, "eval_tasks": eval_10, "horizon": 7200, "eval_horizon": 7200, "k_per_step": 2, "selector": sel, "seed": 1600 + seed_shift + ai})
    elif arm_tag.startswith("arm8_2h"):
        for ai, algo in enumerate(cu.TRAINABLE_18_ALGOS):
            for k_step in (1, 2, 4, 6):
                jobs.append({"arm": arm_tag, "algo": algo, "cond": f"k_{k_step}_maps", "train_tasks": train_12, "eval_tasks": eval_10, "horizon": 7200, "eval_horizon": 7200, "k_per_step": k_step, "seed": 1800 + seed_shift + ai})
    elif arm_tag.startswith("arm5_rep"):
        for ai, algo in enumerate(cu.TRAINABLE_18_ALGOS):
            jobs.append({"arm": arm_tag, "algo": algo, "cond": "train_1h_12games", "train_tasks": train_12, "eval_tasks": eval_10, "horizon": 3600, "eval_horizon": 7200, "k_per_step": 2, "seed": 1500 + seed_shift + ai})
            jobs.append({"arm": arm_tag, "algo": algo, "cond": "train_2h_6games",  "train_tasks": train_6,  "eval_tasks": eval_10, "horizon": 7200, "eval_horizon": 7200, "k_per_step": 1, "seed": 1500 + seed_shift + ai})
    u3.run_arm_suite(arm_tag, jobs)


# ----------------------------------------------------------------------
# STEP 9: Extra Carried-Elo Rounds of Transfer-of-Learning (Fresh Batch 2, 3 Carried-Elo Brackets)
# ----------------------------------------------------------------------
def step_09_transfer_batch2(cores_cap: int):
    out_dir = MQ_DIR / "step09_transfer_batch2"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "TRANSFER_BATCH2_SUMMARY.json"
    if sum_p.exists():
        return
    # Carry Elo directly from completed Stage 3 of transfer_elo!
    prev_sum = json.loads((TE_DIR / "TRANSFER_ELO_SUMMARY.json").read_text())
    elo_state = dict(prev_sum.get("final_elo_ratings", {}))
    # Sample a second distinct 6-cluster stratified batch (seed 2026999, avoiding Batch 1 pairs)
    prev_pairs = json.loads((TE_DIR / "sampled_pairs.json").read_text())
    used_maps = {prev_pairs["pilot_pair"]["map"]} | {p["map"] for p in prev_pairs["stratified_6_pairs"]}
    # Sample fresh pairs from remaining valid pool
    te.OUT_DIR = out_dir
    km = json.loads((BASE / "pca_138/kmeans_clusters.json").read_text())
    sp_s0 = json.loads((T24_DIR / "disjoint_seed0_split.json").read_text())
    sealed = {x[0] for x in sp_s0["final_val_12"]} | {x[0] for x in sp_s0["final_test_6"]} | set(t24.BROKEN_MAPS) | set(te.CODEX_EXCLUSIONS_SEED2) | used_maps
    by_cl = {}
    for mp, info in km["maps"].items():
        if mp not in sealed:
            by_cl.setdefault(int(info["cluster_id"]), []).append(mp)
    rng = np.random.default_rng(2026999)
    batch2 = []
    for cid in sorted(by_cl.keys()):
        cands = sorted(by_cl[cid])
        mp = str(rng.choice(cands))
        cv = str(rng.choice(cu.CIVS_10))
        batch2.append({"pair_idx": cid, "map": mp, "civ": cv, "cluster_id": cid})
    (out_dir / "batch2_pairs.json").write_text(json.dumps(batch2, indent=2))
    hps = te.load_round1_hps()
    res = te.run_one_block("batch2_joint6", batch2, hps, elo_state, seed_offset=9000, elo_repeats=3)
    sum_p.write_text(json.dumps(res, indent=2))


# ----------------------------------------------------------------------
# STEPS 10-11: Full 24-Algorithm Solo Tournament (2-Hour Training, Seeds 0 & 1)
# ----------------------------------------------------------------------
def run_solo_tournament_2h(tag: str, split_seed: int, cores_cap: int):
    out_dir = MQ_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "TOURNAMENT_24_SUMMARY.json"
    if sum_p.exists():
        return
    # Run tournament_24_algos.py in a dedicated subprocess with 2-hour training env override
    env = os.environ.copy()
    env["T24_OUT_DIR"] = str(out_dir)
    env["T24_TRAIN_HORIZON"] = "7200"
    env["T24_SPLIT_SEED"] = str(split_seed)
    cmd = [
        sys.executable, str(BASE / "tournament_24_algos.py"),
        "--cores", str(live_cores(cores_cap)),
        "--anchor-s", "2400",
    ]
    subprocess.run(cmd, env=env, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-for-file", default="")
    ap.add_argument("--cores", type=int, default=10)
    args = ap.parse_args()

    if args.wait_for_file:
        wp = Path(args.wait_for_file)
        print(f"[{now_iso()}] Master Queue waiting for {wp} before starting...", flush=True)
        while not wp.exists():
            time.sleep(30)
        print(f"[{now_iso()}] Detected {wp}! Launching Master Sequential Queue (RAM-safe max {args.cores} cores)...", flush=True)

    st = load_status()
    queue = [
        ("step01_u1_part_a_2h",      lambda: step_01_u1_part_a_2h(args.cores)),
        ("step02_three_way_anova",   lambda: step_02_three_way_anova(args.cores)),
        ("step02b_expanded_hp_sweep", lambda: step_02b_expanded_hp_sweep(args.cores)),
        ("step03_arm1_2h",           lambda: run_arm_2h("arm1_2h_map_diversity", 0)),
        ("step04_arm2_2h",         lambda: run_arm_2h("arm2_2h_multistart", 0)),
        ("step05_arm4_2h",         lambda: run_arm_2h("arm4_2h_curriculum", 0)),
        ("step06_arm6_2h",         lambda: run_arm_2h("arm6_2h_selectors", 0)),
        ("step07_arm8_2h",         lambda: run_arm_2h("arm8_2h_k_per_step", 0)),
        ("step08a_arm5_rep_s1",    lambda: run_arm_2h("arm5_rep_seed1", 10000)),
        ("step08b_arm5_rep_s2",    lambda: run_arm_2h("arm5_rep_seed2", 20000)),
        ("step08c_arm1_rep_s1",    lambda: run_arm_2h("arm1_2h_rep_seed1", 10000)),
        ("step08d_arm1_rep_s2",    lambda: run_arm_2h("arm1_2h_rep_seed2", 20000)),
        ("step09_transfer_batch2", lambda: step_09_transfer_batch2(args.cores)),
        ("step10_t24_2h_seed0",    lambda: run_solo_tournament_2h("tournament_24_2h_seed0", 2026000, args.cores)),
        ("step11_t24_2h_seed1",    lambda: run_solo_tournament_2h("tournament_24_2h_seed1", 2026001, args.cores)),
    ]

    for name, fn in queue:
        if st["steps"].get(name, {}).get("status") == "done":
            print(f"[{now_iso()}] SKIP {name} (already done)", flush=True)
            continue
        print(f"\n[{now_iso()}] >>> STARTING {name} (live_cores={live_cores(args.cores)}) <<<", flush=True)
        st["steps"][name] = {"status": "running", "started_at": now_iso()}
        save_status(st)
        t0 = time.time()
        try:
            fn()
            st["steps"][name] = {"status": "done", "started_at": st["steps"][name]["started_at"], "finished_at": now_iso(), "wall_s": round(time.time() - t0, 1)}
            save_status(st)
            print(f"[{now_iso()}] <<< FINISHED {name} in {time.time() - t0:.1f}s >>>", flush=True)
        except Exception as exc:
            st["steps"][name] = {"status": "failed", "error": str(exc), "failed_at": now_iso(), "wall_s": round(time.time() - t0, 1)}
            save_status(st)
            print(f"[{now_iso()}] !!! FAILED {name}: {exc} (continuing to next step) !!!", flush=True)

    print(f"\n[{now_iso()}] === MASTER SEQUENTIAL QUEUE COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
