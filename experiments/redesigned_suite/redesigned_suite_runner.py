#!/usr/bin/env python3
"""Redesigned High-Power Experimental Suite Runner (RAM-safe 10 cores, 100% resumable).

Replaces the cancelled underpowered single-seed ablations and flawed transfer harness with:
  1. Suite 1 (suite1_factorial_30x10x24): Proportional stratified 30-map x 10-civ x 24-algo
     3-Way Factorial Design (7,200 games, 2h horizon, 1,800s wall cap; supports --shard K/M).
  2. Suite 2 (suite2_uniform_hp_24x4): Uniform 24-algo x 4-trial Hyperparameter Sensitivity Sweep
     (fixed --reward-mode combined across ALL RL algorithms; scored strictly in 2h completion % & median min).
  3. Suite 3 (suite3_redesigned_transfer_1v1): Redesigned 1v1 Transfer-of-Learning + Resource/Market
     & Solo-Counterfactual Study (18 trainable algorithms ONLY, matched baseline opponent, 12 saved 2-player
     Scenario Editor maps, 1,800s wall cap, never counting timeouts as draws).
  4. Suite 4 (suite4_t24_2h_seed0): Full 24-Algorithm 2-Hour Solo Tournament (Seed 0; Seed 1 & 2
     ready for second-machine delegation).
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
OUT_ROOT = Path(os.environ.get("WONDER_REDESIGNED_OUT", str(BASE / "redesigned_suite_editor_verified")))
OUT_ROOT.mkdir(parents=True, exist_ok=True)
STATUS_JSON = OUT_ROOT / "REDESIGNED_SUITE_STATUS.json"

for p in (BASE, UP_DIR, Path(__file__).resolve().parents[1] / "transfer_elo_2h"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common_upgraded as cu  # noqa: E402
import tournament_24_algos as t24  # noqa: E402
import transfer_elo_runner as te  # noqa: E402
from editor_benchmark_inputs import UnavailableLayout, claim_run, controller_input, map_seed, verify_split, with_map_seed
from transfer_scoring import paired_transfer

# Raise duel wall-clock timeout from 480s to 1800s to eliminate computer-timeout artifacts!
te.DUEL_TIMEOUT_S = 1800


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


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


def load_status() -> dict:
    if STATUS_JSON.exists():
        return json.loads(STATUS_JSON.read_text())
    return {"started_at": now_iso(), "suites": {}}


def save_status(st: dict):
    STATUS_JSON.write_text(json.dumps(st, indent=2))


def sample_proportional_30_maps() -> list[dict]:
    """Proportional stratified sample of 30 playable saved Scenario Editor maps across all 6 PCA clusters.
    Strictly excludes the 5 broken Battle Royale maps and 18 sealed Seed 0 global validation/test maps."""
    out_p = OUT_ROOT / "factorial_30_maps.json"
    if out_p.exists():
        return json.loads(out_p.read_text())["maps"]

    by_diff, sealed_list = cu.load_cluster_map_pools()
    sealed = set(sealed_list) | set(t24.BROKEN_MAPS)

    by_cl: dict[int, list[str]] = {}
    for prof in by_diff:
        cid = int(prof["cluster_id"])
        avail = sorted([mp for mp in prof["maps"] if mp not in sealed])
        if avail:
            by_cl[cid] = avail

    total_elig = sum(len(v) for v in by_cl.values())
    # Proportional allocation with floor >= 2 per cluster so every cluster is represented without extreme-cluster skew
    raw_alloc = {cid: max(2, int(round(30.0 * len(v) / total_elig))) for cid, v in by_cl.items()}
    # Adjust largest cluster so total == exactly 30
    while sum(raw_alloc.values()) > 30:
        big = max(raw_alloc, key=lambda c: raw_alloc[c])
        raw_alloc[big] -= 1
    while sum(raw_alloc.values()) < 30:
        big = max(by_cl, key=lambda c: len(by_cl[c]) - raw_alloc[c])
        raw_alloc[big] += 1

    rng = np.random.default_rng(2026300)
    chosen = []
    for cid in sorted(by_cl.keys()):
        k = min(raw_alloc[cid], len(by_cl[cid]))
        picks = sorted(rng.choice(by_cl[cid], size=k, replace=False).tolist())
        for mp in picks:
            chosen.append({"map": mp, "cluster_id": cid, "cluster_pool_size": len(by_cl[cid])})

    out_p.write_text(json.dumps({
        "seed": 2026300,
        "design": "proportional_stratified_30_maps_across_6_pca_clusters",
        "excluded_count": len(sealed),
        "allocation_by_cluster": raw_alloc,
        "maps": chosen,
    }, indent=2))
    return chosen


def build_24_round1_agents(out_dir: Path) -> dict[str, dict]:
    """Load each of the 24 benchmarked algorithms' own Round 1 policy (zero shared planner double-counting)."""
    r1_dir = T24_DIR / "round_1"
    # Fixed neutral baseline Policy::prior_rule() (startvec) for the 5 pure online tree planners
    r1_init = np.array(json.loads((r1_dir / "init_vector.json").read_text())["best_vec"], dtype=float)
    out_dir.mkdir(parents=True, exist_ok=True)
    init_vp = out_dir / "r1_init.vec"
    init_vp.write_text(" ".join(f"{float(x):.6f}" for x in r1_init) + "\n")

    agents: dict[str, dict] = {}
    for algo in cu.ALL_24_ALGOS:
        d = json.loads((r1_dir / f"{algo}.json").read_text())
        if algo.startswith("ps_"):
            vp = out_dir / f"{algo}_r1.vec"
            vp.write_text(" ".join(f"{float(x):.6f}" for x in d["best_vec"]) + "\n")
            agents[algo] = {"type": "vec", "path": str(vp)}
        elif algo.startswith("rl_"):
            agents[algo] = {"type": "rl", "path": str(d["best_ckpt_path"])}
        elif algo == "plan_acmcts":
            ac_ckpt = json.loads((r1_dir / "rl_ac_gae.json").read_text())["best_ckpt_path"]
            agents[algo] = {"type": "acmcts", "path": str(ac_ckpt), "micro": str(init_vp), "sims": 4, "depth": 2, "lookahead": 60, "interval": 60}
        else:
            agents[algo] = {
                "type": "mcts",
                "variant": te.VARIANT_MAP[algo],
                "micro": str(init_vp),
                "sims": 4,
                "depth": 2,
                "lookahead": 60,
                "interval": 60,
                "particles": 4,
            }
    return agents


def suite_identity(groups: dict[str, list[str]]) -> dict:
    return {**te.run_identity(groups), "suite_sha256": te.artifact_sha256(__file__)}


def transfer_tasks(maps: list[dict]) -> list[tuple[str, int, str]]:
    """Retain the chosen seed-2 family when eligible; otherwise keep its map cluster."""
    profiles, sealed = cu.load_cluster_map_pools()
    by_cluster = {int(row["cluster_id"]): sorted(row["maps"]) for row in profiles}
    used = {n: {te.verified_map(row["map"], n)["layout_sha256"] for row in maps[:6]} for n in (1, 2)}
    chosen = []
    for i, row in enumerate(maps[18:30]):
        candidates = [row["map"], *by_cluster[row["cluster_id"]]]
        for family in candidates:
            if family in sealed or family.split("#")[0] in te.EXCLUDED_SEED2_LAYOUTS:
                continue
            key = with_map_seed(family, 2)
            try:
                fingerprints = {n: te.verified_map(key, n)["layout_sha256"] for n in (1, 2)}
            except UnavailableLayout:
                continue
            if any(value in used[n] for n, value in fingerprints.items()):
                continue
            for n, value in fingerprints.items():
                used[n].add(value)
            chosen.append((key, 2, cu.ALL_10_CIVS[(i + 4) % 10]))
            break
        else:
            raise ValueError(f"no independent eligible editor map for {row['map']}")
    return chosen


# ----------------------------------------------------------------------
# SUITE 1: Stratified 30-Map x 10-Civ x 24-Algo Factorial Design (7,200 games)
# ----------------------------------------------------------------------
def run_suite1_factorial(cores_cap: int, shard_idx: int = 0, shard_total: int = 1):
    out_dir = OUT_ROOT / "suite1_factorial_30x10x24"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / (f"FACTORIAL_SUMMARY_shard{shard_idx}of{shard_total}.json" if shard_total > 1 else "FACTORIAL_SUMMARY.json")
    maps_30 = sample_proportional_30_maps()
    shard_maps = [m for i, m in enumerate(maps_30) if i % shard_total == shard_idx]
    map_keys = [m["map"] for m in maps_30]
    verify_split({"factorial": map_keys}, te.verified_map)
    round1 = T24_DIR / "round_1"
    manifest = {**suite_identity({"factorial": map_keys}), "civs": list(cu.ALL_10_CIVS), "shard_count": shard_total,
                "round_1": {name: te.artifact_sha256(round1 / name) for name in
                            ("init_vector.json", *(f"{a}.json" for a in cu.ALL_24_ALGOS))}}
    agents = build_24_round1_agents(OUT_ROOT / "factorial_agents")
    manifest["controllers"] = {name: controller_input(spec) for name, spec in agents.items()}
    claim_run(out_dir, manifest)
    if sum_p.exists():
        return

    jl = out_dir / (f"factorial_games_shard{shard_idx}of{shard_total}.jsonl" if shard_total > 1 else "factorial_games.jsonl")
    done = {}
    if jl.exists():
        for line in jl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["algo"], r["map"], r["civ"])] = r

    jobs = [(a, m["map"], m["cluster_id"], cv) for m in shard_maps for cv in cu.ALL_10_CIVS for a in cu.ALL_24_ALGOS if (a, m["map"], cv) not in done]
    print(f"[Suite 1 Factorial] shard {shard_idx}/{shard_total}: {len(shard_maps)} maps x 10 civs x 24 algos = {len(shard_maps)*240} total ({len(done)} done, {len(jobs)} todo)", flush=True)

    def _run_cell(it):
        a, mp, cid, cv = it
        res = te.run_duel_match(mp, map_seed(mp), cv, 1, agents[a], None, horizon=7200, rng_seed=8800)
        p1 = res.get("p1", {})
        return {
            "algo": a, "map": mp, "cluster_id": cid, "civ": cv,
            "wonder": p1.get("wonder"), "age": p1.get("age"), "villagers": p1.get("villagers"),
            "failed": bool(res.get("failed") or res.get("timeout")),
            "wall_s": res.get("wall_s", 0.0), "match": res,
        }

    done_c = 0
    if jobs:
        with ThreadPoolExecutor(max_workers=live_cores(cores_cap)) as ex:
            for fut in as_completed([ex.submit(_run_cell, j) for j in jobs]):
                rec = fut.result()
                done[(rec["algo"], rec["map"], rec["civ"])] = rec
                with jl.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                done_c += 1
                if done_c % 120 == 0 or done_c == len(jobs):
                    print(f"  [Suite 1 Factorial] progress: {len(done)}/{len(shard_maps)*240} (+{done_c} new)", flush=True)

    all_r = list(done.values())
    n_fail = sum(1 for r in all_r if r.get("failed"))
    clean = [r for r in all_r if not r.get("failed")]
    by_algo = {}
    for a in cu.ALL_24_ALGOS:
        sub = [r for r in clean if r["algo"] == a]
        ws = [r["wonder"] / 60.0 for r in sub if r.get("wonder") and r["wonder"] > 0]
        by_algo[a] = {"n": len(sub), "w2h_rate": round(len(ws) / max(1, len(sub)), 4), "med_min": round(float(np.median(ws)), 2) if ws else None}
    by_civ = {}
    for c in cu.ALL_10_CIVS:
        sub = [r for r in clean if r["civ"] == c]
        ws = [r["wonder"] / 60.0 for r in sub if r.get("wonder") and r["wonder"] > 0]
        by_civ[c] = {"n": len(sub), "w2h_rate": round(len(ws) / max(1, len(sub)), 4), "med_min": round(float(np.median(ws)), 2) if ws else None, "std_min": round(float(np.std(ws)), 2) if ws else None}
    sum_p.write_text(json.dumps({"n_total": len(all_r), "n_failed": n_fail, "by_algo": by_algo, "by_civ": by_civ}, indent=2))


# ----------------------------------------------------------------------
# SUITE 2: Uniform 24-Algo x 4-Trial Hyperparameter Sweep (Fixed Reward Mode!)
# ----------------------------------------------------------------------
def run_suite2_uniform_hp(cores_cap: int):
    out_dir = OUT_ROOT / "suite2_uniform_hp_24x4"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "UNIFORM_HP_24X4_SUMMARY.json"
    maps_30 = sample_proportional_30_maps()
    train_6 = [(m["map"], 7100 + i, cu.ALL_10_CIVS[i % 10]) for i, m in enumerate(maps_30[:6])]
    eval_12 = [(m["map"], 7200 + i, cu.ALL_10_CIVS[(i + 3) % 10]) for i, m in enumerate(maps_30[6:18])]

    groups = {"train": [m[0] for m in train_6], "test": [m[0] for m in eval_12]}
    verify_split(groups, te.verified_map)
    manifest = {**suite_identity(groups), "training": train_6, "evaluation": eval_12,
                "initial_policy_sha256": te.artifact_sha256(T24_DIR / "round_1/init_vector.json")}
    ac_ckpt_default = json.loads((T24_DIR / "round_1/rl_ac_gae.json").read_text())["best_ckpt_path"]
    manifest["ac_checkpoint_sha256"] = te.artifact_sha256(ac_ckpt_default)
    claim_run(out_dir, manifest)
    if sum_p.exists():
        return

    r1_init = np.array(json.loads((T24_DIR / "round_1/init_vector.json").read_text())["best_vec"], dtype=float)
    init_vp = out_dir / "r1_init.vec"
    init_vp.write_text(" ".join(f"{float(x):.6f}" for x in r1_init) + "\n")

    # STRICTLY 4 algorithm-specific trials per algorithm, with IDENTICAL reward_mode="combined" for all RL!
    grids = {
        "ps_cem": [{"m_cands": 4, "m_elite": 2, "sigma0": 0.08}, {"m_cands": 6, "m_elite": 2, "sigma0": 0.12},
                   {"m_cands": 8, "m_elite": 3, "sigma0": 0.16}, {"m_cands": 6, "m_elite": 2, "sigma0": 0.22}],
        "ps_spsa": [{"a0": 0.04, "c0": 0.05}, {"a0": 0.08, "c0": 0.08}, {"a0": 0.14, "c0": 0.10}, {"a0": 0.20, "c0": 0.14}],
        "ps_genetic": [{"m_cands": 4, "mut_std": 0.06}, {"m_cands": 6, "mut_std": 0.10},
                       {"m_cands": 8, "mut_std": 0.15}, {"m_cands": 6, "mut_std": 0.20}],
        "ps_hooke_jeeves": [{"step": 0.06, "decay": 0.80, "block": 2}, {"step": 0.12, "decay": 0.85, "block": 2},
                            {"step": 0.18, "decay": 0.85, "block": 3}, {"step": 0.12, "decay": 0.70, "block": 4}],
        "ps_hill_thompson": [{"step": 0.06, "block": 2}, {"step": 0.10, "block": 4}, {"step": 0.14, "block": 4}, {"step": 0.18, "block": 6}],
        "ps_block_sgd": [{"lr": 0.03, "delta": 0.04, "block": 3}, {"lr": 0.06, "delta": 0.06, "block": 4},
                         {"lr": 0.10, "delta": 0.08, "block": 4}, {"lr": 0.15, "delta": 0.10, "block": 6}],
    }
    for rl_td in ("rl_q_tab", "rl_q_lin", "rl_sarsa_lin", "rl_mc_lin", "rl_replay_q"):
        grids[rl_td] = [
            {"lr": 0.01, "eps": 0.05, "reward": "combined"},
            {"lr": 0.03, "eps": 0.10, "reward": "combined"},
            {"lr": 0.08, "eps": 0.15, "reward": "combined"},
            {"lr": 0.15, "eps": 0.25, "reward": "combined"},
        ]
    for rl_pg in ("rl_ac_gae", "rl_reinforce", "rl_natural_pg", "rl_trpo", "rl_ppo"):
        grids[rl_pg] = [
            {"lr": 0.005, "gamma": 0.99, "lam": 0.90, "reward": "combined"},
            {"lr": 0.015, "gamma": 0.99, "lam": 0.95, "reward": "combined"},
            {"lr": 0.030, "gamma": 0.99, "lam": 0.95, "reward": "combined"},
            {"lr": 0.060, "gamma": 0.97, "lam": 0.98, "reward": "combined"},
        ]
    # Offline batch RL: vary exploration rate eps ONLY under fixed reward="combined" (zero reward-mode confounding!)
    for rl_batch in ("rl_fqi_trees", "rl_lspi"):
        grids[rl_batch] = [
            {"eps": 0.05, "reward": "combined"},
            {"eps": 0.15, "reward": "combined"},
            {"eps": 0.30, "reward": "combined"},
            {"eps": 0.50, "reward": "combined"},
        ]
    for pl in ("plan_mcts", "plan_acmcts", "plan_mcts_pw", "plan_mcts_dpw", "plan_pomcp", "plan_despot"):
        grids[pl] = [
            {"sims": 2, "depth": 2, "particles": 2},
            {"sims": 4, "depth": 2, "particles": 4},
            {"sims": 6, "depth": 3, "particles": 6},
            {"sims": 8, "depth": 3, "particles": 8},
        ]

    jl = out_dir / "uniform_hp_96trials.jsonl"
    done = {}
    if jl.exists():
        for line in jl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["algo"], r["trial_idx"])] = r

    for algo in cu.ALL_24_ALGOS:
        for ti, hp in enumerate(grids[algo]):
            if (algo, ti) in done:
                continue
            t0 = time.time()
            if algo.startswith("ps_"):
                vec, _ = te.train_ps_mode(algo, hp, r1_init, train_6, players=1, player_side=1, opp_vec_path=None, seed=4400)
                res_ev, _, _ = te.eval_vectors_transfer([vec], eval_12, seconds=7200, threads=live_cores(cores_cap), tag=f"uhp_{algo}_{ti}")
                sm = t24.summarize_games(res_ev[0], H=7200.0)
                rec = {"algo": algo, "trial_idx": ti, "hp": hp, "w_2h_rate": sm["w_2h_rate"], "wonder_median_s": sm["wonder_median_s"], "wall_s": round(time.time() - t0, 1)}
            elif algo.startswith("rl_"):
                ckpt_p = out_dir / f"ckpts/{algo}_t{ti}.json"
                training = te.train_rl_mode(algo, hp, train_6, ckpt_path=ckpt_p, players=1, player_side=1,
                                            opp_vec_path=None, episodes=12, threads=live_cores(cores_cap))
                if training.get("error"):
                    raise RuntimeError(f"training {algo} failed: {training}")
                spec = {"type": "rl", "path": str(ckpt_p)}
                with ThreadPoolExecutor(max_workers=live_cores(cores_cap)) as ex:
                    futs = [ex.submit(te.run_duel_match, mp, map_seed(mp), cv, 1, spec, None, 7200, sd) for mp, sd, cv in eval_12]
                    results = [f.result() for f in as_completed(futs)]
                gs = [r.get("p1", {}) for r in results if not (r.get("failed") or r.get("timeout"))]
                ws = [g["wonder"] for g in gs if g.get("wonder") is not None and g["wonder"] > 0]
                rec = {"algo": algo, "trial_idx": ti, "hp": hp, "failed_matches": len(results) - len(gs), "w_2h_rate": round(len(ws) / len(gs), 4) if gs else None, "wonder_median_s": round(float(np.median(ws)), 1) if ws else None, "wall_s": round(time.time() - t0, 1)}
            else:
                if algo == "plan_acmcts":
                    spec = {"type": "acmcts", "path": str(ac_ckpt_default), "micro": str(init_vp), "sims": hp["sims"], "depth": hp["depth"], "lookahead": 60, "interval": 60}
                else:
                    spec = {"type": "mcts", "variant": te.VARIANT_MAP[algo], "micro": str(init_vp), "sims": hp["sims"], "depth": hp["depth"], "lookahead": 60, "interval": 60, "particles": hp["particles"]}
                with ThreadPoolExecutor(max_workers=live_cores(cores_cap)) as ex:
                    futs = [ex.submit(te.run_duel_match, mp, map_seed(mp), cv, 1, spec, None, 7200, sd) for mp, sd, cv in eval_12]
                    results = [f.result() for f in as_completed(futs)]
                gs = [r.get("p1", {}) for r in results if not (r.get("failed") or r.get("timeout"))]
                ws = [g["wonder"] for g in gs if g.get("wonder") is not None and g["wonder"] > 0]
                rec = {"algo": algo, "trial_idx": ti, "hp": hp, "failed_matches": len(results) - len(gs), "w_2h_rate": round(len(ws) / len(gs), 4) if gs else None, "wonder_median_s": round(float(np.median(ws)), 1) if ws else None, "wall_s": round(time.time() - t0, 1)}
            done[(algo, ti)] = rec
            with jl.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  [Suite 2 HP] {algo:18s} trial {ti+1}/4: w2h={100 * (rec['w_2h_rate'] or 0):5.1f}% med={rec['wonder_median_s']/60.0 if rec['wonder_median_s'] else None}m wall={rec['wall_s']}s", flush=True)

    by_algo = {}
    for a in cu.ALL_24_ALGOS:
        rs = [done[(a, i)] for i in range(4) if (a, i) in done]
        rates = [r["w_2h_rate"] for r in rs if r["w_2h_rate"] is not None]
        meds = [r["wonder_median_s"] / 60.0 for r in rs if r["wonder_median_s"]]
        by_algo[a] = {
            "n_trials": len(rs),
            "w2h_range": [min(rates), max(rates)] if rates else None,
            "w2h_spread": round(max(rates) - min(rates), 4) if len(rates) >= 2 else 0.0,
            "med_min_range": [round(min(meds), 1), round(max(meds), 1)] if meds else None,
            "med_min_spread": round(max(meds) - min(meds), 1) if len(meds) >= 2 else None,
        }
    sum_p.write_text(json.dumps({"reward_mode_fixed": "combined", "n_eval_maps": 12, "by_algo": by_algo}, indent=2))


# ----------------------------------------------------------------------
# SUITE 3: Redesigned 1v1 Transfer + Resource/Market & Solo-Counterfactual Study
# ----------------------------------------------------------------------
def run_suite3_redesigned_transfer(cores_cap: int):
    """18 trainable algorithms ONLY (no shared planner double-counting!), matched baseline opponent,
    12 disjoint saved 2-player Scenario Editor maps, recording BOTH 1v1 and Solo Counterfactual Wonder times,
    resources gathered, and final Market prices with 1,800s wall-clock cap (zero timeout draws!)."""
    out_dir = OUT_ROOT / "suite3_redesigned_transfer_1v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "REDESIGNED_TRANSFER_SUMMARY.json"
    maps_30 = sample_proportional_30_maps()
    train_6 = [(m["map"], 0, cu.ALL_10_CIVS[i % 10]) for i, m in enumerate(maps_30[:6])]
    eval_12 = transfer_tasks(maps_30)
    groups = {"train": [m[0] for m in train_6], "test": [m[0] for m in eval_12]}
    verify_split(groups, te.verified_map)
    hps = te.load_round1_hps()
    claim_run(out_dir, {**suite_identity(groups), "training": train_6, "evaluation": eval_12,
                        "initial_policy_sha256": te.artifact_sha256(T24_DIR / "round_1/init_vector.json"),
                        "hyperparameters": hps})

    # Matched-strength baseline opponent: all_fixes baseline vector (realistic, competitive, lets challengers finish Wonders!)
    start_vec = np.array(json.loads((T24_DIR / "round_1/init_vector.json").read_text())["best_vec"], dtype=float)
    opp_vp = out_dir / "matched_baseline_opp.vec"
    opp_vp.write_text(" ".join(f"{float(x):.6f}" for x in start_vec) + "\n")
    opp_spec = {"type": "vec", "path": str(opp_vp)}

    ckpts_dir = out_dir / "ckpts"
    ckpts_dir.mkdir(parents=True, exist_ok=True)

    # Train 18 trainable algorithms in Solo and in 1v1 (vs matched baseline opponent)
    trained_specs: dict[str, dict] = {}
    for algo in cu.TRAINABLE_18_ALGOS:
        hp = dict(hps.get(algo, {}))
        if algo.startswith("rl_"):
            hp["reward"] = "combined"  # uniform fixed reward mode!
        for mode in ("solo", "1v1"):
            key = f"{algo}__{mode}"
            pl = 1 if mode == "solo" else 2
            saved = ckpts_dir / f"{key}.sha256"
            if algo.startswith("ps_"):
                vp = ckpts_dir / f"{key}.vec"
                if not saved.exists():
                    vec, _ = te.train_ps_mode(algo, hp, start_vec, train_6, players=pl, player_side=1, opp_vec_path=opp_vp if pl == 2 else None, seed=6100 + (0 if pl == 1 else 50))
                    vp.write_text(" ".join(f"{float(x):.6f}" for x in vec[:119]) + "\n")
                trained_specs[key] = {"type": "vec", "path": str(vp)}
            else:
                cp = ckpts_dir / f"{key}.json"
                if not saved.exists():
                    training = te.train_rl_mode(algo, hp, train_6, ckpt_path=cp, players=pl, player_side=1,
                                                opp_vec_path=opp_vp if pl == 2 else None, episodes=12,
                                                threads=live_cores(cores_cap))
                    if training.get("error"):
                        raise RuntimeError(f"training {algo} in {mode} failed: {training}")
                trained_specs[key] = {"type": "rl", "path": str(cp)}
            checkpoint = te.artifact_sha256(trained_specs[key]["path"])
            if saved.exists() and saved.read_text().strip() != checkpoint:
                raise ValueError(f"checkpoint hash mismatch for {key}")
            if not saved.exists():
                saved.write_text(checkpoint + "\n")

    # Evaluate all 36 trained policies on 12 disjoint saved 2-player Scenario Editor maps in BOTH:
    #   - solo counterfactual (players=1 on exact same map/seed/civ)
    #   - 1v1 side-swapped (players=2 as P1 and P2 vs matched baseline opponent)
    jl = out_dir / "redesigned_transfer_games.jsonl"
    done = {}
    if jl.exists():
        for line in jl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                key = r["agent"], r["eval_mode"], r["map"]
                if r.get("failed"):
                    continue
                sp = trained_specs[key[0]]
                controllers = (sp, None) if key[1] == "solo_counterfactual" else ((sp, opp_spec) if key[1] == "1v1_p1" else (opp_spec, sp))
                match = r.get("match", {})
                players = 1 if controllers[1] is None else 2
                evidence = te.verified_map(key[2], players)
                if (all(match.get(k) == v for k, v in evidence.items())
                        and match.get("map") == key[2] and match.get("engine_sha256") == te.artifact_sha256(te.BIN_TRANSFER)
                        and te.valid_duel_outcome(match, players)
                        and all(match.get(f"p{i}_inputs") == controller_input(spec)
                                for i, spec in enumerate(controllers, 1) if spec is not None)):
                    done[key] = r

    jobs = [(ag, em, mp, sd, cv) for ag in trained_specs for (mp, sd, cv) in eval_12 for em in ("solo_counterfactual", "1v1_p1", "1v1_p2") if (ag, em, mp) not in done]
    print(f"[Suite 3 Redesigned Transfer] {len(trained_specs)} policies x 12 maps x 3 modes = {len(trained_specs)*36} games ({len(done)} done, {len(jobs)} todo)", flush=True)

    def _run_job(it):
        ag, em, mp, sd, cv = it
        sp = trained_specs[ag]
        if em == "solo_counterfactual":
            res = te.run_duel_match(mp, sd, cv, 1, sp, None, horizon=7200, rng_seed=7701)
            p_me, p_opp = res.get("p1", {}), {}
            is_fail = not te.valid_duel_outcome(res, 1)
            win_flag = None if is_fail else (1.0 if (p_me.get("wonder") and p_me["wonder"] > 0) else 0.0)
        elif em == "1v1_p1":
            res = te.run_duel_match(mp, sd, cv, 2, sp, opp_spec, horizon=7200, rng_seed=7702)
            p_me, p_opp = res.get("p1", {}), res.get("p2", {})
            is_fail = not te.valid_duel_outcome(res, 2)
            win_flag = None if is_fail else (1.0 if res.get("winner") == 1 else (0.5 if res.get("winner") == 0 else 0.0))
        else:
            res = te.run_duel_match(mp, sd, cv, 2, opp_spec, sp, horizon=7200, rng_seed=7702)
            p_me, p_opp = res.get("p2", {}), res.get("p1", {})
            is_fail = not te.valid_duel_outcome(res, 2)
            win_flag = None if is_fail else (1.0 if res.get("winner") == 2 else (0.5 if res.get("winner") == 0 else 0.0))
        return {
            "agent": ag, "eval_mode": em, "map": mp, "civ": cv,
            "failed": is_fail, "win_score": win_flag,
            "wonder_s": None if is_fail else p_me.get("wonder"),
            "opp_wonder_s": None if is_fail else p_opp.get("wonder"),
            "age": p_me.get("age"), "villagers": p_me.get("villagers"),
            "gathered": p_me.get("gathered"), "opp_gathered": p_opp.get("gathered"),
            "market": res.get("market"), "wall_s": res.get("wall_s", 0.0), "match": res,
        }

    done_c = 0
    if jobs:
        with ThreadPoolExecutor(max_workers=live_cores(cores_cap)) as ex:
            for fut in as_completed([ex.submit(_run_job, j) for j in jobs]):
                rec = fut.result()
                done[(rec["agent"], rec["eval_mode"], rec["map"])] = rec
                with jl.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                done_c += 1
                if done_c % 48 == 0 or done_c == len(jobs):
                    print(f"  [Suite 3 Transfer] progress: {len(done)}/{len(trained_specs)*36}", flush=True)

    all_r = list(done.values())
    n_fail = sum(1 for r in all_r if r.get("failed"))
    clean = [r for r in all_r if not r.get("failed")]
    summary = {"n_total": len(all_r), "n_failed": n_fail, "modes": {}}
    for tr_m in ("solo", "1v1"):
        for ev_m, ems in (("solo", ("solo_counterfactual",)), ("1v1", ("1v1_p1", "1v1_p2"))):
            sub = [r for r in clean if r["agent"].endswith(f"__{tr_m}") and r["eval_mode"] in ems]
            ws = [r["wonder_s"] / 60.0 for r in sub if r.get("wonder_s") and r["wonder_s"] > 0]
            wins = [r["win_score"] for r in sub if r.get("win_score") is not None]
            summary["modes"][f"{tr_m}_to_{ev_m}"] = {
                "n_played": len(sub),
                "w2h_rate": round(len(ws) / len(sub), 4) if sub else None,
                "win_rate": round(wins.count(1.0) / len(wins), 4) if wins and ev_m == "1v1" else None,
                "wins": wins.count(1.0) if ev_m == "1v1" else None,
                "draws": wins.count(0.5) if ev_m == "1v1" else None,
                "losses": wins.count(0.0) if ev_m == "1v1" else None,
                "mean_match_points": round(float(np.mean(wins)), 4) if wins and ev_m == "1v1" else None,
                "med_wonder_min": round(float(np.median(ws)), 2) if ws else None,
            }
    # Solo-trained vs 1v1-trained compared on identical (algorithm, mode, map, civ) cells.
    summary["paired_transfer"] = paired_transfer(all_r, cu.TRAINABLE_18_ALGOS)
    sum_p.write_text(json.dumps(summary, indent=2))


# ----------------------------------------------------------------------
# SUITE 4: Full 24-Algorithm 2-Hour Solo Tournament (Seed 0)
# ----------------------------------------------------------------------
def run_suite4_t24_seed0(cores_cap: int):
    out_dir = OUT_ROOT / "suite4_t24_2h_seed0"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(te.benchmark_env()["AOE_REAL_MAP_CACHE"]).resolve()
    if Path(t24.CACHE_PATH).resolve() != cache:
        raise ValueError("the external tournament script still points to another map cache")
    evidence = te.verified_map("arabia#0", 1)
    claim_run(out_dir, {"cache_sha256": evidence["cache_sha256"],
                        "engine_sha256": te.artifact_sha256(t24.BIN_24),
                        "script_sha256": te.artifact_sha256(BASE / "tournament_24_algos.py"),
                        "training_horizon": 7200, "split_seed": 2026000})
    if (out_dir / "TOURNAMENT_24_SUMMARY.json").exists():
        return
    env = os.environ.copy()
    env["T24_OUT_DIR"] = str(out_dir)
    env["T24_TRAIN_HORIZON"] = "7200"
    env["T24_SPLIT_SEED"] = "2026000"
    subprocess.run([sys.executable, str(BASE / "tournament_24_algos.py"), "--cores", str(live_cores(cores_cap)), "--anchor-s", "2400"], env=env, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, default=10)
    ap.add_argument("--only", default="", help="Optional single suite name to run")
    ap.add_argument("--shard", default="0/1", help="Shard K/M for Suite 1 factorial (e.g. 0/2 or 1/2)")
    args = ap.parse_args()
    sh_i, sh_n = [int(x) for x in args.shard.split("/")]

    st = load_status()
    suites = [
        ("suite1_factorial_30x10x24",     lambda: run_suite1_factorial(args.cores, sh_i, sh_n)),
        ("suite2_uniform_hp_24x4",        lambda: run_suite2_uniform_hp(args.cores)),
        ("suite3_redesigned_transfer_1v1", lambda: run_suite3_redesigned_transfer(args.cores)),
        ("suite4_t24_2h_seed0",           lambda: run_suite4_t24_seed0(args.cores)),
    ]
    had_failure = False
    for name, fn in suites:
        if args.only and args.only != name:
            continue
        print(f"\n[{now_iso()}] >>> STARTING {name} (cores={live_cores(args.cores)}) <<<", flush=True)
        st["suites"][name] = {"status": "running", "started_at": now_iso()}
        save_status(st)
        t0 = time.time()
        try:
            fn()
            st["suites"][name] = {"status": "done", "started_at": st["suites"][name]["started_at"], "finished_at": now_iso(), "wall_s": round(time.time() - t0, 1)}
            save_status(st)
            print(f"[{now_iso()}] <<< FINISHED {name} in {time.time() - t0:.1f}s >>>", flush=True)
        except Exception as exc:
            had_failure = True
            st["suites"][name] = {"status": "failed", "error": str(exc), "failed_at": now_iso(), "wall_s": round(time.time() - t0, 1)}
            save_status(st)
            print(f"[{now_iso()}] !!! FAILED {name}: {exc} !!!", flush=True)
    if had_failure:
        sys.exit(1)


if __name__ == "__main__":
    main()
