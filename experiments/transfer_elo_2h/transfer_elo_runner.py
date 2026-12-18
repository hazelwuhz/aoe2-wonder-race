#!/usr/bin/env python3
"""Staged Solo <-> 1v1 Transfer-of-Learning & Cross-Algorithm Single-Elimination Elo Tournament.

Implements the exact 3-stage progression + Stage 4 synthesis comparison:
  - Stage 1 (pilot):  1 stratified (map, civilization) pair — end-to-end validation
  - Stage 2 (joint6): 6 PCA-cluster-stratified (map, civilization) pairs trained jointly
  - Stage 3 (indep6): Same 6 stratified pairs trained independently per pair (carrying Elo)
  - Stage 4 (compare): Cross-stage synthesis + Spearman rank correlation vs. Seed 0 Tournament (#125)

All 24 algorithms compete (48 Elo entrants = 24 solo-trained + 24 1v1-trained, plus un-shifted
baseline online planner controls so both 48-entrant and 43-entrant rankings are reported).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

BASE = Path("/home/w/academics/CGOE/AA228/final project/experiment visuals/wonder-v3/mini-script-priors/followup/equal_budget_arms")
UP_DIR = BASE / "upgraded_ablations"
T24_DIR = BASE / "tournament_24"
OUT_DIR = Path(os.environ.get("WONDER_TRANSFER_OUT", str(BASE / "transfer_elo_editor_verified")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
CORES_FILE = OUT_DIR / "cores.txt"

if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
if str(UP_DIR) not in sys.path:
    sys.path.insert(0, str(UP_DIR))

import common_upgraded as cu  # noqa: E402
import tournament_24_algos as t24  # noqa: E402
from editor_benchmark_inputs import (
    UnavailableLayout, artifact_sha256, claim_run, controller_input, editor_input, map_seed, verify_split, with_map_seed,
)
from transfer_scoring import paired_transfer, restrict_to_common

BIN_TRANSFER = os.environ.get("WONDER_TRANSFER_BIN", "/home/w/aoe2-wonder-race-clone/build-transfer/aoe2sim")
DUEL_TIMEOUT_S = 480
TRAIN_HORIZON = 7200
EVAL_HORIZON = 7200

PURE_ONLINE_PLANNERS = ("plan_mcts", "plan_mcts_pw", "plan_mcts_dpw", "plan_pomcp", "plan_despot")
# 16 editor seed-2 layouts previously listed in results_v11/split_real*.json (flagged by Codex on Issue #126)
EXCLUDED_SEED2_LAYOUTS = {
    "alpine_lakes", "bog_islands", "border_dispute", "chaos_pit",
    "crater", "crater_lake", "dorothea_quarry", "graupel",
    "mired", "pacific_islands", "pilgrims", "salt_marsh",
    "shipwreck", "socotra", "volcanic_island", "water_nomad",
}
VARIANT_MAP = {
    "plan_mcts": "standard",
    "plan_mcts_pw": "pw",
    "plan_mcts_dpw": "dpw",
    "plan_pomcp": "pomcp",
    "plan_despot": "despot",
}


def get_live_cores(default: int = 14) -> int:
    try:
        v = int(CORES_FILE.read_text().strip())
        return max(1, min(14, v))
    except Exception:
        return default


def load_round1_hps() -> dict[str, dict]:
    """Load exact winning Round 1 hyperparameters for all 24 algorithms from Tournament #125."""
    hps = {}
    for algo in cu.ALL_24_ALGOS:
        p = T24_DIR / "round_1" / f"{algo}.json"
        if p.exists():
            d = json.loads(p.read_text())
            hp = d.get("best_hp") or {}
            hps[algo] = dict(hp)
        else:
            hps[algo] = {}
    return hps


def build_transfer_pairs(seed: int = 20261201) -> tuple[dict, list[dict]]:
    """Stratified-sample 6 main maps (1 per PCA cluster) + 1 separate pilot map, strictly excluding:
      - 5 unplayable Battle Royale (br_*) maps
      - 18 untouched Seed 0 global holdout maps (final_val_12 + final_test_6)
      - 16 previously listed seed-2 editor layouts (results_v11/split_real*.json, Issue #126)
    Civilizations are picked by simple random sampling across all 10 built-in civilizations."""
    out_file = OUT_DIR / "sampled_pairs.json"
    if out_file.exists():
        d = json.loads(out_file.read_text())
        if "pilot_pair" in d and "excluded_seed2_layouts" in d:
            return d["pilot_pair"], d["pairs"]

    km = json.loads((BASE / "map_pca_138/kmeans_clusters.json").read_text())
    split = json.loads((T24_DIR / "disjoint_seed0_split.json").read_text())
    holdout = {(t[0] if isinstance(t, list) else t["map"]) for t in split["final_val_12"]} | {(t[0] if isinstance(t, list) else t["map"]) for t in split["final_test_6"]}

    # Sort clusters easiest -> hardest by (wonder_rate, imperial_rate, castle_rate) descending
    profiles = sorted(
        km["cluster_profiles"],
        key=lambda c: (-float(c.get("wonder_rate", 0.0)), -float(c.get("imperial_rate", 0.0)), -float(c.get("castle_rate", 0.0))),
    )
    by_cluster: dict[int, list[str]] = {}
    excluded_keys = []
    cluster_order = []
    for rank_i, prof in enumerate(profiles):
        cid = int(prof["cluster"])
        eligible = []
        for mp in prof["maps"]:
            base_name = mp.split("#")[0]
            if mp.startswith("br_") or mp in holdout or base_name in EXCLUDED_SEED2_LAYOUTS:
                excluded_keys.append(mp)
                continue
            eligible.append(mp)
        if eligible:
            by_cluster[cid] = sorted(eligible)
            cluster_order.append((rank_i, cid))

    rng = np.random.default_rng(seed)
    civs = list(t24.CIVS_10)
    pairs = []
    chosen_layouts = {1: set(), 2: set()}

    candidates_by_cluster = {}
    for _, cid in cluster_order:
        candidates = {}
        for name in by_cluster[cid]:
            try:
                layouts = {n: {verified_map(with_map_seed(name, seed), n)["layout_sha256"]
                               for seed in (0, 1, 2)} for n in (1, 2)}
            except UnavailableLayout:
                continue
            if all(len(layouts[n]) == 3 for n in (1, 2)):
                candidates[name] = layouts
        candidates_by_cluster[cid] = candidates

    def choose_from(cid: int) -> str:
        candidates = candidates_by_cluster[cid]
        for name in rng.permutation(list(candidates)):
            layouts = candidates[name]
            if any(layouts[n] & chosen_layouts[n] for n in (1, 2)):
                continue
            for n in (1, 2):
                chosen_layouts[n].update(layouts[n])
            return str(name)
        raise UnavailableLayout(f"no independent, verified editor maps left in cluster {cid}")

    # Reserve scarce clusters first so aliases in larger clusters cannot consume their only map.
    for rank_i, cid in sorted(cluster_order, key=lambda item: len(candidates_by_cluster[item[1]])):
        chosen_mp = choose_from(cid)
        civ = civs[int(rng.integers(0, len(civs)))]
        pairs.append({"pair_idx": rank_i, "map": chosen_mp, "civ": civ,
                      "cluster_id": cid, "difficulty_rank": rank_i})
    pairs.sort(key=lambda pair: pair["difficulty_rank"])

    for _, easy_cid in cluster_order:
        try:
            pilot_mp = choose_from(easy_cid)
            break
        except UnavailableLayout:
            continue
    else:
        raise ValueError("no verified maps remain for the pilot")
    pilot_pair = {
        "pair_idx": -1,
        "map": pilot_mp,
        "civ": civs[int(rng.integers(0, len(civs)))],
        "cluster_id": easy_cid,
        "difficulty_rank": 0,
    }

    out_file.write_text(json.dumps({
        "seed": seed,
        "excluded_seed2_layouts": sorted(EXCLUDED_SEED2_LAYOUTS),
        "excluded_total_maps": sorted(set(excluded_keys)),
        "pilot_pair": pilot_pair,
        "pairs": pairs,
    }, indent=2))
    return pilot_pair, pairs


def save_vec(vec: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(" ".join(f"{float(x):.6g}" for x in vec[:119]) + "\n")
    return path


def eval_vectors_transfer(
    vecs: list[np.ndarray],
    tasks: list[tuple[str, int, str]],
    seconds: int,
    threads: int,
    players: int = 1,
    player_side: int = 1,
    opp_vec_path: Path | None = None,
    tag: str = "tr",
):
    """Evaluate Policy Search vectors in solo (players=1) or 1v1 (players=2) mode."""
    for key, _, _ in tasks:
        verified_map(key, players)
    uid = next(t24._UID)
    vfile = OUT_DIR / f"_tmp_{tag}_{uid}.vec"
    ofile = OUT_DIR / f"_tmp_{tag}_{uid}.jsonl"
    with vfile.open("w") as f:
        for v in vecs:
            f.write(" ".join(f"{float(x):.6g}" for x in v[:119]) + "\n")
    tasks_str = ",".join(f"{m}@{s}:{c}" for m, s, c in tasks)
    cmd = [
        BIN_TRANSFER, "evalvecs",
        "--vectors", str(vfile),
        "--tasks", tasks_str,
        "--seconds", str(int(seconds)),
        "--reach", "fixed",
        "--threads", str(max(1, threads)),
        "--players", str(int(players)),
        "--player-side", str(int(player_side)),
        "--out", str(ofile),
    ]
    if players >= 2 and opp_vec_path is not None:
        cmd += ["--opponent-vector", str(opp_vec_path)]
    t0 = time.time()
    try:
        result = subprocess.run(cmd, env=benchmark_env(), capture_output=True, text=True, timeout=3600)
        if result.returncode:
            raise RuntimeError(f"vector evaluation failed: {result.stderr[-2000:]}")
        expected = {(candidate, idx) for candidate in range(len(vecs)) for idx in range(len(tasks))}
        seen = set()
        games = [[] for _ in vecs]
        for line in ofile.read_text().splitlines():
            row = json.loads(line)
            match = row["cand"], row["task"]
            if match not in expected or match in seen:
                raise ValueError(f"unexpected or repeated vector result {match}")
            seen.add(match)
            game = row["game"]
            if (game["map"], game["seed"], game["civ"]) != tasks[match[1]] or game["status"] != "played":
                raise ValueError(f"vector result disagrees with requested match {match}")
            games[match[0]].append(game)
        if seen != expected:
            raise ValueError("vector evaluation returned an incomplete batch")
        wall = time.time() - t0
        return games, wall, wall * max(1, threads)
    finally:
        vfile.unlink(missing_ok=True)
        ofile.unlink(missing_ok=True)


def run_init_mini_tournament(pairs: list[dict], out_path: Path, seed: int) -> np.ndarray:
    """Mini-tournament (32 -> 16 -> 8 -> 4 -> 2 -> 1) on seeds 0 & 1 of `pairs` to pick initial vector."""
    if out_path.exists():
        d = json.loads(out_path.read_text())
        return np.array(d["winner_vec"], dtype=float)

    vecs = t24.sample_prior_vectors(32, seed=seed)
    all_tasks = [(with_map_seed(p["map"], sd), 7100 + sd, p["civ"]) for sd in (0, 1) for p in pairs]
    rng = np.random.default_rng(seed + 17)
    idx_order = list(range(len(all_tasks)))
    rng.shuffle(idx_order)
    all_tasks = [all_tasks[i] for i in idx_order]

    alive = list(range(32))
    stages = [1, 2, 4, 8, min(12, len(all_tasks))]
    for si, n_eval in enumerate(stages):
        n_eval = max(1, min(n_eval, len(all_tasks)))
        stage_tasks = all_tasks[:n_eval]
        sub_vecs = [vecs[i] for i in alive]
        res, w, _ = eval_vectors_transfer(
            sub_vecs, stage_tasks, seconds=TRAIN_HORIZON, threads=get_live_cores(14),
            players=1, player_side=1, tag=f"mt_s{si}",
        )
        scored = []
        for pos, orig_i in enumerate(alive):
            gs = res[pos]
            w_cnt = sum(1 for g in gs if g.get("wonder") is not None and float(g["wonder"]) > 0)
            mean_fit = float(np.mean([g["fitness"] for g in gs])) if gs else 0.0
            scored.append((w_cnt, mean_fit, orig_i))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        keep = max(1, len(alive) // 2)
        alive = [x[2] for x in scored[:keep]]
        print(f"    Mini-tournament S{si+1} ({len(sub_vecs)}->{len(alive)}, {n_eval} games): wall={w:.1f}s | leader fit={scored[0][1]:.3f}", flush=True)
        if len(alive) == 1:
            break

    win_i = alive[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "winner_idx": int(win_i),
        "winner_vec": [round(float(x), 6) for x in vecs[win_i]],
        "n_pairs": len(pairs),
    }, indent=2))
    return vecs[win_i]


def train_ps_mode(
    algo: str,
    hp: dict,
    init_vec: np.ndarray,
    train_tasks: list[tuple[str, int, str]],
    players: int,
    player_side: int,
    opp_vec_path: Path | None,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """Train one Policy Search algorithm using Round 1 hyperparameters in solo or 1v1 mode."""
    rng = np.random.default_rng(seed)
    u = t24.to_unit(init_vec)
    s_norm = t24.SENS / max(t24.SENS.max(), 1e-9)
    alpha = 1.0 + 2.0 * s_norm
    beta = np.ones(119, dtype=float)
    best_u = u.copy()
    best_tr = -1.0
    wall_tot, cpu_tot = 0.0, 0.0
    k_batch = min(2, len(train_tasks))
    n_steps = max(4, min(6, len(train_tasks) // max(1, k_batch) * 2))

    def _batch(si: int):
        start = (si * k_batch) % len(train_tasks)
        return [train_tasks[(start + j) % len(train_tasks)] for j in range(k_batch)]

    if algo == "ps_hill_thompson":
        step = float(hp.get("step", 0.10))
        block = int(hp.get("block", 4))
        for si in range(n_steps):
            theta = rng.beta(alpha, beta)
            cs = np.argsort(-theta)[:block]
            eff = np.maximum(step, t24.INT_FLOOR[cs])
            un = u.copy()
            un[cs] = np.clip(un[cs] + rng.normal(0.0, eff), 0.0, 1.0)
            res, w, c = eval_vectors_transfer(
                [t24.from_unit(u), t24.from_unit(un)], _batch(si), TRAIN_HORIZON, get_live_cores(14),
                players=players, player_side=player_side, opp_vec_path=opp_vec_path, tag=f"hc{si}",
            )
            wall_tot += w; cpu_tot += c
            s0 = float(np.mean([g["fitness"] for g in res[0]])) if res[0] else 0.0
            s1 = float(np.mean([g["fitness"] for g in res[1]])) if res[1] else 0.0
            if s1 > s0 + 1e-9:
                u = un; alpha[cs] += 1.0; cur = s1
            else:
                beta[cs] += 1.0; cur = s0
            if cur > best_tr:
                best_tr, best_u = cur, u.copy()

    elif algo == "ps_hooke_jeeves":
        step = float(hp.get("step", 0.12))
        decay = float(hp.get("decay", 0.85))
        block = int(hp.get("block", 2))
        for si in range(n_steps):
            theta = rng.beta(alpha, beta)
            cs = np.argsort(-theta)[:block]
            cands = [u.copy()]
            for idx in cs:
                eff = max(step, float(t24.INT_FLOOR[idx]))
                up = u.copy(); up[idx] = np.clip(up[idx] + eff, 0.0, 1.0)
                um = u.copy(); um[idx] = np.clip(um[idx] - eff, 0.0, 1.0)
                cands.extend([up, um])
            res, w, c = eval_vectors_transfer(
                [t24.from_unit(x) for x in cands], _batch(si), TRAIN_HORIZON, get_live_cores(14),
                players=players, player_side=player_side, opp_vec_path=opp_vec_path, tag=f"hj{si}",
            )
            wall_tot += w; cpu_tot += c
            scores = [float(np.mean([g["fitness"] for g in res[j]])) if res[j] else 0.0 for j in range(len(cands))]
            bj = int(np.argmax(scores))
            if bj > 0 and scores[bj] > scores[0] + 1e-9:
                u = cands[bj]; alpha[cs] += 1.0
            else:
                beta[cs] += 1.0; step = max(0.03, step * decay)
            if scores[bj] > best_tr:
                best_tr, best_u = scores[bj], cands[bj].copy()

    elif algo == "ps_spsa":
        c0 = float(hp.get("c0", 0.10))
        lr0 = float(hp.get("lr0", 0.08))
        for si in range(n_steps):
            ck = c0 / ((si + 1) ** 0.101)
            ak = lr0 / ((si + 1) ** 0.602)
            delta = rng.choice([-1.0, 1.0], size=119)
            eff_c = np.maximum(ck, t24.INT_FLOOR)
            up = np.clip(u + eff_c * delta, 0.0, 1.0)
            um = np.clip(u - eff_c * delta, 0.0, 1.0)
            res, w, c = eval_vectors_transfer(
                [t24.from_unit(up), t24.from_unit(um)], _batch(si), TRAIN_HORIZON, get_live_cores(14),
                players=players, player_side=player_side, opp_vec_path=opp_vec_path, tag=f"sp{si}",
            )
            wall_tot += w; cpu_tot += c
            sp_s = float(np.mean([g["fitness"] for g in res[0]])) if res[0] else 0.0
            sm_s = float(np.mean([g["fitness"] for g in res[1]])) if res[1] else 0.0
            g_est = (sp_s - sm_s) / (2.0 * eff_c * delta)
            u = np.clip(u + ak * np.clip(g_est, -1.0, 1.0), 0.0, 1.0)
            cur = max(sp_s, sm_s)
            if cur > best_tr:
                best_tr, best_u = cur, (up if sp_s >= sm_s else um).copy()

    elif algo == "ps_block_sgd":
        block = int(hp.get("block", 2))
        lr0 = float(hp.get("lr0", 0.12))
        for si in range(n_steps):
            cs = rng.choice(119, size=block, replace=False)
            cands = [u.copy()]
            for idx in cs:
                eff = max(0.08, float(t24.INT_FLOOR[idx]))
                up = u.copy(); up[idx] = np.clip(up[idx] + eff, 0.0, 1.0)
                cands.append(up)
            res, w, c = eval_vectors_transfer(
                [t24.from_unit(x) for x in cands], _batch(si), TRAIN_HORIZON, get_live_cores(14),
                players=players, player_side=player_side, opp_vec_path=opp_vec_path, tag=f"bs{si}",
            )
            wall_tot += w; cpu_tot += c
            scores = [float(np.mean([g["fitness"] for g in res[j]])) if res[j] else 0.0 for j in range(len(cands))]
            grad = np.zeros(119, dtype=float)
            for j, idx in enumerate(cs, start=1):
                eff = max(0.08, float(t24.INT_FLOOR[idx]))
                grad[idx] = (scores[j] - scores[0]) / eff
            u = np.clip(u + lr0 * np.clip(grad, -1.0, 1.0), 0.0, 1.0)
            bj = int(np.argmax(scores))
            if scores[bj] > best_tr:
                best_tr, best_u = scores[bj], cands[bj].copy()

    elif algo == "ps_cem":
        m_cands = int(hp.get("m_cands", 6))
        m_elite = int(hp.get("m_elite", 2))
        mu = u.copy()
        sigma = np.maximum(float(hp.get("sigma0", 0.12)), t24.INT_FLOOR)
        for si in range(max(3, n_steps - 1)):
            cands = [mu.copy()] + [np.clip(mu + rng.normal(0.0, sigma), 0.0, 1.0) for _ in range(m_cands - 1)]
            res, w, c = eval_vectors_transfer(
                [t24.from_unit(x) for x in cands], _batch(si), TRAIN_HORIZON, get_live_cores(14),
                players=players, player_side=player_side, opp_vec_path=opp_vec_path, tag=f"cem{si}",
            )
            wall_tot += w; cpu_tot += c
            scores = np.array([float(np.mean([g["fitness"] for g in res[j]])) if res[j] else 0.0 for j in range(len(cands))])
            order = np.argsort(-scores)
            elites = np.array([cands[j] for j in order[:m_elite]])
            mu = 0.7 * np.mean(elites, axis=0) + 0.3 * mu
            sigma = np.maximum(0.03, np.maximum(np.std(elites, axis=0), t24.INT_FLOOR))
            if float(scores[order[0]]) > best_tr:
                best_tr, best_u = float(scores[order[0]]), cands[int(order[0])].copy()

    elif algo == "ps_genetic":
        m_cands = int(hp.get("m_cands", 6))
        mut_std = float(hp.get("mut_std", 0.10))
        pool = [u.copy()] + [np.clip(u + rng.normal(0.0, np.maximum(mut_std, t24.INT_FLOOR)), 0.0, 1.0) for _ in range(m_cands - 1)]
        for si in range(max(3, n_steps - 1)):
            res, w, c = eval_vectors_transfer(
                [t24.from_unit(x) for x in pool], _batch(si), TRAIN_HORIZON, get_live_cores(14),
                players=players, player_side=player_side, opp_vec_path=opp_vec_path, tag=f"ga{si}",
            )
            wall_tot += w; cpu_tot += c
            scores = np.array([float(np.mean([g["fitness"] for g in res[j]])) if res[j] else 0.0 for j in range(len(pool))])
            order = np.argsort(-scores)
            p1, p2 = pool[int(order[0])].copy(), pool[int(order[1])].copy()
            if float(scores[order[0]]) > best_tr:
                best_tr, best_u = float(scores[order[0]]), p1.copy()
            new_pool = [p1, p2]
            while len(new_pool) < m_cands:
                mask = rng.random(119) < 0.5
                child = np.where(mask, p1, p2)
                child = np.clip(child + rng.normal(0.0, np.maximum(mut_std, t24.INT_FLOOR)), 0.0, 1.0)
                new_pool.append(child)
            pool = new_pool
    else:
        raise ValueError(algo)

    return t24.from_unit(best_u), {"train_score": round(best_tr, 4), "wall_s": round(wall_tot, 1), "cpu_s": round(cpu_tot, 1)}


def train_rl_mode(
    algo: str,
    hp: dict,
    train_tasks: list[tuple[str, int, str]],
    players: int,
    player_side: int,
    opp_vec_path: Path | None,
    ckpt_path: Path,
    episodes: int | None = None,
    threads: int | None = None,
) -> dict:
    """Train one RL algorithm (or plan_acmcts actor) in solo or 1v1 mode and persist its checkpoint."""
    for key, _, _ in train_tasks:
        verified_map(key, players)
    rl_name = "ac_gae" if algo == "plan_acmcts" else algo[3:]
    uid = next(t24._UID)
    tfile = OUT_DIR / f"_tmp_rlt_{uid}.json"
    ofile = OUT_DIR / f"_tmp_rlo_{uid}.json"
    tfile.write_text(json.dumps({
        "train": [{"map": m, "seed": s, "civ": c} for m, s, c in train_tasks],
        "test":  [{"map": train_tasks[0][0], "seed": train_tasks[0][1], "civ": train_tasks[0][2]}],
    }))
    if episodes is None:
        episodes = max(8, len(train_tasks) * 2) if algo != "plan_acmcts" else max(6, len(train_tasks))
    if threads is None:
        threads = get_live_cores(14)
    cmd = [
        BIN_TRANSFER, "rl_train",
        "--algo", rl_name,
        "--tasks", str(tfile),
        "--test-key", "test",
        "--episodes", str(episodes),
        "--workers", str(threads),
        "--horizon", str(TRAIN_HORIZON),
        "--eval-horizon", str(TRAIN_HORIZON),
        "--players", str(players),
        "--player-side", str(player_side),
        "--reward-mode", str(hp.get("reward", "combined")),
        "--out", str(ofile),
    ]
    if players >= 2 and opp_vec_path is not None:
        cmd += ["--opponent-vector", str(opp_vec_path)]
    if "lr" in hp:
        cmd += ["--lr", str(hp["lr"])]
    if "eps" in hp:
        cmd += ["--eps", str(hp["eps"])]
    if "gamma" in hp:
        cmd += ["--gamma", str(hp["gamma"])]
    if "lam" in hp:
        cmd += ["--gae-lambda", str(hp["lam"])]

    t0 = time.time()
    r = subprocess.run(cmd, env=benchmark_env(), capture_output=True, text=True, timeout=1800)
    wall = time.time() - t0
    tfile.unlink(missing_ok=True)
    if r.returncode != 0 or not ofile.exists():
        ofile.unlink(missing_ok=True)
        return {"error": True, "rc": r.returncode, "stderr": r.stderr[-200:], "wall_s": round(wall, 1)}
    data = json.loads(ofile.read_text())
    ofile.unlink(missing_ok=True)
    ev = data.get("evals", [{}])[-1]
    if not isinstance(ev.get("checkpoint_params"), dict) or not ev["checkpoint_params"].get("kind"):
        return {"error": True, "stderr": "trainer produced no loadable checkpoint", "wall_s": round(wall, 1)}
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps({
        "algo": algo,
        "players": players,
        "player_side": player_side,
        "observation_version": data.get("observation_version", "v1"),
        "checkpoint_params": ev.get("checkpoint_params"),
    }))
    curve = data.get("train_curve", [])
    tr_s = float(np.mean([c.get("mean_fitness", 0.0) for c in curve[-3:]])) if curve else 0.0
    return {"train_score": round(tr_s, 4), "wall_s": round(wall, 1), "cpu_s": round(wall * threads, 1)}


def benchmark_env() -> dict:
    env = t24.ENV.copy()
    env["AOE_REAL_MAP_CACHE"] = os.environ.get("AOE_REAL_MAP_CACHE", env["AOE_REAL_MAP_CACHE"])
    return env


def verified_map(key: str, players: int) -> dict:
    cache = Path(benchmark_env()["AOE_REAL_MAP_CACHE"]).resolve()
    manifest = Path(os.environ.get("WONDER_EDITOR_MANIFEST", str(cache.with_name("editor-cache-audit.json")))).resolve()
    return editor_input(cache, manifest, key, players)


def run_identity(groups: dict[str, list[str]]) -> dict:
    return {"engine_sha256": artifact_sha256(BIN_TRANSFER),
            "timeout_seconds": DUEL_TIMEOUT_S,
            "training_horizon": TRAIN_HORIZON, "evaluation_horizon": EVAL_HORIZON,
            "runner_sha256": artifact_sha256(__file__),
            "maps": {split: {key: {str(n): verified_map(key, n) for n in (1, 2)} for key in keys}
                     for split, keys in groups.items()}}


def progress_log(stderr: str | bytes | None) -> list[dict]:
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    events = []
    for line in (stderr or "").splitlines(keepends=True):
        if not line.startswith("match_progress ") or not line.endswith("\n"):
            continue
        try:
            events.append(json.loads(line.removeprefix("match_progress ")))
        except json.JSONDecodeError:
            events.append({"invalid_progress": line.rstrip("\n")})
    return events


def run_duel_match(
    map_name: str,
    seed: int,
    civ: str,
    players: int,
    p1_spec: dict,
    p2_spec: dict | None = None,
    horizon: int = EVAL_HORIZON,
    rng_seed: int = 7000,
) -> dict:
    """Invoke `aoe2sim duel` for either solo replay (players=1) or head-to-head 1v1 match (players=2)."""
    if map_seed(map_name) != seed:
        raise ValueError(f"editor key {map_name} disagrees with requested editor seed {seed}")
    layout = verified_map(map_name, players)
    cmd = [
        BIN_TRANSFER, "duel",
        "--map", map_name,
        "--seed", str(int(seed)),
        "--civ", civ,
        "--players", str(int(players)),
        "--seconds", str(int(horizon)),
        "--rng", str(int(rng_seed)),
        "--diagnostic-interval", "15",
    ]

    def _add(prefix: str, spec: dict):
        cmd.extend([f"--{prefix}-type", spec["type"]])
        if spec.get("path"):
            cmd.extend([f"--{prefix}-path", str(spec["path"])])
        if spec.get("micro"):
            cmd.extend([f"--{prefix}-micro", str(spec["micro"])])
        if spec.get("variant"):
            cmd.extend([f"--{prefix}-variant", str(spec["variant"])])
        for k in ("sims", "depth", "lookahead", "interval", "particles"):
            if k in spec and spec[k] is not None:
                cmd.extend([f"--{prefix}-{k}", str(spec[k])])

    _add("p1", p1_spec)
    if players >= 2 and p2_spec is not None:
        _add("p2", p2_spec)

    t0 = time.monotonic()
    evidence = {"map": map_name, "seed": seed, "rng_seed": rng_seed, "civ": civ,
                "horizon": horizon, "players": players, **layout}
    try:
        evidence["engine_sha256"] = artifact_sha256(BIN_TRANSFER)
        for seat, spec in (("p1", p1_spec), ("p2", p2_spec)):
            if spec is not None:
                evidence[seat + "_inputs"] = controller_input(spec)
        r = subprocess.run(cmd, env=benchmark_env(), capture_output=True, text=True, timeout=DUEL_TIMEOUT_S)
        wall = time.monotonic() - t0
        if r.returncode != 0:
            return {**evidence, "failed": True, "rc": r.returncode, "stderr": r.stderr[-2000:],
                    "progress": progress_log(r.stderr), "wall_s": wall, "winner": None}
        res = json.loads(r.stdout)
        for key in ("map", "seed", "civ", "players", "horizon"):
            if res[key] != evidence[key]:
                raise ValueError(f"engine returned a different {key}")
        winner = res["winner"]
        if type(winner) is not int or winner not in range(players + 1):
            raise ValueError(f"engine returned an invalid winner: {winner!r}")
        for seat, spec in (("p1", p1_spec), ("p2", p2_spec)):
            if spec is not None and res[seat]["controller"]["type"] != spec["type"]:
                raise ValueError(f"engine returned a different controller for {seat}")
        return {**res, **evidence, "progress": progress_log(r.stderr)}
    except subprocess.TimeoutExpired as exc:
        return {**evidence, "failed": True, "timeout": True, "winner": None,
                "wall_s": time.monotonic() - t0, "progress": progress_log(exc.stderr)}
    except (OSError, ValueError, KeyError) as exc:
        return {**evidence, "failed": True, "winner": None, "stderr": str(exc),
                "wall_s": time.monotonic() - t0}


def valid_duel_outcome(result: dict, players: int) -> bool:
    winner = result.get("winner")
    return (not result.get("failed") and not result.get("timeout")
            and type(winner) is int and winner in range(players + 1))


def make_agent_spec(algo: str, hp: dict, ckpt_path: Path | None, micro_path: Path | None = None) -> dict:
    if algo.startswith("ps_"):
        return {"type": "vec", "path": str(ckpt_path)}
    if algo.startswith("rl_"):
        return {"type": "rl", "path": str(ckpt_path)}
    if algo == "plan_acmcts":
        return {"type": "acmcts", "path": str(ckpt_path), "micro": str(micro_path) if micro_path else None, "sims": 4, "depth": 2, "lookahead": 60, "interval": 60}
    return {
        "type": "mcts",
        "variant": VARIANT_MAP[algo],
        "micro": str(micro_path) if micro_path else None,
        "sims": min(6, int(hp.get("sims", 4))),
        "depth": 2 if algo == "plan_despot" else min(3, int(hp.get("depth", 3))),
        "lookahead": int(hp.get("lookahead", 60)),
        "interval": int(hp.get("interval", 60)),
        "particles": int(hp.get("particles", 4)),
    }


def elo_update(ra: float, rb: float, score_a: float, k: float = 32.0) -> tuple[float, float]:
    ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
    return ra + k * (score_a - ea), rb + k * ((1.0 - score_a) - (1.0 - ea))


def run_single_elim_elo(
    entrants: dict[str, dict],
    pairs: list[dict],
    elo: dict[str, float],
    out_jsonl: Path,
    rng_seed: int,
) -> dict:
    """Run a 48-entrant single-elimination cross-algorithm Elo bracket (side-swapped 2-game pairings),
    carrying Elo ratings continuously across rounds."""
    rng = np.random.default_rng(rng_seed)
    names = list(entrants.keys())
    # Seed bracket by current Elo (with deterministic tie-break shuffle)
    rng.shuffle(names)
    names.sort(key=lambda nm: -elo.get(nm, 1500.0))

    # Standard 64-slot single-elimination bracket with 16 first-round byes for 48 entrants
    n = len(names)
    p2 = 1
    while p2 < n:
        p2 *= 2
    n_byes = p2 - n
    byes = names[:n_byes]
    play_in = names[n_byes:]

    history = []
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                history.append(json.loads(line))
    engine = artifact_sha256(BIN_TRANSFER)
    cached = {
        (row["round"], row["a"], row["b"]): row for row in history
        if not row.get("g1_failed", True) and not row.get("g2_failed", True)
        and row.get("engine_sha256") == engine
        and valid_duel_outcome(row.get("match_1", {}), 2)
        and valid_duel_outcome(row.get("match_2", {}), 2)
    }

    round_num = 1
    active_pairs_list = [(play_in[i], play_in[i + 1]) for i in range(0, len(play_in), 2)]
    waiting_byes = list(byes)
    round_records = []

    while active_pairs_list:
        print(f"  [Elo Bracket Round {round_num}: {len(active_pairs_list)} pairings (carrying Elo)]", flush=True)
        pair_obj = pairs[(round_num - 1) % len(pairs)]
        mp, cv = with_map_seed(pair_obj["map"], 2), pair_obj["civ"]

        # Run all side-swapped 2-game pairings in parallel across live cores
        to_run = []
        for idx, (ea_name, eb_name) in enumerate(active_pairs_list):
            if (round_num, ea_name, eb_name) not in cached:
                to_run.append((idx, ea_name, eb_name))

        def _play_pairing(item):
            idx, ea_name, eb_name = item
            # Game 1: A as Player 1 (left) vs B as Player 2 (right)
            g1 = run_duel_match(mp, 2, cv, 2, entrants[ea_name], entrants[eb_name], rng_seed=rng_seed + round_num * 1000 + idx * 2)
            # Game 2: B as Player 1 (left) vs A as Player 2 (right)
            g2 = run_duel_match(mp, 2, cv, 2, entrants[eb_name], entrants[ea_name], rng_seed=rng_seed + round_num * 1000 + idx * 2)
            g1_fail = not valid_duel_outcome(g1, 2)
            g2_fail = not valid_duel_outcome(g2, 2)
            sa1 = None if g1_fail else (1.0 if g1.get("winner") == 1 else (0.0 if g1.get("winner") == 2 else 0.5))
            sa2 = None if g2_fail else (1.0 if g2.get("winner") == 2 else (0.0 if g2.get("winner") == 1 else 0.5))
            # Tiebreak by faster completed Wonder time across the cleanly played games
            wa = [x for x in (None if g1_fail else g1.get("p1", {}).get("wonder"), None if g2_fail else g2.get("p2", {}).get("wonder")) if x is not None and x > 0]
            wb = [x for x in (None if g1_fail else g1.get("p2", {}).get("wonder"), None if g2_fail else g2.get("p1", {}).get("wonder")) if x is not None and x > 0]
            valid_scores = [s for s in (sa1, sa2) if s is not None]
            tot_a = sum(valid_scores) if valid_scores else None
            half_played = 0.5 * len(valid_scores)
            if tot_a is not None and tot_a > half_played:
                adv = ea_name
            elif tot_a is not None and tot_a < half_played:
                adv = eb_name
            else:
                ma = float(np.mean(wa)) if wa else 99999.0
                mb = float(np.mean(wb)) if wb else 99999.0
                adv = ea_name if ma <= mb else eb_name
            return {
                "round": round_num, "map": mp, "civ": cv, "a": ea_name, "b": eb_name,
                "score_a_g1": sa1, "score_a_g2": sa2, "score_a_total": tot_a,
                "g1_failed": g1_fail, "g2_failed": g2_fail, "engine_sha256": engine,
                "match_1": g1, "match_2": g2,
                "wonder_a_mean_s": round(float(np.mean(wa)), 1) if wa else None,
                "wonder_b_mean_s": round(float(np.mean(wb)), 1) if wb else None,
                "winner": adv,
                "wall_s": round(float(g1.get("wall_s", 0.0)) + float(g2.get("wall_s", 0.0)), 1),
            }

        if to_run:
            with ThreadPoolExecutor(max_workers=get_live_cores(14)) as ex:
                futs = [ex.submit(_play_pairing, it) for it in to_run]
                for fut in as_completed(futs):
                    rec = fut.result()
                    cached[(rec["round"], rec["a"], rec["b"])] = rec
                    with out_jsonl.open("a") as f:
                        f.write(json.dumps(rec) + "\n")

        winners = []
        for ea_name, eb_name in active_pairs_list:
            rec = cached[(round_num, ea_name, eb_name)]
            # Update Elo ONLY on cleanly played games (never count computer timeouts as draws!)
            ra, rb = elo.get(ea_name, 1500.0), elo.get(eb_name, 1500.0)
            if rec.get("g1_failed", True) or rec.get("g2_failed", True):
                raise RuntimeError(f"unfinished pairing {ea_name} vs {eb_name}; replay before advancing")
            if rec.get("score_a_g1") is not None and not rec.get("g1_failed"):
                ra, rb = elo_update(ra, rb, rec["score_a_g1"])
            if rec.get("score_a_g2") is not None and not rec.get("g2_failed"):
                ra, rb = elo_update(ra, rb, rec["score_a_g2"])
            elo[ea_name], elo[eb_name] = round(ra, 2), round(rb, 2)
            winners.append(rec["winner"])
            round_records.append(rec)

        next_pool = waiting_byes + winners
        waiting_byes = []
        if len(next_pool) <= 1:
            champion = next_pool[0] if next_pool else None
            break
        active_pairs_list = [(next_pool[i], next_pool[i + 1]) for i in range(0, len(next_pool), 2)]
        round_num += 1

    return {"champion": champion, "n_pairings": len(round_records), "elo": dict(elo)}


def run_one_block(
    block_name: str,
    pairs: list[dict],
    hps: dict[str, dict],
    elo_state: dict[str, float],
    seed_offset: int,
    elo_repeats: int = 1,
) -> dict:
    """Execute one full Transfer + Cross-Algorithm Elo block on `pairs`."""
    bdir = OUT_DIR / block_name
    groups = {"train": [with_map_seed(p["map"], sd) for sd in (0, 1) for p in pairs],
              "test": [with_map_seed(p["map"], 2) for p in pairs]}
    verify_split(groups, verified_map)
    claim_run(bdir, {**run_identity(groups), "pairs": pairs, "hyperparameters": hps,
                    "seed_offset": seed_offset, "rounds": elo_repeats,
                    "tournament_inputs": {name: artifact_sha256(T24_DIR / name) for name in
                                          ("TOURNAMENT_24_SUMMARY.json", "round_1/init_vector.json")}})
    ckpt_dir = bdir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n================ TRANSFER BLOCK: {block_name} ({len(pairs)} pairs) ================", flush=True)
    # 1. Shared initial-vector mini-tournament (seeds 0 & 1)
    init_vec = run_init_mini_tournament(pairs, bdir / "init_mini_tournament.json", seed=2026500 + seed_offset)
    init_vec_path = save_vec(init_vec, ckpt_dir / "init_mini_winner.vec")

    train_tasks = [(with_map_seed(p["map"], sd), 7100 + sd, p["civ"]) for sd in (0, 1) for p in pairs]
    train_log_file = bdir / "training_results.jsonl"
    done_train = {}
    if train_log_file.exists():
        for line in train_log_file.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_train[(r["algo"], r["mode"])] = r

    # 2. Train all 18 trainable algorithms + plan_acmcts in SOLO (left) and 1v1 (right)
    train_order = list(cu.PS_6_ALGOS) + list(cu.RL_12_ALGOS) + ["plan_acmcts"]
    for ai, algo in enumerate(train_order):
        hp = hps.get(algo, {})
        for mode, pl, side in (("solo", 1, 1), ("1v1", 2, 2)):
            if (algo, mode) in done_train:
                prior = done_train[(algo, mode)]
                if prior["checkpoint_sha256"] != artifact_sha256(prior["ckpt"]):
                    raise ValueError(f"checkpoint changed for {algo}/{mode}")
                continue
            opp_p = init_vec_path if pl == 2 else None
            if algo.startswith("ps_"):
                vec, meta = train_ps_mode(algo, hp, init_vec, train_tasks, players=pl, player_side=side, opp_vec_path=opp_p, seed=seed_offset + ai * 13 + pl)
                cpath = save_vec(vec, ckpt_dir / f"{algo}_{mode}.vec")
                rec = {"algo": algo, "mode": mode, "ckpt": str(cpath), **meta}
            else:
                cpath = ckpt_dir / f"{algo}_{mode}_ckpt.json"
                meta = train_rl_mode(algo, hp, train_tasks, players=pl, player_side=side, opp_vec_path=opp_p, ckpt_path=cpath)
                rec = {"algo": algo, "mode": mode, "ckpt": str(cpath), **meta}
            if rec.get("error"):
                raise RuntimeError(f"training {algo} in {mode} failed: {rec}")
            rec["checkpoint_sha256"] = artifact_sha256(cpath)
            done_train[(algo, mode)] = rec
            with train_log_file.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  [Train {block_name}] {algo:16s} {mode:4s} score={rec.get('train_score', 0.0):.3f} wall={rec.get('wall_s', 0.0):.1f}s", flush=True)

    # 3. Build 48 entrant specs (24 solo-trained + 24 1v1-trained) + 5 un-shifted baseline online controls
    solo_base_vec = ckpt_dir / "ps_cem_solo.vec"
    v1_base_vec = ckpt_dir / "ps_cem_1v1.vec"
    entrants: dict[str, dict] = {}
    for algo in cu.ALL_24_ALGOS:
        hp = hps.get(algo, {})
        if algo in PURE_ONLINE_PLANNERS:
            entrants[f"{algo}__solo"] = make_agent_spec(algo, hp, None, micro_path=solo_base_vec if solo_base_vec.exists() else init_vec_path)
            entrants[f"{algo}__1v1"]  = make_agent_spec(algo, hp, None, micro_path=v1_base_vec if v1_base_vec.exists() else init_vec_path)
        elif algo == "plan_acmcts":
            entrants[f"{algo}__solo"] = make_agent_spec(algo, hp, ckpt_dir / f"{algo}_solo_ckpt.json", micro_path=solo_base_vec if solo_base_vec.exists() else init_vec_path)
            entrants[f"{algo}__1v1"]  = make_agent_spec(algo, hp, ckpt_dir / f"{algo}_1v1_ckpt.json", micro_path=v1_base_vec if v1_base_vec.exists() else init_vec_path)
        elif algo.startswith("ps_"):
            entrants[f"{algo}__solo"] = make_agent_spec(algo, hp, ckpt_dir / f"{algo}_solo.vec")
            entrants[f"{algo}__1v1"]  = make_agent_spec(algo, hp, ckpt_dir / f"{algo}_1v1.vec")
        else:
            entrants[f"{algo}__solo"] = make_agent_spec(algo, hp, ckpt_dir / f"{algo}_solo_ckpt.json")
            entrants[f"{algo}__1v1"]  = make_agent_spec(algo, hp, ckpt_dir / f"{algo}_1v1_ckpt.json")

    baseline_planners = {
        f"{algo}__base": make_agent_spec(algo, hps.get(algo, {}), None, micro_path=None)
        for algo in PURE_ONLINE_PLANNERS
    }

    # 4. Held-out Seed 2 Transfer Evaluation (solo->solo, solo->1v1, 1v1->solo, 1v1->1v1 + baseline controls)
    # Use a DISTINCT held-out evaluation opponent (Round 4 CEM champion from #125) and swap sides (P1 & P2) in 1v1!
    t24_sum = json.loads((T24_DIR / "TOURNAMENT_24_SUMMARY.json").read_text())
    heldout_opp_vec = np.array(t24_sum["final_global_selection"]["selected_global_vec"], dtype=float)
    heldout_opp_path = save_vec(heldout_opp_vec, ckpt_dir / "heldout_eval_opp_cem_r4.vec")

    eval_file = bdir / "seed2_transfer_eval.jsonl"
    done_eval = {}
    if eval_file.exists():
        for line in eval_file.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                match = r.get("match", {})
                players = 1 if r.get("eval_mode") == "solo" else 2
                if (match.get("engine_sha256") == artifact_sha256(BIN_TRANSFER)
                        and not r.get("failed") and valid_duel_outcome(match, players)):
                    done_eval[(r["agent"], r["eval_mode"], r["map"])] = r

    opp_spec = {"type": "vec", "path": str(heldout_opp_path)}
    eval_jobs = []
    # Include init_mini_winner as before-training baseline control alongside all 48 entrants + 5 un-shifted planners
    init_baseline = {"init_mini_winner__base": {"type": "vec", "path": str(init_vec_path)}}
    all_eval_agents = {**entrants, **baseline_planners, **init_baseline}
    for aname, aspec in all_eval_agents.items():
        for p in pairs:
            for emode in ("solo", "1v1_p1", "1v1_p2"):
                if (aname, emode, with_map_seed(p["map"], 2)) not in done_eval:
                    eval_jobs.append((aname, aspec, emode, p))

    print(f"  [Seed 2 Transfer Eval: {len(eval_jobs)} games todo across {len(all_eval_agents)} agents x {len(pairs)} pairs x (solo + side-swapped 1v1)]", flush=True)

    def _run_ev(job):
        aname, aspec, emode, p = job
        if emode == "solo":
            res = run_duel_match(with_map_seed(p["map"], 2), 2, p["civ"], 1, aspec, None, rng_seed=seed_offset + 901)
            pinfo = res.get("p1", {})
        elif emode == "1v1_p1":
            # Evaluate as Player 1 (left) vs distinct held-out opponent on Player 2 (right)
            res = run_duel_match(with_map_seed(p["map"], 2), 2, p["civ"], 2, aspec, opp_spec, rng_seed=seed_offset + 902)
            pinfo = res.get("p1", {})
        else:
            # Evaluate as Player 2 (right) vs distinct held-out opponent on Player 1 (left)
            res = run_duel_match(with_map_seed(p["map"], 2), 2, p["civ"], 2, opp_spec, aspec, rng_seed=seed_offset + 902)
            pinfo = res.get("p2", {})
        is_failed = not valid_duel_outcome(res, 1 if emode == "solo" else 2)
        if is_failed:
            win_flag = None
        elif emode == "solo":
            win_flag = 1.0 if (pinfo.get("wonder") is not None and pinfo.get("wonder") > 0) else 0.0
        elif emode == "1v1_p1":
            win_flag = 1.0 if res.get("winner") == 1 else (0.5 if res.get("winner") == 0 else 0.0)
        else:
            win_flag = 1.0 if res.get("winner") == 2 else (0.5 if res.get("winner") == 0 else 0.0)
        return {
            "agent": aname, "eval_mode": emode, "map": res["map"], "civ": p["civ"],
            "wonder": None if is_failed else pinfo.get("wonder"), "age": pinfo.get("age"), "villagers": pinfo.get("villagers"),
            "win_score": win_flag, "wall_s": res.get("wall_s", 0.0),
            "failed": is_failed, "timeout": bool(res.get("timeout")),
            "match": res,
        }

    if eval_jobs:
        with ThreadPoolExecutor(max_workers=get_live_cores(14)) as ex:
            futs = [ex.submit(_run_ev, j) for j in eval_jobs]
            done_c = 0
            for fut in as_completed(futs):
                rec = fut.result()
                done_eval[(rec["agent"], rec["eval_mode"], rec["map"])] = rec
                with eval_file.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                done_c += 1
                if done_c % 24 == 0 or done_c == len(eval_jobs):
                    print(f"    Seed 2 transfer eval progress: {done_c}/{len(eval_jobs)}", flush=True)

    # 5. Cross-Algorithm 48-Entrant Single-Elimination Elo Tournament (side-swapped 2-game pairings; repeated elo_repeats times carrying Elo)
    elo_res = {"champion": None, "elo": dict(elo_state), "champions_by_repeat": []}
    cur_elo = dict(elo_state)
    for rep_i in range(max(1, int(elo_repeats))):
        rep_pairs = pairs[rep_i % len(pairs):] + pairs[:rep_i % len(pairs)]
        rep_jsonl = bdir / (f"elo_matches_rep{rep_i+1}.jsonl" if elo_repeats > 1 else "elo_matches.jsonl")
        rr = run_single_elim_elo(entrants, rep_pairs, cur_elo, rep_jsonl, rng_seed=seed_offset + 5000 + rep_i * 777)
        cur_elo = dict(rr["elo"])
        elo_res["champion"] = rr["champion"]
        elo_res["champions_by_repeat"].append(rr["champion"])
    elo_res["elo"] = cur_elo

    # Aggregate 2x2 transfer table (combining side-swapped 1v1_p1 + 1v1_p2 for 1v1 eval, with explicit W/D/L & timeouts)
    transfer_matrix = {"solo_to_solo": [], "solo_to_1v1": [], "1v1_to_solo": [], "1v1_to_1v1": []}
    for algo in cu.ALL_24_ALGOS:
        for tr_m in ("solo", "1v1"):
            for ev_m in ("solo", "1v1"):
                key = f"{tr_m}_to_{ev_m}"
                ev_modes = ("solo",) if ev_m == "solo" else ("1v1_p1", "1v1_p2")
                rows = [
                    done_eval[(f"{algo}__{tr_m}", em, with_map_seed(p["map"], 2))]
                    for p in pairs for em in ev_modes
                    if (f"{algo}__{tr_m}", em, with_map_seed(p["map"], 2)) in done_eval
                ]
                if rows:
                    played = [r for r in rows if not r.get("failed") and not r.get("timeout") and r.get("win_score") is not None]
                    comp = float(np.mean([1.0 if (r["wonder"] is not None and r["wonder"] > 0) else 0.0 for r in played])) if played else 0.0
                    points = float(np.mean([r["win_score"] for r in played])) if played else 0.0
                    wins = sum(1 for r in played if r["win_score"] == 1.0)
                    draws = sum(1 for r in played if r["win_score"] == 0.5)
                    losses = sum(1 for r in played if r["win_score"] == 0.0)
                    timeouts = sum(1 for r in rows if r.get("failed") or r.get("timeout"))
                    ws = [r["wonder"] / 60.0 for r in played if r["wonder"] is not None and r["wonder"] > 0]
                    transfer_matrix[key].append({
                        "algo": algo, "played": len(played), "total": len(rows),
                        "comp_rate": comp, "win_rate": wins / len(played) if played else 0.0,
                        "mean_match_points": points,
                        "wins": wins, "draws": draws, "losses": losses, "timeouts": timeouts,
                        "med_min": float(np.median(ws)) if ws else None,
                    })

    summary = {
        "block": block_name,
        "pairs": pairs,
        "elo_champion": elo_res["champion"],
        "elo_ratings": elo_res["elo"],
        "transfer_summary": {
            k: {
                "mean_comp_rate": round(float(np.mean([x["comp_rate"] for x in v])), 4) if v else 0.0,
                "mean_win_rate": round(float(np.mean([x["win_rate"] for x in v])), 4) if v else 0.0,
                "median_completed_min": round(float(np.median([x["med_min"] for x in v if x["med_min"] is not None])), 2) if any(x["med_min"] is not None for x in v) else None,
            }
            for k, v in transfer_matrix.items()
        },
        "transfer_by_algo": transfer_matrix,
        # Solo-trained vs 1v1-trained compared on identical (algorithm, mode, map, civ) cells; controls excluded.
        "paired_transfer": paired_transfer(done_eval.values(), cu.ALL_24_ALGOS),
    }
    (bdir / "BLOCK_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    print(f"=== BLOCK {block_name} COMPLETE | Elo Champion: {elo_res['champion']} ===", flush=True)
    for k, v in summary["transfer_summary"].items():
        print(f"  {k:14s}: comp={100*v['mean_comp_rate']:5.1f}%  win={100*v['mean_win_rate']:5.1f}%  med={v['median_completed_min']}m", flush=True)
    return summary


def compare_with_tournament_125(elo: dict[str, float]) -> dict:
    """Compute Spearman rank correlation between 1v1 Elo ratings and Seed 0 Tournament #125 rankings."""
    t24_sum = json.loads((T24_DIR / "TOURNAMENT_24_SUMMARY.json").read_text())
    r1_rank = {e["algo"]: idx + 1 for idx, e in enumerate(t24_sum["rounds"][0]["ranking"])}
    # Final overall tournament rank (survival round, then round rank)
    final_rank = {}
    seen = set()
    rank_cursor = 1
    for rnd in reversed(t24_sum["rounds"]):
        for e in rnd["ranking"]:
            if e["algo"] not in seen:
                final_rank[e["algo"]] = rank_cursor
                seen.add(e["algo"])
                rank_cursor += 1

    out = {}
    for mode_tag in ("solo", "1v1", "mean"):
        # Correlate only entrants that have a rating; a missing entrant is never treated as 1500.
        if mode_tag == "mean":
            rated = {a: 0.5 * (elo[f"{a}__solo"] + elo[f"{a}__1v1"])
                     for a in cu.ALL_24_ALGOS if f"{a}__solo" in elo and f"{a}__1v1" in elo}
        else:
            rated = {a: elo[f"{a}__{mode_tag}"] for a in cu.ALL_24_ALGOS if f"{a}__{mode_tag}" in elo}
        algos, dropped = restrict_to_common(rated, r1_rank, final_rank)
        e_vals = [rated[a] for a in algos]
        # Negative rank so higher = better (aligned with higher Elo = better)
        r1_score = [-r1_rank[a] for a in algos]
        fin_score = [-final_rank[a] for a in algos]
        usable = len(algos) >= 3 and np.std(e_vals) > 1e-9
        rho_r1 = round(float(spearmanr(e_vals, r1_score).statistic), 4) if usable else None
        rho_fin = round(float(spearmanr(e_vals, fin_score).statistic), 4) if usable else None
        out[mode_tag] = {"spearman_vs_r1": rho_r1, "spearman_vs_final": rho_fin,
                         "n": len(algos), "dropped": [a for a in dropped if a in cu.ALL_24_ALGOS]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "joint6", "indep6", "all"], default="all")
    ap.add_argument("--stage2-rounds", type=int, default=3, help="Number of carried-Elo single-elimination brackets in Stage 2 (default 3)")
    ap.add_argument("--wait-for-file", default="", help="Optional path to wait for before starting (e.g. Track U3 arm6_selectors_SUMMARY.json)")
    args = ap.parse_args()

    if args.wait_for_file:
        wp = Path(args.wait_for_file)
        print(f"Waiting for {wp} before claiming cores...", flush=True)
        while not wp.exists():
            time.sleep(30)
        print(f"Detected {wp}! Starting Transfer-of-Learning experiment on {get_live_cores(14)} cores...", flush=True)

    pilot_pair, pairs = build_transfer_pairs()
    hps = load_round1_hps()
    results = {}

    if args.stage in ("pilot", "all"):
        elo_pilot = {f"{a}__{m}": 1500.0 for a in cu.ALL_24_ALGOS for m in ("solo", "1v1")}
        s1 = run_one_block("stage1_pilot", [pilot_pair], hps, elo_pilot, seed_offset=100, elo_repeats=1)
        s1["rank_corr_vs_t125"] = compare_with_tournament_125(s1["elo_ratings"])
        results["stage1_pilot"] = s1

    if args.stage in ("joint6", "all"):
        elo_joint = {f"{a}__{m}": 1500.0 for a in cu.ALL_24_ALGOS for m in ("solo", "1v1")}
        s2 = run_one_block("stage2_joint6", pairs, hps, elo_joint, seed_offset=2000, elo_repeats=args.stage2_rounds)
        s2["rank_corr_vs_t125"] = compare_with_tournament_125(s2["elo_ratings"])
        results["stage2_joint6"] = s2

    if args.stage in ("indep6", "all"):
        elo_indep = {f"{a}__{m}": 1500.0 for a in cu.ALL_24_ALGOS for m in ("solo", "1v1")}
        indep_blocks = []
        for pi, p in enumerate(pairs):
            sb = run_one_block(f"stage3_indep_pair{pi}_{p['map'].replace('#0','')}", [p], hps, elo_indep, seed_offset=4000 + pi * 200)
            # Elo carries continuously across all 6 pairs!
            elo_indep = dict(sb["elo_ratings"])
            indep_blocks.append(sb)
        results["stage3_indep6"] = {
            "blocks": indep_blocks,
            "final_carried_elo": elo_indep,
            "rank_corr_vs_t125": compare_with_tournament_125(elo_indep),
        }

    master = OUT_DIR / "TRANSFER_ELO_MASTER_SUMMARY.json"
    master.write_text(json.dumps(results, indent=2))
    print(f"\n=== TRANSFER-OF-LEARNING & ELO SUITE COMPLETE -> {master} ===", flush=True)


if __name__ == "__main__":
    main()
