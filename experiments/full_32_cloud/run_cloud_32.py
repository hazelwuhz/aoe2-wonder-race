#!/usr/bin/env python3
"""Self-contained 32-Algorithm Cloud & Local Experimental Suite Runner.

Supports all 32 algorithms across 4 representation families using 4 binaries:
  - BIN_WIP   (wip/transfer-1v1-duel-and-handoff): 24 baseline algos + `duel` + `evalvecs --players 2`
  - BIN_MAIN  (main): ps_diag_nes (`transfer --method es`), ps_cma_es / ps_iso_es (`cma_es.py`),
                      il_bc (`behavioral_cloning`), il_dagger (`dagger`), plan_sampled_successors
  - BIN_PERQ  (codex/batch-prioritized-replay): rl_per_q (`prioritized_replay_lin`)
  - BIN_DYNAQ (codex/batch-dyna-q): rl_dyna_q (`dyna_q`)

Suites:
  - factorial   : 30-map x 10-civ x 32-algo Factorial ANOVA (9,600 games, 7200s horizon, 1800s cap)
  - hp_sweep    : Uniform 32-algo x 4-trial HP Sensitivity Sweep (fixed --reward-mode combined)
  - transfer    : Bidirectional Solo <-> 1v1 Transfer-of-Learning (1800s cap, timeouts != draws)
  - tournament  : Full 32-Algorithm 2h Solo Tournament replicate (Seed 1=2026001, Seed 2=2026002)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("AOE_ROOT", Path(__file__).resolve().parents[2]))
BIN_MAIN = Path(os.environ.get("BIN_MAIN", ROOT / "build-rel" / "aoe2sim"))
BIN_WIP = Path(os.environ.get("BIN_WIP", ROOT.parent / "aoe2_wip_wt" / "build-rel" / "aoe2sim"))
BIN_PERQ = Path(os.environ.get("BIN_PERQ", ROOT.parent / "aoe2_perq_wt" / "build-rel" / "aoe2sim"))
BIN_DYNAQ = Path(os.environ.get("BIN_DYNAQ", ROOT.parent / "aoe2_dynaq_wt" / "build-rel" / "aoe2sim"))
CMA_SCRIPT = ROOT / "analysis" / "cma_es.py"
START_VEC = ROOT / "results_v11" / "vectors" / "start.vec"
MAP_CACHE_GZ = ROOT / "results_v11" / "scenario_cache" / "named_map_cache_real.json.gz"
MAP_CACHE = Path("/tmp/named_map_cache_real.json")

DATA_DIR = Path(__file__).resolve().parent
MAPS_30_JSON = ROOT / "experiments" / "factorial_30x10_new8" / "factorial_30_maps.json"
SPLIT0_JSON = ROOT / "experiments" / "factorial_30x10_new8" / "disjoint_seed0_split.json"

ALL_10_CIVS = ["aztecs", "britons", "celts", "chinese", "franks", "generic", "goths", "huns", "khmer", "mongols"]

# 119-coordinate search box from src/search_space.hpp
BOX_LO = np.array([
    14, 4, 6, 8, 0, 3, 0.8, 6, 0, 2, 4, 6, 0, 0, 4, 12, 0, 20, 30, 0, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    5, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 2.5, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 4, 5, 0, 1,
], dtype=float)
BOX_HI = np.array([
    34, 14, 18, 40, 4, 12, 4, 16, 8, 12, 24, 30, 10, 16, 30, 40, 24, 50, 70, 8, 10, 16, 8, 8, 3,
    40, 4000, 4000, 4000, 2000, 2000, 2000, 40, 10, 10,
    12, 5, 40, 6, 20, 20, 12, 1, 30, 12, 40, 1, 40, 1, 40, 1, 40, 1, 1, 20, 20, 30, 1, 1,
    16, 16, 12, 24, 30, 20, 24, 12, 20, 24, 12, 20,
    60, 20, 20, 16, 10, 10, 10, 4, 8, 100, 6, 4, 8, 4, 12, 400, 1, 1, 8, 1, 1, 1, 1, 1, 2, 3, 2, 3, 10, 40,
    1, 20, 1, 3, 1, 1, 1, 1, 30, 40, 40, 60, 60, 60, 128, 80, 300, 3,
], dtype=float)
BOX_INT = np.array([
    1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0,
    0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0,
], dtype=int)
INT_FLOOR = np.where(BOX_INT == 1, 0.5 / np.maximum(BOX_HI - BOX_LO, 1e-9), 0.0)

PS_WIP = ["ps_cem", "ps_genetic", "ps_hooke_jeeves", "ps_spsa", "ps_hill_thompson", "ps_block_sgd"]
PS_NEW = ["ps_cma_es", "ps_diag_nes", "ps_iso_es"]
RL_WIP = [
    "rl_trpo", "rl_reinforce", "rl_ppo", "rl_natural_pg", "rl_ac_gae", "rl_sarsa_lin",
    "rl_lspi", "rl_mc_lin", "rl_fqi_trees", "rl_replay_q", "rl_q_lin", "rl_q_tab",
]
RL_NEW = ["rl_per_q", "rl_dyna_q"]
IL_NEW = ["il_bc", "il_dagger"]
PLAN_WIP = ["plan_despot", "plan_pomcp", "plan_mcts_dpw", "plan_acmcts", "plan_mcts_pw", "plan_mcts"]
PLAN_NEW = ["plan_sampled_successors"]
ALL_32_ALGOS = PS_WIP + PS_NEW + RL_WIP + RL_NEW + IL_NEW + PLAN_WIP + PLAN_NEW

VARIANT_MAP = {
    "plan_mcts": "standard",
    "plan_mcts_pw": "pw",
    "plan_mcts_dpw": "dpw",
    "plan_pomcp": "pomcp",
    "plan_despot": "despot",
}

DUEL_TIMEOUT_S = 1800
_UID = 0


def next_uid() -> int:
    global _UID
    _UID += 1
    return _UID


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_env() -> dict[str, str]:
    if not MAP_CACHE.exists():
        with gzip.open(MAP_CACHE_GZ, "rb") as src, MAP_CACHE.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    env = os.environ.copy()
    env["AOE_REAL_MAP_CACHE"] = str(MAP_CACHE)
    return env


def to_unit(x: np.ndarray) -> np.ndarray:
    return np.clip((x - BOX_LO) / np.maximum(BOX_HI - BOX_LO, 1e-9), 0.0, 1.0)


def from_unit(u: np.ndarray) -> np.ndarray:
    x = BOX_LO + np.clip(u, 0.0, 1.0) * (BOX_HI - BOX_LO)
    return np.where(BOX_INT == 1, np.round(x), x)


def load_start_vec() -> np.ndarray:
    return np.array([float(v) for v in START_VEC.read_text().split()[:119]], dtype=float)


def eval_vectors(
    binary: Path,
    vecs: list[np.ndarray],
    tasks: list[tuple[str, int, str]],
    seconds: int,
    threads: int,
    env: dict[str, str],
    players: int = 1,
    opp_vec_path: Path | None = None,
    work_dir: Path = Path("/tmp"),
) -> list[list[dict]]:
    uid = next_uid()
    vf = work_dir / f"_tmp_v_{uid}.vec"
    of = work_dir / f"_tmp_o_{uid}.jsonl"
    with vf.open("w") as f:
        for v in vecs:
            f.write(" ".join(f"{float(x):.6g}" for x in v[:119]) + "\n")
    tstr = ",".join(f"{m}@{s}:{c}" for m, s, c in tasks)
    cmd = [
        str(binary), "evalvecs",
        "--vectors", str(vf), "--tasks", tstr,
        "--seconds", str(int(seconds)), "--reach", "fixed",
        "--threads", str(max(1, threads)), "--out", str(of),
    ]
    if players >= 2 and opp_vec_path is not None and binary == BIN_WIP:
        cmd += ["--players", str(players), "--player-side", "1", "--opponent-vector", str(opp_vec_path)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=DUEL_TIMEOUT_S)
    vf.unlink(missing_ok=True)
    if r.returncode != 0:
        of.unlink(missing_ok=True)
        raise RuntimeError(f"evalvecs failed (rc={r.returncode}): {r.stderr[-300:]}")
    res: list[list[dict]] = [[] for _ in range(len(vecs))]
    if of.exists():
        for line in of.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            g = row.get("game", row)
            res[int(row["cand"])].append(g)
    of.unlink(missing_ok=True)
    return res


def train_ps(
    algo: str,
    hp: dict,
    init_vec: np.ndarray,
    train_tasks: list[tuple[str, int, str]],
    work_dir: Path,
    env: dict[str, str],
    workers: int,
    horizon: int = 3600,
    players: int = 1,
    opp_vec_path: Path | None = None,
    seed: int = 2026,
) -> Path:
    vec_out = work_dir / f"{algo}_{'1v1' if players == 2 else 'solo'}_{next_uid()}.vec"
    if algo in ("ps_cma_es", "ps_iso_es"):
        method = "cma_es" if algo == "ps_cma_es" else "isotropic_es"
        sp = work_dir / f"_split_{algo}_{next_uid()}.json"
        op = work_dir / f"_out_{algo}_{next_uid()}.json"
        train_maps_set = {m for m, _, _ in train_tasks}
        dummy_map = next(m for m in ("fortified_clearing#0", "oasis#0", "acropolis#0", "arabia#0") if m not in train_maps_set)
        sp.write_text(json.dumps({
            "train": [{"map": m, "seed": s, "civ": c} for m, s, c in train_tasks],
            "test": [{"map": dummy_map, "seed": 9999, "civ": "khmer"}],
        }))
        cmd = [
            sys.executable, str(CMA_SCRIPT),
            "--binary", str(BIN_MAIN), "--split", str(sp), "--start-vector", str(START_VEC),
            "--out", str(op), "--method", method,
            "--population", str(int(hp.get("pop", 8))),
            "--generations", str(int(hp.get("gens", 8))),
            "--sigma", str(float(hp.get("sigma", 0.16))),
            "--seconds", str(horizon), "--eval-seconds", "120",
            "--threads", str(workers), "--seed", str(seed),
        ]
        if method == "isotropic_es":
            cmd += ["--learning-rate", str(float(hp.get("lr", 0.2)))]
        subprocess.run(cmd, env=env, check=True)
        d = json.loads(op.read_text())
        vec = d.get("selected_vector") or d.get("best_vector") or (d.get("best") or {}).get("vector")
        vec_out.write_text(" ".join(f"{float(x):.6g}" for x in vec[:119]) + "\n")
        return vec_out

    if algo == "ps_diag_nes":
        op = work_dir / f"_out_nes_{next_uid()}.json"
        tstr = ",".join(f"{m}@{s}:{c}" for m, s, c in train_tasks)
        dtest = f"{train_tasks[0][0]}@{train_tasks[0][1]}:{train_tasks[0][2]}"
        subprocess.run([
            str(BIN_MAIN), "transfer", "--method", "es",
            "--init", str(START_VEC), "--train", tstr, "--test", dtest,
            "--coords", "all", "--step", str(float(hp.get("step", 0.08))),
            "--budget", str(int(hp.get("budget", 64))),
            "--seconds", str(horizon), "--threads", str(workers),
            "--rng", str(seed), "--out", str(op),
        ], env=env, check=True)
        d = json.loads(op.read_text())
        vec = d.get("best_vector") or d.get("selected_vector") or d.get("vector")
        vec_out.write_text(" ".join(f"{float(x):.6g}" for x in vec[:119]) + "\n")
        return vec_out

    # WIP 6 Policy Search algorithms
    rng = np.random.default_rng(seed)
    u = to_unit(init_vec)
    best_u = u.copy()
    best_tr = -1.0
    k_batch = min(4, len(train_tasks))
    n_steps = max(4, min(8, len(train_tasks) // max(1, k_batch) * 2))

    def _batch(si: int):
        st = (si * k_batch) % len(train_tasks)
        return [train_tasks[(st + j) % len(train_tasks)] for j in range(k_batch)]

    if algo == "ps_hill_thompson":
        step = float(hp.get("step", 0.10))
        block = int(hp.get("block", 4))
        alpha, beta = np.ones(119), np.ones(119)
        for si in range(n_steps):
            cs = np.argsort(-rng.beta(alpha, beta))[:block]
            eff = np.maximum(step, INT_FLOOR[cs])
            un = u.copy()
            un[cs] = np.clip(un[cs] + rng.normal(0.0, eff), 0.0, 1.0)
            res = eval_vectors(BIN_WIP, [from_unit(u), from_unit(un)], _batch(si), horizon, workers, env, players, opp_vec_path, work_dir)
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
            cs = rng.choice(119, size=block, replace=False)
            cands = [u.copy()]
            for idx in cs:
                eff = max(step, float(INT_FLOOR[idx]))
                up = u.copy(); up[idx] = np.clip(up[idx] + eff, 0.0, 1.0)
                um = u.copy(); um[idx] = np.clip(um[idx] - eff, 0.0, 1.0)
                cands.extend([up, um])
            res = eval_vectors(BIN_WIP, [from_unit(x) for x in cands], _batch(si), horizon, workers, env, players, opp_vec_path, work_dir)
            scores = [float(np.mean([g["fitness"] for g in res[j]])) if res[j] else 0.0 for j in range(len(cands))]
            bj = int(np.argmax(scores))
            if bj > 0 and scores[bj] > scores[0] + 1e-9:
                u = cands[bj]
            else:
                step = max(0.03, step * decay)
            if scores[bj] > best_tr:
                best_tr, best_u = scores[bj], cands[bj].copy()
    elif algo == "ps_spsa":
        c0 = float(hp.get("c0", 0.10))
        lr0 = float(hp.get("lr0", 0.08))
        for si in range(n_steps):
            ck = c0 / ((si + 1) ** 0.101)
            ak = lr0 / ((si + 1) ** 0.602)
            delta = rng.choice([-1.0, 1.0], size=119)
            eff_c = np.maximum(ck, INT_FLOOR)
            up = np.clip(u + eff_c * delta, 0.0, 1.0)
            um = np.clip(u - eff_c * delta, 0.0, 1.0)
            res = eval_vectors(BIN_WIP, [from_unit(up), from_unit(um)], _batch(si), horizon, workers, env, players, opp_vec_path, work_dir)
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
                eff = max(0.08, float(INT_FLOOR[idx]))
                up = u.copy(); up[idx] = np.clip(up[idx] + eff, 0.0, 1.0)
                cands.append(up)
            res = eval_vectors(BIN_WIP, [from_unit(x) for x in cands], _batch(si), horizon, workers, env, players, opp_vec_path, work_dir)
            scores = [float(np.mean([g["fitness"] for g in res[j]])) if res[j] else 0.0 for j in range(len(cands))]
            grad = np.zeros(119, dtype=float)
            for j, idx in enumerate(cs, start=1):
                eff = max(0.08, float(INT_FLOOR[idx]))
                grad[idx] = (scores[j] - scores[0]) / eff
            u = np.clip(u + lr0 * np.clip(grad, -1.0, 1.0), 0.0, 1.0)
            bj = int(np.argmax(scores))
            if scores[bj] > best_tr:
                best_tr, best_u = scores[bj], cands[bj].copy()
    elif algo == "ps_cem":
        m_cands = int(hp.get("m_cands", 8))
        m_elite = int(hp.get("m_elite", 3))
        mu = u.copy()
        sigma = np.maximum(float(hp.get("sigma0", 0.16)), INT_FLOOR)
        for si in range(max(4, n_steps)):
            cands = [mu.copy()] + [np.clip(mu + rng.normal(0.0, sigma), 0.0, 1.0) for _ in range(m_cands - 1)]
            res = eval_vectors(BIN_WIP, [from_unit(x) for x in cands], _batch(si), horizon, workers, env, players, opp_vec_path, work_dir)
            scores = np.array([float(np.mean([g["fitness"] for g in res[j]])) if res[j] else 0.0 for j in range(len(cands))])
            order = np.argsort(-scores)
            elites = np.array([cands[j] for j in order[:m_elite]])
            mu = 0.7 * np.mean(elites, axis=0) + 0.3 * mu
            sigma = np.maximum(0.03, np.maximum(np.std(elites, axis=0), INT_FLOOR))
            if float(scores[order[0]]) > best_tr:
                best_tr, best_u = float(scores[order[0]]), cands[int(order[0])].copy()
    elif algo == "ps_genetic":
        m_cands = int(hp.get("m_cands", 8))
        mut_std = float(hp.get("mut_std", 0.10))
        pool = [u.copy()] + [np.clip(u + rng.normal(0.0, np.maximum(mut_std, INT_FLOOR)), 0.0, 1.0) for _ in range(m_cands - 1)]
        for si in range(max(4, n_steps)):
            res = eval_vectors(BIN_WIP, [from_unit(x) for x in pool], _batch(si), horizon, workers, env, players, opp_vec_path, work_dir)
            scores = np.array([float(np.mean([g["fitness"] for g in res[j]])) if res[j] else 0.0 for j in range(len(pool))])
            order = np.argsort(-scores)
            p1, p2 = pool[int(order[0])].copy(), pool[int(order[1])].copy()
            if float(scores[order[0]]) > best_tr:
                best_tr, best_u = float(scores[order[0]]), p1.copy()
            new_pool = [p1, p2]
            while len(new_pool) < m_cands:
                mask = rng.random(119) < 0.5
                child = np.where(mask, p1, p2)
                child = np.clip(child + rng.normal(0.0, np.maximum(mut_std, INT_FLOOR)), 0.0, 1.0)
                new_pool.append(child)
            pool = new_pool
    else:
        raise ValueError(f"Unknown PS algo: {algo}")

    vec_out.write_text(" ".join(f"{float(x):.6g}" for x in from_unit(best_u)[:119]) + "\n")
    return vec_out


def train_rl_or_il(
    algo: str,
    hp: dict,
    train_tasks: list[tuple[str, int, str]],
    work_dir: Path,
    env: dict[str, str],
    workers: int,
    episodes: int = 32,
    horizon: int = 3600,
    players: int = 1,
    opp_vec_path: Path | None = None,
) -> tuple[Path, str]:
    """Train RL/IL algorithm, returning (checkpoint_or_json_path, binary_used)."""
    if algo == "rl_per_q":
        binary, rl_name = BIN_PERQ, "prioritized_replay_lin"
    elif algo == "rl_dyna_q":
        binary, rl_name = BIN_DYNAQ, "dyna_q"
    elif algo == "il_bc":
        binary, rl_name = BIN_MAIN, "behavioral_cloning"
    elif algo == "il_dagger":
        binary, rl_name = BIN_MAIN, "dagger"
    elif algo == "plan_acmcts":
        binary, rl_name = BIN_WIP, "ac_gae"
    else:
        binary, rl_name = BIN_WIP, algo[3:]

    uid = next_uid()
    tf = work_dir / f"_rl_t_{uid}.json"
    of = work_dir / f"_rl_o_{uid}.json"
    ck = work_dir / f"ckpt_{algo}_{uid}.json"
    tf.write_text(json.dumps({
        "train": [{"map": m, "seed": s, "civ": c} for m, s, c in train_tasks],
        "test": [{"map": train_tasks[0][0], "seed": train_tasks[0][1], "civ": train_tasks[0][2]}],
    }))
    cmd = [
        str(binary), "rl_train", "--algo", rl_name,
        "--tasks", str(tf), "--test-key", "test",
        "--episodes", str(episodes), "--workers", str(workers),
        "--horizon", str(horizon), "--reward-mode", "combined",
        "--out", str(of),
    ]
    if binary == BIN_WIP:
        cmd += ["--ckpt-out", str(ck), "--players", str(players), "--player-side", "1"]
        if players >= 2 and opp_vec_path is not None:
            cmd += ["--opponent-vector", str(opp_vec_path)]
    if "lr" in hp:
        cmd += ["--lr", str(hp["lr"])]
    if "eps" in hp:
        cmd += ["--eps", str(hp["eps"])]
    if "gamma" in hp:
        cmd += ["--gamma", str(hp["gamma"])]
    if "lam" in hp and binary == BIN_WIP:
        cmd += ["--gae-lambda", str(hp["lam"])]
    subprocess.run(cmd, env=env, check=True)
    tf.unlink(missing_ok=True)
    return (ck if binary == BIN_WIP and ck.exists() else of), str(binary)


def run_duel(
    binary: Path,
    map_name: str,
    seed: int,
    civ: str,
    players: int,
    p1_spec: dict,
    env: dict[str, str],
    p2_spec: dict | None = None,
    horizon: int = 7200,
    rng_seed: int = 8800,
) -> dict:
    cmd = [
        str(binary), "duel",
        "--map", map_name, "--seed", str(int(seed)), "--civ", civ,
        "--players", str(int(players)), "--seconds", str(int(horizon)),
        "--rng", str(int(rng_seed)),
    ]
    def _add(prefix: str, sp: dict):
        cmd.extend([f"--{prefix}-type", sp["type"]])
        for k in ("path", "micro", "variant", "sims", "depth", "lookahead", "interval", "particles"):
            if sp.get(k) is not None:
                cmd.extend([f"--{prefix}-{k}", str(sp[k])])
    _add("p1", p1_spec)
    if players >= 2 and p2_spec is not None:
        _add("p2", p2_spec)
    t0 = time.time()
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=DUEL_TIMEOUT_S)
        wall = time.time() - t0
        if r.returncode == 0 and r.stdout.strip():
            d = json.loads(r.stdout)
            d["wall_s"] = round(wall, 2)
            return d
        return {"failed": True, "wall_s": round(wall, 2), "winner": 0, "p1": {}, "p2": {}}
    except subprocess.TimeoutExpired:
        return {"failed": True, "timeout": True, "wall_s": round(time.time() - t0, 2), "winner": 0, "p1": {}, "p2": {}}


def eval_main_or_batch_rl(
    algo: str,
    binary: Path,
    train_tasks: list[tuple[str, int, str]],
    eval_tasks: list[tuple[str, int, str]],
    work_dir: Path,
    env: dict[str, str],
    workers: int,
    episodes: int = 32,
    horizon: int = 7200,
) -> list[dict]:
    """Train+eval via rl_train directly for BIN_MAIN / BIN_PERQ / BIN_DYNAQ."""
    rl_name = {"il_bc": "behavioral_cloning", "il_dagger": "dagger", "rl_per_q": "prioritized_replay_lin", "rl_dyna_q": "dyna_q"}[algo]
    uid = next_uid()
    tf = work_dir / f"_batch_t_{uid}.json"
    of = work_dir / f"_batch_o_{uid}.json"
    tf.write_text(json.dumps({
        "train": [{"map": m, "seed": s, "civ": c} for m, s, c in train_tasks],
        "test": [{"map": m, "seed": s, "civ": c} for m, s, c in eval_tasks],
    }))
    subprocess.run([
        str(binary), "rl_train", "--algo", rl_name,
        "--tasks", str(tf), "--test-key", "test",
        "--episodes", str(episodes), "--workers", str(workers),
        "--reward-mode", "combined", "--horizon", str(horizon),
        "--out", str(of),
    ], env=env, check=True)
    d = json.loads(of.read_text())
    ev = d.get("evaluation") or (d.get("evals") or d.get("checkpoints") or [{}])[-1]
    return ev.get("games", [])


def build_agent_spec(
    algo: str,
    hp: dict,
    train_tasks: list[tuple[str, int, str]],
    work_dir: Path,
    env: dict[str, str],
    workers: int,
    players: int = 1,
    opp_vec_path: Path | None = None,
    seed: int = 2026,
) -> dict:
    if algo in PS_WIP + PS_NEW:
        vp = train_ps(algo, hp, load_start_vec(), train_tasks, work_dir, env, workers, 3600, players, opp_vec_path, seed)
        return {"type": "vec", "path": str(vp)}
    if algo in RL_WIP:
        ck, _ = train_rl_or_il(algo, hp, train_tasks, work_dir, env, workers, episodes=max(16, len(train_tasks) * 2), horizon=3600, players=players, opp_vec_path=opp_vec_path)
        return {"type": "rl", "path": str(ck)}
    if algo == "plan_acmcts":
        ck, _ = train_rl_or_il("rl_ac_gae", hp, train_tasks, work_dir, env, workers, episodes=16, horizon=3600, players=players, opp_vec_path=opp_vec_path)
        return {"type": "acmcts", "path": str(ck), "micro": str(START_VEC), "sims": int(hp.get("sims", 4)), "depth": int(hp.get("depth", 2)), "lookahead": 60, "interval": 60}
    if algo in PLAN_WIP:
        return {"type": "mcts", "variant": VARIANT_MAP[algo], "micro": str(START_VEC), "sims": int(hp.get("sims", 4)), "depth": 2 if algo == "plan_despot" else int(hp.get("depth", 3)), "lookahead": 60, "interval": 60, "particles": int(hp.get("particles", 4))}
    raise ValueError(f"Unsupported build_agent_spec for {algo}")


def eval_solo_tasks(algo: str, hp: dict, train_tasks: list, eval_tasks: list, cluster_map: dict, out_dir: Path, env: dict, workers: int, seed: int = 8800) -> list[dict]:
    recs = []
    if algo in IL_NEW + RL_NEW:
        bin_map = {"il_bc": BIN_MAIN, "il_dagger": BIN_MAIN, "rl_per_q": BIN_PERQ, "rl_dyna_q": BIN_DYNAQ}
        ep = 32 if algo in IL_NEW else 64
        games = eval_main_or_batch_rl(algo, bin_map[algo], train_tasks, eval_tasks, out_dir, env, workers, episodes=ep, horizon=7200)
        for g in games:
            w = g.get("wonder")
            recs.append({
                "algo": algo, "map": g["map"], "cluster_id": cluster_map.get(g["map"], -1), "civ": g["civ"],
                "wonder": float(w) if (w is not None and float(w) > 0) else None,
                "age": g.get("age"), "villagers": g.get("villagers"),
                "failed": bool(g.get("failed", False)), "wall_s": float(g.get("wall_s", 0.0)),
            })
        return recs

    if algo == "plan_sampled_successors":
        def _one(mp_sd_cv):
            mp, sd, cv = mp_sd_cv
            of = out_dir / f"_ss_{mp}_{cv}_{next_uid()}.json"
            t0 = time.time()
            try:
                p = subprocess.run([
                    str(BIN_MAIN), "macroeval", "--method", "sampled_successors",
                    "--interval", "180", "--successor-samples", "1", "--sample-depth", "1",
                    "--tasks", f"{mp}@{sd}:{cv}", "--seconds", "7200", "--out", str(of),
                ], env=env, capture_output=True, text=True, timeout=DUEL_TIMEOUT_S)
                wall = time.time() - t0
                if p.returncode == 0 and of.exists():
                    g = json.loads(of.read_text())["algos"]["sampled_successors"]["games"][0]
                    w = g.get("wonder")
                    return {
                        "algo": algo, "map": mp, "cluster_id": cluster_map.get(mp, -1), "civ": cv,
                        "wonder": float(w) if (w is not None and float(w) > 0) else None,
                        "age": g.get("age"), "villagers": (g.get("final") or {}).get("villagers"),
                        "failed": g.get("status") != "played", "wall_s": round(wall, 2),
                    }
            except Exception:
                pass
            return {"algo": algo, "map": mp, "cluster_id": cluster_map.get(mp, -1), "civ": cv, "wonder": None, "age": None, "villagers": None, "failed": True, "wall_s": round(time.time() - t0, 2)}

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_one, t) for t in eval_tasks]):
                recs.append(fut.result())
        return recs

    spec = build_agent_spec(algo, hp, train_tasks, out_dir, env, workers, players=1, seed=seed)
    if spec["type"] == "vec":
        # Fast multi-threaded evalvecs on BIN_WIP
        vp = Path(spec["path"])
        vec = np.array([float(x) for x in vp.read_text().split()[:119]], dtype=float)
        res = eval_vectors(BIN_WIP, [vec], eval_tasks, 7200, workers, env, work_dir=out_dir)[0]
        for g in res:
            w = g.get("wonder")
            recs.append({
                "algo": algo, "map": g["map"], "cluster_id": cluster_map.get(g["map"], -1), "civ": g["civ"],
                "wonder": float(w) if (w is not None and float(w) > 0) else None,
                "age": g.get("age"), "villagers": (g.get("final") or {}).get("villagers"),
                "failed": g.get("status") != "played", "wall_s": float(g.get("wall", 0.0)),
            })
        return recs

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_duel, BIN_WIP, mp, sd, cv, 1, spec, env, None, 7200, seed): (mp, cv) for mp, sd, cv in eval_tasks}
        for fut in as_completed(futs):
            mp, cv = futs[fut]
            res = fut.result()
            p1 = res.get("p1", {})
            w = p1.get("wonder")
            recs.append({
                "algo": algo, "map": mp, "cluster_id": cluster_map.get(mp, -1), "civ": cv,
                "wonder": float(w) if (w is not None and float(w) > 0) else None,
                "age": p1.get("age"), "villagers": p1.get("villagers"),
                "failed": bool(res.get("failed") or res.get("timeout")), "wall_s": res.get("wall_s", 0.0),
            })
    return recs


def default_hp(algo: str) -> dict:
    if algo == "ps_cem":
        return {"m_cands": 8, "m_elite": 3, "sigma0": 0.16}
    if algo == "ps_genetic":
        return {"m_cands": 8, "mut_std": 0.10}
    if algo in ("ps_cma_es", "ps_iso_es"):
        return {"pop": 8, "gens": 8, "sigma": 0.16}
    if algo == "ps_diag_nes":
        return {"step": 0.08, "budget": 64}
    if algo.startswith("rl_") and algo not in ("rl_fqi_trees", "rl_lspi"):
        return {"lr": 0.03, "eps": 0.15, "gamma": 0.99, "lam": 0.95}
    if algo.startswith("plan_"):
        return {"sims": 4, "depth": 2, "particles": 4}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["factorial", "hp_sweep", "transfer", "tournament"], required=True)
    ap.add_argument("--algos", default="", help="Comma-separated algorithm list (overrides shard)")
    ap.add_argument("--shard", default="0/1", help="Shard K/M over ALL_32_ALGOS")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026001)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    env = ensure_env()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    maps30 = json.loads(MAPS_30_JSON.read_text())["maps"]
    cluster_map = {m["map"]: int(m["cluster_id"]) for m in maps30}
    split0 = json.loads(SPLIT0_JSON.read_text())
    train16 = [(t[0], int(t[1]), t[2]) for t in split0["rounds"][0]["train"]]

    if args.algos:
        algos = [a.strip() for a in args.algos.split(",") if a.strip()]
    else:
        k, m = [int(x) for x in args.shard.split("/")]
        algos = [a for i, a in enumerate(ALL_32_ALGOS) if i % m == k]

    print(f"[{now_str()}] Suite={args.suite} algos={algos} workers={args.workers}", flush=True)

    if args.suite == "factorial":
        eval300 = [(m["map"], 8800, cv) for m in maps30 for cv in ALL_10_CIVS]
        jl = out_dir / "factorial_32_games.jsonl"
        done_counts: dict[str, int] = {}
        if jl.exists():
            for line in jl.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    done_counts[r["algo"]] = done_counts.get(r["algo"], 0) + 1
        for algo in algos:
            if done_counts.get(algo, 0) >= 300:
                print(f"[{now_str()}] SKIP factorial {algo} (already {done_counts[algo]}/300)", flush=True)
                continue
            t0 = time.time()
            recs = eval_solo_tasks(algo, default_hp(algo), train16, eval300, cluster_map, out_dir, env, args.workers, seed=8800)
            with jl.open("a") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            print(f"[{now_str()}] factorial {algo}: {len(recs)} games in {time.time()-t0:.1f}s", flush=True)

    elif args.suite == "hp_sweep":
        train6 = [(m["map"], 7100 + i, ALL_10_CIVS[i % 10]) for i, m in enumerate(maps30[:6])]
        eval12 = [(m["map"], 7200 + i, ALL_10_CIVS[(i + 3) % 10]) for i, m in enumerate(maps30[6:18])]
        jl = out_dir / "hp_sweep_32_trials.jsonl"
        done_trials = set()
        if jl.exists():
            for line in jl.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    done_trials.add((r["algo"], int(r["trial_idx"])))
        for algo in algos:
            trials = [
                default_hp(algo),
                {"lr": 0.01, "eps": 0.05, "step": 0.06, "sigma": 0.10, "sims": 2, "depth": 2, "particles": 2},
                {"lr": 0.05, "eps": 0.25, "step": 0.12, "sigma": 0.20, "sims": 6, "depth": 2, "particles": 6},
                {"lr": 0.10, "eps": 0.35, "step": 0.16, "sigma": 0.25, "sims": 8, "depth": 3, "particles": 8},
            ]
            for ti, hp in enumerate(trials):
                if (algo, ti) in done_trials:
                    print(f"[{now_str()}] SKIP hp_sweep {algo} t{ti}", flush=True)
                    continue
                t0 = time.time()
                recs = eval_solo_tasks(algo, hp, train6, eval12, cluster_map, out_dir, env, args.workers, seed=4400 + ti)
                clean = [r for r in recs if not r["failed"]]
                ws = [r["wonder"] / 60.0 for r in clean if r["wonder"]]
                rec = {
                    "algo": algo, "trial_idx": ti, "hp": hp, "n_eval": len(clean),
                    "w2h_rate": round(len(ws) / max(1, len(clean)), 4),
                    "med_min": round(float(np.median(ws)), 2) if ws else None,
                    "wall_s": round(time.time() - t0, 1),
                }
                with jl.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[{now_str()}] hp_sweep {algo} t{ti}: w2h={rec['w2h_rate']} med={rec['med_min']}m", flush=True)

    elif args.suite == "transfer":
        train6 = [(m["map"], 7100 + i, ALL_10_CIVS[i % 10]) for i, m in enumerate(maps30[:6])]
        eval12 = [(m["map"], 7700 + i, ALL_10_CIVS[(i + 5) % 10]) for i, m in enumerate(maps30[18:30])]
        opp_spec = {"type": "vec", "path": str(START_VEC)}
        jl = out_dir / "transfer_32_games.jsonl"
        trainable = [a for a in algos if a in PS_WIP + PS_NEW + RL_WIP]
        for algo in trainable:
            for tr_mode, pl in [("solo", 1), ("1v1", 2)]:
                ag_name = f"{algo}__{tr_mode}"
                sp = build_agent_spec(algo, default_hp(algo), train6, out_dir, env, args.workers, players=pl, opp_vec_path=START_VEC if pl == 2 else None, seed=7700 + pl)
                with ThreadPoolExecutor(max_workers=args.workers) as ex:
                    futs = []
                    for mp, sd, cv in eval12:
                        futs.append((mp, cv, "solo_counterfactual", ex.submit(run_duel, BIN_WIP, mp, sd, cv, 1, sp, env, None, 7200, 7701)))
                        futs.append((mp, cv, "1v1_p1", ex.submit(run_duel, BIN_WIP, mp, sd, cv, 2, sp, env, opp_spec, 7200, 7702)))
                        futs.append((mp, cv, "1v1_p2", ex.submit(run_duel, BIN_WIP, mp, sd, cv, 2, opp_spec, env, sp, 7200, 7703)))
                    with jl.open("a") as f:
                        for mp, cv, em, fut in futs:
                            res = fut.result()
                            is_fail = bool(res.get("failed") or res.get("timeout"))
                            p_me = res.get("p2" if em == "1v1_p2" else "p1", {})
                            p_op = res.get("p1" if em == "1v1_p2" else "p2", {})
                            if is_fail:
                                win_s = None
                            elif em == "solo_counterfactual":
                                win_s = 1.0 if (p_me.get("wonder") and p_me["wonder"] > 0) else 0.0
                            else:
                                target = 2 if em == "1v1_p2" else 1
                                win_s = 1.0 if res.get("winner") == target else (0.5 if res.get("winner") == 0 else 0.0)
                            f.write(json.dumps({
                                "agent": ag_name, "algo": algo, "train_mode": tr_mode, "eval_mode": em,
                                "map": mp, "civ": cv, "failed": is_fail, "win_score": win_s,
                                "wonder_s": None if is_fail else p_me.get("wonder"),
                                "opp_wonder_s": None if is_fail else p_op.get("wonder"),
                                "wall_s": res.get("wall_s", 0.0),
                            }) + "\n")
                print(f"[{now_str()}] transfer {ag_name} done (36 games)", flush=True)

    elif args.suite == "tournament":
        rng = np.random.default_rng(args.seed)
        pool = list(maps30)
        rng.shuffle(pool)
        tr_maps = [(m["map"], args.seed + i, ALL_10_CIVS[i % 10]) for i, m in enumerate(pool[:12])]
        val_maps = [(m["map"], args.seed + 100 + i, ALL_10_CIVS[(i + 2) % 10]) for i, m in enumerate(pool[12:24])]
        test_maps = [(m["map"], args.seed + 200 + i, ALL_10_CIVS[(i + 4) % 10]) for i, m in enumerate(pool[24:30])]
        jl = out_dir / f"tournament_32_seed{args.seed}.jsonl"
        for algo in algos:
            recs = eval_solo_tasks(algo, default_hp(algo), tr_maps, val_maps + test_maps, cluster_map, out_dir, env, args.workers, seed=args.seed)
            with jl.open("a") as f:
                for r in recs:
                    r["seed"] = args.seed
                    f.write(json.dumps(r) + "\n")
            print(f"[{now_str()}] tournament seed={args.seed} {algo}: {len(recs)} games", flush=True)


if __name__ == "__main__":
    main()
