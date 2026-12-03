#!/usr/bin/env python3
"""Task B3 (#136 Work Package B): Representation-Controlled Cross-Family Ablation.

Cleanly separates:
  (i)  Representation gain: 119-coordinate continuous/integer/binary build-order vector
       vs. 27-feature x 59-option temporally extended action interface on Policy::prior_rule().
  (ii) Optimizer gain: Direct Policy Search (Cross-Entropy Method, SPSA)
       vs. Reinforcement Learning (Actor-Critic GAE, REINFORCE, Tabular Q-Learning, Linear SARSA)
       on the EXACT SAME 27-feature x 59-option representation and matched 2-hour budget.

Strict #136 reporting compliance:
  - 2-hour horizon (7200 s) for both training and held-out evaluation.
  - No Robson-Whitlock imputation, no Harrell's C-index, no dimensionless C++ fitness rankings.
  - Reports 2-hour Wonder completion rate (%), median completed Wonder time (minutes),
    interquartile range, 90th-percentile censored time, and non-prior override rate (%).
  - Fully checkpointed per (method, seed) and resumable.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import math
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ARCHIVED_MAP_CACHE = r"C:\Users\hongz\.gemini\antigravity\scratch\aoe2_revised\data\named_map_cache_b3b4.json"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(r"C:\Users\hongz\.gemini\antigravity\scratch\aoe2-wonder-race-main")
SIM_EXE = REPO / "build_win" / "aoe2sim.exe"
DLL_PATH = REPO / "build_win" / "libaoe2live.dll"
OUT_DIR = REPO / "experiments" / "task_b3_representation_ablation"
CKPT_DIR = OUT_DIR / "checkpoints"
FIG_DIR = OUT_DIR / "figures"

HORIZON_S = 7200.0
SEEDS = [101, 102, 103]
TRAIN_EPISODES = 72  # 12 full passes over the 6 PCA cluster training maps per seed
SENTINEL_ZERO_CAPS = (26, 44, 59, 60, 61, 63, 64, 66, 67, 69, 70, 80, 111, 113, 114)


def _sample_coord_block(rng: np.random.Generator, n_dim: int, block_size: int) -> np.ndarray:
    """Draw a block of coordinates from 0..n_dim-1 without replacement (sentinel-0 cap traps down-weighted to 0.15)."""
    w = np.ones(n_dim, dtype=np.float64)
    for idx in SENTINEL_ZERO_CAPS:
        if idx < n_dim:
            w[idx] = 0.15
    w /= w.sum()
    return rng.choice(n_dim, size=min(block_size, n_dim), replace=False, p=w)

TRAIN_TASKS = [
    {"map": "meadow#0", "seed": 7100, "civ": "goths", "cluster": "C0_open_land"},
    {"map": "city_of_lakes#0", "seed": 7100, "civ": "generic", "cluster": "C1_mixed_water"},
    {"map": "mangrove_jungle#0", "seed": 7100, "civ": "celts", "cluster": "C2_amphibious"},
    {"map": "golden_swamp#0", "seed": 7100, "civ": "celts", "cluster": "C3_swamp_gold"},
    {"map": "sacred_springs#0", "seed": 7100, "civ": "goths", "cluster": "C4_contested_res"},
    {"map": "ctr_monsoon#0", "seed": 7100, "civ": "aztecs", "cluster": "C5_island_hybrid"},
]

EVAL_TASKS = [
    {"map": "meadow#1", "seed": 7201, "civ": "franks", "cluster": "C0"},
    {"map": "meadow#2", "seed": 7202, "civ": "britons", "cluster": "C0"},
    {"map": "city_of_lakes#1", "seed": 7201, "civ": "chinese", "cluster": "C1"},
    {"map": "city_of_lakes#2", "seed": 7202, "civ": "mongols", "cluster": "C1"},
    {"map": "mangrove_jungle#1", "seed": 7201, "civ": "khmer", "cluster": "C2"},
    {"map": "mangrove_jungle#2", "seed": 7202, "civ": "aztecs", "cluster": "C2"},
    {"map": "golden_swamp#1", "seed": 7201, "civ": "huns", "cluster": "C3"},
    {"map": "golden_swamp#2", "seed": 7202, "civ": "generic", "cluster": "C3"},
    {"map": "sacred_springs#1", "seed": 7201, "civ": "celts", "cluster": "C4"},
    {"map": "sacred_springs#2", "seed": 7202, "civ": "franks", "cluster": "C4"},
    {"map": "ctr_monsoon#1", "seed": 7201, "civ": "goths", "cluster": "C5"},
    {"map": "ctr_monsoon#2", "seed": 7202, "civ": "britons", "cluster": "C5"},
    {"map": "mountain_pass#1", "seed": 7201, "civ": "mongols", "cluster": "Extra"},
    {"map": "mired#1", "seed": 7201, "civ": "chinese", "cluster": "Extra"},
    {"map": "alpine_lakes#2", "seed": 7202, "civ": "khmer", "cluster": "Extra"},
    {"map": "socotra#2", "seed": 7202, "civ": "huns", "cluster": "Extra"},
    {"map": "enclosed#1", "seed": 7201, "civ": "aztecs", "cluster": "Extra"},
    {"map": "migration#2", "seed": 7202, "civ": "generic", "cluster": "Extra"},
]

# ---------- Global worker state (one DLL loaded per persistent worker process) ----------
_W_LIB = None
_W_ALL_FIXES = None


def _init_worker(dll_path: str, all_fixes_list: list[float]) -> None:
    global _W_LIB, _W_ALL_FIXES
    L = ctypes.CDLL(dll_path)
    L.aoe_macro_create.restype = ctypes.c_void_p
    L.aoe_macro_create.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_double,
        ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int,
    ]
    L.aoe_macro_destroy.argtypes = [ctypes.c_void_p]
    L.aoe_macro_n_actions.restype = ctypes.c_int
    L.aoe_macro_features.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    L.aoe_macro_legal.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    L.aoe_macro_prior.argtypes = [ctypes.c_void_p]
    L.aoe_macro_step.argtypes = [ctypes.c_void_p, ctypes.c_int]
    L.aoe_macro_step.restype = ctypes.c_double
    L.aoe_macro_done.argtypes = [ctypes.c_void_p]
    L.aoe_macro_result.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    L.aoe_live_last_error.restype = ctypes.c_char_p
    _W_LIB = L
    arr_t = ctypes.c_double * len(all_fixes_list)
    _W_ALL_FIXES = arr_t(*all_fixes_list)


def _q_tab_bucket(phi: np.ndarray) -> int:
    """Exact 672-state economic bucket aggregation (4 ages x 7 vil bins x 2 afford x 6 time x 2 idle)."""
    age = int(np.argmax(phi[7:11]))
    vils = phi[5] * 60.0
    vb = min(6, int(vils // 12))
    food = phi[1] * 500.0
    gold = phi[3] * 500.0
    if age == 0:
        aff = 1 if food >= 500.0 else 0
    elif age == 1:
        aff = 1 if (food >= 800.0 and gold >= 200.0) else 0
    elif age == 2:
        aff = 1 if (food >= 1000.0 and gold >= 800.0) else 0
    else:
        aff = 1 if (phi[2] * 500.0 >= 1000.0 and gold >= 1000.0 and phi[4] * 500.0 >= 1000.0) else 0
    tb = min(5, max(0, int(phi[11] * 6.0)))
    idle = 1 if (phi[25] * 10.0 >= 1.0) else 0
    return ((((age * 7 + vb) * 2 + aff) * 6 + tb) * 2 + idle)


def _unpack_lowrank(theta: np.ndarray, n_actions: int = 59, n_feat: int = 27, rank: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s1 = n_actions * rank
    s2 = s1 + rank * n_feat
    U = theta[:s1].reshape(n_actions, rank)
    V = theta[s1:s2].reshape(rank, n_feat)
    b = theta[s2:s2 + n_actions]
    return U, V, b


def _rollout_macro_episode(args: tuple) -> dict:
    """Run one 2-hour MacroEnv episode inside a worker process.

    policy_spec is a dict with key 'kind':
      - 'prior': always execute aoe_macro_prior
      - 'lowrank_linear': logits = prior_bonus * I[a==prior] + (U @ (V @ phi)) + b
      - 'softmax_linear': logits = prior_bonus * I[a==prior] + W @ phi
      - 'q_tab': 672 x 59 table with 1e-12 prior fallback
      - 'sarsa_lin': 59 x 27 linear Q weights with 1e-12 prior fallback
    """
    task, policy_spec, seed, record_traj, greedy = args
    L = _W_LIB
    rng = np.random.default_rng(seed)

    vector = _W_ALL_FIXES
    if "build_vector" in policy_spec:
        values = policy_spec["build_vector"]
        vector = (ctypes.c_double * len(values))(*values)
    micro_only = int(not policy_spec.get("shared_base", False))
    h = L.aoe_macro_create(int(task["seed"]), task["map"].encode(), task["civ"].encode(),
                           task.get("horizon_s", HORIZON_S), 1, vector, micro_only)
    if not h:
        raise RuntimeError(L.aoe_live_last_error().decode())

    fb = (ctypes.c_double * 64)()
    lb = (ctypes.c_int * 128)()
    rb = (ctypes.c_double * 16)()

    kind = policy_spec["kind"]
    prior_bonus = float(policy_spec.get("prior_bonus", 2.0))
    eps = float(policy_spec.get("eps", 0.0)) if not greedy else 0.0

    if kind == "lowrank_linear":
        U, V, b = _unpack_lowrank(policy_spec["theta"])
    elif kind == "softmax_linear":
        W = policy_spec["W"]
    elif kind == "q_tab":
        Q = policy_spec["Q"]
    elif kind == "sarsa_lin":
        W = policy_spec["W"]

    traj = []
    n_steps = 0
    n_overrides = 0
    n_non_noop = 0
    total_reward = 0.0

    try:
        while not L.aoe_macro_done(h):
            nf = L.aoe_macro_features(h, fb, 64)
            phi = np.array(fb[:nf], dtype=np.float64)
            nl = L.aoe_macro_legal(h, lb, 128)
            legal = np.array(lb[:nl], dtype=np.int64)
            prior_a = int(L.aoe_macro_prior(h))

            probs = None
            if kind == "prior":
                action = prior_a
            elif kind == "lowrank_linear":
                h_vec = V @ phi
                logits = (U[legal] @ h_vec) + b[legal]
                logits = logits + prior_bonus * (legal == prior_a)
                if greedy:
                    action = int(legal[int(np.argmax(logits))])
                else:
                    z = logits - np.max(logits)
                    p = np.exp(z)
                    p /= np.sum(p)
                    action = int(legal[int(rng.choice(len(legal), p=p))])
                    probs = p
            elif kind == "softmax_linear":
                logits = (W[legal] @ phi) + prior_bonus * (legal == prior_a)
                z = logits - np.max(logits)
                p = np.exp(z)
                p /= np.sum(p)
                if greedy:
                    action = int(legal[int(np.argmax(logits))])
                else:
                    action = int(legal[int(rng.choice(len(legal), p=p))])
                probs = p
            elif kind == "q_tab":
                s_idx = _q_tab_bucket(phi)
                if not greedy and rng.random() < eps:
                    action = int(legal[int(rng.integers(0, len(legal)))])
                else:
                    qvals = Q[s_idx, legal]
                    qmax = float(np.max(qvals))
                    # 1e-12 prior fallback when prior is tied for max (matches src/rl_train.cpp)
                    prior_pos = np.where(legal == prior_a)[0]
                    if len(prior_pos) > 0 and qvals[prior_pos[0]] >= qmax - 1e-12:
                        action = prior_a
                    else:
                        action = int(legal[int(np.argmax(qvals))])
            elif kind == "sarsa_lin":
                if not greedy and rng.random() < eps:
                    action = int(legal[int(rng.integers(0, len(legal)))])
                else:
                    qvals = W[legal] @ phi
                    qmax = float(np.max(qvals))
                    prior_pos = np.where(legal == prior_a)[0]
                    if len(prior_pos) > 0 and qvals[prior_pos[0]] >= qmax - 1e-12:
                        action = prior_a
                    else:
                        action = int(legal[int(np.argmax(qvals))])
            else:
                action = prior_a

            r = float(L.aoe_macro_step(h, int(action)))
            total_reward += r
            n_steps += 1
            if action != prior_a:
                n_overrides += 1
            if action != 0:
                n_non_noop += 1
            if record_traj:
                traj.append((phi, legal, prior_a, action, r, probs))

        L.aoe_macro_result(h, rb, 16)
        res = list(rb[:16])
    finally:
        L.aoe_macro_destroy(h)

    wonder_s = None if res[1] < 0 else float(res[1])
    return {
        "map": task["map"],
        "seed": int(task["seed"]),
        "civ": task["civ"],
        "cluster": task.get("cluster", ""),
        "wonder_s": wonder_s,
        "completed": wonder_s is not None,
        "end_time_s": float(res[0]),
        "age_rank": int(round(res[2])),
        "wonder_progress": float(res[3]),
        "villagers": int(round(res[12])),
        "feudal_s": None if res[13] < 0 else float(res[13]),
        "castle_s": None if res[14] < 0 else float(res[14]),
        "imperial_s": None if res[15] < 0 else float(res[15]),
        "total_reward": total_reward,
        "n_steps": n_steps,
        "override_rate": n_overrides / max(1, n_steps),
        "non_noop_rate": n_non_noop / max(1, n_steps),
        "traj": traj if record_traj else None,
    }


def objective_loss_minutes(game: dict, horizon: float = 7200) -> float:
    """Strictly time-and-completion objective (lower is better; completed always beats DNF)."""
    if game["completed"]:
        return float(game["wonder_s"]) / 60.0
    age_r = float(game["age_rank"])
    prog = float(game["wonder_progress"])
    # Unfinished penalty strictly > 120.0 min so any completion strictly dominates any DNF
    return horizon / 60.0 + 30.0 * (4.0 - age_r - 0.5 * prog)


def load_bounds_and_all_fixes() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b_raw = subprocess.run([str(SIM_EXE), "policy_bounds"], capture_output=True, text=True, check=True).stdout
    b = json.loads(b_raw)
    lo = np.array(b["lo"], dtype=np.float64)
    hi = np.array(b["hi"], dtype=np.float64)
    is_int = np.array(b["integer"], dtype=np.int64)
    txt = (REPO / "results_v11/vectors/all_fixes.vec").read_text(encoding="utf-8")
    af = np.array([float(t) for t in re.split(r"[\s,]+", txt.strip()) if t], dtype=np.float64)
    return lo, hi, is_int, af


def clip_vec(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, is_int: np.ndarray) -> np.ndarray:
    y = np.clip(x, lo, hi)
    mask = is_int != 0
    y[mask] = np.round(y[mask])
    return y


def _eval_119d_chunk(vectors: list[np.ndarray], tasks: list[dict], threads: int = 2) -> list[list[dict]]:
    expected = len(vectors) * len(tasks)
    with tempfile.TemporaryDirectory() as td:
        vf = Path(td) / "vecs.txt"
        of = Path(td) / "out.jsonl"
        vf.write_text("\n".join(" ".join(repr(float(x)) for x in v) for v in vectors) + "\n", encoding="utf-8")
        tstr = ",".join(f"{t['map']}@{t['seed']}:{t['civ']}" for t in tasks)
        last_err = ""
        for th in (min(threads, max(1, expected)), 1):
            if of.is_file():
                of.unlink()
            proc = subprocess.run([
                str(SIM_EXE), "evalvecs",
                "--vectors", str(vf),
                "--tasks", tstr,
                "--seconds", str(int(HORIZON_S)),
                "--threads", str(th),
                "--reach", "fixed",
                "--out", str(of),
            ], capture_output=True, text=True)
            lines = [ln for ln in of.read_text(encoding="utf-8").splitlines() if ln.strip()] if of.is_file() else []
            if len(lines) == expected:
                grid = [[None for _ in tasks] for _ in vectors]
                age_map = {"dark": 0, "feudal": 1, "castle": 2, "imperial": 3}
                ok = True
                for ln in lines:
                    try:
                        row = json.loads(ln)
                        g = row["game"]
                        grid[row["cand"]][row["task"]] = {
                            "map": g["map"],
                            "seed": int(g["seed"]),
                            "civ": g["civ"],
                            "cluster": tasks[row["task"]].get("cluster", ""),
                            "wonder_s": g["wonder"],
                            "completed": g["wonder"] is not None,
                            "end_time_s": float(g["end_time"]),
                            "age_rank": age_map.get(g["age"], 0),
                            "wonder_progress": float(g.get("wonder_progress", 0.0)),
                            "villagers": int(g["final"]["villagers"]),
                            "feudal_s": g.get("feudal"),
                            "castle_s": g.get("castle"),
                            "imperial_s": g.get("imperial"),
                            "override_rate": 0.0,
                            "non_noop_rate": 0.0,
                        }
                    except Exception:
                        ok = False
                        break
                if ok and all(grid[c][t] is not None for c in range(len(vectors)) for t in range(len(tasks))):
                    return grid  # type: ignore
            last_err = f"rc={proc.returncode} lines={len(lines)}/{expected} stderr={proc.stderr[:200]}"
            print(f"    [WARN] evalvecs retry (threads={th} failed: {last_err})", flush=True)
        raise RuntimeError(f"evalvecs failed after retries: {last_err}")


def eval_119d_batch(vectors: list[np.ndarray], tasks: list[dict], threads: int = 8) -> list[list[dict]]:
    if len(vectors) >= 2:
        max_procs = min(4, len(vectors))
        chunk_size = math.ceil(len(vectors) / max_procs)
        chunks = [vectors[i:i + chunk_size] for i in range(0, len(vectors), chunk_size)]
        out: list[list[dict]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            futs = [ex.submit(_eval_119d_chunk, ch, tasks, 2) for ch in chunks]
            for fut in futs:
                out.extend(fut.result())
        return out
    if len(tasks) >= 6:
        max_procs = min(4, len(tasks) // 2)
        chunk_size = math.ceil(len(tasks) / max_procs)
        tchunks = [tasks[i:i + chunk_size] for i in range(0, len(tasks), chunk_size)]
        row: list[dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(tchunks)) as ex:
            futs = [ex.submit(_eval_119d_chunk, vectors, tc, 2) for tc in tchunks]
            for fut in futs:
                row.extend(fut.result()[0])
        return [row]
    return _eval_119d_chunk(vectors, tasks, 2)


def run_ps_cem_119d(seed: int, lo: np.ndarray, hi: np.ndarray, is_int: np.ndarray, af: np.ndarray, af_train_loss: float) -> dict:
    """Elitist Block Cross-Entropy Method on 119-coordinate vector (m=4 samples/iter x 3 iters x 6 maps = 72 games)."""
    rng = np.random.default_rng(seed)
    span = np.maximum(hi - lo, 1e-6)
    u0 = (af - lo) / span
    mu = u0.copy()
    sigma = np.full_like(mu, 0.10)
    u_incumbent = u0.copy()
    incumbent_loss = af_train_loss
    m_samples = 4
    m_elite = 2
    n_iters = 3  # 4 x 3 x 6 = 72 full 2-hour training rollouts
    block_size = 12

    t0 = time.perf_counter()
    for _ in range(n_iters):
        block = _sample_coord_block(rng, len(mu), block_size)
        z_cands = []
        for _c in range(m_samples):
            z = u_incumbent.copy()
            z[block] = np.clip(mu[block] + sigma[block] * rng.standard_normal(len(block)), 0.0, 1.0)
            z_cands.append(z)
        vecs = [clip_vec(lo + z * span, lo, hi, is_int) for z in z_cands]
        grid = eval_119d_batch(vecs, TRAIN_TASKS, threads=8)
        cand_losses = [float(np.mean([objective_loss_minutes(g) for g in row])) for row in grid]

        pop_u = [u_incumbent] + z_cands
        pop_losses = [incumbent_loss] + cand_losses
        order = np.argsort(pop_losses)
        elites = np.array([pop_u[i] for i in order[:m_elite]])
        mu = 0.7 * np.mean(elites, axis=0) + 0.3 * mu
        sigma[block] = np.clip(0.7 * np.std(elites[:, block], axis=0) + 0.3 * sigma[block], 0.02, 0.22)
        if pop_losses[order[0]] < incumbent_loss - 1e-9:
            u_incumbent = pop_u[order[0]].copy()
            incumbent_loss = float(pop_losses[order[0]])

    final_vec = clip_vec(lo + u_incumbent * span, lo, hi, is_int)
    train_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    eval_games = eval_119d_batch([final_vec], EVAL_TASKS, threads=8)[0]
    eval_wall = time.perf_counter() - t1
    l2_shift = float(np.linalg.norm((final_vec - af) / span))
    return {
        "method": "ps_cem_119d",
        "family": "Direct Policy Search",
        "representation": "119-D Build Vector",
        "seed": seed,
        "train_episodes": TRAIN_EPISODES,
        "train_loss_min": round(incumbent_loss, 3),
        "train_wall_s": round(train_wall, 2),
        "eval_wall_s": round(eval_wall, 2),
        "l2_shift": round(l2_shift, 4),
        "eval_games": eval_games,
    }


def run_ps_spsa_119d(seed: int, lo: np.ndarray, hi: np.ndarray, is_int: np.ndarray, af: np.ndarray, af_train_loss: float) -> dict:
    """Block SPSA on 119-coordinate vector (5 pairs + final validation + baseline = 72 games, +/-0.03 per-step clip)."""
    rng = np.random.default_rng(seed)
    span = np.maximum(hi - lo, 1e-6)
    u = (af - lo) / span
    best_vec = af.copy()
    best_loss = af_train_loss
    n_pairs = 5  # 5 x 2 x 6 = 60 + 6 final check + 6 cached start = 72 training games
    block_size = 16
    c0, lr0 = 0.06, 0.05

    t0 = time.perf_counter()
    for k in range(n_pairs):
        block = _sample_coord_block(rng, len(u), block_size)
        ck = c0 / ((k + 1) ** 0.101)
        ak = lr0 / ((k + 1 + 2.0) ** 0.602)
        delta = np.zeros(len(u), dtype=np.float64)
        delta[block] = rng.choice([-1.0, 1.0], size=len(block))
        up = np.clip(u + ck * delta, 0.0, 1.0)
        um = np.clip(u - ck * delta, 0.0, 1.0)
        vp = clip_vec(lo + up * span, lo, hi, is_int)
        vm = clip_vec(lo + um * span, lo, hi, is_int)
        grid = eval_119d_batch([vp, vm], TRAIN_TASKS, threads=8)
        lp = float(np.mean([objective_loss_minutes(g) for g in grid[0]]))
        lm = float(np.mean([objective_loss_minutes(g) for g in grid[1]]))
        if lp < best_loss - 1e-9:
            best_loss, best_vec = lp, vp.copy()
        if lm < best_loss - 1e-9:
            best_loss, best_vec = lm, vm.copy()
        diff = np.clip((lp - lm) / 30.0, -2.0, 2.0)
        step = np.zeros(len(u), dtype=np.float64)
        step[block] = np.clip(ak * (diff / (2.0 * ck)) * delta[block], -0.03, 0.03)
        u = np.clip(u - step, 0.0, 1.0)

    final_u_vec = clip_vec(lo + u * span, lo, hi, is_int)
    fin_grid = eval_119d_batch([final_u_vec], TRAIN_TASKS, threads=8)[0]
    fin_loss = float(np.mean([objective_loss_minutes(g) for g in fin_grid]))
    if fin_loss < best_loss - 1e-9:
        best_loss, best_vec = fin_loss, final_u_vec.copy()

    train_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    eval_games = eval_119d_batch([best_vec], EVAL_TASKS, threads=8)[0]
    eval_wall = time.perf_counter() - t1
    l2_shift = float(np.linalg.norm((best_vec - af) / span))
    return {
        "method": "ps_spsa_119d",
        "family": "Direct Policy Search",
        "representation": "119-D Build Vector",
        "seed": seed,
        "train_episodes": TRAIN_EPISODES,
        "train_loss_min": round(best_loss, 3),
        "train_wall_s": round(train_wall, 2),
        "eval_wall_s": round(eval_wall, 2),
        "l2_shift": round(l2_shift, 4),
        "eval_games": eval_games,
    }


def eval_macro_policy(pool: mp.Pool, policy_spec: dict, seed: int) -> list[dict]:
    jobs = [(t, policy_spec, seed * 1000 + i, False, True) for i, t in enumerate(EVAL_TASKS)]
    res = pool.map(_rollout_macro_episode, jobs)
    for r in res:
        r.pop("traj", None)
    return res


def eval_macro_train_loss(pool: mp.Pool, policy_spec: dict, seed: int) -> float:
    jobs = [(t, policy_spec, seed * 100 + i, False, True) for i, t in enumerate(TRAIN_TASKS)]
    res = pool.map(_rollout_macro_episode, jobs)
    return float(np.mean([objective_loss_minutes(r) for r in res]))


def run_ps_cem_macro59(pool: mp.Pool, seed: int, prior_train_loss: float) -> dict:
    """Bridge Arm: Elitist CEM optimizing compact low-rank 27x59 option policy (+2.0 prior bonus, 72 games)."""
    rng = np.random.default_rng(seed)
    dim = 59 * 4 + 4 * 27 + 59  # 403 compact parameters
    mu = np.zeros(dim, dtype=np.float64)
    sigma = np.full(dim, 0.18, dtype=np.float64)
    theta_inc = np.zeros(dim, dtype=np.float64)
    inc_loss = prior_train_loss
    m_samples = 4
    m_elite = 2
    n_iters = 3  # 4 x 3 x 6 = 72 full 2-hour training rollouts

    t0 = time.perf_counter()
    for it in range(n_iters):
        cands = [mu + sigma * rng.standard_normal(dim) for _ in range(m_samples)]
        jobs = [
            (task, {"kind": "lowrank_linear", "theta": c, "prior_bonus": 2.0}, seed * 1000 + it * 100 + ci * 10 + ti, False, True)
            for ci, c in enumerate(cands)
            for ti, task in enumerate(TRAIN_TASKS)
        ]
        res = pool.map(_rollout_macro_episode, jobs)
        nt = len(TRAIN_TASKS)
        cand_losses = [
            float(np.mean([objective_loss_minutes(res[ci * nt + ti]) for ti in range(nt)]))
            for ci in range(m_samples)
        ]
        pop_th = [theta_inc] + cands
        pop_losses = [inc_loss] + cand_losses
        order = np.argsort(pop_losses)
        elites = np.array([pop_th[i] for i in order[:m_elite]])
        mu = 0.7 * np.mean(elites, axis=0) + 0.3 * mu
        sigma = np.clip(0.7 * np.std(elites, axis=0) + 0.3 * sigma, 0.04, 0.35)
        if pop_losses[order[0]] < inc_loss - 1e-9:
            theta_inc = pop_th[order[0]].copy()
            inc_loss = float(pop_losses[order[0]])
    train_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    eval_games = eval_macro_policy(pool, {"kind": "lowrank_linear", "theta": theta_inc, "prior_bonus": 2.0}, seed)
    eval_wall = time.perf_counter() - t1
    return {
        "method": "ps_cem_macro59",
        "family": "Direct Policy Search",
        "representation": "27x59 Macro Options",
        "seed": seed,
        "train_episodes": TRAIN_EPISODES,
        "train_loss_min": round(inc_loss, 3),
        "train_wall_s": round(train_wall, 2),
        "eval_wall_s": round(eval_wall, 2),
        "l2_shift": round(float(np.linalg.norm(theta_inc)), 4),
        "eval_games": eval_games,
    }


def run_ps_spsa_macro59(pool: mp.Pool, seed: int, prior_train_loss: float) -> dict:
    """Bridge Arm: Elitist SPSA optimizing compact low-rank 27x59 option policy (+2.0 prior bonus, 72 games)."""
    rng = np.random.default_rng(seed)
    dim = 59 * 4 + 4 * 27 + 59
    theta = np.zeros(dim, dtype=np.float64)
    best_theta = theta.copy()
    best_loss = prior_train_loss
    n_pairs = 5  # 5 x 2 x 6 = 60 + 6 final check + 6 cached baseline = 72 games
    c0, lr0 = 0.18, 0.08
    nt = len(TRAIN_TASKS)

    t0 = time.perf_counter()
    for k in range(n_pairs):
        delta = rng.choice([-1.0, 1.0], size=dim)
        ck = c0 / ((k + 1) ** 0.101)
        ak = lr0 / ((k + 1 + 2.0) ** 0.602)
        tp = np.clip(theta + ck * delta, -3.0, 3.0)
        tm = np.clip(theta - ck * delta, -3.0, 3.0)
        jobs = [
            (task, {"kind": "lowrank_linear", "theta": cand, "prior_bonus": 2.0}, seed * 1000 + k * 100 + ci * 10 + ti, False, True)
            for ci, cand in enumerate((tp, tm))
            for ti, task in enumerate(TRAIN_TASKS)
        ]
        res = pool.map(_rollout_macro_episode, jobs)
        lp = float(np.mean([objective_loss_minutes(r) for r in res[:nt]]))
        lm = float(np.mean([objective_loss_minutes(r) for r in res[nt:]]))
        if lp < best_loss - 1e-9:
            best_loss, best_theta = lp, tp.copy()
        if lm < best_loss - 1e-9:
            best_loss, best_theta = lm, tm.copy()
        diff = np.clip((lp - lm) / 30.0, -2.0, 2.0)
        step = np.clip(ak * (diff / (2.0 * ck)) * delta, -0.08, 0.08)
        theta = np.clip(theta - step, -3.0, 3.0)

    fin_loss = eval_macro_train_loss(pool, {"kind": "lowrank_linear", "theta": theta, "prior_bonus": 2.0}, seed * 10 + 9)
    if fin_loss < best_loss - 1e-9:
        best_loss, best_theta = fin_loss, theta.copy()

    train_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    eval_games = eval_macro_policy(pool, {"kind": "lowrank_linear", "theta": best_theta, "prior_bonus": 2.0}, seed)
    eval_wall = time.perf_counter() - t1
    return {
        "method": "ps_spsa_macro59",
        "family": "Direct Policy Search",
        "representation": "27x59 Macro Options",
        "seed": seed,
        "train_episodes": TRAIN_EPISODES,
        "train_loss_min": round(best_loss, 3),
        "train_wall_s": round(train_wall, 2),
        "eval_wall_s": round(eval_wall, 2),
        "l2_shift": round(float(np.linalg.norm(best_theta)), 4),
        "eval_games": eval_games,
    }


def run_rl_pg_macro59(pool: mp.Pool, seed: int, use_gae: bool) -> dict:
    """Softmax Policy Gradient RL (REINFORCE with linear value baseline vs. Actor-Critic GAE) on 27x59 options."""
    W = np.zeros((59, 27), dtype=np.float64)
    v_w = np.zeros(27, dtype=np.float64)
    gamma = 0.99
    lam = 0.95 if use_gae else 1.0
    lr_a = 0.03
    lr_c = 0.05
    batch_n = 6

    t0 = time.perf_counter()
    for ep0 in range(0, TRAIN_EPISODES, batch_n):
        jobs = [
            (TRAIN_TASKS[(ep0 + j) % len(TRAIN_TASKS)], {"kind": "softmax_linear", "W": W, "prior_bonus": 2.0}, seed * 1000 + ep0 + j, True, False)
            for j in range(min(batch_n, TRAIN_EPISODES - ep0))
        ]
        eps_out = pool.map(_rollout_macro_episode, jobs)
        dW = np.zeros_like(W)
        dv = np.zeros_like(v_w)
        n_steps_tot = 0
        for ep in eps_out:
            traj = ep["traj"] or []
            T = len(traj)
            if T == 0:
                continue
            vals = np.array([float(v_w @ step[0]) for step in traj] + [0.0], dtype=np.float64)
            adv = np.zeros(T, dtype=np.float64)
            ret = np.zeros(T, dtype=np.float64)
            gae = 0.0
            G = 0.0
            for t in reversed(range(T)):
                r_t = traj[t][4]
                G = r_t + gamma * G
                ret[t] = G
                delta = r_t + gamma * vals[t + 1] - vals[t]
                gae = delta + gamma * lam * gae
                adv[t] = gae if use_gae else (G - vals[t])
            adv_std = float(np.std(adv)) + 1e-8
            adv_norm = (adv - np.mean(adv)) / adv_std
            for t in range(T):
                phi, legal, _prior_a, action, _r, probs = traj[t]
                dv += (ret[t] - vals[t]) * phi
                if probs is not None:
                    dW[action] += adv_norm[t] * phi
                    dW[legal] -= (adv_norm[t] * probs[:, None]) * phi[None, :]
                n_steps_tot += 1
        if n_steps_tot > 0:
            W = np.clip(W + lr_a * (dW / len(eps_out)), -5.0, 5.0)
            v_w = np.clip(v_w + lr_c * (dv / max(1, n_steps_tot)), -10.0, 10.0)
    train_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    eval_games = eval_macro_policy(pool, {"kind": "softmax_linear", "W": W, "prior_bonus": 2.0}, seed)
    eval_wall = time.perf_counter() - t1
    name = "rl_ac_gae_macro59" if use_gae else "rl_reinforce_macro59"
    return {
        "method": name,
        "family": "Reinforcement Learning (PG)",
        "representation": "27x59 Macro Options",
        "seed": seed,
        "train_episodes": TRAIN_EPISODES,
        "train_wall_s": round(train_wall, 2),
        "eval_wall_s": round(eval_wall, 2),
        "l2_shift": round(float(np.linalg.norm(W)), 4),
        "eval_games": eval_games,
    }


def run_rl_q_tab_macro59(pool: mp.Pool, seed: int) -> dict:
    """Tabular Q-Learning over 672 economic states x 59 options with 1e-12 prior tie-break fallback."""
    Q = np.zeros((672, 59), dtype=np.float64)
    alpha, gamma, eps = 0.15, 0.99, 0.08
    batch_n = 6
    t0 = time.perf_counter()
    for ep0 in range(0, TRAIN_EPISODES, batch_n):
        jobs = [
            (TRAIN_TASKS[(ep0 + j) % len(TRAIN_TASKS)], {"kind": "q_tab", "Q": Q, "eps": eps}, seed * 1000 + ep0 + j, True, False)
            for j in range(min(batch_n, TRAIN_EPISODES - ep0))
        ]
        eps_out = pool.map(_rollout_macro_episode, jobs)
        for ep in eps_out:
            traj = ep["traj"] or []
            T = len(traj)
            for t in range(T):
                phi, _legal, _pa, a, r, _ = traj[t]
                s = _q_tab_bucket(phi)
                if t + 1 < T:
                    s_next = _q_tab_bucket(traj[t + 1][0])
                    legal_next = traj[t + 1][1]
                    target = r + gamma * float(np.max(Q[s_next, legal_next]))
                else:
                    target = r
                Q[s, a] += alpha * (target - Q[s, a])
    train_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    eval_games = eval_macro_policy(pool, {"kind": "q_tab", "Q": Q}, seed)
    eval_wall = time.perf_counter() - t1
    nonzero_states = int(np.sum(np.any(np.abs(Q) > 1e-12, axis=1)))
    return {
        "method": "rl_q_tab_macro59",
        "family": "Reinforcement Learning (Value)",
        "representation": "27x59 Macro Options",
        "seed": seed,
        "train_episodes": TRAIN_EPISODES,
        "train_wall_s": round(train_wall, 2),
        "eval_wall_s": round(eval_wall, 2),
        "nonzero_states": nonzero_states,
        "l2_shift": round(float(np.linalg.norm(Q)), 4),
        "eval_games": eval_games,
    }


def run_rl_sarsa_lin_macro59(pool: mp.Pool, seed: int) -> dict:
    """Semi-gradient Linear SARSA(lambda=0.8) on 27 features x 59 options."""
    W = np.zeros((59, 27), dtype=np.float64)
    alpha, gamma, lam, eps = 0.005, 0.99, 0.8, 0.08
    batch_n = 6
    t0 = time.perf_counter()
    for ep0 in range(0, TRAIN_EPISODES, batch_n):
        jobs = [
            (TRAIN_TASKS[(ep0 + j) % len(TRAIN_TASKS)], {"kind": "sarsa_lin", "W": W, "eps": eps}, seed * 1000 + ep0 + j, True, False)
            for j in range(min(batch_n, TRAIN_EPISODES - ep0))
        ]
        eps_out = pool.map(_rollout_macro_episode, jobs)
        for ep in eps_out:
            traj = ep["traj"] or []
            T = len(traj)
            E = np.zeros_like(W)
            for t in range(T):
                phi, _legal, _pa, a, r, _ = traj[t]
                q_sa = float(W[a] @ phi)
                if t + 1 < T:
                    q_next = float(W[traj[t + 1][3]] @ traj[t + 1][0])
                    delta = r + gamma * q_next - q_sa
                else:
                    delta = r - q_sa
                E *= (gamma * lam)
                E[a] += phi
                W = np.clip(W + alpha * np.clip(delta, -5.0, 5.0) * E, -5.0, 5.0)
    train_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    eval_games = eval_macro_policy(pool, {"kind": "sarsa_lin", "W": W}, seed)
    eval_wall = time.perf_counter() - t1
    return {
        "method": "rl_sarsa_lin_macro59",
        "family": "Reinforcement Learning (Value)",
        "representation": "27x59 Macro Options",
        "seed": seed,
        "train_episodes": TRAIN_EPISODES,
        "train_wall_s": round(train_wall, 2),
        "eval_wall_s": round(eval_wall, 2),
        "l2_shift": round(float(np.linalg.norm(W)), 4),
        "eval_games": eval_games,
    }


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half)))


def bootstrap_ci(vals: list[float], fn, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    if not vals:
        return (float("nan"), float("nan"))
    arr = np.array(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    stats = np.array([fn(arr[row]) for row in idx])
    return (float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)))


def summarize_and_plot(all_runs: list[dict]) -> dict:
    by_method: dict[str, list[dict]] = {}
    for r in all_runs:
        by_method.setdefault(r["method"], []).append(r)

    rows = []
    for method, runs in by_method.items():
        games = [g for r in runs for g in r["eval_games"]]
        n = len(games)
        done = [g["wonder_s"] / 60.0 for g in games if g["completed"]]
        k = len(done)
        cens = [g["wonder_s"] / 60.0 if g["completed"] else 120.0 for g in games]
        w_lo, w_hi = wilson_ci(k, n)
        med = float(np.median(done)) if done else None
        iqr = float(np.percentile(done, 75) - np.percentile(done, 25)) if done else None
        p90_cens = float(np.percentile(cens, 90))
        mean_cens = float(np.mean(cens))
        mc_lo, mc_hi = bootstrap_ci(cens, np.mean)
        ov_pct = 100.0 * float(np.mean([g.get("override_rate", 0.0) for g in games]))
        rows.append({
            "method": method,
            "family": runs[0]["family"],
            "representation": runs[0]["representation"],
            "n_seeds": len(runs),
            "n_eval_games": n,
            "completed_count": k,
            "completion_rate_pct": round(100.0 * k / max(1, n), 1),
            "completion_ci95": [round(w_lo, 1), round(w_hi, 1)],
            "median_completed_min": round(med, 2) if med is not None else None,
            "iqr_completed_min": round(iqr, 2) if iqr is not None else None,
            "p90_censored_min": round(p90_cens, 2),
            "mean_censored_min": round(mean_cens, 2),
            "mean_censored_ci95": [round(mc_lo, 2), round(mc_hi, 2)],
            "override_rate_pct": round(ov_pct, 2),
            "mean_train_wall_s": round(float(np.mean([r["train_wall_s"] for r in runs])), 2),
        })

    rows.sort(key=lambda x: (-x["completion_rate_pct"], x["median_completed_min"] if x["median_completed_min"] is not None else 999.0))
    rmap = {r["method"]: r for r in rows}

    # Explicit Representation vs Optimizer decomposition
    decomp = {
        "representation_effect_cem_comp_pp": round(rmap["ps_cem_119d"]["completion_rate_pct"] - rmap["ps_cem_macro59"]["completion_rate_pct"], 1),
        "representation_effect_spsa_comp_pp": round(rmap["ps_spsa_119d"]["completion_rate_pct"] - rmap["ps_spsa_macro59"]["completion_rate_pct"], 1),
        "representation_effect_cem_median_min": round((rmap["ps_cem_119d"]["median_completed_min"] or 120.0) - (rmap["ps_cem_macro59"]["median_completed_min"] or 120.0), 2),
        "representation_effect_spsa_median_min": round((rmap["ps_spsa_119d"]["median_completed_min"] or 120.0) - (rmap["ps_spsa_macro59"]["median_completed_min"] or 120.0), 2),
        "optimizer_effect_within_macro59_cem_vs_ac_gae_pp": round(rmap["ps_cem_macro59"]["completion_rate_pct"] - rmap["rl_ac_gae_macro59"]["completion_rate_pct"], 1),
        "optimizer_effect_within_macro59_cem_vs_qtab_pp": round(rmap["ps_cem_macro59"]["completion_rate_pct"] - rmap["rl_q_tab_macro59"]["completion_rate_pct"], 1),
        "optimizer_effect_within_macro59_cem_vs_sarsa_pp": round(rmap["ps_cem_macro59"]["completion_rate_pct"] - rmap["rl_sarsa_lin_macro59"]["completion_rate_pct"], 1),
    }

    summary = {"horizon_s": HORIZON_S, "seeds": SEEDS, "train_episodes": TRAIN_EPISODES, "n_train_tasks": len(TRAIN_TASKS), "n_eval_tasks": len(EVAL_TASKS), "methods": rows, "decomposition": decomp}
    (OUT_DIR / "b3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render 3-panel publication figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = FIG_DIR / "b3_representation_vs_optimizer.png"
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), dpi=180)

    labels_pretty = {
        "ps_cem_119d": "Cross-Entropy Method (119-Coordinate Vector)",
        "ps_spsa_119d": "Simultaneous Perturbation (119-Coordinate Vector)",
        "ctrl_all_fixes_119d": "Baseline Control: all_fixes (119-Coordinate)",
        "ps_cem_macro59": "Cross-Entropy Method (27x59 Options)",
        "ps_spsa_macro59": "Simultaneous Perturbation (27x59 Options)",
        "ctrl_prior_macro": "Baseline Control: Policy::prior_rule (27x59)",
        "rl_ac_gae_macro59": "Actor-Critic GAE (27x59 Options)",
        "rl_reinforce_macro59": "REINFORCE with Baseline (27x59 Options)",
        "rl_q_tab_macro59": "Tabular Q-Learning (27x59 Options)",
        "rl_sarsa_lin_macro59": "Linear SARSA (27x59 Options)",
    }

    # Panel A: 2-Hour Wonder Completion Rate (%) with 95% Wilson CIs
    ax = axes[0]
    y = np.arange(len(rows))
    rates = [r["completion_rate_pct"] for r in rows]
    err_lo = [r["completion_rate_pct"] - r["completion_ci95"][0] for r in rows]
    err_hi = [r["completion_ci95"][1] - r["completion_rate_pct"] for r in rows]
    cols = ["#7f8c8d" if r["method"].startswith("ctrl_") else ("#1f77b4" if r["representation"] == "119-D Build Vector" else ("#d35400" if r["family"] == "Direct Policy Search" else "#8e44ad")) for r in rows]
    ax.barh(y, rates, xerr=[err_lo, err_hi], color=cols, alpha=0.88, capsize=3, height=0.64)
    for yi, r in enumerate(rows):
        ax.text(min(102, r["completion_ci95"][1] + 1.5), yi, f"{r['completion_rate_pct']:.1f}%", va="center", fontsize=8.2)
    ax.set_yticks(y)
    ax.set_yticklabels([labels_pretty.get(r["method"], r["method"]) for r in rows], fontsize=8.3)
    ax.set_xlim(0, 118)
    ax.set_ylim(len(rows) + 0.55, -0.6)
    ax.set_xlabel("2-Hour Completion Rate (%) with 95% Wilson CI", fontsize=9.0)
    ax.set_title("A. 2-Hour Completion Rate\n(Blue: 119-Coordinate | Orange: Search-59 | Purple: RL-59 | Gray: Controls)", fontweight="bold", fontsize=9.0)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Median Completed Wonder Time (minutes) with Interquartile Range bars
    ax2 = axes[1]
    meds = [r["median_completed_min"] if r["median_completed_min"] is not None else 120.0 for r in rows]
    iqrs = [r["iqr_completed_min"] if r["iqr_completed_min"] is not None else 0.0 for r in rows]
    ax2.barh(y, meds, xerr=[np.array(iqrs) * 0.5, np.array(iqrs) * 0.5], color=cols, alpha=0.88, capsize=3, height=0.64)
    ax2.axvline(60.0, color="#c0392b", linestyle="--", linewidth=1.0, label="1-Hour Mark (60 min)")
    for yi, (m, iq) in enumerate(zip(meds, iqrs)):
        ax2.text(m + iq * 0.5 + 1.2, yi, f"{m:.1f} min", va="center", fontsize=8.2)
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in rows])
    ax2.set_xlim(0, max(meds) + 34)
    ax2.set_ylim(len(rows) + 0.55, -0.6)
    ax2.set_xlabel("Median Completed Wonder Time (minutes; ±0.5 Interquartile Range)", fontsize=9.0)
    ax2.set_title("B. Median Wonder Speed\n(Completed Held-Out Games, Lower Is Faster)", fontweight="bold", fontsize=9.2)
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(axis="x", alpha=0.25)

    # Panel C: Override Rate (%) vs. 2-Hour Completion Rate (%) on the Shared 27x59 Interface
    ax3 = axes[2]
    macro_rows = sorted(
        [r for r in rows if r["representation"] == "27x59 Macro Options"],
        key=lambda r: (r["override_rate_pct"], r["completion_rate_pct"]),
    )
    placed: list[tuple[float, float]] = []
    for idx_m, r in enumerate(macro_rows):
        c = "#7f8c8d" if r["method"].startswith("ctrl_") else ("#d35400" if r["family"] == "Direct Policy Search" else "#8e44ad")
        x_pt, y_pt = r["override_rate_pct"], r["completion_rate_pct"]
        ax3.scatter(x_pt, y_pt, s=95, color=c, edgecolors="black", linewidths=0.7, zorder=4)
        short = labels_pretty.get(r["method"], r["method"]).replace(" (27x59 Options)", "").replace(" (27x59)", "")
        dy = 6
        for px, py in placed:
            if abs(px - x_pt) < 8.0 and abs(py - y_pt) < 7.0:
                dy = -14 if dy > 0 else dy - 12
        placed.append((x_pt, y_pt))
        dx = -6 if x_pt > 65.0 else 6
        ha = "right" if dx < 0 else "left"
        ax3.annotate(short, (x_pt, y_pt), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8)
    ax3.set_xlabel("Mean Non-Prior Option Override Rate (% of 20 s Steps)")
    ax3.set_ylabel("Held-Out 2-Hour Completion Rate (%)")
    ax3.set_title("C. Mechanism Inside Shared 27x59 Interface:\nOverride Frequency vs. Completion Stability", fontweight="bold", fontsize=9.5)
    ax3.margins(x=0.14, y=0.14)
    ax3.grid(alpha=0.28)

    fig.suptitle("Task B3: Representation-Controlled Cross-Family Ablation (2-Hour Horizon, 3 Seeds x 18 Held-Out Maps)", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved summary {OUT_DIR / 'b3_summary.json'} and figure {fig_path}")
    return summary


def main() -> int:
    os.environ.setdefault("AOE_REAL_MAP_CACHE", ARCHIVED_MAP_CACHE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    lo, hi, is_int, af = load_bounds_and_all_fixes()
    all_runs: list[dict] = []

    def load_or_run(tag: str, fn):
        p = CKPT_DIR / f"{tag}.json"
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            print(f"  [RESUME] {tag}: {sum(1 for g in data['eval_games'] if g['completed'])}/{len(data['eval_games'])} completed")
            all_runs.append(data)
            return
        t0 = time.perf_counter()
        data = fn()
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        k = sum(1 for g in data["eval_games"] if g["completed"])
        n = len(data["eval_games"])
        done = [g["wonder_s"] / 60.0 for g in data["eval_games"] if g["completed"]]
        med = f"{np.median(done):.1f}m" if done else "NoComp"
        print(f"  [DONE] {tag:28s} ({time.perf_counter()-t0:5.1f}s) -> {k}/{n} ({100*k/n:.1f}%) med={med}")
        all_runs.append(data)

    # 1. Baseline control B: all_fixes 119-coordinate vector (0 training)
    load_or_run("ctrl_all_fixes_119d", lambda: {
        "method": "ctrl_all_fixes_119d",
        "family": "Baseline Control",
        "representation": "119-D Build Vector",
        "seed": 0,
        "train_episodes": 0,
        "train_wall_s": 0.0,
        "eval_wall_s": 0.0,
        "l2_shift": 0.0,
        "eval_games": eval_119d_batch([af], EVAL_TASKS, threads=8)[0],
    })

    # 2. Direct Policy Search on 119-coordinate vector (3 seeds, matched 72 training games/seed)
    need_119d = any(not (CKPT_DIR / f"{m}_s{sd}.json").is_file() for m in ("ps_cem_119d", "ps_spsa_119d") for sd in SEEDS)
    af_train_loss = 0.0
    if need_119d:
        af_tr = eval_119d_batch([af], TRAIN_TASKS, threads=8)[0]
        af_train_loss = float(np.mean([objective_loss_minutes(g) for g in af_tr]))
        print(f"  [BASELINE 119-D TRAIN] all_fixes mean loss = {af_train_loss:.2f} min ({sum(g['completed'] for g in af_tr)}/{len(af_tr)} completed)", flush=True)
    for sd in SEEDS:
        load_or_run(f"ps_cem_119d_s{sd}", lambda s=sd: run_ps_cem_119d(s, lo, hi, is_int, af, af_train_loss))
        load_or_run(f"ps_spsa_119d_s{sd}", lambda s=sd: run_ps_spsa_119d(s, lo, hi, is_int, af, af_train_loss))

    # 3. Persistent worker pool for all 27x59 Macro-Option methods (loads map cache ONCE per worker!)
    with mp.Pool(processes=args.workers, initializer=_init_worker, initargs=(str(DLL_PATH), af.tolist())) as pool:
        load_or_run("ctrl_prior_macro", lambda: {
            "method": "ctrl_prior_macro",
            "family": "Baseline Control",
            "representation": "27x59 Macro Options",
            "seed": 0,
            "train_episodes": 0,
            "train_wall_s": 0.0,
            "eval_wall_s": 0.0,
            "l2_shift": 0.0,
            "eval_games": eval_macro_policy(pool, {"kind": "prior"}, 0),
        })
        need_macro_ps = any(not (CKPT_DIR / f"{m}_s{sd}.json").is_file() for m in ("ps_cem_macro59", "ps_spsa_macro59") for sd in SEEDS)
        prior_train_loss = 0.0
        if need_macro_ps:
            prior_train_loss = eval_macro_train_loss(pool, {"kind": "prior"}, 0)
            print(f"  [BASELINE 27x59 TRAIN] Policy::prior_rule mean loss = {prior_train_loss:.2f} min", flush=True)
        for sd in SEEDS:
            load_or_run(f"ps_cem_macro59_s{sd}", lambda s=sd: run_ps_cem_macro59(pool, s, prior_train_loss))
            load_or_run(f"ps_spsa_macro59_s{sd}", lambda s=sd: run_ps_spsa_macro59(pool, s, prior_train_loss))
            load_or_run(f"rl_ac_gae_macro59_s{sd}", lambda s=sd: run_rl_pg_macro59(pool, s, use_gae=True))
            load_or_run(f"rl_reinforce_macro59_s{sd}", lambda s=sd: run_rl_pg_macro59(pool, s, use_gae=False))
            load_or_run(f"rl_q_tab_macro59_s{sd}", lambda s=sd: run_rl_q_tab_macro59(pool, s))
            load_or_run(f"rl_sarsa_lin_macro59_s{sd}", lambda s=sd: run_rl_sarsa_lin_macro59(pool, s))

    # Write flat JSONL of all held-out games
    jsonl_path = OUT_DIR / "b3_eval_games.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fout:
        for r in all_runs:
            for g in r["eval_games"]:
                rec = {"method": r["method"], "family": r["family"], "representation": r["representation"], "train_seed": r["seed"], **g}
                fout.write(json.dumps(rec) + "\n")

    summary = summarize_and_plot(all_runs)
    print("\n=== TASK B3 SUMMARY ===")
    for m in summary["methods"]:
        print(
            f"  {m['method']:24s} | {m['representation']:19s} | 2h={m['completion_rate_pct']:5.1f}% "
            f"[{m['completion_ci95'][0]:.1f},{m['completion_ci95'][1]:.1f}] | med={str(m['median_completed_min']):>6s}m "
            f"| p90_cens={m['p90_censored_min']:5.1f}m | ov={m['override_rate_pct']:5.1f}%"
        )
    print("Decomposition:", json.dumps(summary["decomposition"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
