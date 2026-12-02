#!/usr/bin/env python3
"""Task B4 (#136 Work Package B): Risk-Sensitive (Conditional Value at Risk & Minimax)
Cross-Entropy Method Study with Matched Full-Covariance CMA-ES and SPSA Benchmarks.

Compares 3 Cross-Entropy Method risk objectives on the 119-coordinate economic vector
across 3 independent random seeds (201, 202, 203) at 2-hour horizon (7200 s):
  1. cem_mean_control   : Baseline Cross-Entropy Method minimizing mean 2-hour Wonder-time loss
  2. cem_cvar_tail      : Tail-Weighted Conditional Value at Risk: 0.5 * mean + 0.5 * mean(worst 2 maps)
  3. cem_minimax_worst  : Lexicographic worst-case resilience (maximize completed maps, then minimize worst map)
Alongside matched-budget benchmarks (144 full 2-hour training games per seed = 24 candidate
evaluations x 6 PCA cluster Seed-#0 training maps via aoe2sim.exe evalvecs --threads 8):
  4. cma_es_mean        : Full-covariance CMA-ES (pure-NumPy Windows-portable implementation)
  5. ps_spsa_trust      : Simultaneous Perturbation Stochastic Approximation (c0=0.14, lr0=0.12)
And unlearned / reference controls:
  6. ctrl_all_fixes     : Unlearned baseline control (all_fixes.vec)
  7. ref_v16b_hill_s5   : Wave 2 / Wave 4B multi-map champion reference (v16b_hill_s5)

Evaluated disjointly on 24 unseen 2-hour (map, civ) tasks spanning all 6 PCA clusters & 10 civilizations.
Strictly adheres to #136 Part 4 rules (no Robson-Whitlock, no Harrell's C-index, no fitness ranking).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

os.environ["AOE_REAL_MAP_CACHE"] = r"C:\Users\hongz\.gemini\antigravity\scratch\aoe2_revised\data\named_map_cache_b3b4.json"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(r"C:\Users\hongz\.gemini\antigravity\scratch\aoe2-wonder-race-main")
SIM_EXE = REPO / "build_win" / "aoe2sim.exe"
OUT_DIR = REPO / "experiments" / "task_b4_risk_sensitive_cem"
CKPT_DIR = OUT_DIR / "checkpoints"
FIG_DIR = OUT_DIR / "figures"

HORIZON_S = 7200.0
SEEDS = [201, 202, 203]
THREADS = 8
SENTINEL_ZERO_CAPS = (26, 44, 59, 60, 61, 63, 64, 66, 67, 69, 70, 80, 111, 113, 114)


def _sample_coord_block(rng: np.random.Generator, n_dim: int, block_size: int) -> np.ndarray:
    """Draw block_size coordinates from 0..n_dim-1 without replacement (sentinel-0 cap traps down-weighted to 0.15)."""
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
    {"map": "meadow#1", "seed": 7201, "civ": "franks", "cluster": "C0", "hard": False},
    {"map": "meadow#2", "seed": 7202, "civ": "britons", "cluster": "C0", "hard": False},
    {"map": "city_of_lakes#1", "seed": 7201, "civ": "chinese", "cluster": "C1", "hard": False},
    {"map": "city_of_lakes#2", "seed": 7202, "civ": "mongols", "cluster": "C1", "hard": False},
    {"map": "mangrove_jungle#1", "seed": 7201, "civ": "khmer", "cluster": "C2", "hard": True},
    {"map": "mangrove_jungle#2", "seed": 7202, "civ": "aztecs", "cluster": "C2", "hard": True},
    {"map": "golden_swamp#1", "seed": 7201, "civ": "huns", "cluster": "C3", "hard": False},
    {"map": "golden_swamp#2", "seed": 7202, "civ": "generic", "cluster": "C3", "hard": False},
    {"map": "sacred_springs#1", "seed": 7201, "civ": "celts", "cluster": "C4", "hard": True},
    {"map": "sacred_springs#2", "seed": 7202, "civ": "franks", "cluster": "C4", "hard": True},
    {"map": "ctr_monsoon#1", "seed": 7201, "civ": "goths", "cluster": "C5", "hard": True},
    {"map": "ctr_monsoon#2", "seed": 7202, "civ": "britons", "cluster": "C5", "hard": True},
    {"map": "mountain_pass#1", "seed": 7201, "civ": "mongols", "cluster": "Extra", "hard": False},
    {"map": "mired#1", "seed": 7201, "civ": "chinese", "cluster": "Extra", "hard": True},
    {"map": "alpine_lakes#2", "seed": 7202, "civ": "khmer", "cluster": "Extra", "hard": False},
    {"map": "socotra#2", "seed": 7202, "civ": "huns", "cluster": "Extra", "hard": False},
    {"map": "enclosed#1", "seed": 7201, "civ": "aztecs", "cluster": "Extra", "hard": False},
    {"map": "migration#2", "seed": 7202, "civ": "generic", "cluster": "Extra", "hard": True},
    {"map": "arabia#2", "seed": 7202, "civ": "franks", "cluster": "Extra", "hard": False},
    {"map": "crater#2", "seed": 7202, "civ": "celts", "cluster": "Extra", "hard": False},
    {"map": "pilgrims#2", "seed": 7202, "civ": "mongols", "cluster": "Extra", "hard": True},
    {"map": "volcanic_island#2", "seed": 7202, "civ": "britons", "cluster": "Extra", "hard": True},
    {"map": "salt_marsh#2", "seed": 7202, "civ": "goths", "cluster": "Extra", "hard": True},
    {"map": "nomad#2", "seed": 7202, "civ": "khmer", "cluster": "Extra", "hard": True},
]


class PureNumpyCMAES:
    """Full-covariance CMA-ES (adapted from analysis/cma_es.py without Unix-only resource module)."""

    def __init__(self, mean: np.ndarray, sigma: float, n_samples: int, rng: np.random.Generator):
        self.mean = np.asarray(mean, dtype=float).copy()
        self.n = len(mean)
        self.sigma = float(sigma)
        self.n_samples = int(n_samples)
        self.rng = rng
        self.mu = max(2, n_samples // 2)
        self.weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights /= self.weights.sum()
        self.mueff = 1.0 / float(np.dot(self.weights, self.weights))
        n, m = self.n, self.mueff
        self.cc = (4.0 + m / n) / (n + 4.0 + 2.0 * m / n)
        self.cs = (m + 2.0) / (n + m + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + m)
        self.cmu = min(1.0 - self.c1, 2.0 * (m - 2.0 + 1.0 / m) / ((n + 2.0) ** 2 + m))
        self.ds = 1.0 + 2.0 * max(0.0, math.sqrt((m - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chi = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))
        self.cov = np.eye(n)
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.generation = 0

    def ask(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        eigvals, basis = np.linalg.eigh(self.cov)
        eigvals = np.maximum(eigvals, 1e-12)
        scales = np.sqrt(eigvals)
        transform = basis * scales
        inv_sqrt = (basis / scales) @ basis.T
        steps = self.rng.standard_normal((self.n_samples, self.n)) @ transform.T
        return self.mean + self.sigma * steps, steps, inv_sqrt

    def tell(self, steps: np.ndarray, inv_sqrt: np.ndarray, losses: np.ndarray) -> None:
        order = np.argsort(np.asarray(losses, dtype=float), kind="stable")
        ranked_w = np.zeros(self.n_samples, dtype=float)
        ranked_w[:self.mu] = self.weights
        step_mean = ranked_w @ steps[order]
        self.mean = np.clip(self.mean + self.sigma * step_mean, 0.0, 1.0)
        self.generation += 1
        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * (inv_sqrt @ step_mean)
        ps_norm = float(np.linalg.norm(self.ps))
        hsig = 1.0 if ps_norm / math.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.generation)) < (1.4 + 2.0 / (self.n + 1.0)) * self.chi else 0.0
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * step_mean
        rank_mu = (steps[order].T * ranked_w) @ steps[order]
        cov_new = (
            (1.0 - self.c1 - self.cmu) * self.cov
            + self.c1 * (np.outer(self.pc, self.pc) + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.cov)
            + self.cmu * rank_mu
        )
        self.cov = 0.5 * (cov_new + cov_new.T)
        self.sigma = float(np.clip(self.sigma * math.exp((self.cs / self.ds) * (ps_norm / self.chi - 1.0)), 0.02, 0.35))


def parse_coord_names() -> dict[str, int]:
    src = (REPO / "src" / "search_space.hpp").read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"pol\.([a-z_\[\]0-9]+) = (?:ri|clip_coord|flag|[A-Z_]+\[ri)\((\d+)", src):
        out[m.group(1)] = int(m.group(2))
    return out


def load_bounds_and_vectors() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b = json.loads(subprocess.run([str(SIM_EXE), "policy_bounds"], capture_output=True, text=True, check=True).stdout)
    lo = np.array(b["lo"], dtype=np.float64)
    hi = np.array(b["hi"], dtype=np.float64)
    is_int = np.array(b["integer"], dtype=np.int64)
    af = np.array([float(t) for t in re.split(r"[\s,]+", (REPO / "results_v11/vectors/all_fixes.vec").read_text().strip()) if t], dtype=np.float64)
    v16_line = [l for l in (REPO / "results_v11/vectors/best_v16b_search_s5_s6.txt").read_text().splitlines() if l.strip()][0]
    v16_vals = [float(t) for t in re.split(r"[\s,]+", v16_line.strip()) if t]
    v16 = af.copy()
    v16[:min(len(v16_vals), len(af))] = v16_vals[:len(af)]
    return lo, hi, is_int, af, v16


def clip_vec(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, is_int: np.ndarray) -> np.ndarray:
    y = np.clip(x, lo, hi)
    mask = is_int != 0
    y[mask] = np.round(y[mask])
    return y


def _eval_chunk(vectors: list[np.ndarray], tasks: list[dict], threads: int = 2) -> list[list[dict]]:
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
                        t_meta = tasks[row["task"]]
                        grid[row["cand"]][row["task"]] = {
                            "map": g["map"],
                            "seed": int(g["seed"]),
                            "civ": g["civ"],
                            "cluster": t_meta.get("cluster", ""),
                            "hard": bool(t_meta.get("hard", False)),
                            "wonder_s": g["wonder"],
                            "completed": g["wonder"] is not None,
                            "completed_1h": g["wonder"] is not None and g["wonder"] <= 3600.0,
                            "age_rank": age_map.get(g["age"], 0),
                            "wonder_progress": float(g.get("wonder_progress", 0.0)),
                            "villagers": int(g["final"]["villagers"]),
                        }
                    except Exception:
                        ok = False
                        break
                if ok and all(grid[c][t] is not None for c in range(len(vectors)) for t in range(len(tasks))):
                    return grid  # type: ignore
            last_err = f"rc={proc.returncode} lines={len(lines)}/{expected} stderr={proc.stderr[:200]}"
            print(f"    [WARN] evalvecs retry (threads={th} failed: {last_err})", flush=True)
        raise RuntimeError(f"evalvecs failed after retries: {last_err}")


def eval_batch(vectors: list[np.ndarray], tasks: list[dict], threads: int = THREADS) -> list[list[dict]]:
    """Run candidate x task batches across up to 4 concurrent 2-thread processes (= 8 cores, avoids MinGW high-thread heap race)."""
    if len(vectors) >= 2:
        max_procs = min(4, len(vectors))
        chunks = []
        chunk_size = math.ceil(len(vectors) / max_procs)
        for i in range(0, len(vectors), chunk_size):
            chunks.append(vectors[i:i + chunk_size])
        out: list[list[dict]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            futs = [ex.submit(_eval_chunk, ch, tasks, 2) for ch in chunks]
            for fut in futs:
                out.extend(fut.result())
        return out
    if len(tasks) >= 6:
        max_procs = min(4, len(tasks) // 2)
        chunk_size = math.ceil(len(tasks) / max_procs)
        tchunks = [tasks[i:i + chunk_size] for i in range(0, len(tasks), chunk_size)]
        row: list[dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(tchunks)) as ex:
            futs = [ex.submit(_eval_chunk, vectors, tc, 2) for tc in tchunks]
            for fut in futs:
                row.extend(fut.result()[0])
        return [row]
    return _eval_chunk(vectors, tasks, 2)


def game_time_loss(g: dict) -> float:
    if g["completed"]:
        return float(g["wonder_s"]) / 60.0
    return 120.0 + 30.0 * (4.0 - float(g["age_rank"]) - 0.5 * float(g["wonder_progress"]))


def aggregate_risk_objective(games: list[dict], mode: str) -> tuple:
    """Return sortable tuple (lower is strictly better) using only completion & Wonder time."""
    losses = [game_time_loss(g) for g in games]
    s_losses = sorted(losses, reverse=True)
    mean_l = float(np.mean(losses))
    worst2_mean = float(np.mean(s_losses[:2]))
    n_comp = sum(1 for g in games if g["completed"])
    if mode == "mean":
        return (mean_l,)
    if mode == "cvar_tail":
        return (0.5 * mean_l + 0.5 * worst2_mean,)
    if mode == "minimax_worst":
        # Lexicographic: maximize completed map count first, then minimize worst-map loss, then mean
        return (-n_comp, s_losses[0], mean_l)
    raise ValueError(mode)


def extract_key_params(vec: np.ndarray, cmap: dict[str, int]) -> dict[str, float]:
    keys = ["feudal_villager_count", "sell_food_for_age_gold", "market_gold_floor", "boar_extra_hunters", "castle_villager_count", "imperial_villager_count"]
    return {k: round(float(vec[cmap[k]]), 3) for k in keys if k in cmap}


def run_cem_variant(method_name: str, risk_mode: str, seed: int, lo: np.ndarray, hi: np.ndarray, is_int: np.ndarray, af: np.ndarray, cmap: dict[str, int], af_train_games: list[dict]) -> dict:
    """Elitist Block CEM (m=6 samples/iter x 4 iters x 6 maps = 144 training games, B=14 coordinates/iter)."""
    rng = np.random.default_rng(seed)
    span = np.maximum(hi - lo, 1e-6)
    u0 = (af - lo) / span
    mu = u0.copy()
    sigma = np.full_like(mu, 0.12)
    u_incumbent = u0.copy()
    inc_key = aggregate_risk_objective(af_train_games, risk_mode)
    m_samples = 6
    m_elite = 2
    n_iters = 4  # 6 x 4 x 6 = 144 full 2-hour training games
    block_size = 14

    t0 = time.perf_counter()
    for _ in range(n_iters):
        block = _sample_coord_block(rng, len(mu), block_size)
        z_cands = []
        for _c in range(m_samples):
            z = u_incumbent.copy()
            z[block] = np.clip(mu[block] + sigma[block] * rng.standard_normal(len(block)), 0.0, 1.0)
            z_cands.append(z)
        vecs = [clip_vec(lo + z * span, lo, hi, is_int) for z in z_cands]
        grid = eval_batch(vecs, TRAIN_TASKS, threads=THREADS)
        cand_keys = [aggregate_risk_objective(grid[i], risk_mode) for i in range(m_samples)]

        pop_u = [u_incumbent] + z_cands
        pop_keys = [inc_key] + cand_keys
        order = sorted(range(len(pop_u)), key=lambda i: pop_keys[i])
        elites = np.array([pop_u[i] for i in order[:m_elite]])
        mu = 0.7 * np.mean(elites, axis=0) + 0.3 * mu
        sigma[block] = np.clip(0.7 * np.std(elites[:, block], axis=0) + 0.3 * sigma[block], 0.02, 0.25)
        if pop_keys[order[0]] < inc_key:
            u_incumbent = pop_u[order[0]].copy()
            inc_key = pop_keys[order[0]]

    final_vec = clip_vec(lo + u_incumbent * span, lo, hi, is_int)
    train_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    eval_games = eval_batch([final_vec], EVAL_TASKS, threads=THREADS)[0]
    eval_wall = time.perf_counter() - t1
    return {
        "method": method_name,
        "risk_mode": risk_mode,
        "seed": seed,
        "train_games": m_samples * n_iters * len(TRAIN_TASKS),
        "train_wall_s": round(train_wall, 2),
        "eval_wall_s": round(eval_wall, 2),
        "l2_shift": round(float(np.linalg.norm((final_vec - af) / span)), 4),
        "key_params": extract_key_params(final_vec, cmap),
        "final_vector": [round(float(x), 6) for x in final_vec],
        "eval_games": eval_games,
    }


def run_cma_es(seed: int, lo: np.ndarray, hi: np.ndarray, is_int: np.ndarray, af: np.ndarray, cmap: dict[str, int], af_train_games: list[dict]) -> dict:
    """Full-covariance CMA-ES on the 104 non-sentinel-cap coordinates with elitist best tracking (8 x 3 x 6 = 144 games)."""
    rng = np.random.default_rng(seed)
    span = np.maximum(hi - lo, 1e-6)
    u0 = (af - lo) / span
    active_idx = np.array([i for i in range(len(af)) if i not in SENTINEL_ZERO_CAPS], dtype=np.int64)
    cma = PureNumpyCMAES(u0[active_idx], sigma=0.06, n_samples=8, rng=rng)
    n_gens = 3  # 8 x 3 x 6 = 144 full 2-hour training games
    best_vec = af.copy()
    best_loss = aggregate_risk_objective(af_train_games, "mean")[0]

    t0 = time.perf_counter()
    for _ in range(n_gens):
        proposals, steps, inv_sqrt = cma.ask()
        vecs = []
        for p in proposals:
            u_full = u0.copy()
            u_full[active_idx] = np.clip(p, 0.0, 1.0)
            vecs.append(clip_vec(lo + u_full * span, lo, hi, is_int))
        grid = eval_batch(vecs, TRAIN_TASKS, threads=THREADS)
        losses = np.array([aggregate_risk_objective(grid[i], "mean")[0] for i in range(len(vecs))], dtype=float)
        winner = int(np.argmin(losses))
        if float(losses[winner]) < best_loss - 1e-9:
            best_loss = float(losses[winner])
            best_vec = vecs[winner].copy()
        cma.tell(steps, inv_sqrt, losses)

    train_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    eval_games = eval_batch([best_vec], EVAL_TASKS, threads=THREADS)[0]
    eval_wall = time.perf_counter() - t1
    return {
        "method": "cma_es_mean",
        "risk_mode": "mean_cma_es",
        "seed": seed,
        "train_games": 8 * n_gens * len(TRAIN_TASKS),
        "train_wall_s": round(train_wall, 2),
        "eval_wall_s": round(eval_wall, 2),
        "l2_shift": round(float(np.linalg.norm((best_vec - af) / span)), 4),
        "key_params": extract_key_params(best_vec, cmap),
        "final_vector": [round(float(x), 6) for x in best_vec],
        "eval_games": eval_games,
    }


def run_spsa(seed: int, lo: np.ndarray, hi: np.ndarray, is_int: np.ndarray, af: np.ndarray, cmap: dict[str, int], af_train_games: list[dict]) -> dict:
    """Block SPSA (11 pairs + final validation + cached baseline = 144 games, B=16, c0=0.06, +/-0.03 clip)."""
    rng = np.random.default_rng(seed)
    span = np.maximum(hi - lo, 1e-6)
    u = (af - lo) / span
    best_vec = af.copy()
    best_loss = aggregate_risk_objective(af_train_games, "mean")[0]
    n_pairs = 11  # 11 x 2 x 6 = 132 + 6 final check + 6 cached baseline = 144 training games
    block_size = 16
    c0, lr0 = 0.06, 0.05

    t0 = time.perf_counter()
    for k in range(n_pairs):
        block = _sample_coord_block(rng, len(u), block_size)
        ck = c0 / ((k + 1) ** 0.101)
        ak = lr0 / ((k + 1 + 4.0) ** 0.602)
        delta = np.zeros(len(u), dtype=np.float64)
        delta[block] = rng.choice([-1.0, 1.0], size=len(block))
        vp = clip_vec(lo + np.clip(u + ck * delta, 0.0, 1.0) * span, lo, hi, is_int)
        vm = clip_vec(lo + np.clip(u - ck * delta, 0.0, 1.0) * span, lo, hi, is_int)
        grid = eval_batch([vp, vm], TRAIN_TASKS, threads=THREADS)
        lp = aggregate_risk_objective(grid[0], "mean")[0]
        lm = aggregate_risk_objective(grid[1], "mean")[0]
        if lp < best_loss - 1e-9:
            best_loss, best_vec = lp, vp.copy()
        if lm < best_loss - 1e-9:
            best_loss, best_vec = lm, vm.copy()
        diff = np.clip((lp - lm) / 30.0, -2.0, 2.0)
        step = np.zeros(len(u), dtype=np.float64)
        step[block] = np.clip(ak * (diff / (2.0 * ck)) * delta[block], -0.03, 0.03)
        u = np.clip(u - step, 0.0, 1.0)

    final_u_vec = clip_vec(lo + u * span, lo, hi, is_int)
    fin_games = eval_batch([final_u_vec], TRAIN_TASKS, threads=THREADS)[0]
    fin_loss = aggregate_risk_objective(fin_games, "mean")[0]
    if fin_loss < best_loss - 1e-9:
        best_loss, best_vec = fin_loss, final_u_vec.copy()

    train_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    eval_games = eval_batch([best_vec], EVAL_TASKS, threads=THREADS)[0]
    eval_wall = time.perf_counter() - t1
    return {
        "method": "ps_spsa_trust",
        "risk_mode": "mean_spsa",
        "seed": seed,
        "train_games": (n_pairs * 2 + 2) * len(TRAIN_TASKS),
        "train_wall_s": round(train_wall, 2),
        "eval_wall_s": round(eval_wall, 2),
        "l2_shift": round(float(np.linalg.norm((best_vec - af) / span)), 4),
        "key_params": extract_key_params(best_vec, cmap),
        "final_vector": [round(float(x), 6) for x in best_vec],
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
        k1h = sum(1 for g in games if g["completed_1h"])
        hard_games = [g for g in games if g.get("hard")]
        k_hard = sum(1 for g in hard_games if g["completed"])
        cens = [g["wonder_s"] / 60.0 if g["completed"] else 120.0 for g in games]
        w_lo, w_hi = wilson_ci(k, n)
        wh_lo, wh_hi = wilson_ci(k_hard, len(hard_games))
        mean_kp = {}
        for kname in runs[0]["key_params"]:
            mean_kp[kname] = round(float(np.mean([r["key_params"][kname] for r in runs])), 2)
        rows.append({
            "method": method,
            "n_seeds": len(runs),
            "n_eval_games": n,
            "completed_count": k,
            "completion_2h_pct": round(100.0 * k / max(1, n), 1),
            "completion_2h_ci95": [round(w_lo, 1), round(w_hi, 1)],
            "completion_1h_pct": round(100.0 * k1h / max(1, n), 1),
            "hard_map_2h_pct": round(100.0 * k_hard / max(1, len(hard_games)), 1),
            "hard_map_2h_ci95": [round(wh_lo, 1), round(wh_hi, 1)],
            "median_completed_min": round(float(np.median(done)), 2) if done else None,
            "iqr_completed_min": round(float(np.percentile(done, 75) - np.percentile(done, 25)), 2) if done else None,
            "p90_censored_min": round(float(np.percentile(cens, 90)), 2),
            "mean_censored_min": round(float(np.mean(cens)), 2),
            "mean_l2_shift": round(float(np.mean([r["l2_shift"] for r in runs])), 3),
            "mean_key_params": mean_kp,
        })

    rows.sort(key=lambda x: (-x["completion_2h_pct"], x["median_completed_min"] if x["median_completed_min"] is not None else 999.0))
    summary = {"horizon_s": HORIZON_S, "seeds": SEEDS, "n_train_tasks": len(TRAIN_TASKS), "n_eval_tasks": len(EVAL_TASKS), "methods": rows}
    (OUT_DIR / "b4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 3-panel publication figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = FIG_DIR / "b4_risk_pareto_frontier.png"
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.5), dpi=180)

    pretty = {
        "cem_mean_control": "CEM Mean (Control)",
        "cem_cvar_tail": "CEM Tail-Weighted CVaR",
        "cem_minimax_worst": "CEM Minimax Worst-Case",
        "cma_es_mean": "CMA-ES (Full Covariance)",
        "ps_spsa_trust": "Simultaneous Perturbation",
        "ctrl_all_fixes": "Baseline Control: all_fixes",
        "ref_v16b_hill_s5": "Reference: v16b Hill Seed 5",
    }
    colors = {
        "cem_mean_control": "#2980b9",
        "cem_cvar_tail": "#27ae60",
        "cem_minimax_worst": "#16a085",
        "cma_es_mean": "#8e44ad",
        "ps_spsa_trust": "#d35400",
        "ctrl_all_fixes": "#7f8c8d",
        "ref_v16b_hill_s5": "#c0392b",
    }

    # Panel A: Median Completed Wonder Time vs. 2-Hour Completion Rate Pareto Frontier
    ax = axes[0]
    offsets_a = {
        "ref_v16b_hill_s5": (8, -16, "left"),
        "ps_spsa_trust": (0, 12, "center"),
        "cma_es_mean": (-10, -14, "right"),
        "cem_cvar_tail": (-14, 14, "right"),
        "ctrl_all_fixes": (-14, -18, "right"),
        "cem_mean_control": (-14, -4, "right"),
        "cem_minimax_worst": (-14, -22, "right"),
    }
    # Merge identical Pareto coordinates cleanly for display while showing both dots
    for r in rows:
        mx = r["median_completed_min"] or 120.0
        cy = r["completion_2h_pct"]
        c = colors.get(r["method"], "#34495e")
        # Tiny jitter ONLY on identical (cem_mean_control, cem_minimax_worst) markers so both dots remain visible
        jx = -0.06 if r["method"] == "cem_mean_control" else (0.06 if r["method"] == "cem_minimax_worst" else 0.0)
        ax.scatter(mx + jx, cy, s=115, color=c, edgecolors="black", linewidths=0.8, zorder=4)
        dx, dy, ha = offsets_a.get(r["method"], (8, 6, "left"))
        label = pretty.get(r["method"], r["method"])
        if r["method"] == "cem_mean_control":
            label = "CEM Mean & Minimax (tied)"
        elif r["method"] == "cem_minimax_worst":
            continue
        ax.annotate(
            label,
            (mx + jx, cy),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=8.2,
            arrowprops=dict(arrowstyle="-", color="#7f8c8d", lw=0.7, shrinkA=0, shrinkB=5),
        )
    ax.set_xlabel("Median Completed Wonder Time (minutes, lower = faster)")
    ax.set_ylabel("Held-Out 2-Hour Wonder Completion Rate (%, higher = safer)")
    ax.set_title("A. Speed vs. Reliability Pareto Frontier\n(Upper-Left = Faster & Higher Completion)", fontweight="bold", fontsize=9.5)
    ax.set_xlim(50.3, 60.4)
    ax.set_ylim(72.6, 80.3)
    ax.grid(alpha=0.28)

    # Panel B: Overall vs. Hard-Map (Hybrid/Water/Swamp) 2-Hour Completion Rate (%)
    ax2 = axes[1]
    y = np.arange(len(rows))
    ax2.barh(y - 0.18, [r["completion_2h_pct"] for r in rows], height=0.34, color=[colors.get(r["method"], "#34495e") for r in rows], alpha=0.90, label="All 24 Unseen Maps")
    ax2.barh(y + 0.18, [r["hard_map_2h_pct"] for r in rows], height=0.34, color=[colors.get(r["method"], "#34495e") for r in rows], alpha=0.45, hatch="//", edgecolor="black", linewidth=0.5, label="12 Hard Hybrid/Island Maps")
    for yi, r in enumerate(rows):
        ax2.text(r["completion_2h_pct"] + 1.2, yi - 0.18, f"{r['completion_2h_pct']:.1f}%", va="center", fontsize=8)
        ax2.text(r["hard_map_2h_pct"] + 1.2, yi + 0.18, f"{r['hard_map_2h_pct']:.1f}%", va="center", fontsize=8)
    ax2.set_yticks(y)
    ax2.set_yticklabels([pretty.get(r["method"], r["method"]) for r in rows], fontsize=8.3)
    ax2.set_xlim(0, 114)
    ax2.set_ylim(len(rows) + 0.9, -0.6)
    ax2.set_xlabel("2-Hour Wonder Completion Rate (%)")
    ax2.set_title("B. Overall vs. Hard-Map Resilience\n(Solid: All 24 Maps | Hatched: 12 Hard Maps)", fontweight="bold", fontsize=9.5)
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(axis="x", alpha=0.25)

    # Panel C: Learned Feudal Villager Target & L2 Displacement Across Risk Regimes
    ax3 = axes[2]
    feudals = [r["mean_key_params"].get("feudal_villager_count", 0.0) for r in rows]
    shifts = [r["mean_l2_shift"] for r in rows]
    bars = ax3.barh(y, feudals, color=[colors.get(r["method"], "#34495e") for r in rows], alpha=0.88, height=0.58)
    for yi, (fv, sh) in enumerate(zip(feudals, shifts)):
        ax3.text(fv + 0.5, yi, f"{fv:.1f} villagers (L2 shift {sh:.2f})", va="center", fontsize=8)
    ax3.set_yticks(y)
    ax3.set_yticklabels(["" for _ in rows])
    ax3.set_xlim(0, max(feudals) + 25)
    ax3.set_ylim(len(rows) + 0.9, -0.6)
    ax3.set_xlabel("Learned Mean Feudal Villager Target (with Normalized L2 Shift)")
    ax3.set_title("C. Economic Aggression vs. Trust-Region Shift\n(Feudal Villager Count & Parameter Displacement)", fontweight="bold", fontsize=9.5)
    ax3.grid(axis="x", alpha=0.25)

    fig.suptitle("Task B4: Risk-Sensitive Cross-Entropy Method Study (2-Hour Horizon, 3 Seeds x 24 Unseen Maps)", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'b4_summary.json'} and {fig_path}")
    return summary


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cmap = parse_coord_names()
    lo, hi, is_int, af, v16 = load_bounds_and_vectors()
    span = np.maximum(hi - lo, 1e-6)
    all_runs: list[dict] = []

    def load_or_run(tag: str, fn):
        p = CKPT_DIR / f"{tag}.json"
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            print(f"  [RESUME] {tag}")
            all_runs.append(data)
            return
        t0 = time.perf_counter()
        data = fn()
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        k = sum(1 for g in data["eval_games"] if g["completed"])
        n = len(data["eval_games"])
        done = [g["wonder_s"] / 60.0 for g in data["eval_games"] if g["completed"]]
        med = f"{np.median(done):.1f}m" if done else "NoComp"
        print(f"  [DONE] {tag:28s} ({time.perf_counter()-t0:5.1f}s) -> {k}/{n} ({100*k/n:.1f}%) med={med} L2={data['l2_shift']}")
        all_runs.append(data)

    # Controls
    load_or_run("ctrl_all_fixes", lambda: {
        "method": "ctrl_all_fixes",
        "risk_mode": "control",
        "seed": 0,
        "train_games": 0,
        "train_wall_s": 0.0,
        "eval_wall_s": 0.0,
        "l2_shift": 0.0,
        "key_params": extract_key_params(af, cmap),
        "final_vector": [round(float(x), 6) for x in af],
        "eval_games": eval_batch([af], EVAL_TASKS, threads=THREADS)[0],
    })
    load_or_run("ref_v16b_hill_s5", lambda: {
        "method": "ref_v16b_hill_s5",
        "risk_mode": "reference",
        "seed": 0,
        "train_games": 0,
        "train_wall_s": 0.0,
        "eval_wall_s": 0.0,
        "l2_shift": round(float(np.linalg.norm((v16 - af) / span)), 4),
        "key_params": extract_key_params(v16, cmap),
        "final_vector": [round(float(x), 6) for x in v16],
        "eval_games": eval_batch([v16], EVAL_TASKS, threads=THREADS)[0],
    })

    need_train = any(
        not (CKPT_DIR / f"{m}_s{sd}.json").is_file()
        for m in ("cem_mean_control", "cem_cvar_tail", "cem_minimax_worst", "cma_es_mean", "ps_spsa_trust")
        for sd in SEEDS
    )
    af_train_games: list[dict] = []
    if need_train:
        af_train_games = eval_batch([af], TRAIN_TASKS, threads=THREADS)[0]
        k_tr = sum(1 for g in af_train_games if g["completed"])
        print(f"  [BASELINE TRAIN] all_fixes on 6 TRAIN_TASKS: {k_tr}/{len(af_train_games)} completed, mean_loss={aggregate_risk_objective(af_train_games, 'mean')[0]:.2f}m", flush=True)

    for sd in SEEDS:
        load_or_run(f"cem_mean_control_s{sd}", lambda s=sd: run_cem_variant("cem_mean_control", "mean", s, lo, hi, is_int, af, cmap, af_train_games))
        load_or_run(f"cem_cvar_tail_s{sd}", lambda s=sd: run_cem_variant("cem_cvar_tail", "cvar_tail", s, lo, hi, is_int, af, cmap, af_train_games))
        load_or_run(f"cem_minimax_worst_s{sd}", lambda s=sd: run_cem_variant("cem_minimax_worst", "minimax_worst", s, lo, hi, is_int, af, cmap, af_train_games))
        load_or_run(f"cma_es_mean_s{sd}", lambda s=sd: run_cma_es(s, lo, hi, is_int, af, cmap, af_train_games))
        load_or_run(f"ps_spsa_trust_s{sd}", lambda s=sd: run_spsa(s, lo, hi, is_int, af, cmap, af_train_games))

    jsonl_path = OUT_DIR / "b4_eval_games.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fout:
        for r in all_runs:
            for g in r["eval_games"]:
                fout.write(json.dumps({"method": r["method"], "risk_mode": r["risk_mode"], "train_seed": r["seed"], **g}) + "\n")

    summary = summarize_and_plot(all_runs)
    print("\n=== TASK B4 SUMMARY ===")
    for m in summary["methods"]:
        print(
            f"  {m['method']:20s} | 2h={m['completion_2h_pct']:5.1f}% [{m['completion_2h_ci95'][0]:.1f},{m['completion_2h_ci95'][1]:.1f}] "
            f"| hard={m['hard_map_2h_pct']:5.1f}% | med={str(m['median_completed_min']):>6s}m | p90={m['p90_censored_min']:5.1f}m | L2={m['mean_l2_shift']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
