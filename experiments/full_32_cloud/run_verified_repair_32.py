#!/usr/bin/env python3
"""Verified Repair & Full-32-Algorithm Expansion Runner.

Fixes every methodological issue uncovered in the audit of our initial 32-algorithm dataset
and GitHub Issues #126, #136, and PR #161 (codex/verified-transfer-runner, 6f3f717):

1. Uses BIN_VERIFIED (6f3f717) for all `duel` / `rl_train` / `evalvecs --players 2` calls,
   preventing the silent `q_tab` / `q_lin` fallback to Prior (which occurred on 8474f03).
2. Purges & replays the 6 affected value-based RL algorithms (`rl_q_tab`, `rl_q_lin`,
   `rl_sarsa_lin`, `rl_mc_lin`, `rl_replay_q`, `rl_lspi`) across all 4 suites.
3. Fixes ignored HP forwarding in `hp_sweep` for `il_bc`, `il_dagger`, `rl_dyna_q`,
   `rl_per_q`, `rl_fqi_trees`, `rl_lspi`, `plan_sampled_successors`, and widens LR on PG.
4. Upgrades `transfer` (Suite 3):
   - Uses TRUE `players=2` optimization for `ps_cma_es__1v1`, `ps_diag_nes__1v1`, `ps_iso_es__1v1`.
   - Adds HP-tuned Bidirectional Solo <-> 1v1 transfer for all 6 `wip` Online Planners
     (`plan_mcts`, `plan_mcts_pw`, `plan_mcts_dpw`, `plan_pomcp`, `plan_despot`, `plan_acmcts`).
   - Adds Solo-trained `solo_to_solo` + `solo_to_1v1` transfer evaluation via BIN_VERIFIED `duel`
     for `il_bc`, `il_dagger`, `rl_dyna_q`, `rl_per_q` (and `solo_counterfactual` for `plan_sampled_successors`).
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path("/Users/hazelwu/Desktop/CS 238/final project/aoe nov 12/aoe2_new8_wt")
BIN_VERIFIED = Path("/Users/hazelwu/Desktop/CS 238/final project/aoe nov 12/aoe2_verified_wt/build-rel/aoe2sim")
BIN_MAIN = ROOT / "build-rel" / "aoe2sim"
BIN_PERQ = Path("/Users/hazelwu/Desktop/CS 238/final project/aoe nov 12/aoe2_perq_wt/build-rel/aoe2sim")
BIN_DYNAQ = Path("/Users/hazelwu/Desktop/CS 238/final project/aoe nov 12/aoe2_dynaq_wt/build-rel/aoe2sim")
CMA_SCRIPT = ROOT / "analysis" / "cma_es.py"
START_VEC = ROOT / "results_v11" / "vectors" / "start.vec"
MAP_CACHE = Path("/tmp/named_map_cache_real.json")

MAPS_30_JSON = ROOT / "experiments" / "factorial_30x10_new8" / "factorial_30_maps.json"
SPLIT0_JSON = ROOT / "experiments" / "factorial_30x10_new8" / "disjoint_seed0_split.json"
RES_DIR = ROOT / "experiments" / "full_32_cloud" / "results"
BACKUP_DIR = RES_DIR / "pre_6f3f717_backup"
REPAIR_WORK = RES_DIR / "repair_work"
REPAIR_WORK.mkdir(parents=True, exist_ok=True)
BACKUP_DIR.mkdir(parents=True, exist_ok=True)

# Import helpers cleanly from run_cloud_32
sys.path.insert(0, str(ROOT / "experiments" / "full_32_cloud"))
import run_cloud_32 as rc  # noqa: E402

rc.BIN_WIP = BIN_VERIFIED

VALUE_6_RL = ["rl_q_tab", "rl_q_lin", "rl_sarsa_lin", "rl_mc_lin", "rl_replay_q", "rl_lspi"]
HP_FIX_ALGOS = [
    "rl_q_tab", "rl_q_lin", "rl_sarsa_lin", "rl_mc_lin", "rl_replay_q", "rl_lspi",
    "rl_fqi_trees", "rl_dyna_q", "rl_per_q", "il_bc", "il_dagger", "plan_sampled_successors",
    "rl_ac_gae", "rl_natural_pg", "rl_reinforce", "rl_trpo",
]
PLAN_6_WIP = ["plan_mcts", "plan_mcts_pw", "plan_mcts_dpw", "plan_pomcp", "plan_despot", "plan_acmcts"]
NEW_4_SOLO = ["il_bc", "il_dagger", "rl_dyna_q", "rl_per_q"]
ES_3_1V1 = ["ps_cma_es", "ps_diag_nes", "ps_iso_es"]

ALL_32 = rc.ALL_32_ALGOS


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def make_1v1_evalvecs_wrapper(out_dir: Path) -> Path:
    """Create a tiny executable shim so cma_es.py optimizes against players=2 via BIN_VERIFIED."""
    sh = out_dir / "evalvecs_1v1_shim.sh"
    sh.write_text(
        f"#!/usr/bin/env bash\n"
        f"exec {repr(str(BIN_VERIFIED))} \"$@\" --players 2 --player-side 1 --opponent-vector {repr(str(START_VEC))}\n"
    )
    sh.chmod(sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return sh


def train_ps_1v1_new3(algo: str, train_tasks: list[tuple[str, int, str]], out_dir: Path, env: dict[str, str], workers: int, seed: int = 7702) -> Path:
    vec_out = out_dir / f"{algo}_1v1_verified.vec"
    init_vec = rc.load_start_vec()
    if algo in ("ps_cma_es", "ps_iso_es"):
        method = "cma_es" if algo == "ps_cma_es" else "isotropic_es"
        shim = make_1v1_evalvecs_wrapper(out_dir)
        sp = out_dir / f"_split_{algo}_1v1.json"
        op = out_dir / f"_out_{algo}_1v1.json"
        train_maps = {m for m, _, _ in train_tasks}
        dummy = next(m for m in ("fortified_clearing#0", "oasis#0", "acropolis#0", "arabia#0") if m not in train_maps)
        sp.write_text(json.dumps({
            "train": [{"map": m, "seed": s, "civ": c} for m, s, c in train_tasks],
            "test": [{"map": dummy, "seed": 9999, "civ": "khmer"}],
        }))
        cmd = [
            sys.executable, str(CMA_SCRIPT),
            "--binary", str(shim), "--split", str(sp), "--start-vector", str(START_VEC),
            "--out", str(op), "--method", method,
            "--population", "8", "--generations", "8", "--sigma", "0.16",
            "--seconds", "3600", "--eval-seconds", "120",
            "--threads", str(workers), "--seed", str(seed),
        ]
        if method == "isotropic_es":
            cmd += ["--learning-rate", "0.2"]
        subprocess.run(cmd, env=env, check=True)
        d = json.loads(op.read_text())
        vec = d.get("selected_vector") or d.get("best_vector") or (d.get("best") or {}).get("vector")
        vec_out.write_text(" ".join(f"{float(x):.6g}" for x in vec[:119]) + "\n")
        return vec_out

    if algo == "ps_diag_nes":
        # Exact Kochenderfer Eq 10.13 Diagonal Gaussian NES (BENCH.md:146-154) using BIN_VERIFIED players=2
        rng = np.random.default_rng(seed)
        mu = rc.to_unit(init_vec)
        log_sig = np.log(np.maximum(0.16, rc.INT_FLOOR))
        best_u = mu.copy()
        best_fit = -1.0
        pop = 8
        ranks = np.arange(pop, dtype=float)
        raw_u = np.maximum(0.0, np.log(pop / 2.0 + 1.0) - np.log(ranks + 1.0))
        weights = raw_u / raw_u.sum() - 1.0 / pop
        for gen in range(8):
            sig = np.exp(log_sig)
            eps_mat = rng.normal(0.0, 1.0, size=(pop, 119))
            cands_u = [np.clip(mu + sig * eps_mat[k], 0.0, 1.0) for k in range(pop)]
            cands_x = [rc.from_unit(u) for u in cands_u]
            res = rc.eval_vectors(BIN_VERIFIED, cands_x, train_tasks, 3600, workers, env, players=2, opp_vec_path=START_VEC, work_dir=out_dir)
            fits = np.array([float(np.mean([g["fitness"] for g in res[k]])) if res[k] else 0.0 for k in range(pop)])
            order = np.argsort(-fits)
            if float(fits[order[0]]) > best_fit:
                best_fit = float(fits[order[0]])
                best_u = cands_u[int(order[0])].copy()
            g_mu = np.zeros(119)
            g_ls = np.zeros(119)
            for rk, ci in enumerate(order):
                z = eps_mat[int(ci)]
                g_mu += weights[rk] * z
                g_ls += weights[rk] * 0.5 * (z * z - 1.0)
            mu = np.clip(mu + 0.2 * sig * g_mu, 0.0, 1.0)
            log_sig = np.clip(log_sig + 0.1 * g_ls, np.log(np.maximum(0.02, rc.INT_FLOOR)), np.log(0.5))
        vec_out.write_text(" ".join(f"{float(x):.6g}" for x in rc.from_unit(best_u)[:119]) + "\n")
        return vec_out

    raise ValueError(algo)


def hp_grid_for(algo: str) -> list[dict]:
    if algo == "il_bc" or algo == "il_dagger":
        return [
            {"lr": 0.005, "episodes": 16},
            {"lr": 0.03, "episodes": 32},
            {"lr": 0.10, "episodes": 48},
            {"lr": 0.25, "episodes": 64},
        ]
    if algo == "rl_dyna_q":
        return [
            {"lr": 0.05, "eps": 0.05, "planning_steps": 1, "episodes": 32},
            {"lr": 0.15, "eps": 0.15, "planning_steps": 5, "episodes": 32},
            {"lr": 0.25, "eps": 0.25, "planning_steps": 10, "episodes": 32},
            {"lr": 0.40, "eps": 0.35, "planning_steps": 20, "episodes": 32},
        ]
    if algo == "rl_per_q":
        return [
            {"lr": 0.01, "eps": 0.10, "priority_alpha": 0.2, "replay_updates": 4, "episodes": 48},
            {"lr": 0.02, "eps": 0.20, "priority_alpha": 0.6, "replay_updates": 8, "episodes": 48},
            {"lr": 0.04, "eps": 0.30, "priority_alpha": 0.8, "replay_updates": 12, "episodes": 48},
            {"lr": 0.08, "eps": 0.40, "priority_alpha": 0.95, "replay_updates": 16, "episodes": 48},
        ]
    if algo in ("rl_fqi_trees", "rl_lspi"):
        return [
            {"episodes": 16, "obs": "v1"},
            {"episodes": 32, "obs": "v1"},
            {"episodes": 48, "obs": "v2"},
            {"episodes": 64, "obs": "v2_priority"},
        ]
    if algo in ("rl_ac_gae", "rl_natural_pg", "rl_reinforce", "rl_trpo"):
        return [
            {"lr": 0.01, "gamma": 0.99, "lam": 0.90, "obs": "v1"},
            {"lr": 0.05, "gamma": 0.99, "lam": 0.95, "obs": "v1"},
            {"lr": 0.20, "gamma": 0.99, "lam": 0.95, "obs": "v2"},
            {"lr": 0.50, "gamma": 0.97, "lam": 0.98, "obs": "v2_priority"},
        ]
    if algo in ("rl_q_tab", "rl_q_lin", "rl_sarsa_lin", "rl_mc_lin", "rl_replay_q"):
        return [
            {"lr": 0.01, "eps": 0.05},
            {"lr": 0.03, "eps": 0.15},
            {"lr": 0.08, "eps": 0.25},
            {"lr": 0.20, "eps": 0.35},
        ]
    if algo == "plan_sampled_successors":
        return [
            {"interval": 120, "samples": 1, "depth": 1},
            {"interval": 180, "samples": 1, "depth": 1},
            {"interval": 300, "samples": 1, "depth": 1},
            {"interval": 600, "samples": 2, "depth": 1},
        ]
    if algo in PLAN_6_WIP:
        return [
            {"sims": 2, "depth": 2, "particles": 2},
            {"sims": 4, "depth": 2, "particles": 4},
            {"sims": 6, "depth": 2, "particles": 6},
            {"sims": 8, "depth": 3, "particles": 8},
        ]
    return [rc.default_hp(algo)]


def run_rl_train_with_hp(
    algo: str,
    hp: dict,
    train_tasks: list[tuple[str, int, str]],
    eval_tasks: list[tuple[str, int, str]],
    work_dir: Path,
    env: dict[str, str],
    workers: int,
    horizon_train: int = 3600,
    horizon_eval: int = 7200,
    players: int = 1,
    opp_vec_path: Path | None = None,
) -> tuple[Path, Path]:
    """Train via rl_train forwarding all HPs cleanly, returning (ckpt_or_json_path, raw_json_path)."""
    if algo == "rl_per_q":
        binary, rl_name = BIN_PERQ, "prioritized_replay_lin"
    elif algo == "rl_dyna_q":
        binary, rl_name = BIN_DYNAQ, "dyna_q"
    elif algo == "il_bc":
        binary, rl_name = BIN_MAIN, "behavioral_cloning"
    elif algo == "il_dagger":
        binary, rl_name = BIN_MAIN, "dagger"
    elif algo == "plan_acmcts":
        binary, rl_name = BIN_VERIFIED, "ac_gae"
    else:
        binary, rl_name = BIN_VERIFIED, algo[3:]

    uid = rc.next_uid()
    tf = work_dir / f"_rep_t_{uid}.json"
    of = work_dir / f"_rep_o_{uid}.json"
    ck = work_dir / f"ckpt_{algo}_{uid}.json"
    tf.write_text(json.dumps({
        "train": [{"map": m, "seed": s, "civ": c} for m, s, c in train_tasks],
        "test": [{"map": m, "seed": s, "civ": c} for m, s, c in eval_tasks],
    }))
    episodes = int(hp.get("episodes", 64 if algo in ("rl_per_q", "rl_dyna_q") else 32))
    cmd = [
        str(binary), "rl_train", "--algo", rl_name,
        "--tasks", str(tf), "--test-key", "test",
        "--episodes", str(episodes), "--workers", str(workers),
        "--reward-mode", "combined", "--out", str(of),
    ]
    if binary == BIN_VERIFIED:
        cmd += ["--horizon", str(horizon_train), "--eval-horizon", str(horizon_eval), "--ckpt-out", str(ck), "--players", str(players), "--player-side", "1"]
        if players >= 2 and opp_vec_path is not None:
            cmd += ["--opponent-vector", str(opp_vec_path)]
    else:
        cmd += ["--horizon", str(horizon_eval)]
    if "obs" in hp:
        cmd += ["--observations", str(hp["obs"])]
    if "lr" in hp:
        cmd += ["--lr", str(hp["lr"])]
    if "eps" in hp:
        cmd += ["--eps", str(hp["eps"])]
    if "gamma" in hp:
        cmd += ["--gamma", str(hp["gamma"])]
    if "lam" in hp and binary == BIN_VERIFIED:
        cmd += ["--gae-lambda", str(hp["lam"])]
    if "planning_steps" in hp and binary == BIN_DYNAQ:
        cmd += ["--planning-steps", str(hp["planning_steps"])]
    if "priority_alpha" in hp and binary == BIN_PERQ:
        cmd += ["--priority-alpha", str(hp["priority_alpha"])]
    if "replay_updates" in hp and binary == BIN_PERQ:
        cmd += ["--replay-updates", str(hp["replay_updates"])]

    subprocess.run(cmd, env=env, check=True)
    tf.unlink(missing_ok=True)
    return (ck if (binary == BIN_VERIFIED and ck.exists()) else of), of


def eval_duel_solo(spec: dict, eval_tasks: list[tuple[str, int, str]], algo: str, cluster_map: dict[str, int], env: dict[str, str], workers: int, seed: int) -> list[dict]:
    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(rc.run_duel, BIN_VERIFIED, mp, sd, cv, 1, spec, env, None, 7200, seed): (mp, cv) for mp, sd, cv in eval_tasks}
        for fut in as_completed(futs):
            mp, cv = futs[fut]
            res = fut.result()
            p1 = res.get("p1", {})
            w = p1.get("wonder")
            recs.append({
                "algo": algo, "map": mp, "cluster_id": cluster_map.get(mp, -1), "civ": cv,
                "wonder": float(w) if (w is not None and float(w) > 0) else None,
                "age": p1.get("age"), "villagers": p1.get("villagers"),
                "failed": bool(res.get("failed") or res.get("timeout")),
                "wall_s": res.get("wall_s", 0.0),
            })
    return recs


def eval_transfer_games(ag_name: str, algo: str, tr_mode: str, sp: dict, eval_tasks: list[tuple[str, int, str]], env: dict[str, str], workers: int, only_solo: bool = False) -> list[dict]:
    opp_spec = {"type": "vec", "path": str(START_VEC)}
    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = []
        for mp, sd, cv in eval_tasks:
            futs.append((mp, cv, "solo_counterfactual", ex.submit(rc.run_duel, BIN_VERIFIED, mp, sd, cv, 1, sp, env, None, 7200, 7701)))
            if not only_solo:
                futs.append((mp, cv, "1v1_p1", ex.submit(rc.run_duel, BIN_VERIFIED, mp, sd, cv, 2, sp, env, opp_spec, 7200, 7702)))
                futs.append((mp, cv, "1v1_p2", ex.submit(rc.run_duel, BIN_VERIFIED, mp, sd, cv, 2, opp_spec, env, sp, 7200, 7703)))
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
            recs.append({
                "agent": ag_name, "algo": algo, "train_mode": tr_mode, "eval_mode": em,
                "map": mp, "civ": cv, "failed": is_fail, "win_score": win_s,
                "wonder_s": None if is_fail else p_me.get("wonder"),
                "opp_wonder_s": None if is_fail else p_op.get("wonder"),
                "wall_s": res.get("wall_s", 0.0),
            })
    return recs


def purge_jsonl(path: Path, keep_fn):
    if not path.exists():
        return 0
    bak = BACKUP_DIR / path.name
    if not bak.exists():
        shutil.copy2(path, bak)
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    kept = [r for r in rows if keep_fn(r)]
    with path.open("w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    return len(rows) - len(kept)


def select_best_planner_hp(algo: str, train_tasks: list[tuple[str, int, str]], players: int, work_dir: Path, env: dict[str, str], workers: int, seed: int) -> dict:
    grid = hp_grid_for(algo)
    opp_spec = {"type": "vec", "path": str(START_VEC)} if players >= 2 else None
    ac_ckpt = None
    if algo == "plan_acmcts":
        ac_ckpt, _ = run_rl_train_with_hp("rl_ac_gae", {"lr": 0.03, "episodes": 16}, train_tasks, [train_tasks[0]], work_dir, env, workers, 3600, 3600, players, START_VEC if players >= 2 else None)

    best_hp, best_key = grid[0], (-1.0, -1e9)
    for ti, hp in enumerate(grid):
        if algo == "plan_acmcts":
            sp = {"type": "acmcts", "path": str(ac_ckpt), "micro": str(START_VEC), "sims": hp["sims"], "depth": hp["depth"], "lookahead": 60, "interval": 60}
        else:
            sp = {"type": "mcts", "variant": rc.VARIANT_MAP[algo], "micro": str(START_VEC), "sims": hp["sims"], "depth": 2 if algo == "plan_despot" else hp["depth"], "lookahead": 60, "interval": 60, "particles": hp["particles"]}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(rc.run_duel, BIN_VERIFIED, mp, sd, cv, players, sp, env, opp_spec, 3600, seed + ti) for mp, sd, cv in train_tasks]
            rs = [f.result() for f in as_completed(futs)]
        clean = [r for r in rs if not (r.get("failed") or r.get("timeout"))]
        if not clean:
            continue
        if players == 1:
            ws = [r["p1"]["wonder"] for r in clean if r.get("p1", {}).get("wonder")]
            rate = len(ws) / len(clean)
            med = float(np.median(ws)) if ws else 9999.0
        else:
            wins = [1.0 if r.get("winner") == 1 else (0.5 if r.get("winner") == 0 else 0.0) for r in clean]
            ws = [r["p1"]["wonder"] for r in clean if r.get("p1", {}).get("wonder")]
            rate = float(np.mean(wins))
            med = float(np.median(ws)) if ws else 9999.0
        key = (rate, -med)
        if key > best_key:
            best_key = key
            best_hp = hp
    if algo == "plan_acmcts":
        return {"type": "acmcts", "path": str(ac_ckpt), "micro": str(START_VEC), "sims": best_hp["sims"], "depth": best_hp["depth"], "lookahead": 60, "interval": 60, "_selected_hp": best_hp}
    return {"type": "mcts", "variant": rc.VARIANT_MAP[algo], "micro": str(START_VEC), "sims": best_hp["sims"], "depth": 2 if algo == "plan_despot" else best_hp["depth"], "lookahead": 60, "interval": 60, "particles": best_hp["particles"], "_selected_hp": best_hp}


def main():
    env = rc.ensure_env()
    workers = 8
    maps30 = json.loads(MAPS_30_JSON.read_text())["maps"]
    cluster_map = {m["map"]: int(m["cluster_id"]) for m in maps30}
    split0 = json.loads(SPLIT0_JSON.read_text())
    train16 = [(t[0], int(t[1]), t[2]) for t in split0["rounds"][0]["train"]]
    eval300 = [(m["map"], 8800, cv) for m in maps30 for cv in rc.ALL_10_CIVS]
    train6 = [(m["map"], 7100 + i, rc.ALL_10_CIVS[i % 10]) for i, m in enumerate(maps30[:6])]
    eval12_hp = [(m["map"], 7200 + i, rc.ALL_10_CIVS[(i + 3) % 10]) for i, m in enumerate(maps30[6:18])]
    eval12_tr = [(m["map"], 7700 + i, rc.ALL_10_CIVS[(i + 5) % 10]) for i, m in enumerate(maps30[18:30])]

    fact_jl = RES_DIR / "factorial_32_games.jsonl"
    hp_jl = RES_DIR / "hp_sweep_32_trials.jsonl"
    tr_jl = RES_DIR / "transfer_32_games.jsonl"
    t1_jl = RES_DIR / "tournament_32_seed2026001.jsonl"
    t2_jl = RES_DIR / "tournament_32_seed2026002.jsonl"

    # 1. Purge stale VALUE_6_RL rows ONCE (tracked via flag file so resumes never wipe repaired data)
    purge_flag = RES_DIR / ".purged_6f3f717.done"
    if not purge_flag.exists():
        print(f"[{now_str()}] Backing up and purging stale rows before verified replay...", flush=True)
        print("  purged factorial:", purge_jsonl(fact_jl, lambda r: r["algo"] not in VALUE_6_RL), flush=True)
        print("  purged hp_sweep :", purge_jsonl(hp_jl, lambda r: r["algo"] not in set(HP_FIX_ALGOS)), flush=True)
        print("  purged transfer :", purge_jsonl(tr_jl, lambda r: (r["algo"] not in VALUE_6_RL) and not (r["algo"] in ES_3_1V1 and r.get("train_mode") == "1v1") and r["algo"] not in PLAN_6_WIP + NEW_4_SOLO + ["plan_sampled_successors"]), flush=True)
        print("  purged t2026001 :", purge_jsonl(t1_jl, lambda r: r["algo"] not in VALUE_6_RL), flush=True)
        print("  purged t2026002 :", purge_jsonl(t2_jl, lambda r: r["algo"] not in VALUE_6_RL), flush=True)
        purge_flag.write_text(now_str() + "\n")

    def _count_algo(jl: Path, algo_key: str) -> int:
        if not jl.exists():
            return 0
        return sum(1 for l in jl.read_text().splitlines() if l.strip() and json.loads(l).get("algo") == algo_key)

    def _done_hp_trials(jl: Path) -> set[tuple[str, int]]:
        if not jl.exists():
            return set()
        return {(r["algo"], int(r["trial_idx"])) for r in (json.loads(l) for l in jl.read_text().splitlines() if l.strip())}

    def _done_agents(jl: Path) -> set[str]:
        if not jl.exists():
            return set()
        counts: dict[str, int] = {}
        for l in jl.read_text().splitlines():
            if l.strip():
                ag = json.loads(l)["agent"]
                counts[ag] = counts.get(ag, 0) + 1
        return {ag for ag, n in counts.items() if n >= 36}

    # 2. Suite 1: Replay VALUE_6_RL with BIN_VERIFIED (1,800 games)
    for algo in VALUE_6_RL:
        if _count_algo(fact_jl, algo) >= 300:
            print(f"[{now_str()}] SKIP verified factorial {algo}", flush=True)
            continue
        t0 = time.time()
        ck, _ = run_rl_train_with_hp(algo, rc.default_hp(algo), train16, [train16[0]], REPAIR_WORK, env, workers, 3600, 3600, 1, None)
        recs = eval_duel_solo({"type": "rl", "path": str(ck)}, eval300, algo, cluster_map, env, workers, 8800)
        with fact_jl.open("a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(f"[{now_str()}] VERIFIED factorial {algo}: {len(recs)} games in {time.time()-t0:.1f}s", flush=True)

    # 3. Suite 2: Verified & expanded HP sweep for HP_FIX_ALGOS (64 trials)
    done_hp = _done_hp_trials(hp_jl)
    for algo in HP_FIX_ALGOS:
        for ti, hp in enumerate(hp_grid_for(algo)):
            if (algo, ti) in done_hp:
                print(f"[{now_str()}] SKIP verified hp_sweep {algo} t{ti}", flush=True)
                continue
            t0 = time.time()
            if algo == "plan_sampled_successors":
                def _ss_one(mp_sd_cv):
                    mp, sd, cv = mp_sd_cv
                    of = REPAIR_WORK / f"_ss_hp_{ti}_{mp}_{cv}_{rc.next_uid()}.json"
                    try:
                        p = subprocess.run([
                            str(BIN_MAIN), "macroeval", "--method", "sampled_successors",
                            "--interval", str(hp["interval"]), "--successor-samples", str(hp["samples"]),
                            "--sample-depth", str(hp["depth"]), "--tasks", f"{mp}@{sd}:{cv}",
                            "--seconds", "7200", "--out", str(of),
                        ], env=env, capture_output=True, text=True, timeout=rc.DUEL_TIMEOUT_S)
                        if p.returncode == 0 and of.exists():
                            g = json.loads(of.read_text())["algos"]["sampled_successors"]["games"][0]
                            w = g.get("wonder")
                            return {"failed": g.get("status") != "played", "wonder": float(w) if (w is not None and float(w) > 0) else None}
                    except Exception:
                        pass
                    return {"failed": True, "wonder": None}
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    recs = list(ex.map(_ss_one, eval12_hp))
            elif algo in ("il_bc", "il_dagger", "rl_dyna_q", "rl_per_q"):
                _, of = run_rl_train_with_hp(algo, hp, train6, eval12_hp, REPAIR_WORK, env, workers, 3600, 7200, 1, None)
                d = json.loads(of.read_text())
                ev = d.get("evaluation") or (d.get("evals") or d.get("checkpoints") or [{}])[-1]
                recs = [{"failed": bool(g.get("failed", False)), "wonder": float(g["wonder"]) if (g.get("wonder") is not None and float(g["wonder"]) > 0) else None} for g in ev.get("games", [])]
            else:
                ck, _ = run_rl_train_with_hp(algo, hp, train6, [train6[0]], REPAIR_WORK, env, workers, 3600, 3600, 1, None)
                recs = eval_duel_solo({"type": "rl", "path": str(ck)}, eval12_hp, algo, cluster_map, env, workers, 4400 + ti)

            clean = [r for r in recs if not r["failed"]]
            ws = [r["wonder"] / 60.0 for r in clean if r["wonder"]]
            rec = {
                "algo": algo, "trial_idx": ti, "hp": hp, "n_eval": len(clean),
                "w2h_rate": round(len(ws) / max(1, len(clean)), 4),
                "med_min": round(float(np.median(ws)), 2) if ws else None,
                "wall_s": round(time.time() - t0, 1), "verified": True,
            }
            with hp_jl.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{now_str()}] VERIFIED hp_sweep {algo} t{ti}: n={len(clean)} w2h={rec['w2h_rate']} med={rec['med_min']}m", flush=True)

    # 4. Suite 3: Repaired VALUE_6_RL + TRUE 1v1 ES_3_1V1 + HP-Tuned PLAN_6_WIP + Solo->1v1 NEW_4_SOLO
    done_ag = _done_agents(tr_jl)
    for algo in VALUE_6_RL:
        for tr_mode, pl in [("solo", 1), ("1v1", 2)]:
            ag = f"{algo}__{tr_mode}"
            if ag in done_ag:
                print(f"[{now_str()}] SKIP transfer {ag}", flush=True)
                continue
            ck, _ = run_rl_train_with_hp(algo, rc.default_hp(algo), train6, [train6[0]], REPAIR_WORK, env, workers, 3600, 3600, pl, START_VEC if pl == 2 else None)
            recs = eval_transfer_games(ag, algo, tr_mode, {"type": "rl", "path": str(ck)}, eval12_tr, env, workers)
            with tr_jl.open("a") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            print(f"[{now_str()}] VERIFIED transfer {ag}: 36 games", flush=True)

    for algo in ES_3_1V1:
        ag = f"{algo}__1v1"
        if ag in done_ag:
            print(f"[{now_str()}] SKIP transfer {ag}", flush=True)
            continue
        vp = train_ps_1v1_new3(algo, train6, REPAIR_WORK, env, workers, seed=7702)
        recs = eval_transfer_games(ag, algo, "1v1", {"type": "vec", "path": str(vp)}, eval12_tr, env, workers)
        with tr_jl.open("a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(f"[{now_str()}] TRUE-1v1 transfer {ag}: 36 games", flush=True)

    for algo in PLAN_6_WIP:
        for tr_mode, pl in [("solo", 1), ("1v1", 2)]:
            ag = f"{algo}__{tr_mode}"
            if ag in done_ag:
                print(f"[{now_str()}] SKIP transfer {ag}", flush=True)
                continue
            sp_full = select_best_planner_hp(algo, train6, pl, REPAIR_WORK, env, workers, seed=7700 + pl)
            sel_hp = sp_full.pop("_selected_hp", {})
            recs = eval_transfer_games(ag, algo, tr_mode, sp_full, eval12_tr, env, workers)
            with tr_jl.open("a") as f:
                for r in recs:
                    r["selected_hp"] = sel_hp
                    f.write(json.dumps(r) + "\n")
            print(f"[{now_str()}] HP-TUNED transfer {ag} (hp={sel_hp}): 36 games", flush=True)

    for algo in NEW_4_SOLO:
        ag = f"{algo}__solo"
        if ag in done_ag:
            print(f"[{now_str()}] SKIP transfer {ag}", flush=True)
            continue
        _, ck = run_rl_train_with_hp(algo, rc.default_hp(algo), train6, [train6[0]], REPAIR_WORK, env, workers, 3600, 3600, 1, None)
        recs = eval_transfer_games(ag, algo, "solo", {"type": "rl", "path": str(ck)}, eval12_tr, env, workers)
        with tr_jl.open("a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(f"[{now_str()}] SOLO->1v1 transfer {ag}: 36 games", flush=True)

    # 5. Suite 4: Replay VALUE_6_RL on Tournaments Seed 1 & Seed 2
    for sd, jl in [(2026001, t1_jl), (2026002, t2_jl)]:
        rng = np.random.default_rng(sd)
        pool = list(maps30)
        rng.shuffle(pool)
        tr_m = [(m["map"], sd + i, rc.ALL_10_CIVS[i % 10]) for i, m in enumerate(pool[:12])]
        ev_m = [(m["map"], sd + 100 + i, rc.ALL_10_CIVS[(i + 2) % 10]) for i, m in enumerate(pool[12:24])] + \
               [(m["map"], sd + 200 + i, rc.ALL_10_CIVS[(i + 4) % 10]) for i, m in enumerate(pool[24:30])]
        for algo in VALUE_6_RL:
            if _count_algo(jl, algo) >= 18:
                print(f"[{now_str()}] SKIP verified tournament {sd} {algo}", flush=True)
                continue
            ck, _ = run_rl_train_with_hp(algo, rc.default_hp(algo), tr_m, [tr_m[0]], REPAIR_WORK, env, workers, 3600, 3600, 1, None)
            recs = eval_duel_solo({"type": "rl", "path": str(ck)}, ev_m, algo, cluster_map, env, workers, sd)
            with jl.open("a") as f:
                for r in recs:
                    r["seed"] = sd
                    f.write(json.dumps(r) + "\n")
            print(f"[{now_str()}] VERIFIED tournament seed={sd} {algo}: {len(recs)} games", flush=True)

    print(f"[{now_str()}] ALL VERIFIED REPAIRS & EXPANSIONS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
