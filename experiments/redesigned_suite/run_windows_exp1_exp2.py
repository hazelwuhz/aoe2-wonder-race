#!/usr/bin/env python3
"""Windows Background Orchestrator for Experiment 1 (8-Algo Factorial Extension -> 30x10x32)
and Experiment 2 (Full 32-Algorithm 2-Hour Solo Tournament, Seeds 1 & 2).

Uses strictly single-threaded C++ processes (--threads 1 / --workers 1) across 6 OS
processes to guarantee zero MinGW GCC 16 multi-thread heap races on Windows, and fast
uncompressed subset map caches under experiments/_caches/.
100% resumable via per-algorithm/per-seed JSON checkpoints.
"""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = Path(r"C:\Users\hongz\.gemini\antigravity\scratch\aoe2-wonder-race-main")
sys.path.insert(0, str(REPO / "experiments"))
import common_splits as cs  # noqa: E402

OUT_EXP1 = REPO / "experiments" / "redesigned_suite" / "exp1_factorial_8new"
OUT_EXP2 = REPO / "experiments" / "redesigned_suite" / "exp2_tournament_32_s1_s2"
FACTORIAL_JSON = REPO / "experiments" / "redesigned_suite" / "factorial_30_maps.json"
CACHE_FACT30 = REPO / "experiments" / "_caches" / "named_map_cache_factorial30.json"

HORIZON_S = 7200.0
MAX_PROCS = 6


def ensure_factorial30_cache(maps_30: list[str]) -> Path:
    if CACHE_FACT30.is_file():
        return CACHE_FACT30
    CACHE_FACT30.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cs.FULL_CACHE_GZ, "rt", encoding="utf-8") as f:
        full_cache = json.load(f)
    p1 = full_cache["1"]
    sub_p1 = {k: p1[k] for k in maps_30 if k in p1}
    missing = [k for k in maps_30 if k not in sub_p1]
    if missing:
        raise RuntimeError(f"Missing maps in real cache: {missing}")
    CACHE_FACT30.write_text(json.dumps({"1": sub_p1}, separators=(",", ":")), encoding="utf-8")
    print(f"[Cache] Wrote {CACHE_FACT30.name} ({len(sub_p1)} maps, {CACHE_FACT30.stat().st_size/1e6:.2f} MB)", flush=True)
    return CACHE_FACT30


def run_evalvecs_300(name: str, slug: str, vec: list[float], tasks_300: list[dict], cache_path: Path, out_dir: Path) -> dict:
    ck = out_dir / f"fact_{slug}.json"
    if ck.is_file():
        return json.loads(ck.read_text(encoding="utf-8"))
    print(f"[Exp 1] Evaluating {name} on 300 factorial games (30 maps x 10 civs)...", flush=True)
    t0 = time.time()
    # Split 300 tasks across 6 single-threaded subprocesses (50 games each)
    chunks = [(list(range(k, len(tasks_300), MAX_PROCS)), [tasks_300[i] for i in range(k, len(tasks_300), MAX_PROCS)]) for k in range(MAX_PROCS)]
    games = [{} for _ in range(len(tasks_300))]
    with ThreadPoolExecutor(max_workers=MAX_PROCS) as ex:
        futs = {
            ex.submit(cs.run_evalvecs_safe, [vec], sub_t, cache_path, HORIZON_S, 1, 1, 3600): idxs
            for idxs, sub_t in chunks
        }
        for fut in as_completed(futs):
            idxs = futs[fut]
            sub_grid = fut.result()
            for j, orig_i in enumerate(idxs):
                games[orig_i] = sub_grid[0][j]
    times = [g.get("wonder") for g in games]
    summ = cs.summarize_times(times, HORIZON_S)
    rec = {"slug": slug, "name": name, "n_games": len(games), "wall_s": round(time.time() - t0, 1), "summary": summ, "games": games}
    ck.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"  done {name:42s} | done={summ['completion_rate_pct']:5.1f}% | med={summ['median_completed_min']}m | wall={rec['wall_s']:.1f}s", flush=True)
    return rec


def run_rl_train_factorial(name: str, slug: str, algo_cli: str, train18: list[dict], tasks_300: list[dict], cache_combined: Path, out_dir: Path) -> dict:
    ck = out_dir / f"fact_{slug}.json"
    if ck.is_file():
        return json.loads(ck.read_text(encoding="utf-8"))
    print(f"[Exp 1] Training (72 eps on train18) & evaluating {name} on 300 factorial games (6 parallel workers)...", flush=True)
    t0 = time.time()
    tasks_file = out_dir / f"tasks_{slug}.json"
    tasks_file.write_text(json.dumps({
        "train": [{"map": t["map"], "seed": t["seed"], "civ": t["civ"]} for t in train18],
        "val_tiny": [{"map": t["map"], "seed": t["seed"], "civ": t["civ"]} for t in train18[:2]],
    }), encoding="utf-8")
    raw_out = out_dir / f"raw_rl_{slug}.json"
    env = os.environ.copy()
    env["AOE_REAL_MAP_CACHE"] = str(cache_combined)
    if not raw_out.is_file():
        proc = subprocess.run([
            str(cs.SIM_EXE), "rl_train",
            "--algo", algo_cli,
            "--episodes", "72",
            "--workers", "1",
            "--horizon", str(int(HORIZON_S)),
            "--reward-mode", "combined",
            "--tasks", str(tasks_file),
            "--test-key", "val_tiny",
            "--out", str(raw_out),
        ], env=env, capture_output=True, text=True, timeout=28800)
        if proc.returncode != 0 or not raw_out.is_file():
            raise RuntimeError(f"rl_train {algo_cli} failed rc={proc.returncode}: {proc.stderr[-300:]}")
    doc = json.loads(raw_out.read_text(encoding="utf-8"))
    ck_params = doc["evals"][-1]["checkpoint_params"]
    import eval_rl_pool  # noqa: E402
    games = eval_rl_pool.eval_checkpoint_parallel(ck_params, tasks_300, cache_combined, n_procs=MAX_PROCS)
    times = [g.get("wonder") for g in games]
    summ = cs.summarize_times(times, HORIZON_S)
    rec = {"slug": slug, "name": name, "n_games": len(games), "wall_s": round(time.time() - t0, 1), "summary": summ, "games": games}
    ck.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"  done {name:42s} | done={summ['completion_rate_pct']:5.1f}% | med={summ['median_completed_min']}m | wall={rec['wall_s']:.1f}s", flush=True)
    return rec


def run_sampled_successors_300(tasks_300: list[dict], cache_path: Path, out_dir: Path) -> dict:
    ck = out_dir / "fact_sampled_successors.json"
    if ck.is_file():
        return json.loads(ck.read_text(encoding="utf-8"))
    print("[Exp 1] Evaluating Sampled-Successor Search (4x2) on 300 factorial games...", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["AOE_REAL_MAP_CACHE"] = str(cache_path)

    def run_chunk(sub_tasks: list[dict]) -> list[dict]:
        with tempfile.TemporaryDirectory(prefix="aoe_ss_") as td:
            op = Path(td) / "out.json"
            proc = subprocess.run([
                str(cs.SIM_EXE), "macroeval",
                "--method", "sampled_successors",
                "--successor-samples", "4",
                "--sample-depth", "2",
                "--tasks", cs.tasks_to_cli(sub_tasks),
                "--seconds", str(int(HORIZON_S)),
                "--threads", "1",
                "--out", str(op),
            ], env=env, capture_output=True, text=True, timeout=57600)
            if proc.returncode != 0 or not op.is_file():
                raise RuntimeError(f"sampled_successors failed rc={proc.returncode}: {proc.stderr[-250:]}")
            return json.loads(op.read_text(encoding="utf-8"))["algos"]["sampled_successors"]["games"]

    chunks = [(list(range(k, len(tasks_300), MAX_PROCS)), [tasks_300[i] for i in range(k, len(tasks_300), MAX_PROCS)]) for k in range(MAX_PROCS)]
    games = [{} for _ in range(len(tasks_300))]
    with ThreadPoolExecutor(max_workers=MAX_PROCS) as ex:
        futs = {ex.submit(run_chunk, sub_t): idxs for idxs, sub_t in chunks}
        for fut in as_completed(futs):
            idxs = futs[fut]
            sub_g = fut.result()
            for j, orig_i in enumerate(idxs):
                games[orig_i] = sub_g[j]
    times = [g.get("wonder") for g in games]
    summ = cs.summarize_times(times, HORIZON_S)
    rec = {"slug": "sampled_successors", "name": "Sampled-Successor Search (4x2)", "n_games": len(games), "wall_s": round(time.time() - t0, 1), "summary": summ, "games": games}
    ck.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"  done Sampled-Successor Search (4x2)        | done={summ['completion_rate_pct']:5.1f}% | med={summ['median_completed_min']}m | wall={rec['wall_s']:.1f}s", flush=True)
    return rec


def run_experiment_1(splits: dict) -> dict:
    OUT_EXP1.mkdir(parents=True, exist_ok=True)
    fact_meta = json.loads(FACTORIAL_JSON.read_text(encoding="utf-8"))
    maps_30 = [m["map"] for m in fact_meta["maps"]]
    cache30 = ensure_factorial30_cache(maps_30)

    # Combined cache for train18 + factorial30 (for RL/imitation training + 300-game eval)
    cache_comb = REPO / "experiments" / "_caches" / "named_map_cache_train18_fact30.json"
    if not cache_comb.is_file():
        c1 = json.loads(Path(splits["caches"]["train18"]).read_text(encoding="utf-8"))["1"]
        c2 = json.loads(cache30.read_text(encoding="utf-8"))["1"]
        merged = dict(c1)
        merged.update(c2)
        cache_comb.write_text(json.dumps({"1": merged}, separators=(",", ":")), encoding="utf-8")

    tasks_300 = []
    for m_obj in fact_meta["maps"]:
        for civ in cs.CIVS_10:
            tasks_300.append({"map": m_obj["map"], "seed": 0, "civ": civ, "cluster": int(m_obj["cluster_id"])})
    assert len(tasks_300) == 300

    # Load trained CMA-ES vector from B4; train Rank-Shaped ES & Isotropic ES quickly via Stage 5 helper if not present
    b4_cma = json.loads((REPO / "experiments/task_b4_risk_sensitive_cem/checkpoints/cma_es_mean_s201.json").read_text(encoding="utf-8"))["final_vector"]
    sys.path.insert(0, str(REPO / "experiments" / "stage5_leaderboard_parameter_search"))
    import run_stage5_parameter_search as s5  # noqa: E402
    bounds = cs.load_policy_bounds()
    _, af_vec = cs.load_start_and_all_fixes()
    space = s5.SpaceHelper(bounds, af_vec)
    base18_p = OUT_EXP1 / "baseline_train18.json"
    if base18_p.is_file():
        b18_games = json.loads(base18_p.read_text(encoding="utf-8"))
    else:
        b18_games = cs.eval_vectors_parallel([af_vec], splits["train18"], splits["caches"]["train18"], HORIZON_S, MAX_PROCS, 1)[0]
        base18_p.write_text(json.dumps(b18_games), encoding="utf-8")
    b18_by_map = {t["map"]: g for t, g in zip(splits["train18"], b18_games)}

    rec_nes = s5.train_one_algorithm_seed("rank_shaped_es", "Rank-Shaped Evolution Strategies", 0, space, splits["train18"], b18_by_map, splits["caches"]["train18"])
    rec_iso = s5.train_one_algorithm_seed("isotropic_es", "Isotropic Evolution Strategies", 0, space, splits["train18"], b18_by_map, splits["caches"]["train18"])

    results = []
    results.append(run_evalvecs_300("Full-Covariance CMA-ES", "cma_es", b4_cma, tasks_300, cache30, OUT_EXP1))
    results.append(run_evalvecs_300("Rank-Shaped Evolution Strategies", "rank_shaped_es", rec_nes["final_vector"], tasks_300, cache30, OUT_EXP1))
    results.append(run_evalvecs_300("Isotropic Evolution Strategies", "isotropic_es", rec_iso["final_vector"], tasks_300, cache30, OUT_EXP1))

    # Run remaining RL jobs sequentially (each trains in ~5m on 1 core and evaluates 300 games across 6 parallel processes)
    sys.path.insert(0, str(REPO / "experiments" / "redesigned_suite"))
    rl_jobs = [
        ("Behavioral Cloning", "behavioral_cloning", "behavioral_cloning"),
        ("Dataset Aggregation (DAgger)", "dagger", "dagger"),
        ("Linear Q-Learning (Combined)", "q_lin_combined", "q_lin"),
        ("Tabular Q-Learning (Combined)", "q_tab_combined", "q_tab"),
    ]
    for nm, sl, cli in rl_jobs:
        results.append(run_rl_train_factorial(nm, sl, cli, splits["train18"], tasks_300, cache_comb, OUT_EXP1))

    results.append(run_sampled_successors_300(tasks_300, cache30, OUT_EXP1))

    summary = {
        "experiment": "Exp 1: 8-Algorithm Factorial Extension on factorial_30_maps.json x 10 Civilizations",
        "n_maps": 30,
        "n_civs": 10,
        "n_games_per_algorithm": 300,
        "horizon_s": HORIZON_S,
        "algorithms": [{k: v for k, v in r.items() if k != "games"} for r in results],
    }
    (OUT_EXP1 / "exp1_factorial_8new_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Exp 1 COMPLETE] Saved {OUT_EXP1 / 'exp1_factorial_8new_summary.json'}", flush=True)
    return summary


def main() -> int:
    splits = cs.ensure_canonical_splits_and_caches()
    print("=== STARTING EXPERIMENT 1 (8-Algorithm Factorial Extension -> Complete 30x10x32) ===", flush=True)
    run_experiment_1(splits)

    print("\n=== STARTING EXPERIMENT 2 (Full 14 Parameter-Space Search x 5 Seeds -> 120 Unseen Maps) ===", flush=True)
    proc = subprocess.run(
        [sys.executable, "-u", str(REPO / "experiments" / "stage5_leaderboard_parameter_search" / "run_stage5_parameter_search.py")],
        cwd=str(REPO),
    )
    if proc.returncode != 0:
        print(f"WARNING: Stage 5 exited with code {proc.returncode}", flush=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
