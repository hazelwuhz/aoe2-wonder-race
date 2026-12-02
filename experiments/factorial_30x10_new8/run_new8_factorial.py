#!/usr/bin/env python3
"""30-Map x 10-Civ x 8-New-Algorithm Factorial Benchmark (2,400 held-out 2h games).

Evaluates the 8 newly merged algorithms on `main` (+ batch PRs #152/#154) on the exact
same `factorial_30_maps.json` x 10 civilizations x seed 8800 x 7200s horizon protocol
as Suite 1 (`suite1_factorial_30x10x24`), producing a 1:1 mergeable JSONL dataset
(`factorial_games_new8.jsonl`) for the full 30 x 10 x 32 factorial table.

Waves:
  --wave A : il_bc, il_dagger, rl_dyna_q, rl_per_q (4 algos, 1,200 held-out games)
  --wave B : ps_diag_nes, ps_cma_es, ps_iso_es     (3 algos,   900 held-out games)
  --wave C : plan_sampled_successors               (1 algo,    300 held-out games)
  --wave all : runs A, B, C sequentially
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

ROOT = Path("/Users/hazelwu/Desktop/CS 238/final project/aoe nov 12/aoe2_new8_wt")
EXP_DIR = ROOT / "experiments" / "factorial_30x10_new8"
RAW_DIR = EXP_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

BIN_MAIN = ROOT / "build-rel" / "aoe2sim"
BIN_PERQ = Path("/Users/hazelwu/Desktop/CS 238/final project/aoe nov 12/aoe2_perq_wt/build-rel/aoe2sim")
BIN_DYNAQ = Path("/Users/hazelwu/Desktop/CS 238/final project/aoe nov 12/aoe2_dynaq_wt/build-rel/aoe2sim")
CMA_SCRIPT = ROOT / "analysis" / "cma_es.py"
START_VEC = ROOT / "results_v11" / "vectors" / "start.vec"

MAP_CACHE = Path("/tmp/named_map_cache_real.json")
MAP_CACHE_GZ = ROOT / "results_v11" / "scenario_cache" / "named_map_cache_real.json.gz"

TASKS_JSON = EXP_DIR / "tasks_new8_factorial.json"
MAPS_JSON = EXP_DIR / "factorial_30_maps.json"
OUT_JSONL = EXP_DIR / "factorial_games_new8.jsonl"
SUMMARY_JSON = EXP_DIR / "FACTORIAL_NEW8_SUMMARY.json"

ALL_10_CIVS = ["aztecs", "britons", "celts", "chinese", "franks", "generic", "goths", "huns", "khmer", "mongols"]


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_cache() -> dict[str, str]:
    if not MAP_CACHE.exists():
        import gzip
        import shutil
        with gzip.open(MAP_CACHE_GZ, "rb") as src, MAP_CACHE.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    env = os.environ.copy()
    env["AOE_REAL_MAP_CACHE"] = str(MAP_CACHE)
    return env


def load_cluster_lookup() -> dict[str, int]:
    maps = json.loads(MAPS_JSON.read_text())["maps"]
    return {m["map"]: int(m["cluster_id"]) for m in maps}


def load_existing_jsonl() -> dict[tuple[str, str, str], dict]:
    done: dict[tuple[str, str, str], dict] = {}
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["algo"], r["map"], r["civ"])] = r
    return done


def append_records(records: list[dict]):
    done = load_existing_jsonl()
    new_recs = [r for r in records if (r["algo"], r["map"], r["civ"]) not in done]
    if not new_recs:
        return
    with OUT_JSONL.open("a") as f:
        for r in new_recs:
            f.write(json.dumps(r) + "\n")


def run_cmd(cmd: list[str], env: dict[str, str], label: str) -> float:
    print(f"[{now_str()}] START {label}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, cwd=str(ROOT), capture_output=False)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode} after {dt:.1f}s")
    print(f"[{now_str()}] DONE  {label} in {dt:.1f}s ({dt/60.0:.2f} min)", flush=True)
    return dt


def ingest_rl_train_json(algo_key: str, raw_path: Path, cluster_map: dict[str, int]):
    d = json.loads(raw_path.read_text())
    # rl_train outputs final evaluation under "evaluation" or last element of "eval_history" / "checkpoints"
    ev = d.get("evaluation")
    if ev is None:
        for k in ("evals", "eval_history", "checkpoints"):
            if k in d and isinstance(d[k], list) and d[k]:
                ev = d[k][-1]
                break
    if ev is None or "games" not in ev:
        raise RuntimeError(f"Could not find final evaluation games in {raw_path}; keys={list(d.keys())}")

    games = ev["games"]
    recs = []
    for g in games:
        mp = g["map"]
        cv = g["civ"]
        w = g.get("wonder")
        recs.append({
            "algo": algo_key,
            "map": mp,
            "cluster_id": cluster_map.get(mp, -1),
            "civ": cv,
            "wonder": float(w) if (w is not None and float(w) > 0) else None,
            "age": g.get("age"),
            "villagers": g.get("villagers"),
            "failed": bool(g.get("failed", False)),
            "wall_s": float(g.get("wall_s", 0.0)),
        })
    append_records(recs)
    print(f"[{now_str()}] Ingested {len(recs)} games for {algo_key} from {raw_path.name}", flush=True)


def run_wave_a(workers: int, env: dict[str, str], cluster_map: dict[str, int]):
    specs = [
        (
            "il_bc",
            BIN_MAIN,
            [
                "rl_train", "--algo", "behavioral_cloning",
                "--tasks", str(TASKS_JSON), "--test-key", "test",
                "--episodes", "32", "--workers", str(workers),
                "--horizon", "7200", "--out", str(RAW_DIR / "il_bc.json"),
            ],
            RAW_DIR / "il_bc.json",
        ),
        (
            "il_dagger",
            BIN_MAIN,
            [
                "rl_train", "--algo", "dagger",
                "--tasks", str(TASKS_JSON), "--test-key", "test",
                "--episodes", "32", "--workers", str(workers),
                "--horizon", "7200", "--out", str(RAW_DIR / "il_dagger.json"),
            ],
            RAW_DIR / "il_dagger.json",
        ),
        (
            "rl_dyna_q",
            BIN_DYNAQ,
            [
                "rl_train", "--algo", "dyna_q",
                "--tasks", str(TASKS_JSON), "--test-key", "test",
                "--episodes", "64", "--workers", str(workers),
                "--reward-mode", "combined", "--horizon", "7200",
                "--out", str(RAW_DIR / "rl_dyna_q.json"),
            ],
            RAW_DIR / "rl_dyna_q.json",
        ),
        (
            "rl_per_q",
            BIN_PERQ,
            [
                "rl_train", "--algo", "prioritized_replay_lin",
                "--tasks", str(TASKS_JSON), "--test-key", "test",
                "--episodes", "64", "--workers", str(workers),
                "--reward-mode", "combined", "--horizon", "7200",
                "--out", str(RAW_DIR / "rl_per_q.json"),
            ],
            RAW_DIR / "rl_per_q.json",
        ),
    ]
    for algo_key, binary, args, raw_path in specs:
        if not raw_path.exists():
            run_cmd([str(binary)] + args, env, algo_key)
        else:
            print(f"[{now_str()}] SKIP {algo_key} (raw output exists: {raw_path.name})", flush=True)
        ingest_rl_train_json(algo_key, raw_path, cluster_map)
        write_summary()


def ingest_evalvecs_jsonl(algo_key: str, eval_jsonl: Path, cluster_map: dict[str, int]):
    recs = []
    for line in eval_jsonl.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        g = row.get("game", row)
        mp = g["map"]
        cv = g["civ"]
        w = g.get("wonder")
        final = g.get("final") or {}
        recs.append({
            "algo": algo_key,
            "map": mp,
            "cluster_id": cluster_map.get(mp, -1),
            "civ": cv,
            "wonder": float(w) if (w is not None and float(w) > 0) else None,
            "age": g.get("age"),
            "villagers": final.get("villagers"),
            "failed": g.get("status") != "played",
            "wall_s": float(g.get("wall", 0.0)),
        })
    append_records(recs)
    print(f"[{now_str()}] Ingested {len(recs)} games for {algo_key} from {eval_jsonl.name}", flush=True)


def run_wave_b(workers: int, env: dict[str, str], cluster_map: dict[str, int]):
    tasks_data = json.loads(TASKS_JSON.read_text())
    train_spec = ",".join(f"{t['map']}@{t['seed']}:{t['civ']}" for t in tasks_data["train"])
    test_spec = ",".join(f"{t['map']}@{t['seed']}:{t['civ']}" for t in tasks_data["test"])

    # 1. Diagonal NES (aoe2sim transfer --method es) -> then evalvecs on all 300 2h tasks
    nes_train_json = RAW_DIR / "ps_diag_nes_train.json"
    nes_vec_path = RAW_DIR / "ps_diag_nes.vec"
    nes_eval_jsonl = RAW_DIR / "ps_diag_nes_eval.jsonl"
    if not nes_train_json.exists():
        # Use 1 quick dummy test task during transfer so we can run full 300-task 2h eval cleanly via evalvecs
        dummy_test = f"{tasks_data['test'][0]['map']}@{tasks_data['test'][0]['seed']}:{tasks_data['test'][0]['civ']}"
        run_cmd([
            str(BIN_MAIN), "transfer", "--method", "es",
            "--init", str(START_VEC),
            "--train", train_spec,
            "--test", dummy_test,
            "--coords", "all",
            "--step", "0.08",
            "--budget", "64",
            "--seconds", "3600",
            "--threads", str(workers),
            "--rng", "2026",
            "--out", str(nes_train_json),
        ], env, "ps_diag_nes_train")
    if not nes_vec_path.exists():
        d = json.loads(nes_train_json.read_text())
        vec = d.get("best_vector") or d.get("selected_vector") or d.get("vector")
        if vec is None:
            raise RuntimeError(f"Could not find best vector in {nes_train_json}; keys={list(d.keys())}")
        nes_vec_path.write_text(" ".join(f"{float(x):.6g}" for x in vec) + "\n")
    if not nes_eval_jsonl.exists():
        run_cmd([
            str(BIN_MAIN), "evalvecs",
            "--vectors", str(nes_vec_path),
            "--tasks", test_spec,
            "--seconds", "7200",
            "--reach", "fixed",
            "--threads", str(workers),
            "--out", str(nes_eval_jsonl),
        ], env, "ps_diag_nes_eval300")
    ingest_evalvecs_jsonl("ps_diag_nes", nes_eval_jsonl, cluster_map)
    write_summary()

    # 2 & 3. CMA-ES and Isotropic ES via analysis/cma_es.py
    for algo_key, method in [("ps_cma_es", "cma_es"), ("ps_iso_es", "isotropic_es")]:
        raw_json = RAW_DIR / f"{algo_key}.json"
        if not raw_json.exists():
            run_cmd([
                sys.executable, str(CMA_SCRIPT),
                "--binary", str(BIN_MAIN),
                "--split", str(TASKS_JSON),
                "--start-vector", str(START_VEC),
                "--out", str(raw_json),
                "--method", method,
                "--population", "8",
                "--generations", "8",
                "--sigma", "0.16",
                "--seconds", "3600",
                "--eval-seconds", "7200",
                "--threads", str(workers),
                "--seed", "2026",
            ], env, algo_key)
        else:
            print(f"[{now_str()}] SKIP {algo_key} (raw output exists: {raw_json.name})", flush=True)
        # Ingest selected vector's 300 test games from cma_es.py output
        d = json.loads(raw_json.read_text())
        # cma_es.py writes test games under d["test"]["selected"]["games"] or similar
        sel = None
        if isinstance(d.get("test"), dict):
            for k in ("selected", "best", "final"):
                if isinstance(d["test"].get(k), dict) and "games" in d["test"][k]:
                    sel = d["test"][k]["games"]
                    break
        if sel is None and isinstance(d.get("test_games"), list):
            sel = d["test_games"]
        if sel is None:
            # Fallback: extract best vector and run evalvecs cleanly
            vec = d.get("selected_vector") or d.get("best_vector") or (d.get("best") or {}).get("vector")
            if vec is None:
                raise RuntimeError(f"Could not find test games or best vector in {raw_json}; keys={list(d.keys())}")
            vp = RAW_DIR / f"{algo_key}.vec"
            vp.write_text(" ".join(f"{float(x):.6g}" for x in vec) + "\n")
            ej = RAW_DIR / f"{algo_key}_eval.jsonl"
            if not ej.exists():
                run_cmd([
                    str(BIN_MAIN), "evalvecs",
                    "--vectors", str(vp), "--tasks", test_spec,
                    "--seconds", "7200", "--reach", "fixed",
                    "--threads", str(workers), "--out", str(ej),
                ], env, f"{algo_key}_eval300")
            ingest_evalvecs_jsonl(algo_key, ej, cluster_map)
        else:
            recs = []
            for row in sel:
                g = row.get("game", row)
                mp = g["map"]
                cv = g["civ"]
                w = g.get("wonder")
                final = g.get("final") or {}
                recs.append({
                    "algo": algo_key,
                    "map": mp,
                    "cluster_id": cluster_map.get(mp, -1),
                    "civ": cv,
                    "wonder": float(w) if (w is not None and float(w) > 0) else None,
                    "age": g.get("age"),
                    "villagers": final.get("villagers"),
                    "failed": g.get("status") != "played",
                    "wall_s": float(g.get("wall", 0.0)),
                })
            append_records(recs)
            print(f"[{now_str()}] Ingested {len(recs)} games for {algo_key} from {raw_json.name}", flush=True)
        write_summary()


def run_wave_c(workers: int, env: dict[str, str], cluster_map: dict[str, int]):
    algo_key = "plan_sampled_successors"
    tasks_data = json.loads(TASKS_JSON.read_text())["test"]
    done = load_existing_jsonl()
    todo = [t for t in tasks_data if (algo_key, t["map"], t["civ"]) not in done]
    print(f"[{now_str()}] START {algo_key}: {len(tasks_data) - len(todo)}/{len(tasks_data)} done, {len(todo)} todo on {workers} workers", flush=True)
    if not todo:
        write_summary()
        return

    tmp_dir = RAW_DIR / "plan_sampled_successors_cells"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def _run_one(idx_task):
        idx, t = idx_task
        mp, seed, cv = t["map"], int(t["seed"]), t["civ"]
        out_p = tmp_dir / f"cell_{idx:03d}.json"
        t0 = time.time()
        try:
            proc = subprocess.run([
                str(BIN_MAIN), "macroeval",
                "--method", "sampled_successors",
                "--successor-samples", "1",
                "--sample-depth", "1",
                "--tasks", f"{mp}@{seed}:{cv}",
                "--seconds", "7200",
                "--out", str(out_p),
            ], env=env, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
            wall = time.time() - t0
            if proc.returncode != 0 or not out_p.exists():
                return {
                    "algo": algo_key, "map": mp, "cluster_id": cluster_map.get(mp, -1), "civ": cv,
                    "wonder": None, "age": None, "villagers": None, "failed": True, "wall_s": wall,
                }
            d = json.loads(out_p.read_text())
            g = d["algos"]["sampled_successors"]["games"][0]
            w = g.get("wonder")
            final = g.get("final") or {}
            return {
                "algo": algo_key, "map": mp, "cluster_id": cluster_map.get(mp, -1), "civ": cv,
                "wonder": float(w) if (w is not None and float(w) > 0) else None,
                "age": g.get("age"), "villagers": final.get("villagers"),
                "failed": g.get("status") != "played", "wall_s": wall,
            }
        except Exception:
            return {
                "algo": algo_key, "map": mp, "cluster_id": cluster_map.get(mp, -1), "civ": cv,
                "wonder": None, "age": None, "villagers": None, "failed": True, "wall_s": time.time() - t0,
            }

    t_start = time.time()
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, (i, t)) for i, t in enumerate(todo)]
        for fut in as_completed(futs):
            rec = fut.result()
            with OUT_JSONL.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            completed += 1
            if completed % 15 == 0 or completed == len(todo):
                elapsed = time.time() - t_start
                rate = completed / max(elapsed, 1e-6)
                rem_min = (len(todo) - completed) / max(rate, 1e-6) / 60.0
                print(f"[{now_str()}] {algo_key}: {completed}/{len(todo)} new done ({elapsed/60.0:.1f}m elapsed, ~{rem_min:.1f}m remaining)", flush=True)
                write_summary()
    write_summary()


def write_summary():
    done = load_existing_jsonl()
    all_r = list(done.values())
    algos = sorted({r["algo"] for r in all_r})
    by_algo = {}
    for a in algos:
        sub = [r for r in all_r if r["algo"] == a]
        clean = [r for r in sub if not r.get("failed")]
        ws = [r["wonder"] / 60.0 for r in clean if r.get("wonder") and r["wonder"] > 0]
        by_algo[a] = {
            "n_total": len(sub),
            "n_failed": len(sub) - len(clean),
            "w2h_rate": round(len(ws) / max(1, len(clean)), 4),
            "med_min": round(float(np.median(ws)), 2) if ws else None,
            "std_min": round(float(np.std(ws)), 2) if ws else None,
            "mean_wall_s": round(float(np.mean([r.get("wall_s", 0.0) for r in sub])), 2) if sub else None,
        }
    by_civ = {}
    for c in ALL_10_CIVS:
        sub = [r for r in all_r if r["civ"] == c and not r.get("failed")]
        ws = [r["wonder"] / 60.0 for r in sub if r.get("wonder") and r["wonder"] > 0]
        by_civ[c] = {
            "n": len(sub),
            "w2h_rate": round(len(ws) / max(1, len(sub)), 4),
            "med_min": round(float(np.median(ws)), 2) if ws else None,
        }
    SUMMARY_JSON.write_text(json.dumps({
        "updated_at": now_str(),
        "n_total_games": len(all_r),
        "target_total_games": 2400,
        "by_algo": by_algo,
        "by_civ": by_civ,
    }, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", choices=["A", "B", "C", "all"], default="all")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    env = ensure_cache()
    cluster_map = load_cluster_lookup()

    if args.wave in ("A", "all"):
        run_wave_a(args.workers, env, cluster_map)
    if args.wave in ("B", "all"):
        run_wave_b(args.workers, env, cluster_map)
    if args.wave in ("C", "all"):
        run_wave_c(args.workers, env, cluster_map)

    write_summary()
    print(f"[{now_str()}] ALL REQUESTED WAVES COMPLETE. Summary written to {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    main()
