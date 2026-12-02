#!/usr/bin/env python3
"""Master local orchestrator for all 4 Full-32-Algorithm Suites (100% resumable).

Runs sequentially on 8 cores (no CPU oversubscription):
  1. Suite 1: 30x10x32 Factorial ANOVA (remaining algos after Wave A)
  2. Suite 2: Uniform 32-Algo x 4-Trial HP Sensitivity Sweep (--reward-mode combined)
  3. Suite 3: Bidirectional Solo <-> 1v1 Transfer-of-Learning (matched baseline opp, 1800s cap)
  4. Suite 4: Full 32-Algorithm 2h Solo Tournament (Seed 1=2026001, Seed 2=2026002)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("/Users/hazelwu/Desktop/CS 238/final project/aoe nov 12/aoe2_new8_wt")
CLOUD_DIR = ROOT / "experiments" / "full_32_cloud"
RES_DIR = CLOUD_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
RUNNER = CLOUD_DIR / "run_cloud_32.py"
NEW8_JSONL = ROOT / "experiments" / "factorial_30x10_new8" / "factorial_games_new8.jsonl"
FACT_JSONL = RES_DIR / "factorial_32_games.jsonl"
STATUS_FILE = RES_DIR / "MASTER_STATUS.json"


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sync_new8_into_factorial():
    if not NEW8_JSONL.exists():
        return
    existing = set()
    if FACT_JSONL.exists():
        for line in FACT_JSONL.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                existing.add((r["algo"], r["map"], r["civ"]))
    added = 0
    with FACT_JSONL.open("a") as out:
        for line in NEW8_JSONL.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["algo"], r["map"], r["civ"])
            if k not in existing:
                out.write(line + "\n")
                existing.add(k)
                added += 1
    if added:
        print(f"[{now_str()}] Synced {added} completed Wave-A games into {FACT_JSONL.name}", flush=True)


def run_step(name: str, cmd: list[str], st: dict):
    if st.get(name, {}).get("status") == "done":
        print(f"[{now_str()}] SKIP {name} (already done)", flush=True)
        return
    st[name] = {"status": "running", "started_at": now_str()}
    STATUS_FILE.write_text(json.dumps(st, indent=2) + "\n")
    t0 = time.time()
    print(f"\n[{now_str()}] >>> START {name} <<<", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    dt = round(time.time() - t0, 1)
    st[name] = {"status": "done", "started_at": st[name]["started_at"], "finished_at": now_str(), "wall_s": dt}
    STATUS_FILE.write_text(json.dumps(st, indent=2) + "\n")
    print(f"[{now_str()}] <<< DONE  {name} in {dt}s ({dt/60.0:.1f}m) >>>", flush=True)


def main():
    st = json.loads(STATUS_FILE.read_text()) if STATUS_FILE.exists() else {}
    sync_new8_into_factorial()

    steps = [
        ("suite1_factorial_32", [sys.executable, str(RUNNER), "--suite", "factorial", "--workers", "8", "--out-dir", str(RES_DIR)]),
        ("suite2_hp_sweep_32x4", [sys.executable, str(RUNNER), "--suite", "hp_sweep", "--workers", "8", "--out-dir", str(RES_DIR)]),
        ("suite3_transfer_bidirectional", [sys.executable, str(RUNNER), "--suite", "transfer", "--workers", "8", "--out-dir", str(RES_DIR)]),
        ("suite4_tournament_seed1", [sys.executable, str(RUNNER), "--suite", "tournament", "--seed", "2026001", "--workers", "8", "--out-dir", str(RES_DIR)]),
        ("suite4_tournament_seed2", [sys.executable, str(RUNNER), "--suite", "tournament", "--seed", "2026002", "--workers", "8", "--out-dir", str(RES_DIR)]),
    ]
    for name, cmd in steps:
        run_step(name, cmd, st)
        sync_new8_into_factorial()

    print(f"[{now_str()}] ALL 32-ALGORITHM SUITES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
