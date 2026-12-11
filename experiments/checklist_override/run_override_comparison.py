#!/usr/bin/env python3
"""Checklist-override comparison (issue #136): each method with and without its
starting nudge toward the hand-written macro-action checklist.

Arms: --checklist-nudge on (default behaviour) and off. Both arms of a method
get the same budget: the same 16 training games (RL methods), the same 8
evaluation games, full 2-hour (7,200 game-second) episodes, fixed reach.

Tasks are round 1 of the seed-0 24-algorithm tournament (branch
results/tournament-24-seed0, TOURNAMENT_24_SUMMARY.json): 16 training maps and
8 evaluation maps, each with its civilization, map seed 0. No map is dropped,
graupel#0 and sacred_springs#0 (the slow ones) included.

Methods run here are the ones on main: rl_train ac_gae, reinforce, ac and
q_tab, and macroeval mcts and acmcts. natural_pg, trpo and ppo (rl_train) and
the PW/DPW/POMCP/DESPOT planners exist only on wip/transfer-1v1-duel-and-handoff
and are not covered until that code reaches main.

Usage (on a machine with the aoe2_revised data folder):
  python3 experiments/checklist_override/run_override_comparison.py \
      --bin build/aoe2sim --out-dir experiments/checklist_override/out --workers 8
  python3 experiments/checklist_override/summarize_override_comparison.py experiments/checklist_override/out
Add --dry-run to print the commands without running them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

TRAIN_TASKS = [
    ("land_nomad#0", 0, "khmer"), ("dunesprings#0", 0, "mongols"), ("cenotes#0", 0, "franks"),
    ("wade#0", 0, "goths"), ("nomad#0", 0, "franks"), ("runestones#0", 0, "chinese"),
    ("cliffbound#0", 0, "generic"), ("islands#0", 0, "britons"), ("steppe#0", 0, "britons"),
    ("oasis#0", 0, "aztecs"), ("morass#0", 0, "mongols"), ("crater_lake#0", 0, "generic"),
    ("chaos_pit#0", 0, "celts"), ("marketplace#0", 0, "huns"), ("mired#0", 0, "chinese"),
    ("land_madness#0", 0, "celts"),
]
EVAL_TASKS = [
    ("baltic#0", 0, "britons"), ("graupel#0", 0, "aztecs"), ("arena#0", 0, "generic"),
    ("ghost_lake#0", 0, "mongols"), ("bog_islands#0", 0, "goths"), ("valley#0", 0, "celts"),
    ("sacred_springs#0", 0, "franks"), ("glacis#0", 0, "chinese"),
]
RL_METHODS = ("ac_gae", "reinforce", "ac", "q_tab")
PLANNERS = ("mcts", "acmcts")
ARMS = ("on", "off")
HORIZON_S = 7200
TRAIN_EPISODES = 16  # tournament round-1 training games per trial


def spec(tasks):
    return ",".join(f"{m}@{s}:{c}" for m, s, c in tasks)


def commands(binary: str, out_dir: Path, workers: int, episodes: int):
    task_file = out_dir / "tasks.json"
    cmds = []
    # Reference: the checklist itself, played once on the same evaluation games.
    cmds.append(("prior", "reference", [binary, "rl_train", "--algo", "prior", "--tasks", str(task_file),
                 "--test-key", "test", "--episodes", "1", "--workers", str(workers),
                 "--horizon", str(HORIZON_S), "--out", str(out_dir / "rl_prior.json")]))
    for algo in RL_METHODS:
        for arm in ARMS:
            cmds.append((algo, arm, [binary, "rl_train", "--algo", algo, "--tasks", str(task_file),
                         "--test-key", "test", "--episodes", str(episodes), "--workers", str(workers),
                         "--horizon", str(HORIZON_S), "--checklist-nudge", arm,
                         "--out", str(out_dir / f"rl_{algo}_{arm}.json")]))
    for arm in ARMS:
        cmds.append(("+".join(PLANNERS), arm, [binary, "macroeval", "--method", ",".join(PLANNERS),
                     "--tasks", spec(EVAL_TASKS), "--train", spec(TRAIN_TASKS), "--episodes", str(episodes),
                     "--seconds", str(HORIZON_S), "--reach", "fixed", "--threads", str(workers),
                     "--checklist-nudge", arm, "--out", str(out_dir / f"macro_{arm}.json")]))
    return cmds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default="build/aoe2sim")
    ap.add_argument("--out-dir", default="experiments/checklist_override/out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=TRAIN_EPISODES)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.workers < 1 or args.episodes < 1:
        ap.error("--workers and --episodes must be positive")

    out_dir = Path(args.out_dir)
    cmds = commands(args.bin, out_dir, args.workers, args.episodes)
    if args.dry_run:
        for _, _, cmd in cmds:
            print(shlex.join(cmd))
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tasks.json").write_text(json.dumps({
        "train": [{"map": m, "seed": s, "civ": c} for m, s, c in TRAIN_TASKS],
        "test": [{"map": m, "seed": s, "civ": c} for m, s, c in EVAL_TASKS],
    }, indent=1))
    manifest = {"binary": args.bin, "binary_sha256": hashlib.sha256(Path(args.bin).read_bytes()).hexdigest(), "horizon_s": HORIZON_S, "train_episodes": args.episodes,
                "workers": args.workers, "reach": "fixed", "train_tasks": TRAIN_TASKS, "eval_tasks": EVAL_TASKS,
                "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                "runs": []}
    failed = False
    for algo, arm, cmd in cmds:
        print(f"[{time.strftime('%H:%M:%S')}] {algo} nudge={arm}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        run = {"algo": algo, "arm": arm, "cmd": cmd, "rc": r.returncode, "wall_s": round(time.time() - t0, 1),
               "stderr_tail": r.stderr[-2000:]}
        manifest["runs"].append(run)
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
        if r.returncode != 0:
            failed = True
            print(f"  failed rc={r.returncode}: {r.stderr[-500:]}", file=sys.stderr, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
