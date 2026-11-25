#!/bin/bash
# Longer run of the best method (17 Nov 2026): importance-weighted hill climbing, B = 4, 600 training games (the 288-game run was
# still improving at the end). Same engine (build_v11x), split and seed as hill_weighted_b4. Runs after the per-phase comparison.
cd "$(dirname "$0")/.."
while pgrep -f run_overnight.sh >/dev/null || pgrep -f run_phase.sh >/dev/null; do sleep 30; done
export AOE_BIN="$PWD/build_v11x/aoe2sim"
python3 analysis/search_v11.py hill --select weighted --block 4 --budget 600 --threads 8 --name hill_weighted_b4_long > results_v11/long.log 2>&1
echo ALL_DONE >> results_v11/long.log
