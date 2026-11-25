#!/bin/bash
# Follow-up queue (17 Nov 2026), after the per-phase comparison and the 600-game run. Engine build_v11x, split v11, budget 288 training games,
# same settings as hill_weighted_b4 except where noted.
# 1. Two more search seeds of importance-weighted B = 4 (is the 0.766 -> 0.892 gain one lucky search?).
# 2. Block size under importance weighting: B = 1, 2, 3, 8, 16 (the B sweep so far drew coordinates uniformly).
cd "$(dirname "$0")/.."
while pgrep -f run_phase.sh >/dev/null || pgrep -f run_long.sh >/dev/null; do sleep 30; done
export AOE_BIN="$PWD/build_v11x/aoe2sim"
L=results_v11/more.log
S="python3 analysis/search_v11.py"
echo "start $(date)" >> $L
for SEED in 6 7; do $S hill --select weighted --block 4 --budget 288 --threads 8 --seed $SEED --name hill_weighted_b4_s$SEED >> $L 2>&1; echo "weighted B=4 seed $SEED done $(date)" >> $L; done
for B in 1 2 3 8 16; do $S hill --select weighted --block $B --budget 288 --threads 8 >> $L 2>&1; echo "weighted B=$B done $(date)" >> $L; done
echo "ALL_DONE $(date)" >> $L
