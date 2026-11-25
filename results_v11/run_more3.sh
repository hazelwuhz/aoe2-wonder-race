#!/bin/bash
# Overfitting fixes (17 Nov 2026), after run_more2.sh: importance-weighted hill climbing, B = 4, 600 training games, seed 5, build_v11x,
# compared with hill_weighted_b4_long (same settings, test 0.892 at 300 games -> 0.853 at 600).
# 1) keep a move only if it beats the incumbent by 0.02 on its 6-game minibatch (half the kept moves of the long run were smaller);
# 2) early stopping: 4 of the 12 training games held out for validation; report the best-on-validation vector.
cd "$(dirname "$0")/.."
while pgrep -f run_more.sh >/dev/null || pgrep -f run_more2.sh >/dev/null; do sleep 30; done
export AOE_BIN="$PWD/build_v11x/aoe2sim"
L=results_v11/more.log
S="python3 analysis/search_v11.py"
$S hill --select weighted --block 4 --budget 600 --threads 8 --accept-margin 0.02 --name hill_weighted_b4_m02_600 >> $L 2>&1; echo "margin 0.02 done $(date)" >> $L
$S hill --select weighted --block 4 --budget 600 --threads 8 --val 4 --name hill_weighted_b4_val4_600 >> $L 2>&1; echo "val4 done $(date)" >> $L
echo "ALL_DONE3 $(date)" >> $L
