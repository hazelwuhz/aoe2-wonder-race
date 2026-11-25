#!/bin/bash
# Follow-up 2 (17 Nov 2026), after run_more.sh: search only the top K parameters by importance (K = 8, 32), moving 4 of them per step,
# drawn uniformly from that pool. Answers "top 8 or 32 parameters?" literally (top-ranked mode cycles through the whole ranking instead).
# Engine build_v11x, split v11, budget 288 training games, seed 5, same settings as hill_weighted_b4.
cd "$(dirname "$0")/.."
while pgrep -f run_phase.sh >/dev/null || pgrep -f run_long.sh >/dev/null || pgrep -f run_more.sh >/dev/null; do sleep 30; done
export AOE_BIN="$PWD/build_v11x/aoe2sim"
L=results_v11/more.log
for K in 8 32; do python3 analysis/search_v11.py hill --select pool --pool $K --block 4 --budget 288 --threads 8 --name hill_pool${K}_b4 >> $L 2>&1; echo "pool top $K done $(date)" >> $L; done
echo "ALL_DONE2 $(date)" >> $L
