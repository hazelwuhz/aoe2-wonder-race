#!/bin/bash
# Search on engine v15 (17 Nov 2026): does tuning still help on top of the game AI's Wonder Race rules? The three best v11 searches,
# same split, seed 5, 288 training games: random search and hill climbing, importance-weighted, B = 8; hill climbing on the top 8, B = 4.
cd "$(dirname "$0")/.."
export AOE_BIN="$PWD/build_v15/aoe2sim"
L=results_v11/more.log
S="python3 analysis/search_v11.py"
$S random --select weighted --block 8 --budget 288 --threads 8 --name random_weighted_b8_v15 >> $L 2>&1; echo "v15 random weighted B=8 done $(date)" >> $L
$S hill --select weighted --block 8 --budget 288 --threads 8 --name hill_weighted_b8_v15 >> $L 2>&1; echo "v15 hill weighted B=8 done $(date)" >> $L
$S hill --select pool --pool 8 --block 4 --budget 288 --threads 8 --name hill_pool8_b4_v15 >> $L 2>&1; echo "v15 hill pool8 done $(date)" >> $L
echo "ALL_DONE_V15S $(date)" >> $L
