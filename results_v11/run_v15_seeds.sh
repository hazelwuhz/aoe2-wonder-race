#!/bin/bash
# Seed replicates of the best v15 search (17 Nov 2026): hill climbing on the top 8 parameters, B = 4, 288 training games, seeds 6 and 7.
cd "$(dirname "$0")/.."
export AOE_BIN="$PWD/build_v15/aoe2sim"
L=results_v11/more.log
for SEED in 6 7; do
  python3 analysis/search_v11.py hill --select pool --pool 8 --block 4 --budget 288 --threads 8 --seed $SEED --name hill_pool8_b4_v15_s$SEED >> $L 2>&1; echo "v15 pool8 seed $SEED done $(date)" >> $L
done
echo "ALL_DONE_V15SEEDS $(date)" >> $L
