#!/bin/bash
# Q6 (17 Nov 2026): does importance weighting help other search methods? Random search, CEM and SPSA from the start vector,
# 8 coordinates per step drawn uniformly vs by importance; 288 training games, seed 5, build_v11x (same as the hill-climbing runs).
cd "$(dirname "$0")/.."
export AOE_BIN="$PWD/build_v11x/aoe2sim"
L=results_v11/more.log
for M in random cem spsa; do
  for SEL in uniform weighted; do
    python3 analysis/search_v11.py $M --select $SEL --block 8 --budget 288 --threads 8 --name ${M}_${SEL}_b8 >> $L 2>&1; echo "$M $SEL B=8 done $(date)" >> $L
  done
done
echo "ALL_DONE5 $(date)" >> $L
