#!/bin/bash
# Overnight experiments, 17 Nov 2026, engine build_v11x (frozen v11), split results_v11/split_v11.json
# (train 12 games on 8 named maps + 4 generator seeds; test 30 games on the other 12 maps x 2 seeds + 6 generator seeds;
# civilizations from all 10, Huns and Khmer included). Order = priority.
cd "$(dirname "$0")/.."
export AOE_BIN="$PWD/build_v11x/aoe2sim"
L=results_v11/overnight.log
S="python3 analysis/search_v11.py"
echo "start $(date)" >> $L
# 1. baseline: start and all-fixes vectors on train + test + every civ on the generator test seeds
$S bench --threads 8 >> $L 2>&1; echo "bench done $(date)" >> $L
# 2. one parameter at a time, all metrics, on the 6-game screen subset of train
$S rank --threads 8 --chunk 24 >> $L 2>&1; echo "rank done $(date)" >> $L
# 3. block size (hill climbing, B random coordinates per step) and coordinate selection at B = 4
for B in 1 4 16 119; do $S hill --select uniform --block $B --budget 288 --threads 8 >> $L 2>&1; echo "hill uniform B=$B done $(date)" >> $L; done
for M in topk weighted thompson; do $S hill --select $M --block 4 --budget 288 --threads 8 >> $L 2>&1; echo "hill $M B=4 done $(date)" >> $L; done
# 4. actor-critic: learning rate 20x, 50x, 100x the default 0.03, and 100x decaying by 10% every 8 episodes
export AOE_LIB="$PWD/build_v11x/libaoe2live.dylib" AOE_OUT="$PWD/results_v11/rl" AOE_TASKS="$PWD/results_v11/split_v11.json" AOE_TEST_KEY=test
mkdir -p results_v11/rl
for LR in 0.6 1.5 3.0; do python3 analysis/rl_suite.py ac --episodes 96 --workers 8 --lr $LR --tag lr$LR >> $L 2>&1; echo "ac lr $LR done $(date)" >> $L; done
python3 analysis/rl_suite.py ac --episodes 96 --workers 8 --lr 3.0 --lr-decay 0.9 --tag lr3.0_decay0.9 >> $L 2>&1; echo "ac decay done $(date)" >> $L
# 5. random starts (uniform random point of the box) for each search method, all coordinates
for M in hill random cem spsa; do $S $M --select all --block 119 --random-start 1 --budget 288 --threads 8 --name ${M}_all_rs1 >> $L 2>&1; echo "$M random start done $(date)" >> $L; done
# 6. more block sizes
for B in 2 8 32; do $S hill --select uniform --block $B --budget 288 --threads 8 >> $L 2>&1; echo "hill uniform B=$B done $(date)" >> $L; done
echo "ALL_DONE $(date)" >> $L
