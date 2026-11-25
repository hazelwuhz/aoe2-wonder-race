#!/bin/bash
# 24 Nov: gaps run - give non-hill methods more coverage, add 2-player, game lengths, GA/EA, transfer, macroeval
# Uses search_v11.py correctly (no --map; uses AOE_SPLIT for tasks).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/opt/anaconda3/bin/python3
export AOE_BIN="$PWD/build_real/aoe2sim" AOE_SPLIT="$PWD/results_v11/split_real.json"
export AOE_LIB="$PWD/build_real/libaoe2live.dylib" AOE_TASKS="$AOE_SPLIT" AOE_TEST_KEY=test
L=results_v11/gaps.log; echo "gaps start $(date)" >> $L
B="--threads 8 --budget 288 --start-from fixes"

run() { local name=$1; shift; [ -f "results_v11/search/$name.json" ] && { echo "skip $name" >> $L; return; }
  $PY analysis/search_v11.py "$@" --name $name >> $L 2>&1; echo "$name done $(date)" >> $L; }

# SPSA extra seeds
for SD in 8 9 10 11; do run real_spsa_all_fixes_s$SD spsa --select all --block 119 $B --seed $SD; done
# CEM extra seeds  
for SD in 8 9 10 11; do run real_cem_pool8_fixes_s$SD cem --select pool --pool 8 --block 4 --minibatch 12 $B --seed $SD; done
# Random extra seeds
for SD in 8 9 10 11 12 13 14 15; do run real_random_all_fixes_s$SD random --select all --block 119 $B --seed $SD; done
# SGD
for SD in 0 1 2 3 4 5; do run real_sgd_all_s$SD sgd --select all --block 119 $B --seed $SD; done
# Phase
for SD in 0 1 2; do run real_phase_b4_s$SD hill --select pool --pool 8 --block 4 $B --phase-sets 4 --seed $SD; done

# Different game lengths: use surrogate horizon flags (--reward surrogate:T)
for HR in 1800 5400; do
  run real_hill_h${HR}_s0 hill --select pool --pool 8 --block 4 $B --reward "surrogate:$HR" --seed 0
  run real_cem_h${HR}_s0  cem  --select pool --pool 8 --block 4 --minibatch 12 $B --reward "surrogate:$HR" --seed 0
done

# 2-player split (if it exists)
if [ -f results_v11/split_real_2p.json ]; then
  export AOE_SPLIT="$PWD/results_v11/split_real_2p.json"
  for SD in 0 1 2; do run real_2p_hill_s$SD hill --select pool --pool 8 --block 4 $B --seed $SD; done
  export AOE_SPLIT="$PWD/results_v11/split_real.json"
fi

# GA/EA via search_driver.py
for VARIANT in select mutate both; do
  for SD in 0 1; do
    OUT=results_v11/search/real_ea_${VARIANT}_s${SD}.json
    [ -s "$OUT" ] && { echo "skip ea_${VARIANT}_s${SD}" >> $L; continue; }
    echo "start ea_${VARIANT}_s${SD} $(date)" >> $L
    $PY analysis/search_driver.py ea --variant $VARIANT --pop 20 --sigma 0.15 \
      --seed $SD --out "$OUT" >> $L 2>&1 && echo "done ea_${VARIANT}_s${SD} $(date)" >> $L \
      || echo "FAIL ea_${VARIANT}_s${SD} $(date)" >> $L
  done
done

# Transfer
for SD in 0 1; do
  OUT=results_v11/search/real_transfer_hill_s${SD}.json
  [ -s "$OUT" ] && { echo "skip transfer_s$SD" >> $L; continue; }
  echo "start transfer_s$SD $(date)" >> $L
  $AOE_BIN transfer --method hill --wonder --seed $SD --seconds 3600 \
    --split results_v11/split_real.json --train >> $L 2>&1 \
    && echo "done transfer_s$SD $(date)" >> $L || echo "FAIL transfer_s$SD $(date)" >> $L
done

# macroeval (acmcts)
for SD in 0 1 2; do
  OUT=results_v11/search/real_macroeval_s${SD}.json
  [ -s "$OUT" ] && { echo "skip macroeval_s$SD" >> $L; continue; }
  echo "start macroeval_s$SD $(date)" >> $L
  $AOE_BIN macroeval --search prior,mcts,ac,acmcts --seed $SD \
    --seconds 1800 --episodes 10 >> $L 2>&1 \
    && echo "done macroeval_s$SD $(date)" >> $L || echo "FAIL macroeval_s$SD $(date)" >> $L
done

echo "ALL_DONE_GAPS $(date)" >> $L
