#!/bin/bash
# 19 Nov 2026: every search method on the real saved maps (split_real.json: 16 train games at seeds 0-1 of 8 maps, 48 test games at seeds 2-5
# of 12 other maps), engine build_real (= v18 + "map#seed" keys), start from all fixes, 288 training games, seed 5. Log: results_v11/queue_real.log.
cd "$(dirname "$0")/.."
export AOE_BIN="$PWD/build_real/aoe2sim" AOE_SPLIT="$PWD/results_v11/split_real.json"
L=results_v11/queue_real.log; S="/opt/anaconda3/bin/python3 analysis/search_v11.py"; echo "start $(date)" >> $L
B="--threads 8 --seed 5 --budget 288 --start-from fixes"
$S hill   --select pool --pool 8 --block 4 $B --name real_hill_pool8_b4_fixes   >> $L 2>&1; echo "hill done $(date)" >> $L
$S random --select all --block 119 $B --name real_random_all_fixes             >> $L 2>&1; echo "random done $(date)" >> $L
$S cem    --select pool --pool 8 --block 4 --minibatch 12 $B --name real_cem_pool8_fixes >> $L 2>&1; echo "cem done $(date)" >> $L
$S spsa   --select all --block 119 $B --name real_spsa_all_fixes               >> $L 2>&1; echo "spsa done $(date)" >> $L
$S hill   --select weighted --block 4 $B --name real_hill_weighted_b4_fixes    >> $L 2>&1; echo "hill weighted done $(date)" >> $L
$S random --select weighted --block 8 $B --name real_random_weighted_b8_fixes  >> $L 2>&1; echo "random weighted done $(date)" >> $L
echo "ALL_DONE_REAL $(date)" >> $L
