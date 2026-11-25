#!/bin/bash
# Top-8 hill climbing on engine v15, starting from the all-fixes vector instead of the start vector (17 Nov 2026 evening).
# The start-vector runs kept failing Shipwreck (no farming without natural food) and stalled in Feudal where age_bank is off.
cd "$(dirname "$0")/.."
export AOE_BIN="$PWD/build_v15/aoe2sim"
L=results_v11/more.log
for SEED in 5 6; do
  python3 analysis/search_v11.py hill --select pool --pool 8 --block 4 --budget 288 --threads 8 --seed $SEED --start-from fixes --name hill_pool8_b4_v15_fixes_s$SEED >> $L 2>&1; echo "v15 pool8 from fixes seed $SEED done $(date)" >> $L
done
echo "ALL_DONE_V15FIX $(date)" >> $L
