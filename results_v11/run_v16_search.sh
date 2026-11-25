#!/bin/bash
# S18 (17 Nov 2026 night): top-8 hill climbing on engine v16b (market + unstick + stay on by default, N24 fix), from the all-fixes vector, seeds 5
# and 6, same split / budget / settings as hill_pool8_b4_v15_fixes_s5/s6. Waits for the Q6 grid (run_q6.sh).
cd "$(dirname "$0")/.."
while pgrep -f run_q6.sh >/dev/null; do sleep 60; done
export AOE_BIN="$PWD/build_v16b/aoe2sim"
L=results_v11/more.log
for SEED in 5 6; do
  python3 analysis/search_v11.py hill --select pool --pool 8 --block 4 --budget 288 --threads 8 --seed $SEED --start-from fixes --name hill_pool8_b4_v16b_fixes_s$SEED >> $L 2>&1; echo "v16b pool8 from fixes seed $SEED done $(date)" >> $L
done
echo "ALL_DONE_V16S $(date)" >> $L
