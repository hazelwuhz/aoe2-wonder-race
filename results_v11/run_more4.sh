#!/bin/bash
# Thompson sampling with an informative prior (17 Nov 2026), after run_more3.sh: Beta(1 + 2s, 1 + 2(1 - s)), s = normalised sensitivity,
# which spreads draws about like the importance-weighted rule (simulated: 45% from the top 10, 73% from the top 30, 5% no-effect).
# Same settings as hill_thompson_b4 / hill_weighted_b4: B = 4, 288 training games, seed 5, build_v11x.
cd "$(dirname "$0")/.."
while pgrep -f run_more.sh >/dev/null || pgrep -f run_more2.sh >/dev/null || pgrep -f run_more3.sh >/dev/null; do sleep 30; done
export AOE_BIN="$PWD/build_v11x/aoe2sim"
L=results_v11/more.log
python3 analysis/search_v11.py hill --select thompson --block 4 --ts-prior 2 --budget 288 --threads 8 --name hill_thompson_b4_p2 >> $L 2>&1; echo "thompson prior 2 done $(date)" >> $L
echo "ALL_DONE4 $(date)" >> $L
