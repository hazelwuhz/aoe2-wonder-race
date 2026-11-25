#!/bin/bash
# Q6 surrogate x method grid (17 Nov 2026). After the surrogate data run (analysis/surrogate_v11.py data):
#  1. fit the surrogate on the full v11 games (cut-off T* by the v5 rule; 2400 if no T qualifies);
#  2. hill / random / CEM / SPSA, 8 coordinates per step drawn uniformly or by importance, with the surrogate reward,
#     at the same simulated budget as the full-game arms of the weighting x method grid (288 full-game equivalents:
#     288 x 3600 / T games stopped at T); seed 5, lam 4, minibatch 6, step 0.08, build_v11x, split v11;
#  3. random / CEM / SPSA on all 119 coordinates from the start vector with full games (the block column of the grid;
#     hill climbing on all coordinates is hill_uniform_b119).
cd "$(dirname "$0")/.."
export AOE_BIN="$PWD/build_v11x/aoe2sim"
L=results_v11/q6.log
while pgrep -f "surrogate_v11.py data" >/dev/null; do sleep 30; done
python3 analysis/surrogate_v11.py fit >> $L 2>&1
T=$(python3 -c "import json;r=json.load(open('results_v11/surrogate/report.json'));print(r['T_star'] or 2400)")
echo "surrogate T=$T $(date)" >> $L
for M in hill random cem spsa; do
  for SEL in uniform weighted; do
    python3 analysis/search_v11.py $M --select $SEL --block 8 --budget 288 --threads 8 --reward surrogate:$T --name ${M}_${SEL}_b8_sur$T >> $L 2>&1
    echo "$M $SEL B=8 surrogate:$T done $(date)" >> $L
  done
done
for M in random cem spsa; do
  python3 analysis/search_v11.py $M --select all --budget 288 --threads 8 --name ${M}_all >> $L 2>&1
  echo "$M all coordinates done $(date)" >> $L
done
echo "ALL_DONE_Q6 $(date)" >> $L
