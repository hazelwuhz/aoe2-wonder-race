#!/bin/bash
# Elitist CEM (17 Nov 2026), after run_more5.sh: the incumbent competes with each generation. Plain CEM with importance weighting
# collapsed (test F 0.766 -> 0.230 in 72 games) because it always moves to the population's best and the weighted draws keep hitting the
# most harmful parameters. B = 8, 288 training games, seed 5, build_v11x; uniform and weighted.
cd "$(dirname "$0")/.."
while pgrep -f run_more5.sh >/dev/null; do sleep 30; done
export AOE_BIN="$PWD/build_v11x/aoe2sim"
L=results_v11/more.log
for SEL in weighted uniform; do
  python3 analysis/search_v11.py cem --select $SEL --block 8 --budget 288 --threads 8 --cem-elitist --name cem_elitist_${SEL}_b8 >> $L 2>&1; echo "cem elitist $SEL B=8 done $(date)" >> $L
done
echo "ALL_DONE6 $(date)" >> $L
