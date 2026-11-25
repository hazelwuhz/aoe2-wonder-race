#!/bin/bash
# HRL-lite matched comparison (17 Nov 2026), after the overnight queue: one micro set vs one micro set per age,
# importance-weighted hill climbing on micro parameters only, B = 4, 288 training games each, same seed, engine build_v12x.
cd "$(dirname "$0")/.."
while pgrep -f run_overnight.sh >/dev/null; do sleep 30; done
export AOE_BIN="$PWD/build_v12x/aoe2sim"
L=results_v11/phase.log
echo "start $(date)" >> $L
python3 analysis/search_v11.py phase --phase-sets 1 --block 4 --budget 288 --threads 8 >> $L 2>&1; echo "phase1 done $(date)" >> $L
python3 analysis/search_v11.py phase --phase-sets 4 --block 4 --budget 288 --threads 8 >> $L 2>&1; echo "phase4 done $(date)" >> $L
echo ALL_DONE >> $L
