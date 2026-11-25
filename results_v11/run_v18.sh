#!/bin/bash
# Engine v18 = v16b rules + map cache v13 (ordinary shallows walkable and buildable, never farmed; 18 Nov 2026).
# Against v16s_on_50.jsonl / v16s_best_on_42.jsonl (v16b on cache v12). Waits for the jiggle A/B.
cd "$(dirname "$0")/.."
while pgrep -f run_v17j.sh >/dev/null; do sleep 60; done
T=$(cat results_v11/tasks50.txt)
S=$(cat results_v11/tasks_split42.txt)
run() { local out=$1 vec=$2 tasks=$3; shift 3; nice -n 15 ./build_v18/aoe2sim evalvecs --vectors $vec --tasks "$tasks" --seconds 3600 --threads 4 --reach fixed --out results_v11/$out > /dev/null 2>&1; echo "$out done $(date)"; }
run v18_50.jsonl results_v10/v8_vectors.txt "$T"
run v18_best_42.jsonl results_v11/vectors/best_v15_fixes_s5_s6.txt "$S"
echo "ALL_DONE_V18 $(date)"
