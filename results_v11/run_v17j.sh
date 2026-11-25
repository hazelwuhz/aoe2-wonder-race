#!/bin/bash
# v17 jiggle (18 Nov 2026, AOE_V17_JIGGLE) on top of v16b defaults + walking collisions (AOE_V17_WALK=1), build_v17j.
# Compared with v17w_on_50.jsonl / v17w_best_on_42.jsonl (walking collisions without jiggle) and with v16s_on_50 (no collisions).
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
S=$(cat results_v11/tasks_split42.txt)
run() { local out=$1 vec=$2 tasks=$3; shift 3; env "$@" nice -n 15 ./build_v17j/aoe2sim evalvecs --vectors $vec --tasks "$tasks" --seconds 3600 --threads 4 --reach fixed --out results_v11/$out > /dev/null 2>&1; echo "$out done $(date)"; }
run v17j_jiggle_50.jsonl results_v10/v8_vectors.txt "$T" AOE_V17_WALK=1 AOE_V17_JIGGLE=1
run v17j_best_jiggle_42.jsonl results_v11/vectors/best_v15_fixes_s5_s6.txt "$S" AOE_V17_WALK=1 AOE_V17_JIGGLE=1
echo "ALL_DONE_V17J $(date)"
