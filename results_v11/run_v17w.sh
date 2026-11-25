#!/bin/bash
# v17 walking collisions (18 Nov 2026, AOE_V17_WALK) on top of engine v16b (market + unstick + stay on by default), build_v17w.
# Parity: walk off must equal v16s_on_50.jsonl (= v16b defaults). Then walk on: 50 benchmark games and the best v15 vectors on 42 split games.
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
S=$(cat results_v11/tasks_split42.txt)
run() { local out=$1 vec=$2 tasks=$3; shift 3; env "$@" ./build_v17w/aoe2sim evalvecs --vectors $vec --tasks "$tasks" --seconds 3600 --threads 4 --reach fixed --out results_v11/$out > /dev/null 2>&1; echo "$out done $(date)"; }
run v17w_off_50.jsonl results_v10/v8_vectors.txt "$T" AOE_V17_WALK=0
run v17w_on_50.jsonl results_v10/v8_vectors.txt "$T" AOE_V17_WALK=1
run v17w_best_on_42.jsonl results_v11/vectors/best_v15_fixes_s5_s6.txt "$S" AOE_V17_WALK=1
echo "ALL_DONE_V17W $(date)"
