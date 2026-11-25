#!/bin/bash
# v16 stay rule (18 Nov 2026, AOE_V16_STAY): on top of engine v16's defaults (market + unstick), build_v16s.
# Parity: stay off must equal v16d U+M (v16d_UM_50.jsonl). Then stay on: 50 benchmark games and the best v15 vectors on the 42 split games.
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
S=$(cat results_v11/tasks_split42.txt)
run() { local out=$1 vec=$2 tasks=$3; shift 3; env "$@" ./build_v16s/aoe2sim evalvecs --vectors $vec --tasks "$tasks" --seconds 3600 --threads 4 --reach fixed --out results_v11/$out > /dev/null 2>&1; echo "$out done $(date)"; }
run v16s_off_50.jsonl results_v10/v8_vectors.txt "$T" AOE_V16_STAY=0
run v16s_on_50.jsonl results_v10/v8_vectors.txt "$T" AOE_V16_STAY=1
run v16s_best_on_42.jsonl results_v11/vectors/best_v15_fixes_s5_s6.txt "$S" AOE_V16_STAY=1
echo "ALL_DONE_V16S_AB $(date)"
