#!/bin/bash
# Engine v16m = v15 + need-based market rule (AOE_V16_MARKET=1; 17 Nov 2026, W14 "market policy").
# 1. 50 benchmark games, start + all-fixes vectors: parity (rule off must equal v15_50.jsonl) and rule on.
# 2. The two best v15 vectors (top-8 hill climbing from all fixes, seeds 5 and 6) on the 42 split games (30 test + 12 train), off and on.
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
S=$(cat results_v11/tasks_split42.txt)
run() { local out=$1 vec=$2 tasks=$3; shift 3; env "$@" ./build_v16m/aoe2sim evalvecs --vectors $vec --tasks "$tasks" --seconds 3600 --threads 4 --reach fixed --out results_v11/$out > /dev/null 2>&1; echo "$out done $(date)"; }
run v16m_parity_50.jsonl results_v10/v8_vectors.txt "$T" AOE_V16_MARKET=0
run v16m_50.jsonl results_v10/v8_vectors.txt "$T" AOE_V16_MARKET=1
run v16m_best_off_42.jsonl results_v11/vectors/best_v15_fixes_s5_s6.txt "$S" AOE_V16_MARKET=0
run v16m_best_on_42.jsonl results_v11/vectors/best_v15_fixes_s5_s6.txt "$S" AOE_V16_MARKET=1
echo "ALL_DONE_V16M $(date)"
