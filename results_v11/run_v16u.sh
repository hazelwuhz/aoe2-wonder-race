#!/bin/bash
# v16 rules beyond the market (17 Nov 2026 night), build_v16u (= v16m source + unstick + satellite camps, all switchable):
#   U = AOE_V16_UNSTICK (free villagers sealed in a pocket beside the Town Center), C = AOE_V16_CAMPS (drop-off on land with none),
#   M = AOE_V16_MARKET. 50 benchmark games (start + all-fixes vectors) per variant, parity with everything off; then the two best
#   v15 vectors on the 42 split games for U, U+M, U+M+C. Waits for run_v16m.sh.
cd "$(dirname "$0")/.."
while pgrep -f run_v16m.sh >/dev/null; do sleep 30; done
T=$(cat results_v11/tasks50.txt)
S=$(cat results_v11/tasks_split42.txt)
run() { local out=$1 vec=$2 tasks=$3; shift 3; env "$@" ./build_v16u/aoe2sim evalvecs --vectors $vec --tasks "$tasks" --seconds 3600 --threads 4 --reach fixed --out results_v11/$out > /dev/null 2>&1; echo "$out done $(date)"; }
V=results_v10/v8_vectors.txt
B=results_v11/vectors/best_v15_fixes_s5_s6.txt
run v16u_parity_50.jsonl $V "$T" AOE_V16_UNSTICK=0
run v16u_U_50.jsonl $V "$T" AOE_V16_UNSTICK=1
run v16u_C_50.jsonl $V "$T" AOE_V16_CAMPS=1
run v16u_UM_50.jsonl $V "$T" AOE_V16_UNSTICK=1 AOE_V16_MARKET=1
run v16u_UMC_50.jsonl $V "$T" AOE_V16_UNSTICK=1 AOE_V16_MARKET=1 AOE_V16_CAMPS=1
run v16u_best_U_42.jsonl $B "$S" AOE_V16_UNSTICK=1
run v16u_best_UM_42.jsonl $B "$S" AOE_V16_UNSTICK=1 AOE_V16_MARKET=1
run v16u_best_UMC_42.jsonl $B "$S" AOE_V16_UNSTICK=1 AOE_V16_MARKET=1 AOE_V16_CAMPS=1
echo "ALL_DONE_V16U $(date)"
