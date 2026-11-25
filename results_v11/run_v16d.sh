#!/bin/bash
# v16 rules, clean A/B (17 Nov 2026 night) on build_v16d = v16 source with the N24 fix (spending floors zeroed when a game
# starts; before, the first villager order of a game saw the floors of the previous game on the same thread).
#   M = AOE_V16_MARKET, U = AOE_V16_UNSTICK, C = AOE_V16_CAMPS. Baseline = all off on the same build.
# 50 benchmark games x (start, all-fixes) vectors; the two best v15 vectors on the 42 split games (30 test + 12 train).
# Last: the baseline again with 8 threads instead of 4, to check that results no longer depend on the batch.
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
S=$(cat results_v11/tasks_split42.txt)
run() { local out=$1 vec=$2 tasks=$3 th=$4; shift 4; env "$@" ./build_v16d/aoe2sim evalvecs --vectors $vec --tasks "$tasks" --seconds 3600 --threads $th --reach fixed --out results_v11/$out > /dev/null 2>&1; echo "$out done $(date)"; }
V=results_v10/v8_vectors.txt
B=results_v11/vectors/best_v15_fixes_s5_s6.txt
run v16d_off_50.jsonl $V "$T" 4 AOE_V16_MARKET=0
run v16d_M_50.jsonl $V "$T" 4 AOE_V16_MARKET=1
run v16d_U_50.jsonl $V "$T" 4 AOE_V16_UNSTICK=1
run v16d_UM_50.jsonl $V "$T" 4 AOE_V16_UNSTICK=1 AOE_V16_MARKET=1
run v16d_best_off_42.jsonl $B "$S" 4 AOE_V16_MARKET=0
run v16d_best_M_42.jsonl $B "$S" 4 AOE_V16_MARKET=1
run v16d_best_UM_42.jsonl $B "$S" 4 AOE_V16_UNSTICK=1 AOE_V16_MARKET=1
run v16d_best_U_42.jsonl $B "$S" 4 AOE_V16_UNSTICK=1
run v16d_UMC_50.jsonl $V "$T" 4 AOE_V16_UNSTICK=1 AOE_V16_MARKET=1 AOE_V16_CAMPS=1
run v16d_C_50.jsonl $V "$T" 4 AOE_V16_CAMPS=1
run v16d_best_UMC_42.jsonl $B "$S" 4 AOE_V16_UNSTICK=1 AOE_V16_MARKET=1 AOE_V16_CAMPS=1
run v16d_off_50_t8.jsonl $V "$T" 8 AOE_V16_MARKET=0
echo "ALL_DONE_V16D $(date)"
