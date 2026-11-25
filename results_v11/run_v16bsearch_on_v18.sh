#!/bin/bash
# 18 Nov 2026: the two v16b-search final vectors (hill top-8, minibatch 6, seeds 5 and 6) on engine v18, 30 test + 12 train games.
# The 12 train games check that the training trajectory is unchanged by the shallows rule (v18 vs v16b); the 30 test games give the
# minibatch-6 result on v18 to compare with the minibatch-12 (full batch) run of queue B.
cd "$(dirname "$0")/.."
S=$(cat results_v11/tasks_split42.txt)
nice -n 15 ./build_v18/aoe2sim evalvecs --vectors results_v11/vectors/best_v16b_search_s5_s6.txt --tasks "$S" --seconds 3600 --threads 4 --reach fixed --out results_v11/v16bsearch_best_on_42_v18.jsonl > /dev/null 2>&1
echo "ALL_DONE_V16BS_V18 $(date)" >> results_v11/queue18b.log
