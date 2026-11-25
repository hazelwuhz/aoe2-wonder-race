#!/bin/bash
# v15 ablation: each Promisory rule alone (the other off). Default build = both on (v15_50.jsonl).
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
run() { local out=$1; shift; env "$@" ./build_v15/aoe2sim evalvecs --vectors results_v10/v8_vectors.txt --tasks "$T" --seconds 3600 --threads 4 --reach fixed --out results_v11/$out > /dev/null 2>&1; echo "$out done $(date)"; }
run v15_allbuild_only_50.jsonl AOE_V15_NOFOOD=0
run v15_nofood_only_50.jsonl AOE_V15_ALLBUILD=0
run v15_check_50.jsonl
