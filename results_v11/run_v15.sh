#!/bin/bash
# Engine v15 = v14 + Promisory's Wonder Race rules (AOE_V15_PROMISORY). 50 benchmark games, both vectors, 4 threads.
# Parity: AOE_V15_PROMISORY=0 must equal v14_50.jsonl.
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
run() { local out=$1; shift; env "$@" ./build_v15/aoe2sim evalvecs --vectors results_v10/v8_vectors.txt --tasks "$T" --seconds 3600 --threads 4 --reach fixed --out results_v11/$out > /dev/null 2>&1; echo "$out done $(date)"; }
run v15_parity_50.jsonl AOE_V15_PROMISORY=0
run v15_50.jsonl
