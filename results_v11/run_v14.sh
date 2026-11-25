#!/bin/bash
# Engine v14 = v13 + walking villagers lose a smooth detour's length when they pass within 0.4 tiles of a standing villager
# (AOE_V14_COLLIDE). 50 benchmark games, both vectors, 4 threads. Parity: AOE_V14_COLLIDE=0 must equal v13_50.jsonl.
cd "$(dirname "$0")/.."
while pgrep -f v13_vectors.py >/dev/null; do sleep 20; done
T=$(cat results_v11/tasks50.txt)
run() { local out=$1; shift; env "$@" ./build_v14/aoe2sim evalvecs --vectors results_v10/v8_vectors.txt --tasks "$T" --seconds 3600 --threads 4 --reach fixed --out results_v11/$out > /dev/null 2>&1; echo "$out done $(date)"; }
run v14_parity_50.jsonl AOE_V14_COLLIDE=0
run v14_50.jsonl
