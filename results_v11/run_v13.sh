#!/bin/bash
# Engine v13 (four rules) on the 50 benchmark games (25 maps x 2 seeds), start and all-fixes vectors, 1 hour, fixed reach, 4 threads.
# Rules: WONDER_SITE (site cascade), KEEP_DROPOFF (never delete drop-offs/market to make room), WIDEN (wider radii before deleting;
# no farm replaces a farm), FARM_DELETE (deleting a farm removes its food). Earlier partial builds: v13a_site_50, v13b_site_dropoff_50,
# v13_dropoff_only_50.
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
run() { local out=$1; shift; env "$@" ./build_v13/aoe2sim evalvecs --vectors results_v10/v8_vectors.txt --tasks "$T" --seconds 3600 --threads 4 --reach fixed --out results_v11/$out > /dev/null 2>&1; echo "$out done $(date)"; }
run v13_parity_50.jsonl AOE_V13_WONDER_SITE=0 AOE_V13_KEEP_DROPOFF=0 AOE_V13_WIDEN=0 AOE_V13_FARM_DELETE=0
run v13_50.jsonl
run v13_nokeep_50.jsonl AOE_V13_KEEP_DROPOFF=0
run v13_farmdel_only_50.jsonl AOE_V13_WONDER_SITE=0 AOE_V13_KEEP_DROPOFF=0 AOE_V13_WIDEN=0
