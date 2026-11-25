#!/bin/bash
# v13 after restricting the wider site searches to the Town Center's own land (17 Nov 2026). v13c_crosswater_50.jsonl = the earlier
# all-rules run (houses/Mill could go to another island). Parity (all rules off) must still equal v12b_50.jsonl.
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
run() { local out=$1; shift; env "$@" ./build_v13/aoe2sim evalvecs --vectors results_v10/v8_vectors.txt --tasks "$T" --seconds 3600 --threads 4 --reach fixed --out results_v11/$out > /dev/null 2>&1; echo "$out done $(date)"; }
run v13_50.jsonl
run v13_parity_50.jsonl AOE_V13_WONDER_SITE=0 AOE_V13_KEEP_DROPOFF=0 AOE_V13_WIDEN=0 AOE_V13_FARM_DELETE=0
run v13_nokeep_50.jsonl AOE_V13_KEEP_DROPOFF=0
