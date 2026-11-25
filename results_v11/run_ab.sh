#!/bin/bash
# v11 A/B (17 Nov 2026): each v11 change on 50 games (25 benchmark maps x 2 game seeds) x {start, all_fixes}.
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
run() { local tag=$1; shift; env "$@" ./build_v11/aoe2sim evalvecs --vectors results_v10/v8_vectors.txt --tasks "$T" --seconds 3600 --threads 4 --reach fixed --out results_v11/ab_$tag.jsonl > results_v11/ab_$tag.log 2>&1; echo "$tag done"; }
run v10 AOE_MOVE_LEGACY=1 &
run site AOE_V11_MOVE=0 AOE_V11_SITE=1 AOE_V11_FERRY=0 &
wait
run move AOE_V11_MOVE=1 AOE_V11_SITE=0 AOE_V11_FERRY=0 &
run site_move AOE_V11_MOVE=1 AOE_V11_SITE=1 AOE_V11_FERRY=0 &
wait
run all AOE_V11_MOVE=1 AOE_V11_SITE=1 AOE_V11_FERRY=1 &
run all_stay AOE_V11_MOVE=1 AOE_V11_SITE=1 AOE_V11_FERRY=1 AOE_V11_STAY=1 &
wait
echo ALL_DONE
