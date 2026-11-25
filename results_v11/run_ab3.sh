#!/bin/bash
# v11 A/B round 3 (17 Nov 2026), on the v11 map cache (forests, land origins, mine shapes, berry ids), 50 games x 2 vectors:
#   base     = building sites need a builder's region + gather reachability check + stand on a carcass/sheep tile
#              (+ boarding give-up / stuck-ship relanding), no move redirect, no ferry rules, no spots
#   spots    = base + standing spots (capacity from free room around a tree/mine/bush)
#   spots_goto = spots + targets inside a building/forest redirected to a reachable tile within 4 tiles
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
run() { local tag=$1; shift; env "$@" ./build_v11b/aoe2sim evalvecs --vectors results_v10/v8_vectors.txt --tasks "$T" --seconds 3600 --threads 3 --reach fixed --out results_v11/ab3_$tag.jsonl > results_v11/ab3_$tag.log 2>&1; echo "$tag done"; }
B="AOE_V11_SITE=1 AOE_V11_FERRY=0 AOE_V11_MOVE=1 AOE_V11_GUARD=1 AOE_V11_OWNTILE=1 AOE_V11_SHIP=1"
run base $B AOE_V11_GOTO=0 AOE_V11_SPOTS=0 &
run spots $B AOE_V11_GOTO=0 AOE_V11_SPOTS=1 &
run spots_goto $B AOE_V11_GOTO=1 AOE_V11_SPOTS=1 &
wait
echo ALL_DONE
