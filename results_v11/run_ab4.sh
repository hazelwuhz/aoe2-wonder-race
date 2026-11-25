#!/bin/bash
# v11 A/B round 4 (17 Nov 2026), v11 maps, build_v11c (adds: boarding only when the ship is reachable, ship sails to
# stranded villagers, herding and sheep-scouting targets must be reachable). 50 games x 2 vectors.
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
run() { local tag=$1; shift; env "$@" ./build_v11c/aoe2sim evalvecs --vectors results_v10/v8_vectors.txt --tasks "$T" --seconds 3600 --threads 4 --reach fixed --out results_v11/ab4_$tag.jsonl > results_v11/ab4_$tag.log 2>&1; echo "$tag done"; }
B="AOE_V11_SITE=1 AOE_V11_FERRY=0 AOE_V11_MOVE=1 AOE_V11_GUARD=1 AOE_V11_OWNTILE=1 AOE_V11_SHIP=1 AOE_V11_SPOTS=1"
run spots $B AOE_V11_GOTO=0 &
run spots_goto $B AOE_V11_GOTO=1 &
wait
echo ALL_DONE
