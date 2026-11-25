#!/bin/bash
# v11 A/B round 2 (17 Nov 2026): the four parts of the move change, one at a time (site rule on, ferry off), on the
# old map cache; and the v11 map cache (forests, land origins, mine shapes, berries) against the old one.
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
OLD="$PWD/../aoe2_revised/data/named_map_cache.json"
NEW="$PWD/../aoe2_revised/data/named_map_cache_v11.json"
run() { local tag=$1; shift; env "$@" ./build_v11/aoe2sim evalvecs --vectors results_v10/v8_vectors.txt --tasks "$T" --seconds 3600 --threads 3 --reach fixed --out results_v11/ab2_$tag.jsonl > results_v11/ab2_$tag.log 2>&1; echo "$tag done"; }
B="AOE_V11_SITE=1 AOE_V11_FERRY=0 AOE_V11_MOVE=1"
run goto  "AOE_NAMED_MAP_CACHE=$OLD" $B AOE_V11_GOTO=1 AOE_V11_GUARD=0 AOE_V11_OWNTILE=0 AOE_V11_SHIP=0 &
run guard "AOE_NAMED_MAP_CACHE=$OLD" $B AOE_V11_GOTO=0 AOE_V11_GUARD=1 AOE_V11_OWNTILE=0 AOE_V11_SHIP=0 &
run owntile "AOE_NAMED_MAP_CACHE=$OLD" $B AOE_V11_GOTO=0 AOE_V11_GUARD=0 AOE_V11_OWNTILE=1 AOE_V11_SHIP=0 &
wait
run ship "AOE_NAMED_MAP_CACHE=$OLD" $B AOE_V11_GOTO=0 AOE_V11_GUARD=0 AOE_V11_OWNTILE=0 AOE_V11_SHIP=1 &
run v10_newmaps "AOE_NAMED_MAP_CACHE=$NEW" AOE_MOVE_LEGACY=1 &
run site_newmaps "AOE_NAMED_MAP_CACHE=$NEW" AOE_V11_SITE=1 AOE_V11_FERRY=0 AOE_V11_MOVE=0 &
wait
echo ALL_DONE
