#!/bin/bash
# v15 clips: start vector, all fixes, and the best v15 search vector (hill climbing on the top 8, seed 5) on the three clip maps.
cd "$(dirname "$0")"
V="$PWD/vectors"
MAPS="gen:7203 bog_islands crater_lake"
./make_clips_v15.sh "vector:$V/start.vec" "v15 start vector" $MAPS &
./make_clips_v15.sh "vector:$V/all_fixes.vec" "v15 all fixes" $MAPS &
./make_clips_v15.sh "vector:$V/best_v15_hill_pool8.txt" "v15 best search" $MAPS &
wait
echo CLIPS15_DONE
