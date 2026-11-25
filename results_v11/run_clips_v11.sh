#!/bin/bash
cd "$(dirname "$0")"
V="$PWD/vectors"
MAPS="gen:7203 bog_islands crater_lake"
./make_clips_v11.sh "vector:$V/start.vec" "start vector" $MAPS &
./make_clips_v11.sh "vector:$V/all_fixes.vec" "all fixes" $MAPS &
./make_clips_v11.sh "vector:$V/hill_weighted_b4.vec" "hill importance-weighted" $MAPS &
wait
./make_clips_v11.sh "vector:$V/hill_topk_b4.vec" "hill top-ranked" $MAPS &
./make_clips_v11.sh "macro:prior" "checklist planner" $MAPS &
./make_clips_v11.sh "macro:mcts:4" "MCTS planner" gen:7203 &
wait
echo CLIPS_DONE
