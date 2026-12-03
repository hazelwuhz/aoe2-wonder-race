#!/usr/bin/env bash
# Named-map check for #104 and #107. Requires the imported editor seed-0 maps.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "usage: bash tools/check_ferry_regression.sh SIMULATOR MAP_CACHE SHARED_VECTOR OUTPUT_DIR" >&2
    exit 2
fi
simulator=$1
export AOE_REAL_MAP_CACHE=$2
shared_vector=$3
output_dir=$4
mkdir -p "$output_dir"
"$simulator" startvec > "$output_dir/vectors.txt"
cat "$shared_vector" >> "$output_dir/vectors.txt"
"$simulator" evalvecs \
    --tasks 'nile_delta#0@7000:aztecs,migration#0@7000:aztecs' \
    --vectors "$output_dir/vectors.txt" --seconds 3600 --reach fixed --threads 2 \
    --out "$output_dir/ferry.jsonl"
jq -cs 'map({
    candidate: .cand,
    map: .game.map,
    age: .game.age,
    wood: .game.gathered[1],
    unloads: (.game.commands["transport:unload"][1] // 0)
})' "$output_dir/ferry.jsonl" | tee "$output_dir/ferry-summary.json"
# The repaired matches make at most two crossings. Four allows ordinary
# retries while catching the historical hundreds of repeated unload orders.
jq -e 'length == 4 and
    ([.[] | [.candidate,.map]] | unique | length) == 4 and
    all(.[]; .wood > 0 and .unloads <= 4)' "$output_dir/ferry-summary.json" >/dev/null
