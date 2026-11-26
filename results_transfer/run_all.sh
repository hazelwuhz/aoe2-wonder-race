#!/bin/bash
# Transfer + micro benchmark, C++ engine. 15 Nov 2026.
# Each line: split coords method. 3 searches at a time, 3 threads each.
set -euo pipefail
cd "$(dirname "$0")/.."
R=results_transfer
jobs=""
for spec in "A all" "A micro" "B all"; do
  set -- $spec
  for m in random hill cem spsa reinforce; do jobs+="$1 $2 $m"$'\n'; done
done
printf "%s" "$jobs" | xargs -P 3 -L 1 sh -c './build_native/aoe2sim transfer --split $0 --coords $1 --method $2 --budget 40 --threads 3 --out '"$R"'/$0_$1_$2.json > '"$R"'/$0_$1_$2.txt 2>&1'
echo ALL_DONE
