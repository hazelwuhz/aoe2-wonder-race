#!/usr/bin/env bash
# Rebuild the bundled ruleset files (#182). Needs the aoe2_revised package for mechanics.json
# and a local clone of https://github.com/SiegeEngineers/aoe2techtree for the DE data.
#   experiments/ruleset/make.sh /path/to/aoe2_revised /path/to/aoe2techtree
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
REVISED="${1:?path to aoe2_revised}"
TT="${2:?path to an aoe2techtree clone}"
T="$ROOT/tools/aoe2rules.py"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# patch number, aoe2techtree commit
PATCHES=("177723 daf5fa18de62da1d18d3a1549024314c3d164a4f" "188329 e56728e76b7d08301fba7b18d5f16bc8554c109a")
for p in "${PATCHES[@]}"; do
  set -- $p
  git -C "$TT" show "$2:data/data.json" > "$WORK/data_$1.json"
  git -C "$TT" show "$2:data/locales/en/strings.json" > "$WORK/strings_$1.json"
  python3 "$T" import "$WORK/data_$1.json" --strings "$WORK/strings_$1.json" --patch "$1" --commit "$2" -o "$WORK/de_$1.json"
  python3 "$T" subset "$WORK/de_$1.json" --ids "$HERE/de_ids.json" -o "$HERE/reference_de_$1.json"
done
python3 "$T" catalog "$REVISED/data/mechanics.json" --ids "$HERE/de_ids.json" -o "$HERE/engine_catalog.json"
python3 "$T" matrix "$HERE/engine_catalog.json" "$HERE/reference_de_188329.json" --ids "$HERE/de_ids.json" > "$HERE/matrix.md"
python3 "$T" diff "$WORK/de_177723.json" "$WORK/de_188329.json" > "$HERE/diff_177723_to_188329.md"
