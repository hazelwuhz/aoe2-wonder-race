#!/bin/bash
# Native build without cmake (paths with spaces are fine).
# Usage: tools/build_native.sh [outdir]   default: build_native/
# Produces aoe2sim, selftest and libaoe2live.{dylib,so}.
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$HERE/build_native}"
DATA_ROOT="$(cd "${AOE2_REVISED_DIR:-$HERE/../aoe2_revised}" && pwd)"
mkdir -p "$OUT"
CXX=(c++)
CLT=/Library/Developer/CommandLineTools
# macOS without an accepted Xcode license: call the Command Line Tools compiler directly.
[ -x $CLT/usr/bin/clang++ ] && CXX=($CLT/usr/bin/clang++ -isysroot $CLT/SDKs/MacOSX.sdk)
FLAGS=(-std=c++17 -O2 -ffp-contract=off "-I$HERE/src" "-DAOE2_REVISED_DIR=\"$DATA_ROOT\"")
SRCS=(); for f in world named_maps engine engine_ai policy policy_grad rl_chapter online_ch9 snapshot commands command_log; do SRCS+=("$HERE/src/$f.cpp"); done
EXT=so; [ "$(uname)" = Darwin ] && EXT=dylib
"${CXX[@]}" "${FLAGS[@]}" "$HERE/src/main.cpp" "${SRCS[@]}" -o "$OUT/aoe2sim" -lpthread
"${CXX[@]}" "${FLAGS[@]}" "$HERE/src/selftest.cpp" "${SRCS[@]}" -o "$OUT/selftest" -lpthread
"${CXX[@]}" "${FLAGS[@]}" -fPIC -shared "${SRCS[@]}" "$HERE/src/live_api.cpp" -o "$OUT/libaoe2live.$EXT"
echo "built in $OUT"
