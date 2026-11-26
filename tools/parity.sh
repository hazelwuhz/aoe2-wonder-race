#!/bin/bash
# Event-stream parity: C++ aoe2sim vs Python MacroEnv prior rule. Usage: tools/parity.sh SEED [--wonder]
# Set AOE2SIM to choose the executable and AOE2_REVISED_DIR to choose the reference package.
set -e
HERE="$(cd "$(dirname "$0")/.." && pwd)"; SEED="${1:-7000}"; W="${2:-}"; T="$(mktemp -d)"
trap 'rm -rf -- "$T"' EXIT
flags=()
if [[ "$W" == "--wonder" ]]; then flags+=("$W"); fi
"${AOE2SIM:-$HERE/build_native/aoe2sim}" prior --seed "$SEED" "${flags[@]}" --tick 0.5 --legacy 1 --events "$T/c.txt" >/dev/null
if [[ -n "${AOE2_REVISED_DIR:-}" ]]; then
    package_parent="$(cd "$AOE2_REVISED_DIR/.." && pwd)"
    export PYTHONPATH="$package_parent${PYTHONPATH:+:$PYTHONPATH}"
else
    export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$HERE/.."
fi
python3 - "$SEED" "$W" "$T/p.txt" <<'PY'
import sys
from aoe2_revised.macro_actions import MacroEnv
seed,w,out=int(sys.argv[1]),sys.argv[2]=="--wonder",sys.argv[3]
sec=3600.0 if w else 300.0
env=MacroEnv(seed,horizon=max(1800.0,sec),interval=20.0,tick=0.5,play_to_wonder=w); env.run_prior(sec)
open(out,"w").write("".join(f"{e.kind}\t{int(round(e.time*1e6))}\t{e.actor}\n" for e in env.sim.events))
PY
if diff -q "$T/c.txt" "$T/p.txt" >/dev/null; then
    echo "seed $SEED $W: identical ($(wc -l <"$T/p.txt") events)"
else
    echo "seed $SEED $W: DIFFERENT"
    diff "$T/c.txt" "$T/p.txt" | sed -n '1,6p'
    exit 1
fi
