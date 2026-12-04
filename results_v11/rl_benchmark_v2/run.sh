#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."

BIN=${WONDER_RL_BIN:-build_v20/aoe2sim}
TASKS=${WONDER_RL_TASKS:?Set WONDER_RL_TASKS to a verified Scenario Editor split}
OUT=${WONDER_RL_OUT:?Set WONDER_RL_OUT to a new benchmark directory}
: "${AOE_REAL_MAP_CACHE:?Set AOE_REAL_MAP_CACHE to the verified editor map cache}"
: "${WONDER_EDITOR_MANIFEST:?Set WONDER_EDITOR_MANIFEST to the matching editor-cache-audit.json}"
LOG=$OUT/benchmark_v2.log
ALGOS=(q_tab sarsa_lin q_lin mc_lin fqi_trees lspi ac ac_gae ac_shaped ac_dirichlet reinforce random_legal dyna_q prioritized_replay_lin behavioral_cloning dagger)

python3 - "$TASKS" "$OUT" "$AOE_REAL_MAP_CACHE" "$WONDER_EDITOR_MANIFEST" "$BIN" <<'PY'
import hashlib, json, re, sys
from pathlib import Path

tasks, out, cache, manifest, engine = map(Path, sys.argv[1:])

def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

maps = json.loads(manifest.read_text())
cache_digest = sha256(cache)
if cache_digest != maps['cache_sha256']:
    sys.exit('Editor cache does not match the manifest')
seen = {}
split = json.loads(tasks.read_text())
for phase in ('train', 'test'):
    if not split[phase]:
        sys.exit(f'Empty {phase} split')
    for task in split[phase]:
        key = task['map']
        if not re.fullmatch(r'[a-z0-9_]+#[0-9]+', key) or key not in maps['map_files']:
            sys.exit(f'Unknown editor map key {key}')
        if key in maps['modes']['1']['zero_wood']:
            sys.exit(f'No imported wood on {key}')
        digest = maps['map_files'][key]['solo_layout_sha256']
        if digest in seen and seen[digest] != (phase, key):
            sys.exit(f'Duplicate layout {key} and {seen[digest][1]}')
        seen[digest] = phase, key
receipt = out / 'RUN_INPUTS.json'
identity = json.dumps({'engine': sha256(engine), 'tasks': sha256(tasks), 'map_cache': cache_digest,
                       'worker_count': 4, 'episodes': 128, 'reward_mode': 'combined'}, sort_keys=True)
if receipt.exists():
    if receipt.read_text() != identity:
        sys.exit(f'Benchmark inputs changed in {out}')
else:
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        sys.exit(f'Unverified historical results in {out}; choose a new directory')
    receipt.write_text(identity)
PY

verify_result() {
    python3 - "$1" "$2" "$TASKS" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path

filename, algo, tasks = sys.argv[1:]
result = json.loads(Path(filename).read_text())
expected = Counter((g['map'], g['seed'], g['civ']) for g in json.loads(Path(tasks).read_text())['test'])
evaluation = result['evals'][-1]
actual = Counter((g['map'], g['seed'], g['civ']) for g in evaluation['games'])
if result['algo'] != algo or algo != 'random_legal' and evaluation['episodes'] != 128 or actual != expected:
    sys.exit(f'{filename} does not contain the requested completed evaluation')
PY
}

for algo in "${ALGOS[@]}"; do
    output=$OUT/$algo.json
    if [[ -f "$output" ]]; then
        verify_result "$output" "$algo"
        echo "--- SKIP $algo (verified) ---" | tee -a "$LOG"
        continue
    fi
    temporary=$(mktemp "$OUT/$algo.XXXXXX")
    trap 'rm -f -- "$temporary"' EXIT
    echo "--- START $algo at $(date) ---" | tee -a "$LOG"
    "$BIN" rl_train --algo "$algo" --episodes 128 --workers 4 --reward-mode combined \
         --tasks "$TASKS" --test-key test --out "$temporary" 2>&1 | tee -a "$LOG"
    verify_result "$temporary" "$algo"
    mv -- "$temporary" "$output"
    trap - EXIT
    echo "--- DONE $algo at $(date) ---" | tee -a "$LOG"
done
