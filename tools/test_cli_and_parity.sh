#!/bin/bash
# End-to-end CLI, data-root, evalvecs, and parity exit-code regression checks (#2, #4, #5, #14).
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
AOE2SIM="${AOE2SIM:-$HERE/build-local/aoe2sim}"
export AOE2_REVISED_DIR="${AOE2_REVISED_DIR:-/home/w/strategy-games-ai/aoe2_revised}"

TMP="$(mktemp -d)"
trap 'rm -rf -- "$TMP"' EXIT

# 1. Issue #14: invalid --snap-every must exit 1 before starting evaluation
for bad_snap in 0 -1 nan inf junk 5abc 1e999; do
    set +e
    out="$("$AOE2SIM" prior --seed 7000 --seconds 20 --snap-every "$bad_snap" 2>&1)"
    rc=$?
    set -e
    if [[ "$rc" -ne 1 ]] || [[ "$out" != *"--snap-every must be positive"* ]]; then
        echo "FAIL #14: --snap-every $bad_snap returned rc=$rc out=$out" >&2
        exit 1
    fi
done

# 2. Issue #5: evalvecs fails fast (rc=1) on unwritable --out and succeeds (rc=0) on writable --out
"$AOE2SIM" startvec > "$TMP/start.vec"
set +e
bad_eval="$("$AOE2SIM" evalvecs --vectors "$TMP/start.vec" --tasks 'gen@7000:aztecs' --seconds 20 --threads 1 --out "$TMP/no_such_dir/out.jsonl" 2>&1)"
rc_bad=$?
set -e
if [[ "$rc_bad" -ne 1 ]] || [[ "$bad_eval" != *"evalvecs: cannot open output file"* ]]; then
    echo "FAIL #5 (unwritable): rc=$rc_bad out=$bad_eval" >&2
    exit 1
fi

"$AOE2SIM" evalvecs --vectors "$TMP/start.vec" --tasks 'gen@7000:aztecs' --seconds 20 --threads 1 --out "$TMP/ok.jsonl" >/dev/null
test -s "$TMP/ok.jsonl"
grep -q '"cand":0' "$TMP/ok.jsonl"

# A requested interval smaller than the engine tick can only sample observed states.
timeout 15 "$AOE2SIM" evalvecs --vectors "$TMP/start.vec" --tasks 'gen@7000:aztecs' \
    --seconds 60 --threads 1 --keep-snaps --snap-every 1e-300 --out "$TMP/tiny-vector.jsonl"
timeout 15 "$AOE2SIM" macroeval --method prior --tasks 'gen@7000:aztecs' \
    --seconds 60 --threads 1 --keep-snaps --snap-every 1e-300 --out "$TMP/tiny-macro.json"
jq -e '[.game.snaps[].t] | length > 0 and length <= 120 and . == (unique | sort)' "$TMP/tiny-vector.jsonl" >/dev/null
jq -e '[.algos.prior.games[0].snaps[].t] == [20, 40, 60]' "$TMP/tiny-macro.json" >/dev/null

# A missing editor map must not look like an ordinary unfinished match.
printf '%s\n' '{"1":{}}' > "$TMP/empty-map-cache.json"
tasks='gen@7000:aztecs,land_madness#0@7000:aztecs'
set +e
AOE_REAL_MAP_CACHE="$TMP/empty-map-cache.json" "$AOE2SIM" evalvecs \
    --vectors "$TMP/start.vec" --tasks "$tasks" --seconds 20 --threads 1 --out "$TMP/partial.jsonl"
rc_vector=$?
AOE_REAL_MAP_CACHE="$TMP/empty-map-cache.json" "$AOE2SIM" macroeval \
    --method prior --tasks "$tasks" --seconds 20 --threads 1 --out "$TMP/partial-macro.json"
rc_macro=$?
set -e
[[ "$rc_vector" -eq 1 && "$rc_macro" -eq 1 ]]
jq -es 'map(.game.status) == ["played", "failed"]' "$TMP/partial.jsonl" >/dev/null
jq -e '(.algos.prior.games|map(.status)) == ["played", "failed"]' "$TMP/partial-macro.json" >/dev/null

# Failed training matches must stop search. Failed evaluation matches must reach the caller.
played='gen@7000:aztecs'
missing='land_madness#0@7000:aztecs'
set +e
AOE_REAL_MAP_CACHE="$TMP/empty-map-cache.json" "$AOE2SIM" playtasks \
    --train "$tasks" --seconds 20 --threads 1 --out "$TMP/playtasks.json"
rc_play=$?
AOE_REAL_MAP_CACHE="$TMP/empty-map-cache.json" "$AOE2SIM" transfer \
    --method random --train "$tasks" --test "$played" --budget 1 --seconds 20 --threads 1 --out "$TMP/train-fail.json"
rc_train=$?
AOE_REAL_MAP_CACHE="$TMP/empty-map-cache.json" "$AOE2SIM" transfer \
    --method random --train "$played" --test "$missing" --budget 1 --seconds 20 --threads 1 --out "$TMP/test-fail.json"
rc_test=$?
set -e
[[ "$rc_play" -eq 1 && "$rc_train" -eq 1 && "$rc_test" -eq 1 ]]
jq -e '([.games[].status] == ["played", "failed"])' "$TMP/playtasks.json" >/dev/null
jq -e '.status == "failed" and .phase == "train" and ([.games[].status] == ["played", "failed"]) and (has("best_vector")|not)' \
    "$TMP/train-fail.json" >/dev/null
jq -e '.status == "failed" and .train.best[0].status == "played" and .test.best[0].status == "failed"' \
    "$TMP/test-fail.json" >/dev/null
"$AOE2SIM" transfer --method random --train "$played" --test 'gen@7001:aztecs' \
    --budget 1 --seconds 20 --threads 1 --out "$TMP/transfer-ok.json"
jq -e '.status == "played" and .test.best[0].status == "played"' "$TMP/transfer-ok.json" >/dev/null

# 3. Issue #4: prior launched from outside the repository root succeeds using configured AOE2_REVISED_DIR
smoke_out="$(cd "$TMP" && "$AOE2SIM" prior --seed 7000 --seconds 300 --tick 0.5 --legacy 1)"
grep -q '^events 566$' <<<"$smoke_out"

# A command-wide civilization supplies the default for tasks without their own civilization.
"$AOE2SIM" playtasks --train 'gen@7000:aztecs,gen@7000:generic,gen@7000' \
    --civ franks --seconds 20 --threads 1 --out "$TMP/mixed-civs.json"
jq -e '[.games[].civ] == ["aztecs", "generic", "franks"]' "$TMP/mixed-civs.json" >/dev/null
"$AOE2SIM" transfer --method random --train 'gen@7000:aztecs' --test 'gen@7001:britons,gen@7002' \
    --budget 1 --civ franks --seconds 20 --threads 1 --out "$TMP/transfer-civs.json"
jq -e '.train.best[0].civ == "aztecs" and ([.test.best[].civ] == ["britons", "franks"])' \
    "$TMP/transfer-civs.json" >/dev/null

# 4. Issue #2: tools/parity.sh exits 0 on identical streams and exits 1 printing DIFFERENT on mismatch
match_out="$(AOE2SIM="$AOE2SIM" "$HERE/tools/parity.sh" 7000)"
grep -q 'identical (566 events)' <<<"$match_out"

cat > "$TMP/aoe2sim_mismatch" <<EOF
#!/bin/bash
"$AOE2SIM" "\$@"
for ((i=1; i<=\$#; i++)); do
    if [[ "\${!i}" == "--events" ]]; then
        next=\$((i+1))
        printf 'injected_mismatch\t999999\tnone\n' >> "\${!next}"
    fi
done
EOF
chmod +x "$TMP/aoe2sim_mismatch"

set +e
diff_out="$(AOE2SIM="$TMP/aoe2sim_mismatch" "$HERE/tools/parity.sh" 7000 2>&1)"
rc_diff=$?
set -e
if [[ "$rc_diff" -ne 1 ]] || [[ "$diff_out" != *"DIFFERENT"* ]]; then
    echo "FAIL #2 (mismatch): rc=$rc_diff out=$diff_out" >&2
    exit 1
fi

# With zero search simulations, MCTS uses its rollout policy on every decision.
"$AOE2SIM" macroeval --method prior,mcts --tasks 'gen@7000:aztecs' \
    --seconds 60 --sims 0 --threads 1 --out "$TMP/decision-counts.json"
jq -e '[.algos.prior.games[0], .algos.mcts.games[0]] |
    all(.[]; .status == "played" and .decisions == 3 and .disagree == 0)' \
    "$TMP/decision-counts.json" >/dev/null

# Forward search is a separate benchmark method and emits the usual match records.
"$AOE2SIM" macroeval --method prior,forward_two --tasks 'gen@7000:aztecs' \
    --seconds 20 --threads 1 --out "$TMP/forward-two.json"
jq -e '[.algos.prior.games[0], .algos.forward_two.games[0]] |
    all(.[]; .status == "played" and .decisions == 1)' "$TMP/forward-two.json" >/dev/null

echo "test_cli_and_parity: all checks (#2, #4, #5, #14) passed"
