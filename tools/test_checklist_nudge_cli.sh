#!/bin/bash
# Checks for the checklist-override logging and --checklist-nudge (issue #136).
# Part 1 needs only the binary. Part 2 also needs the aoe2_revised data folder;
# it plays one short generated-map game per arm to check that the new JSON
# fields are written. Part 2's numbers are a field check, not results.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
AOE2SIM="${AOE2SIM:-$HERE/build/aoe2sim}"
TMP="$(mktemp -d)"
trap 'rm -rf -- "$TMP"' EXIT

expect_fail() {
    local message="$1"
    shift
    set +e
    local out
    out="$("$AOE2SIM" "$@" 2>&1)"
    local rc=$?
    set -e
    if [[ "$rc" -ne 1 ]] || [[ "$out" != *"$message"* ]]; then
        echo "FAIL: $* returned rc=$rc, wanted 1 and '$message'; got: $out" >&2
        exit 1
    fi
}

# Part 1: argument checks (no data needed).
expect_fail "must be on or off" rl_train --algo q_tab --checklist-nudge maybe
expect_fail "no checklist head start" rl_train --algo prior --checklist-nudge off
expect_fail "no checklist head start" rl_train --algo behavioral_cloning --checklist-nudge off
expect_fail "applies only to" rl_train --algo q_tab --prior-bonus-init 1
expect_fail "must be finite" rl_train --algo ac_gae --prior-bonus-init inf
expect_fail "sets the starting bonus to 0" rl_train --algo reinforce --checklist-nudge off --prior-bonus-init 1
expect_fail "must be on or off" macroeval --checklist-nudge sideways
expect_fail "must be a finite number" macroeval --prior-bonus-init abc
expect_fail "sets the actor's starting bonus to 0" macroeval --method ac --checklist-nudge off --prior-bonus-init 2
echo "part 1: argument checks passed"

# Part 2: output fields (needs aoe2_revised next to the repo, or AOE2_REVISED_DIR at build time).
set +e
"$AOE2SIM" rl_train --algo prior --episodes 1 --workers 1 --tasks /nonexistent >/dev/null 2>"$TMP/probe.txt"
set -e
if grep -q "cannot open .*macro_actions.json" "$TMP/probe.txt"; then
    echo "part 2 skipped: simulator data (aoe2_revised) not found"
    exit 0
fi

cat > "$TMP/tasks.json" <<'JSON'
{"train": [{"map": "gen", "seed": 7000, "civ": "generic"}],
 "test":  [{"map": "gen", "seed": 7001, "civ": "generic"}]}
JSON
for nudge in on off; do
    "$AOE2SIM" rl_train --algo q_tab --episodes 1 --workers 1 --horizon 600 --tasks "$TMP/tasks.json" \
        --test-key test --checklist-nudge "$nudge" --out "$TMP/q_tab_$nudge.json" >/dev/null
    "$AOE2SIM" rl_train --algo ac_gae --episodes 2 --workers 1 --horizon 600 --tasks "$TMP/tasks.json" \
        --test-key test --checklist-nudge "$nudge" --out "$TMP/ac_gae_$nudge.json" >/dev/null
    "$AOE2SIM" macroeval --method prior,mcts --tasks gen@7001:generic --seconds 600 --reach fixed \
        --checklist-nudge "$nudge" --out "$TMP/macro_$nudge.json" >/dev/null
done
python3 - "$TMP" <<'PY'
import json, math, sys
tmp = sys.argv[1]
for nudge in ("on", "off"):
    for algo in ("q_tab", "ac_gae"):
        d = json.load(open(f"{tmp}/{algo}_{nudge}.json"))
        assert d["behavior_policy"]["checklist_nudge"] == nudge, (algo, nudge)
        if algo == "ac_gae":
            want = 2.0 if nudge == "on" else 0.0
            assert d["behavior_policy"]["prior_bonus_init"] == want and d["beta_start"] == want, (algo, nudge)
        assert d["training_checklist"]["decisions"] > 0, (algo, nudge)
        game = d["evals"][-1]["games"][0]
        c = game["checklist"]
        assert c["decisions"] == c["checklist_illegal"] + c["checklist_forced"] + c["choice_decisions"]
        assert 0 <= c["overrides"] <= c["choice_decisions"]
        assert c["explored_decisions"] == 0, "evaluation is greedy"
        assert len(game["override_action_counts"]) == d["A"]
        assert sum(game["override_action_counts"]) == c["overrides"]
    m = json.load(open(f"{tmp}/macro_{nudge}.json"))
    assert m["reach"] == "fixed" and m["checklist_nudge"] == nudge
    prior_game = m["algos"]["prior"]["games"][0]
    assert prior_game["checklist"]["overrides"] == 0, "the checklist never overrides itself"
    assert "prior_override_rate" in m["algos"]["mcts"]["games"][0]
print("part 2: output fields present (600 s field check; not results)")
PY
