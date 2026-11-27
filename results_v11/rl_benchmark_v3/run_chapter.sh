#!/bin/bash
# Chapter RL and policy-gradient methods — per-map evaluation
#
# These subcommands run on a single map/seed each and produce text output;
# they are NOT compatible with the --tasks batch interface of rl_train or macroeval.
#
# rl  --method METHOD: 13 chapter RL methods (MDP algorithms from Ch. 7-9)
# pg  --method METHOD: 7 policy-gradient methods (Ch. 13)
#
# This script loops over the 12 benchmark maps × every rl + pg method and writes
# stdout to individual files in $OUT/rl/ and $OUT/pg/.
#
# Runtime: each game is ~1 s.  12 maps × (13+7) methods = 240 runs ≈ 4 min.
# Note: q_tab/sarsa/etc. in the rl subcommand use a *different* state/action
# representation than rl_train (original chapter formulations, not macro-action).
# Results are not directly comparable to Section 1 of run.sh.

set -e
cd "$(dirname "$0")/../.."

BIN=build_v19/aoe2sim
OUT=results_v11/rl_benchmark_v3
LOG=$OUT/benchmark_chapter.log
mkdir -p "$OUT/rl" "$OUT/pg"

# 12 training maps (same as tasks_v2.json "train" key)
MAPS=(
    "crater:chinese:7000"
    "volcanic_island:mongols:7000"
    "pilgrims:aztecs:7000"
    "migration:chinese:7000"
    "gen:chinese:7002"
    "gen:goths:7001"
    "alpine_lakes:aztecs:7000"
    "border_dispute:goths:7000"
    "enclosed:aztecs:7000"
    "socotra:generic:7000"
    "dorothea_quarry:britons:7000"
    "graupel:aztecs:7000"
)

RL_METHODS=(
    ml_full ml_randomized prioritized_sweeping rmax
    bayesian_mdp bayes_adaptive posterior_sampling
    q_learning sarsa sarsa_lambda reward_shaping gradient_q replay_q
)

PG_METHODS=(
    full_return reward_to_go baseline natural trpo ppo restricted_actor
)

echo "=== Chapter methods benchmark: $(date) ===" | tee "$LOG"

for MAP_SPEC in "${MAPS[@]}"; do
    MAP=$(echo "$MAP_SPEC" | cut -d: -f1)
    CIV=$(echo "$MAP_SPEC" | cut -d: -f2)
    SEED=$(echo "$MAP_SPEC" | cut -d: -f3)

    for METHOD in "${RL_METHODS[@]}"; do
        OUT_FILE="$OUT/rl/${METHOD}_${MAP}_${SEED}.txt"
        if [[ -f "$OUT_FILE" ]]; then continue; fi
        echo "rl/$METHOD  $MAP@$SEED ($CIV)" | tee -a "$LOG"
        $BIN rl \
            --method "$METHOD" \
            --map "$MAP" \
            --seed "$SEED" \
            --civ "$CIV" \
            --wonder \
            > "$OUT_FILE" 2>&1
    done

    for METHOD in "${PG_METHODS[@]}"; do
        OUT_FILE="$OUT/pg/${METHOD}_${MAP}_${SEED}.txt"
        if [[ -f "$OUT_FILE" ]]; then continue; fi
        echo "pg/$METHOD  $MAP@$SEED ($CIV)" | tee -a "$LOG"
        $BIN pg \
            --method "$METHOD" \
            --map "$MAP" \
            --seed "$SEED" \
            --civ "$CIV" \
            --wonder \
            > "$OUT_FILE" 2>&1
    done
done

echo "=== Done: $(date) ===" | tee -a "$LOG"
