#!/bin/bash
# RL Benchmark v3 — full algorithm inventory
#
# Sections:
#   1  rl_train  (10): q_tab sarsa_lin q_lin mc_lin fqi_trees lspi ac ac_gae ac_shaped ac_dirichlet
#   2  transfer  (5):  random hill cem spsa reinforce
#   3  macroeval (1):  prior   (scripted baseline, no training)
#   3b macroeval (3):  ac mcts acmcts   -- COMMENTED: mcts/acmcts slow; uncomment to run
#
# Not included here (run per-map, different output format):
#   rl chapter methods (13): ml_full ml_randomized prioritized_sweeping rmax bayesian_mdp
#                             bayes_adaptive posterior_sampling q_learning sarsa sarsa_lambda
#                             reward_shaping gradient_q replay_q
#   pg methods (7):           full_return reward_to_go baseline natural trpo ppo restricted_actor
#   See run_chapter.sh for per-map invocations of the above.
#
# Budget parity:
#   rl_train:  128 episodes × 12 train maps = 1,536 training game simulations
#   transfer:  --budget 128 × 12 train maps = 1,536 candidate-map evaluations (B=8 per iter = 16 iters)
#   macroeval: prior is deterministic (1 game per test map); mcts/acmcts add rollouts per step

set -e
cd "$(dirname "$0")/../.."

BIN=build_v19/aoe2sim
TASKS_JSON=results_v11/rl_benchmark/tasks_v2.json
OUT=results_v11/rl_benchmark_v3
LOG=$OUT/benchmark_v3.log

# Generate comma-separated task specs from tasks_v2.json
TRAIN_SPEC=$(python3 -c "
import json
with open('results_v11/rl_benchmark/tasks_v2.json') as f:
    t = json.load(f)
print(','.join('{map}@{seed}:{civ}'.format(**x) for x in t['train']))
")
TEST_SPEC=$(python3 -c "
import json
with open('results_v11/rl_benchmark/tasks_v2.json') as f:
    t = json.load(f)
print(','.join('{map}@{seed}:{civ}'.format(**x) for x in t['test']))
")
TRAIN_N=$(echo "$TRAIN_SPEC" | tr ',' '\n' | wc -l | tr -d ' ')
TEST_N=$(echo  "$TEST_SPEC"  | tr ',' '\n' | wc -l | tr -d ' ')

echo "=== RL Benchmark v3: 128 eps, 4 workers, combined reward ===" | tee "$LOG"
echo "=== train tasks=$TRAIN_N  test tasks=$TEST_N ===" | tee -a "$LOG"
echo "Start: $(date)" | tee -a "$LOG"

# ==================================================================
# Section 1 — rl_train algorithms (10, same as v2)
# ==================================================================
RL_ALGOS=(q_tab sarsa_lin q_lin mc_lin fqi_trees lspi ac ac_gae ac_shaped ac_dirichlet)
echo "--- Section 1: rl_train (${#RL_ALGOS[@]}) ---" | tee -a "$LOG"
for ALGO in "${RL_ALGOS[@]}"; do
    if [[ -f "$OUT/${ALGO}.json" ]]; then
        echo "--- SKIP rl_train/$ALGO (output exists) ---" | tee -a "$LOG"
        continue
    fi
    echo "--- START rl_train/$ALGO at $(date) ---" | tee -a "$LOG"
    $BIN rl_train \
        --algo "$ALGO" \
        --episodes 128 \
        --workers 4 \
        --reward-mode combined \
        --tasks "$TASKS_JSON" \
        --out "$OUT/${ALGO}.json" \
        2>&1 | tee -a "$LOG"
    echo "--- DONE rl_train/$ALGO at $(date) ---" | tee -a "$LOG"
done

# ==================================================================
# Section 2 — transfer / policy-search algorithms (5)
# --budget 128 candidates; B=8 per iteration → 16 search iterations
# Each candidate evaluated on all TRAIN_N training maps
# ==================================================================
TRANSFER_ALGOS=(random hill cem spsa reinforce)
echo "--- Section 2: transfer (${#TRANSFER_ALGOS[@]}, budget=128) ---" | tee -a "$LOG"
for ALGO in "${TRANSFER_ALGOS[@]}"; do
    if [[ -f "$OUT/transfer_${ALGO}.json" ]]; then
        echo "--- SKIP transfer/$ALGO (output exists) ---" | tee -a "$LOG"
        continue
    fi
    echo "--- START transfer/$ALGO at $(date) ---" | tee -a "$LOG"
    $BIN transfer \
        --method "$ALGO" \
        --train "$TRAIN_SPEC" \
        --test  "$TEST_SPEC" \
        --budget 128 \
        --out "$OUT/transfer_${ALGO}.json" \
        2>&1 | tee -a "$LOG"
    echo "--- DONE transfer/$ALGO at $(date) ---" | tee -a "$LOG"
done

# ==================================================================
# Section 3a — macroeval: prior (scripted checklist, no training)
# ==================================================================
echo "--- Section 3a: macroeval/prior ---" | tee -a "$LOG"
if [[ -f "$OUT/macroeval_prior.json" ]]; then
    echo "--- SKIP macroeval/prior (output exists) ---" | tee -a "$LOG"
else
    echo "--- START macroeval/prior at $(date) ---" | tee -a "$LOG"
    $BIN macroeval \
        --method prior \
        --split A \
        --tasks "$TEST_SPEC" \
        --out "$OUT/macroeval_prior.json" \
        2>&1 | tee -a "$LOG"
    echo "--- DONE macroeval/prior at $(date) ---" | tee -a "$LOG"
fi

# ==================================================================
# Section 3b — macroeval: ac + mcts + acmcts
# ac:     trains actor-critic for 128 episodes then evaluates on test maps
# mcts:   UCT tree search at each macro decision (--sims rollouts per step)
# acmcts: trained AC as prior + tree search
#
# WARNING: mcts/acmcts are SLOW. With --sims 4 and a 1-hour game horizon,
# each test game can take 10–30 min.  On 65 test maps this is 10-32 hours.
# Run on a subset (run_chapter.sh) or overnight.  Uncomment when ready.
# ==================================================================
# echo "--- Section 3b: macroeval/ac at $(date) ---" | tee -a "$LOG"
# $BIN macroeval \
#     --method ac \
#     --split A \
#     --tasks "$TEST_SPEC" \
#     --episodes 128 \
#     --out "$OUT/macroeval_ac.json" \
#     2>&1 | tee -a "$LOG"
#
# echo "--- Section 3b: macroeval/mcts+acmcts at $(date) ---" | tee -a "$LOG"
# $BIN macroeval \
#     --method mcts,acmcts \
#     --split A \
#     --tasks "$TEST_SPEC" \
#     --episodes 128 \
#     --sims 4 \
#     --out "$OUT/macroeval_mcts_acmcts.json" \
#     2>&1 | tee -a "$LOG"

echo "=== All done: $(date) ===" | tee -a "$LOG"
