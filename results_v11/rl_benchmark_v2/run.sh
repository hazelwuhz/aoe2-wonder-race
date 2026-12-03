#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
BIN=build_v20/aoe2sim
TASKS=results_v11/rl_benchmark/tasks_v2.json
OUT=results_v11/rl_benchmark_v2
LOG=$OUT/benchmark_v2.log
ALGOS=(q_tab sarsa_lin q_lin mc_lin fqi_trees lspi ac ac_gae ac_shaped ac_dirichlet reinforce random_legal dyna_q prioritized_replay_lin behavioral_cloning dagger)

echo "=== RL Benchmark v2: 128 eps, 4 workers, 65 eval maps, combined reward ===" >> "$LOG"
echo "Resume: $(date)" | tee -a "$LOG"
for ALGO in "${ALGOS[@]}"; do
    if [ -f "$OUT/${ALGO}.json" ]; then
        echo "--- SKIP $ALGO (already done) ---" | tee -a "$LOG"
        continue
    fi
    echo "--- START $ALGO at $(date) ---" | tee -a "$LOG"
    $BIN rl_train \
        --algo "$ALGO" \
        --episodes 128 \
        --workers 4 \
        --reward-mode combined \
        --tasks "$TASKS" \
        --out "$OUT/${ALGO}.json" \
        2>&1 | tee -a "$LOG"
    echo "--- DONE $ALGO at $(date) ---" | tee -a "$LOG"
done
echo "=== All done: $(date) ===" | tee -a "$LOG"
