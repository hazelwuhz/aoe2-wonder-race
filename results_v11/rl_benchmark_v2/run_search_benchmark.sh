#!/bin/bash
# Search-method benchmark: MCTS, transfer/reinforce, GA/EA variants on the same 65 test tasks
# as rl_benchmark_v2. Idempotent: skips outputs that already exist.
set -e
cd "$(dirname "$0")/../.."

BIN=build_v20/aoe2sim
PY=/opt/anaconda3/bin/python3
OUT=results_v11/rl_benchmark_v2
LOG=$OUT/benchmark_search.log
TASKS=results_v11/rl_benchmark/tasks_v2.json

echo "=== Search Benchmark: MCTS / transfer / GA/EA on 65 test tasks ===" >> "$LOG"
echo "Start: $(date)" | tee -a "$LOG"

# Build train/test task spec strings from tasks_v2.json
TEST_TASKS=$($PY -c "
import json
t = json.load(open('$TASKS'))
print(','.join(f\"{x['map']}@{x['seed']}:{x['civ']}\" for x in t['test']))
")
TRAIN_TASKS=$($PY -c "
import json
t = json.load(open('$TASKS'))
print(','.join(f\"{x['map']}@{x['seed']}:{x['civ']}\" for x in t['train']))
")

run_transfer() {
    local METHOD=$1
    local OUTF="$OUT/transfer_${METHOD}.json"
    [ -f "$OUTF" ] && { echo "--- SKIP transfer_$METHOD ---" | tee -a "$LOG"; return; }
    echo "--- START transfer_$METHOD at $(date) ---" | tee -a "$LOG"
    $BIN transfer \
        --method "$METHOD" \
        --train "$TRAIN_TASKS" \
        --test  "$TEST_TASKS" \
        --coords macro \
        --budget 128 \
        --threads 4 \
        --out "$OUTF" \
        2>&1 | tee -a "$LOG"
    echo "--- DONE transfer_$METHOD at $(date) ---" | tee -a "$LOG"
}

run_ea() {
    local VARIANT=$1
    local OUTF="$OUT/ea_${VARIANT}.json"
    [ -f "$OUTF" ] && { echo "--- SKIP ea_$VARIANT ---" | tee -a "$LOG"; return; }
    echo "--- START ea_$VARIANT at $(date) ---" | tee -a "$LOG"
    export AOE_BIN="$PWD/$BIN"
    export AOE_SPLIT="$PWD/$TASKS"
    export AOE_TEST_KEY=test
    $PY analysis/search_v11.py ea --variant "$VARIANT" \
        --budget 128 --threads 4 --name "bench_ea_$VARIANT" \
        2>&1 | tee -a "$LOG"
    # copy from search results
    cp -f "results_v11/search/bench_ea_${VARIANT}.json" "$OUTF" 2>/dev/null || true
    echo "--- DONE ea_$VARIANT at $(date) ---" | tee -a "$LOG"
}

# MCTS: run on each test map individually (--sims 16, 1-h game), aggregate results
run_mcts() {
    local OUTF="$OUT/mcts.json"
    [ -f "$OUTF" ] && { echo "--- SKIP mcts ---" | tee -a "$LOG"; return; }
    echo "--- START mcts at $(date) ---" | tee -a "$LOG"
    $PY - <<'PYEOF' >> "$LOG" 2>&1
import json, subprocess, sys, os
tasks = json.load(open("results_v11/rl_benchmark/tasks_v2.json"))["test"]
bin_path = "build_v20/aoe2sim"
results = []
for t in tasks:
    map_name = t["map"]; seed = t["seed"]
    cmd = [bin_path, "mcts", "--map", map_name, "--seed", str(seed),
           "--wonder", "--sims", "16", "--seconds", "3600"]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=600).decode()
        # parse fitness from output lines
        fitness = None
        for line in out.splitlines():
            if "fitness" in line.lower():
                try: fitness = float(line.split()[-1])
                except: pass
        results.append({"map": map_name, "seed": seed, "civ": t["civ"],
                         "fitness": fitness, "output": out[:200]})
        print(f"mcts {map_name}#{seed} fit={fitness}", flush=True)
    except Exception as e:
        results.append({"map": map_name, "seed": seed, "civ": t["civ"], "fitness": None, "error": str(e)})
        print(f"mcts {map_name}#{seed} ERROR: {e}", flush=True)

fits = [r["fitness"] for r in results if r.get("fitness") is not None]
mean_fit = sum(fits)/len(fits) if fits else 0
out = {"algo": "mcts", "fitness": mean_fit, "games": results}
json.dump(out, open("results_v11/rl_benchmark_v2/mcts.json", "w"))
print(f"mcts done: mean_fitness={mean_fit:.4f} ({len(fits)}/{len(results)} valid)")
PYEOF
    echo "--- DONE mcts at $(date) ---" | tee -a "$LOG"
}

# Run all methods
run_transfer reinforce
run_transfer hill
run_transfer cem
run_ea select
run_ea mutate
run_ea both
run_mcts

echo "=== All search benchmark done: $(date) ===" | tee -a "$LOG"
