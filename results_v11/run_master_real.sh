#!/bin/bash
# 19 Nov 2026: 48-hour data-gathering queue on the real saved maps (split_real.json). Idempotent: a search whose results_v11/search/NAME.json
# exists is skipped, so it can be restarted any time. Order: (0) every earlier final vector on the real test games, (1) search methods and
# variants, (2) classical RL and actor-critic. Log: results_v11/master_real.log.
cd "$(dirname "$0")/.."
PY=/opt/anaconda3/bin/python3
export AOE_BIN="$PWD/build_real/aoe2sim" AOE_SPLIT="$PWD/results_v11/split_real.json" AOE_LIB="$PWD/build_real/libaoe2live.dylib"
export AOE_TASKS="$AOE_SPLIT" AOE_TEST_KEY=test
L=results_v11/master_real.log; echo "master start $(date)" >> $L
while pgrep -f run_queue_real.sh >/dev/null; do sleep 120; done
if [ ! -f results_v11/real_eval_finals.jsonl ]; then
  $PY - <<'PYEOF'
import json,glob,os
names=[];vecs=[]
for p in sorted(glob.glob("results_v11/search/*.json")):
    n=os.path.basename(p)[:-5]
    if n.startswith("real_") or n=="bench": continue
    try: v=json.load(open(p))["final_vector"]
    except Exception: continue
    if len(v)==119: names.append(n); vecs.append(v)
open("results_v11/real_finals_vectors.txt","w").write("\n".join(" ".join(repr(float(x)) for x in v) for v in vecs)+"\n")
json.dump(names,open("results_v11/real_finals_names.json","w"))
s=json.load(open("results_v11/split_real.json"))
open("results_v11/real_test_tasks.txt","w").write(",".join(f"{t['map']}@{t['seed']}:{t['civ']}" for t in s["test"]))
print(len(names),"vectors")
PYEOF
  $AOE_BIN evalvecs --vectors results_v11/real_finals_vectors.txt --tasks "$(cat results_v11/real_test_tasks.txt)" --seconds 3600 --threads 8 --reach fixed --out results_v11/real_eval_finals.jsonl > /dev/null 2>&1
  echo "finals on real test done $(date)" >> $L
fi
B="--threads 8 --budget 288 --start-from fixes"
run() { local name=$1; shift; [ -f results_v11/search/$name.json ] && return; $PY analysis/search_v11.py "$@" --name $name >> $L 2>&1; echo "$name done $(date)" >> $L; }
# seeds 6 and 7 of the headline methods (the queue before this one ran seed 5)
for SD in 6 7; do
  run real_hill_pool8_b4_fixes_s$SD hill --select pool --pool 8 --block 4 $B --seed $SD
  run real_random_all_fixes_s$SD random --select all --block 119 $B --seed $SD
  run real_cem_pool8_fixes_s$SD cem --select pool --pool 8 --block 4 --minibatch 12 $B --seed $SD
  run real_spsa_all_fixes_s$SD spsa --select all --block 119 $B --seed $SD
done
# selection rules and block sizes for hill climbing
for BL in 1 2 8 16 32; do run real_hill_uniform_b${BL}_fixes hill --select uniform --block $BL $B --seed 5; done
run real_hill_topk_b4_fixes hill --select topk --block 4 $B --seed 5
run real_hill_thompson_b4_fixes hill --select thompson --block 4 $B --seed 5
run real_hill_all_b119_fixes hill --select all --block 119 $B --seed 5
run real_hill_val4_fixes hill --select pool --pool 8 --block 4 --val 4 $B --seed 5
# other searchers and variants
run real_cem_weighted_b8_fixes cem --select weighted --block 8 $B --seed 5
run real_cem_elitist_pool8_fixes cem --select pool --pool 8 --block 4 --minibatch 12 --cem-elitist $B --seed 5
run real_spsa_weighted_b8_fixes spsa --select weighted --block 8 $B --seed 5
run real_random_uniform_b8_fixes random --select uniform --block 8 $B --seed 5
run real_sgd_pool8_fixes sgd --select pool --pool 8 --block 4 $B --seed 5
run real_phase1_weighted_b4_fixes phase --phase-sets 1 --select weighted --block 4 $B --seed 5
run real_phase4_weighted_b4_fixes phase --phase-sets 4 --select weighted --block 4 $B --seed 5
# random starts (not from all fixes)
for M in "hill --select all --block 119" "random --select all --block 119" "cem --select all --block 119" "spsa --select all --block 119"; do
  set -- $M; run real_$1_all_rs1 $M --random-start 1 --threads 8 --budget 288 --seed 5
done
# surrogate reward (training games cut at 2400 s)
run real_hill_pool8_sur2400_fixes hill --select pool --pool 8 --block 4 --reward surrogate:2400 $B --seed 5
echo "searches done $(date)" >> $L
# classical RL and actor-critic on the macro-action MDP
for A in prior random batch fit_potential q_tab sarsa_lin q_lin mc_lin fqi_trees lspi ac ac_shaped ac_dirichlet; do
  [ -f results_v11/rl/real_$A.done ] && continue
  $PY analysis/rl_suite.py $A --episodes 256 --workers 8 --eval-every 64 --tag real_$A >> $L 2>&1; touch results_v11/rl/real_$A.done
  echo "rl $A done $(date)" >> $L
done
echo "ALL_DONE_MASTER_REAL $(date)" >> $L
