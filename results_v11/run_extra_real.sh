#!/bin/bash
# 20 Nov 2026: open-ended gathering on the real maps (until the user says pause). Starts when run_master_real.sh has finished its searches; idempotent.
# Dimensions: hyperparameters (step, lambda, minibatch, margin, budget, pool size), selection and block size per searcher, surrogate-reward horizons,
# other train/test map folds, RL learning rates / decay / batch / epsilon / init. Log: results_v11/extra_real.log
cd "$(dirname "$0")/.."
PY=/opt/anaconda3/bin/python3; L=results_v11/extra_real.log
export AOE_BIN="$PWD/build_real/aoe2sim" AOE_SPLIT="$PWD/results_v11/split_real.json" AOE_LIB="$PWD/build_real/libaoe2live.dylib" AOE_TASKS="$PWD/results_v11/split_real.json" AOE_TEST_KEY=test
while ! grep -q "searches done" results_v11/master_real.log; do sleep 300; done
# other map folds: 8 train maps drawn at random from the 20, the rest test (real seeds 0-1 train, 2-5 test)
$PY - <<'PYEOF'
import json,random,os
s=json.load(open("results_v11/split_real.json")); cache=json.load(open("../aoe2_revised/data/named_map_cache_real.json"))["1"]
maps=sorted({k.split("#")[0] for k in cache}); CIVS=["generic","britons","franks","mongols","chinese","celts","goths","aztecs","huns","khmer"]
for f in (1,2,3):
    r=random.Random(2000+f); tm=r.sample(maps,8); te=[m for m in maps if m not in tm]
    mk=lambda ms,ks,b: [{"map":f"{m}#{k}","seed":b+k,"civ":r.choice(CIVS)} for m in ms for k in ks if f"{m}#{k}" in cache]
    tr=mk(tm,(0,1),7100); tt=mk(te,(2,3,4,5),7200)
    json.dump({"train":tr,"test":tt,"screen":tr[:6],"train_maps":tm,"test_maps":te},open(f"results_v11/split_real_f{f}.json","w"))
PYEOF
B="--threads 8 --start-from fixes"
run() { local name=$1; shift; [ -f results_v11/search/$name.json ] && return; $PY analysis/search_v11.py "$@" --name $name >> $L 2>&1; echo "$name done $(date)" >> $L; }
H="hill --select pool --pool 8 --block 4"
for FOLD in 1 2 3; do AOE_SPLIT=$PWD/results_v11/split_real_f$FOLD.json run real_f${FOLD}_hill_pool8 $H --budget 288 $B --seed 5; AOE_SPLIT=$PWD/results_v11/split_real_f$FOLD.json run real_f${FOLD}_random_weighted_b8 random --select weighted --block 8 --budget 288 $B --seed 5; done
for ST in 0.04 0.16 0.3; do run real_hill_step$ST $H --step $ST --budget 288 $B --seed 5; done
for LM in 2 8; do run real_hill_lam$LM $H --lam $LM --budget 288 $B --seed 5; done
for MB in 3 12 24; do run real_hill_mb$MB $H --minibatch $MB --budget 288 $B --seed 5; done
for MG in 0.02 0.05; do run real_hill_margin$MG $H --accept-margin $MG --budget 288 $B --seed 5; done
for K in 4 16 32; do run real_hill_pool$K hill --select pool --pool $K --block 4 --budget 288 $B --seed 5; done
run real_hill_pool8_budget600 $H --budget 600 $B --seed 5
for T in 1200 1800 3000; do run real_hill_pool8_sur$T $H --reward surrogate:$T --budget 288 $B --seed 5; done
for BL in 4 16 32; do run real_random_weighted_b$BL random --select weighted --block $BL --budget 288 $B --seed 5; done
for BL in 4 16; do run real_cem_weighted_b$BL cem --select weighted --block $BL --budget 288 $B --seed 5; run real_spsa_weighted_b$BL spsa --select weighted --block $BL --budget 288 $B --seed 5; done
for D in 0.05 0.2; do run real_spsa_pool8_delta$D spsa --select pool --pool 8 --block 4 --delta $D --budget 288 $B --seed 5; done
for LR in 0.02 0.3; do run real_sgd_pool8_lr$LR sgd --select pool --pool 8 --block 4 --lr $LR --budget 288 $B --seed 5; done
echo "search variants done $(date)" >> $L
# RL learning rates, decay, batch, exploration, initialisation (actor-critic family)
rl() { local tag=$1; shift; [ -f results_v11/rl/real_x_$tag.done ] && return; $PY analysis/rl_suite.py "$@" --episodes 256 --workers 8 --eval-every 64 --tag real_x_$tag >> $L 2>&1; touch results_v11/rl/real_x_$tag.done; echo "rl $tag done $(date)" >> $L; }
for LR in 0.03 0.3 1.5 3.0; do rl ac_lr$LR ac --lr $LR; done
for D in 0.9 0.98; do rl ac_lr3_decay$D ac --lr 3.0 --lr-decay $D --lr-decay-every 8; done
for BT in 4 16; do rl ac_batch$BT ac --batch $BT; done
for EP in 0.05 0.3; do rl ac_eps$EP ac --eps $EP; done
for IN in dirichlet gaussian lognormal exponential poisson; do rl ac_init_$IN ac --init $IN --beta0 0; done
for B0 in 0 1 4; do rl ac_beta0_$B0 ac --beta0 $B0; done
for LR in 0.03 0.3; do rl acshaped_lr$LR ac_shaped --lr $LR; rl acdir_lr$LR ac_dirichlet --lr $LR; done
for SD in 1 2; do for A in ac q_tab sarsa_lin fqi_trees; do rl ${A}_seed$SD $A --seed $SD; done; done
echo "ALL_DONE_EXTRA_REAL $(date)" >> $L
