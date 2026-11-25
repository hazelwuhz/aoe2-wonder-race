#!/bin/bash
# Queue B of 18 Nov 2026 (backlog items that need no new code). Starts when the v16b search and the v18 A/B are done;
# runs next to the actor-critic queue (run_queue_18nov.sh). Log: results_v11/queue18b.log.
# 1. Larger minibatch (user: "need a larger batch size"): top-8 hill climbing from all fixes on engine v18, 12 and 24 games per
#    step instead of 6, same split / seed / budget (288 training games) as hill_pool8_b4_v16b_fixes_s5; CEM from all fixes with 12.
# 2. Mired, larger sample (user: herdables, boar deaths, does the scout find stone): the two best v15 vectors and all fixes on
#    10 Mired seeds (7300-7309), engine v18, one hour.
# 3. Random starts run longer (user: "I don't see a plateau yet"): the four random-start searches again on build_v11x with the
#    same seed and random start, 600 training games instead of 288 (deterministic, so the first 288 replay the earlier runs).
cd "$(dirname "$0")/.."
while pgrep -f run_v16_search.sh >/dev/null || pgrep -f run_v18.sh >/dev/null; do sleep 60; done
L=results_v11/queue18b.log
S="python3 analysis/search_v11.py"
echo "start $(date)" >> $L
export AOE_BIN="$PWD/build_v18/aoe2sim"
for MB in 12 24; do
  $S hill --select pool --pool 8 --block 4 --minibatch $MB --budget 288 --threads 8 --seed 5 --start-from fixes --name hill_pool8_b4_mb${MB}_v18_fixes_s5 >> $L 2>&1
  echo "hill top-8 minibatch $MB done $(date)" >> $L
done
$S cem --select pool --pool 8 --block 4 --minibatch 12 --budget 288 --threads 8 --seed 5 --start-from fixes --name cem_pool8_mb12_v18_fixes_s5 >> $L 2>&1
echo "cem top-8 minibatch 12 done $(date)" >> $L
CIVS=(aztecs britons celts chinese goths huns khmer mongols generic aztecs)
T=""; for i in 0 1 2 3 4 5 6 7 8 9; do T="$T${T:+,}mired@730$i:${CIVS[$i]}"; done
./build_v18/aoe2sim evalvecs --vectors results_v11/vectors/best_v15_fixes_s5_s6.txt --tasks "$T" --seconds 3600 --threads 8 --reach fixed --out results_v11/mired10_best_v18.jsonl > /dev/null 2>&1
./build_v18/aoe2sim evalvecs --vectors results_v10/v8_vectors.txt --tasks "$T" --seconds 3600 --threads 8 --reach fixed --out results_v11/mired10_v8_v18.jsonl > /dev/null 2>&1
echo "mired 10 seeds done $(date)" >> $L
export AOE_BIN="$PWD/build_v11x/aoe2sim"
for M in hill random cem spsa; do
  $S $M --select all --block 119 --random-start 1 --budget 600 --threads 8 --name ${M}_all_rs1_600 >> $L 2>&1
  echo "$M random start 600 done $(date)" >> $L
done
echo "ALL_DONE_Q18B $(date)" >> $L
