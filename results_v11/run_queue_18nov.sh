#!/bin/bash
# Queue of 18 Nov 2026 (after the v16 search): keeps the machine busy.
# 1. Two-hour horizon (user request): start, all fixes, the four random-start finals and two best v11 vectors on the 30 test games,
#    7,200 s instead of 3,600 s, on build_v11x (the engine they were searched on) and on build_v16.
# 2. Actor-critic learning-rate schedules with learning curves (greedy policy on all 30 test games every 32/64 episodes), build_v11x
#    as before: 100x (lr 3.0) decayed 10% per game; 2% per game; 0.5% per game; and the default lr 0.03 held for 512 episodes.
cd "$(dirname "$0")/.."
while pgrep -f run_v16_search.sh >/dev/null || pgrep -f run_q6.sh >/dev/null; do sleep 60; done
L=results_v11/queue18.log
T=$(cat results_v11/tasks_test30.txt)
for B in build_v11x build_v16; do
  ./$B/aoe2sim evalvecs --vectors results_v11/vectors/twohour_vectors.txt --tasks "$T" --seconds 7200 --threads 8 --reach fixed --out results_v11/twohour_$B.jsonl > /dev/null 2>&1
  echo "two-hour $B done $(date)" >> $L
done
export AOE_LIB="$PWD/build_v11x/libaoe2live.dylib" AOE_OUT="$PWD/results_v11/rl" AOE_TASKS="$PWD/results_v11/split_v11.json" AOE_TEST_KEY=test
python3 analysis/rl_suite.py ac --episodes 256 --workers 8 --lr 3.0 --lr-decay 0.9 --lr-decay-every 1 --eval-every 32 --tag lr3.0_pergame0.9 >> $L 2>&1; echo "ac 100x decay 10%/game done $(date)" >> $L
python3 analysis/rl_suite.py ac --episodes 256 --workers 8 --lr 3.0 --lr-decay 0.98 --lr-decay-every 1 --eval-every 32 --tag lr3.0_pergame0.98 >> $L 2>&1; echo "ac 100x decay 2%/game done $(date)" >> $L
python3 analysis/rl_suite.py ac --episodes 512 --workers 8 --lr 3.0 --lr-decay 0.995 --lr-decay-every 1 --eval-every 64 --tag lr3.0_pergame0.995 >> $L 2>&1; echo "ac 100x decay 0.5%/game done $(date)" >> $L
python3 analysis/rl_suite.py ac --episodes 512 --workers 8 --lr 0.03 --eval-every 64 --tag lr0.03_long512 >> $L 2>&1; echo "ac default lr 512 episodes done $(date)" >> $L
echo "ALL_DONE_Q18 $(date)" >> $L
