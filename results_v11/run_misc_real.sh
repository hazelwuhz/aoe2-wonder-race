#!/bin/bash
# 19 Nov 2026: the single-game C++ methods (rl, pg, mcts, ac, wondersearch, prior, boom, hill, cem) on 6 real test maps, one core, 1 h Wonder races.
# stdout goes to results_v11/real_misc/<cmd>_<method>_<map>.txt; skipped if present. Log: results_v11/misc_real.log
cd "$(dirname "$0")/.."
B=$PWD/build_real/aoe2sim; D=results_v11/real_misc; mkdir -p $D; L=results_v11/misc_real.log
SLOW="alpine_lakes#2 graupel#2"  # MCTS 8 sims took 2 h per 1-h game, so only two maps
MAPS="alpine_lakes#2 graupel#2 mired#2 shipwreck#2 pacific_islands#2 salt_marsh#2"
go() { local tag=$1; local m=$2; shift 2; local f="$D/${tag}_${m/\#/_s}.txt"; [ -s "$f" ] && return; "$B" "$@" --map "$m" --seed 7000 --wonder --seconds 3600 > "$f" 2>&1; echo "$tag $m done $(date)" >> $L; }
for m in $SLOW; do go mcts8 $m mcts --sims 8; go ac4 $m ac --episodes 4; done
for m in $MAPS; do
  for x in prior boom; do go $x $m $x; done
  for w in hill cem fd regression restricted; do go ws_$w $m wondersearch --method $w; done
  for r in ml_full ml_randomized prioritized_sweeping rmax bayesian_mdp bayes_adaptive posterior_sampling q_learning sarsa sarsa_lambda reward_shaping gradient_q replay_q; do go rl_$r $m rl --method $r; done
  for p in full_return reward_to_go baseline natural trpo ppo restricted_actor; do go pg_$p $m pg --method $p; done
done
for m in $MAPS; do for x in hill cem; do go $x $m $x; done; done
echo "ALL_DONE_MISC_REAL $(date)" >> $L
