# How often each method overrides the hand-written checklist (issue #136)

The macro-action checklist ("the prior", `MacroEnv::prior_index()` in
`src/policy.cpp`) is the scripted build order. Every method below starts with a
head start toward it. The paper review (Appendix A §4.4 of the handoff) found
that nine RL and planning methods have identical factorial outcomes, which
suggests they played the checklist in every game. This folder measures that
directly and adds a way to remove the head start.

## What counts as an override

At each macro decision (one every 20 game seconds), the engine now records the
checklist's action in that state next to the action the method chose. An
**override** is a decision where they differ. The **override rate** is
overrides divided by *choice decisions*: decisions where the checklist's
action was legal and at least one other action was legal too. Decisions where
only one action was legal, or where the checklist's action was not legal, are
counted separately and left out of the rate. Evaluation games are greedy
(no epsilon), so every override in them is the method's own choice.

Code: `src/prior_override.hpp` (counter), `src/rl_train.cpp` (all `rl_train`
methods), `src/main.cpp` (`macroeval` methods).

Output fields:
- `rl_train`: each evaluation game has `checklist` (counts and
  `override_rate`), `prior_override_rate`, and `override_action_counts`
  (which action was chosen instead, per action index). Each evaluation has a
  pooled `prior_override_rate`, `prior_override_rate_game_mean` and
  `games_with_override`. The run has `training_checklist` for its training
  games, where `policy_override_rate` leaves out epsilon-exploration draws.
- `macroeval`: each game has `checklist` and `prior_override_rate`, measured
  against the hand-written checklist even for `acmcts`, whose own `prior` is
  the actor. The older `disagree` field is unchanged; for `acmcts` it counts
  disagreements with the actor, not the checklist.

## Where the head start enters each method (main at a26be11)

| Method | Head start toward the checklist | `--checklist-nudge off` |
| --- | --- | --- |
| `ac`, `ac_gae`, `ac_shaped`, `reinforce` (rl_train) | Softmax logit bonus `beta` on the checklist action, starting at 2.0 and then learned (step 0.03). With untrained weights, greedy evaluation picks the checklist. | `beta` starts at 0 (still learned). `--prior-bonus-init B` sets any start. |
| `ac_dirichlet` (rl_train) | None (`beta` starts at 0; random Dirichlet first-feature weights). | No change. |
| `q_tab`, `dyna_q` (rl_train) | Q starts at 0. Ties within 1e-12 of the best go to the checklist, so every unvisited state plays the checklist. | Ties broken uniformly at random among the tied legal actions. |
| `q_lin`, `sarsa_lin`, `mc_lin`, `prioritized_replay_lin`, `lspi` (rl_train) | Same tie-break. `lspi` also learns only from games played by the checklist with epsilon 0.3. | Uniform tie-break. The `lspi` training data is unchanged. |
| `fqi_trees` (rl_train) | Picks the checklist when its predicted value is within 1e-9 of the best; trains on checklist-played games with epsilon 0.3. | Uniform tie-break. Training data unchanged. |
| `behavioral_cloning`, `dagger` | They imitate the checklist by design. | Rejected (nothing to remove). |
| `mcts` (macroeval) | Expands the checklist's action first at every node, and rolls out with the checklist past the search depth. With the default 4 simulations, the root tries the checklist plus 3 other actions. | Checklist no longer expanded first. Rollouts still follow the checklist (that is the rollout policy, a separate factor in #40). |
| `acmcts` (macroeval) | Same, with the trained actor in the checklist's place; the actor starts with the +2 bonus. | Actor not expanded first; actor starts with no bonus. |
| `ac` (macroeval) | Actor starts with the +2 bonus. | Starts at 0. |
| `rollout_one`, `forward_two`, `open_loop_three`, `branch_bound_two`, `sampled_successors` (macroeval) | No preference at the root (ties go to the lowest action index); continuations follow the checklist. | No change. |

Not on main, so not covered yet: `natural_pg`, `trpo`, `ppo` (`run_pg_family`
in `src/rl_train.cpp` on `wip/transfer-1v1-duel-and-handoff`, which also starts
`beta` at 2.0) and the `pw`, `dpw`, `pomcp`, `despot` planner variants used by
the tournament runners. `run_pg_family` plays through the same
`run_round`/`evaluate` path, so it gets the override fields once that code
reaches main; its `beta = 2.0` start needs the same `prior_bonus_init` wiring.

## What the committed results already show

Tournament round 1 (24 algorithms, 8 evaluation maps at map seed 0,
`TOURNAMENT_24_SUMMARY.json` on `results/tournament-24-seed0`): `rl_trpo`,
`rl_reinforce`, `rl_ppo`, `rl_natural_pg` and `rl_ac_gae` all have 5/8 Wonders
within 1 hour, 8/8 within 2 hours, median 3,371.8 s and mean 3,541.1 s.
`rl_q_tab` has the same median and a mean of 3,708.9 s. `plan_pomcp` and
`plan_mcts_dpw` both have median 3,367.2 s and mean 3,539.8 s. Identical
summaries are what playing the same actions would produce, but the summary
does not contain decisions, so it cannot show the override rate. No committed
per-game log has decision-level data either (the Track U4 480-game log has
end-of-game and 1-hour snapshots only).

## Running the comparison

Needs the `aoe2_revised` data folder next to the repo (or `AOE2_REVISED_DIR`
at build time). Both arms of each method get the same budget: 16 training games
(RL methods; the `ac`/`acmcts` actor too), the same 8 evaluation games, full
7,200-game-second episodes, `--reach fixed`. Tasks are tournament round 1's 16
training and 8 evaluation maps with their civilizations, map seed 0, no map
dropped.

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
cmake --build build --target prior_override_test && ./build/prior_override_test
tools/test_checklist_nudge_cli.sh
python3 experiments/checklist_override/run_override_comparison.py --bin build/aoe2sim --workers 8
python3 experiments/checklist_override/summarize_override_comparison.py experiments/checklist_override/out
```

The summary prints, per method and arm, the pooled override rate, the number
of games with any override, Wonders within 2 hours and the median Wonder time
in game minutes; `out/per_game.csv` has one row per game with map, map seed
and civilization.
