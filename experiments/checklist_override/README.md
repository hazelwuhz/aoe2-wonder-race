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

## Results: 16 training games, map seed 0 (run on 2026-12-11)

Files: `results_16games_seed0/` (`summary.json`, `per_game.csv`, the raw
`rl_*.json` and `macro_*.json`, `manifest.json` with commands, exit codes and
data hashes). Every number below is one greedy evaluation game per map, map
seed 0, full 7,200-game-second horizon, fixed reach. RL methods and the
`acmcts` actor trained on the same 16 games in both arms (one pass over the 16
training maps); `mcts` has no training. Wonder times are game minutes. These
are single runs with no repeat seeds, so a difference of a few minutes on one
map is not evidence of anything.

How it was run: binary built from commit 7cc22ab on a 4-core cloud machine
(`--workers 4`). The RL methods trained with `rl_train`'s default reward
at the time, `combined`, which adds the end-of-game fitness score to the last
reward (`behavior_policy.reward_mode` in each `rl_*.json`). Main has since
made `cpp` the default and needs `--legacy-fitness` for that term (#176), so a
rerun on current main would train without it. The reported numbers use only
Wonder completion and time, never fitness. The game data came from the repo, not from the owner's Mac:
`mechanics.json` and `macro_actions.json` from
`results/factorial-30x10-new8-algos` at 34f26f1
(`experiments/full_32_cloud/data/`), and the 1v1 map cache from
`results_v11/scenario_cache/named_map_cache_real.json.gz` on main. That
`macro_actions.json` lists 67 actions; the code pins 59 (`aoe2selftest
mdp-actions`), and the extra 8 are appended at the end (see #175), so the run
used the first 59, and `aoe2selftest mdp-actions` passed with them. The data
files' sha256 are in `manifest.json`. None of the data is committed here. The
Mac copy may differ, so these numbers are for this data copy only.

After all 16 training games (evaluation at the end of training):

| Method | Nudge | Override rate | Games with any override | Wonders by 2 h | Median Wonder min (misses count as > 2 h) |
| --- | --- | --- | --- | --- | --- |
| checklist alone | | 0.000 | 0/8 | 8/8 | 56.0 |
| `ac` | on | 0.000 | 0/8 | 8/8 | 56.0 |
| `ac` | off | 0.989 | 8/8 | 1/8 | past 2 h |
| `ac_gae` | on | 1.000 | 8/8 | 3/8 | past 2 h |
| `ac_gae` | off | 0.878 | 8/8 | 8/8 | 94.3 |
| `reinforce` | on | 0.000 | 0/8 | 8/8 | 56.0 |
| `reinforce` | off | 0.998 | 8/8 | 8/8 | 63.2 |
| `q_tab` | on | 0.621 | 8/8 | 8/8 | 92.0 |
| `q_tab` | off | 0.967 | 8/8 | 4/8 | past 2 h |
| `mcts` | on | 0.034 | 8/8 | 8/8 | 55.7 |
| `mcts` | off | 0.956 | 8/8 | 5/8 | 99.9 |
| `acmcts` | on | 0.034 | 8/8 | 8/8 | 55.7 |
| `acmcts` | off | 0.953 | 8/8 | 6/8 | 84.3 |

The override rate is pooled over the 8 games (overrides / choice decisions).

Per map, Wonder minute / override rate (`miss`: no Wonder within 2 hours):

| Method | Nudge | baltic#0 britons | graupel#0 aztecs | arena#0 generic | ghost_lake#0 mongols | bog_islands#0 goths | valley#0 celts | sacred_springs#0 franks | glacis#0 chinese |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prior | reference | 59.6 / 0.00 | 82.9 / 0.00 | 41.9 / 0.00 | 51.0 / 0.00 | 65.1 / 0.00 | 52.4 / 0.00 | 76.5 / 0.00 | 41.3 / 0.00 |
| ac | on | 59.6 / 0.00 | 82.9 / 0.00 | 41.9 / 0.00 | 51.0 / 0.00 | 65.1 / 0.00 | 52.4 / 0.00 | 76.5 / 0.00 | 41.3 / 0.00 |
| ac | off | miss / 1.00 | miss / 1.00 | 98.6 / 0.98 | miss / 0.99 | miss / 0.98 | miss / 0.96 | miss / 1.00 | miss / 1.00 |
| ac_gae | on | miss / 1.00 | miss / 1.00 | 61.2 / 1.00 | 74.4 / 1.00 | 101.9 / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 |
| ac_gae | off | 96.8 / 0.92 | 117.6 / 0.91 | 55.4 / 0.77 | 77.3 / 0.85 | 99.3 / 0.90 | 91.8 / 0.90 | 116.1 / 0.87 | 58.3 / 0.82 |
| reinforce | on | 59.6 / 0.00 | 82.9 / 0.00 | 41.9 / 0.00 | 51.0 / 0.00 | 65.1 / 0.00 | 52.4 / 0.00 | 76.5 / 0.00 | 41.3 / 0.00 |
| reinforce | off | 65.1 / 1.00 | 86.6 / 1.00 | 52.1 / 0.99 | 65.2 / 0.99 | 51.1 / 1.00 | 61.4 / 1.00 | 81.5 / 1.00 | 55.1 / 1.00 |
| q_tab | on | 92.4 / 0.88 | 93.4 / 0.86 | 43.7 / 0.17 | 50.6 / 0.24 | 91.6 / 0.78 | 114.5 / 0.72 | 109.4 / 0.49 | 42.8 / 0.19 |
| q_tab | off | miss / 0.99 | miss / 0.98 | 90.8 / 0.99 | 91.5 / 1.00 | miss / 0.99 | 90.0 / 0.99 | miss / 0.83 | 86.0 / 0.99 |
| mcts | on | 59.0 / 0.05 | 82.8 / 0.02 | 42.2 / 0.03 | 52.4 / 0.07 | 65.9 / 0.03 | 52.0 / 0.03 | 76.3 / 0.03 | 43.7 / 0.03 |
| mcts | off | 105.6 / 0.95 | miss / 0.96 | 65.4 / 0.97 | 75.6 / 0.97 | miss / 0.96 | 94.1 / 0.96 | miss / 0.94 | 67.7 / 0.95 |
| acmcts | on | 59.0 / 0.05 | 82.8 / 0.02 | 42.2 / 0.03 | 52.4 / 0.07 | 65.9 / 0.03 | 52.0 / 0.03 | 76.3 / 0.03 | 43.7 / 0.03 |
| acmcts | off | 94.5 / 0.95 | miss / 0.95 | 65.4 / 0.97 | 66.5 / 0.95 | 88.3 / 0.96 | 80.4 / 0.94 | miss / 0.94 | 67.9 / 0.96 |

The `rl_train` evaluation after half the training (8 games) is in the second
table of `summarize_override_comparison.py` and in `summary.json`. Two points
from it: `ac_gae` with the nudge on still played the checklist exactly after
8 games (0 overrides, 8/8, 56.0 min), and `reinforce` with the nudge off
reached 8/8 Wonders with a median of 53.9 min after 8 games, 2.1 min faster
than the checklist, then 63.2 min after 16.

What this shows, for this data copy, these 8 maps and this budget:
- With the default head start, `ac` and `reinforce` never left the checklist
  in evaluation (0 overrides in 1,406 choice decisions each, the same decisions as the checklist alone), so their results
  are the checklist's results. `ac_gae` played the checklist exactly after 8
  training games; by 16 its checklist bonus had gone from +2.0 to -13.2
  (`beta_end` in `rl_ac_gae_on.json`), it overrode every decision and built
  only 3 Wonders. With the nudge off its bonus went from 0 to +54.5, yet it
  overrode 88% of decisions, so its weights grew large in both arms; its
  learning looks unstable at this step size (0.03), and its two arms say
  little about the nudge itself. `mcts` and `acmcts` overrode 3.4% of decisions and finished
  within about a minute of the checklist on every map; their 16 games are
  identical, because after 16 training games the `acmcts` actor still picks
  the checklist's action wherever the tree asks it.
- Without the head start, every method overrode the checklist in 88% to 100%
  of decisions. Only `reinforce` and `ac_gae` still built a Wonder on all 8
  maps, and all methods were slower than the checklist on median. So with 16
  training games, the head start is what keeps these methods at the
  checklist's level; none learned a better build order from 16 games.
- `q_tab` with the nudge on is the only default method that departs from the
  checklist a lot (62% of decisions, up from 35% after 8 games), and it got
  slower as it did (median 74.5 min after 8 games, 92.0 after 16).

What this does not show (see the 64-game section below for longer training):
whether still longer training leaves the checklist. The
tournament gave each method a CPU-time budget (`anchor_cpu_s` 2,400 in
`TOURNAMENT_24_SUMMARY.json`), not a game count, and I did not work out how
many training games that came to, so these 16 games may be less training than
the tournament's.
`natural_pg`, `trpo`, `ppo` and the `pw`/`dpw`/`pomcp`/`despot` planners are
not on main and were not run. One map seed and one run per cell.

## Results: 64 training games, map seed 0 (run on 2026-12-11)

Files: `results_64games_seed0/`. Same 8 evaluation maps and civilizations, map
seed 0, 2-hour games, fixed reach, same data copy (the data hashes in
`manifest.json` match the 16-game run), binary from the same source
(7cc22ab; the runner recorded 9ce1ea9, which changes only results and docs).
The four `rl_train` methods trained on 64 games in each arm, which is four
passes over the 16 training maps; the planners were not rerun. Evaluation
after half (32) and all (64) of the training games.

After all 64 training games:

| Method | Nudge | Override rate | Games with any override | Wonders by 2 h | Median Wonder min (misses count as > 2 h) |
| --- | --- | --- | --- | --- | --- |
| checklist alone | | 0.000 | 0/8 | 8/8 | 56.0 |
| `ac` | on | 1.000 | 8/8 | 5/8 | 109.1 |
| `ac` | off | 1.000 | 8/8 | 6/8 | 108.4 |
| `ac_gae` | on | 1.000 | 8/8 | 0/8 | past 2 h |
| `ac_gae` | off | 1.000 | 8/8 | 7/8 | 101.7 |
| `reinforce` | on | 0.000 | 0/8 | 8/8 | 56.0 |
| `reinforce` | off | 1.000 | 8/8 | 6/8 | 90.7 |
| `q_tab` | on | 0.571 | 8/8 | 5/8 | 106.5 |
| `q_tab` | off | 0.991 | 8/8 | 0/8 | past 2 h |

Per map, Wonder minute / override rate (`miss`: no Wonder within 2 hours):

| Method | Nudge | baltic#0 britons | graupel#0 aztecs | arena#0 generic | ghost_lake#0 mongols | bog_islands#0 goths | valley#0 celts | sacred_springs#0 franks | glacis#0 chinese |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prior | reference | 59.6 / 0.00 | 82.9 / 0.00 | 41.9 / 0.00 | 51.0 / 0.00 | 65.1 / 0.00 | 52.4 / 0.00 | 76.5 / 0.00 | 41.3 / 0.00 |
| ac | on | 110.8 / 1.00 | miss / 1.00 | 85.8 / 1.00 | 92.7 / 1.00 | 107.5 / 1.00 | miss / 1.00 | miss / 1.00 | 73.0 / 1.00 |
| ac | off | 109.5 / 1.00 | miss / 1.00 | 78.4 / 1.00 | 107.3 / 1.00 | 91.9 / 1.00 | 113.2 / 1.00 | miss / 1.00 | 60.1 / 1.00 |
| ac_gae | on | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 |
| ac_gae | off | 101.5 / 1.00 | 111.7 / 1.00 | 64.0 / 1.00 | 92.0 / 1.00 | 101.8 / 1.00 | 103.9 / 1.00 | miss / 1.00 | 62.7 / 1.00 |
| reinforce | on | 59.6 / 0.00 | 82.9 / 0.00 | 41.9 / 0.00 | 51.0 / 0.00 | 65.1 / 0.00 | 52.4 / 0.00 | 76.5 / 0.00 | 41.3 / 0.00 |
| reinforce | off | 109.5 / 1.00 | miss / 1.00 | 52.0 / 1.00 | 65.9 / 1.00 | 91.9 / 1.00 | 89.5 / 1.00 | miss / 1.00 | 50.5 / 1.00 |
| q_tab | on | 112.3 / 0.96 | miss / 0.19 | 46.0 / 0.56 | 60.6 / 0.86 | 100.7 / 0.92 | 85.6 / 0.93 | miss / 0.43 | miss / 0.03 |
| q_tab | off | miss / 1.00 | miss / 1.00 | miss / 0.98 | miss / 1.00 | miss / 1.00 | miss / 0.96 | miss / 1.00 | miss / 0.98 |

What changed with four times the training:
- `reinforce` with the head start still made exactly the checklist's choices
  in all 8 games after 32 and 64 training games (its checklist bonus stayed near
  2.0, ending at 1.99). Without the head start it overrode every decision and built 6 Wonders.
- `ac` with the head start played the checklist exactly after 32 games, then
  left it completely by 64 (bonus 1.58, override rate 1.000) and built only 5
  Wonders, all slower than the checklist's.
- `ac_gae`'s actor weights grew to magnitudes in the thousands in both arms
  and did not change between 32 and 64 games (identical evaluations at both
  points). That looks like a saturated softmax that no longer learns, likely
  from the step size, but I did not test the cause.
- `q_tab` with the head start overrode 57% of decisions and built 5 Wonders;
  without it, none.
- No method in either arm built a Wonder faster than the checklist on any of
  the 8 maps. Every result that matched the checklist did so by making the
  checklist's choices.

So on this data copy, these maps and these budgets, the methods that look like
the checklist do so because the head start keeps them on it, and leaving it
(with or without the head start) made them slower. The tournament gave each
method a CPU-time budget rather than a game count, so this still does not show
what the tournament's own training produced.
