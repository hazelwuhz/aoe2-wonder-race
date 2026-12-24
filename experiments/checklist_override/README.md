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

## Results (rerun 2026-12-23 and 24 on current main, no fitness score)

Every run below was made with the binary built from this branch after merging
main at 78a4ee3 (branch commit 904eb81). On that code `rl_train` trains with
`--reward-mode cpp` by default, so no method's reward includes the old fitness
score, and no output file stores it. These results replace the first run of
2026-12-11, whose RL methods trained with the old `combined` reward (`cpp`
plus the fitness score on the last step). The numbers reported are Wonder
completion within 2 hours and Wonder time; a missed Wonder is counted as later
than 2 hours in the median (the median is "past 2 h" when half or more
missed).

Setup, the same for every row: tournament round 1's 8 evaluation maps at map
seed 0 with their civilizations, one greedy evaluation game per map, full
7,200-game-second games, fixed reach, 4 workers on a 4-core cloud machine.
RL methods (and the `acmcts` actor) trained on round 1's 16 training maps, the
same number of games in both arms. Single runs, no repeat seeds.

Game data: not the owner's Mac copy. `mechanics.json` and the first 59 entries
of `macro_actions.json` from `results/factorial-30x10-new8-algos` at 34f26f1
(`experiments/full_32_cloud/data/`; that file lists 67 actions, the code pins
59, and `aoe2selftest mdp-actions` passes only with the 59-entry list), and the
1v1 map cache from `results_v11/scenario_cache/named_map_cache_real.json.gz`
on main. sha256: mechanics `31bd6888271f2f3a...`, 59-action
list `6264d6537d725b04...`, map cache
`82f210df627c19e0...` (full values in each
`manifest.json`). None of the data is committed.

The checklist's own 8 games, and `mcts`/`acmcts` with the head start, are
identical to the first run's, so main's engine changes since then did not
touch these games. The run was paused and resumed by `--skip-existing`; the
`manifest_part*.json` files hold the run records from each part (every run
exited 0).

### 16 training games (`results_16games_seed0/`)

| Method | Nudge | Override rate | Games with any override | Wonders by 2 h | Median Wonder min (misses count as > 2 h) |
| --- | --- | --- | --- | --- | --- |
| checklist alone |  | 0.000 | 0/8 | 8/8 | 56.0 |
| `ac` | on | 0.000 | 0/8 | 8/8 | 56.0 |
| `ac` | off | 0.994 | 8/8 | 8/8 | 60.9 |
| `ac_gae` | on | 0.962 | 8/8 | 0/8 | past 2 h |
| `ac_gae` | off | 0.975 | 8/8 | 6/8 | 108.7 |
| `reinforce` | on | 0.000 | 0/8 | 8/8 | 56.0 |
| `reinforce` | off | 0.999 | 8/8 | 0/8 | past 2 h |
| `q_tab` | on | 0.621 | 8/8 | 8/8 | 92.0 |
| `q_tab` | off | 0.967 | 8/8 | 4/8 | past 2 h |
| `mcts` | on | 0.034 | 8/8 | 8/8 | 55.7 |
| `mcts` | off | 0.956 | 8/8 | 5/8 | 99.9 |
| `acmcts` | on | 0.034 | 8/8 | 8/8 | 55.7 |
| `acmcts` | off | 0.953 | 8/8 | 6/8 | 84.3 |

Per map, Wonder minute / override rate (`miss`: no Wonder within 2 hours):

| Method | Nudge | baltic#0 britons | graupel#0 aztecs | arena#0 generic | ghost_lake#0 mongols | bog_islands#0 goths | valley#0 celts | sacred_springs#0 franks | glacis#0 chinese |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| checklist | reference | 59.6 / 0.00 | 82.9 / 0.00 | 41.9 / 0.00 | 51.0 / 0.00 | 65.1 / 0.00 | 52.4 / 0.00 | 76.5 / 0.00 | 41.3 / 0.00 |
| ac | on | 59.6 / 0.00 | 82.9 / 0.00 | 41.9 / 0.00 | 51.0 / 0.00 | 65.1 / 0.00 | 52.4 / 0.00 | 76.5 / 0.00 | 41.3 / 0.00 |
| ac | off | 68.1 / 1.00 | 91.1 / 1.00 | 49.2 / 0.99 | 57.5 / 0.98 | 59.5 / 1.00 | 62.3 / 0.98 | 106.9 / 1.00 | 46.9 / 1.00 |
| ac_gae | on | miss / 0.97 | miss / 0.93 | miss / 0.96 | miss / 0.97 | miss / 0.95 | miss / 0.97 | miss / 0.95 | miss / 1.00 |
| ac_gae | off | 109.5 / 0.99 | 118.1 / 0.97 | 67.5 / 0.96 | miss / 0.97 | 107.8 / 0.97 | 105.0 / 0.97 | miss / 0.97 | 65.8 / 1.00 |
| reinforce | on | 59.6 / 0.00 | 82.9 / 0.00 | 41.9 / 0.00 | 51.0 / 0.00 | 65.1 / 0.00 | 52.4 / 0.00 | 76.5 / 0.00 | 41.3 / 0.00 |
| reinforce | off | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 0.99 |
| q_tab | on | 92.4 / 0.88 | 93.4 / 0.86 | 43.7 / 0.17 | 50.6 / 0.24 | 91.6 / 0.78 | 114.5 / 0.72 | 109.4 / 0.49 | 42.8 / 0.19 |
| q_tab | off | miss / 0.99 | miss / 0.98 | 90.8 / 0.99 | 91.5 / 1.00 | miss / 0.99 | 90.0 / 0.99 | miss / 0.83 | 86.0 / 0.99 |
| mcts | on | 59.0 / 0.05 | 82.8 / 0.02 | 42.2 / 0.03 | 52.4 / 0.07 | 65.9 / 0.03 | 52.0 / 0.03 | 76.3 / 0.03 | 43.7 / 0.03 |
| mcts | off | 105.6 / 0.95 | miss / 0.96 | 65.4 / 0.97 | 75.6 / 0.97 | miss / 0.96 | 94.1 / 0.96 | miss / 0.94 | 67.7 / 0.95 |
| acmcts | on | 59.0 / 0.05 | 82.8 / 0.02 | 42.2 / 0.03 | 52.4 / 0.07 | 65.9 / 0.03 | 52.0 / 0.03 | 76.3 / 0.03 | 43.7 / 0.03 |
| acmcts | off | 94.5 / 0.95 | miss / 0.95 | 65.4 / 0.97 | 66.5 / 0.95 | 88.3 / 0.96 | 80.4 / 0.94 | miss / 0.94 | 67.9 / 0.96 |

### 64 training games (`results_64games_seed0/`, the four `rl_train` methods)

| Method | Nudge | Override rate | Games with any override | Wonders by 2 h | Median Wonder min (misses count as > 2 h) |
| --- | --- | --- | --- | --- | --- |
| checklist alone |  | 0.000 | 0/8 | 8/8 | 56.0 |
| `ac` | on | 1.000 | 8/8 | 0/8 | past 2 h |
| `ac` | off | 1.000 | 8/8 | 5/8 | 109.1 |
| `ac_gae` | on | 1.000 | 8/8 | 8/8 | 90.4 |
| `ac_gae` | off | 1.000 | 8/8 | 6/8 | 108.4 |
| `reinforce` | on | 0.000 | 0/8 | 8/8 | 56.0 |
| `reinforce` | off | 1.000 | 8/8 | 8/8 | 67.6 |
| `q_tab` | on | 0.571 | 8/8 | 5/8 | 106.5 |
| `q_tab` | off | 0.991 | 8/8 | 0/8 | past 2 h |

Per map, Wonder minute / override rate:

| Method | Nudge | baltic#0 britons | graupel#0 aztecs | arena#0 generic | ghost_lake#0 mongols | bog_islands#0 goths | valley#0 celts | sacred_springs#0 franks | glacis#0 chinese |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| checklist | reference | 59.6 / 0.00 | 82.9 / 0.00 | 41.9 / 0.00 | 51.0 / 0.00 | 65.1 / 0.00 | 52.4 / 0.00 | 76.5 / 0.00 | 41.3 / 0.00 |
| ac | on | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 | miss / 1.00 |
| ac | off | 110.8 / 1.00 | miss / 1.00 | 85.8 / 1.00 | 92.7 / 1.00 | 107.5 / 1.00 | miss / 1.00 | miss / 1.00 | 73.0 / 1.00 |
| ac_gae | on | 94.5 / 1.00 | 104.4 / 1.00 | 49.0 / 1.00 | 78.5 / 1.00 | 96.0 / 1.00 | 86.3 / 1.00 | 117.2 / 1.00 | 44.9 / 1.00 |
| ac_gae | off | 109.5 / 1.00 | miss / 1.00 | 78.4 / 1.00 | 107.3 / 1.00 | 91.9 / 1.00 | 113.2 / 1.00 | miss / 1.00 | 60.1 / 1.00 |
| reinforce | on | 59.6 / 0.00 | 82.9 / 0.00 | 41.9 / 0.00 | 51.0 / 0.00 | 65.1 / 0.00 | 52.4 / 0.00 | 76.5 / 0.00 | 41.3 / 0.00 |
| reinforce | off | 62.5 / 1.00 | 87.6 / 1.00 | 73.0 / 1.00 | 50.8 / 1.00 | 52.8 / 1.00 | 48.1 / 1.00 | 72.7 / 1.00 | 72.9 / 1.00 |
| q_tab | on | 112.3 / 0.96 | miss / 0.19 | 46.0 / 0.56 | 60.6 / 0.86 | 100.7 / 0.92 | 85.6 / 0.93 | miss / 0.43 | miss / 0.03 |
| q_tab | off | miss / 1.00 | miss / 1.00 | miss / 0.98 | miss / 1.00 | miss / 1.00 | miss / 0.96 | miss / 1.00 | miss / 0.98 |

The evaluation after half the training (8 and 32 games) is in the second table
of `summarize_override_comparison.py` and in `summary.json`.

### What this shows, for this data copy, these maps and these budgets

- No method, in either arm, at 16 or 64 games, built a Wonder faster than the
  checklist's median of 56.0 minutes. Every result that matched the checklist
  did so by making exactly the checklist's choices.
- With the head start, `reinforce` played exactly the checklist's choices
  after 8, 16, 32 and 64 training games (its checklist bonus stayed at about 2.0).
  `ac` did the same up to 32 games, then left the checklist completely by 64
  and built no Wonder. `mcts` and `acmcts` overrode 3.4% of decisions and
  stayed within about a minute of the checklist on every map; their games are
  identical because the `acmcts` actor still picks the checklist's action.
- Without the head start, every method overrode 95% to 100% of decisions and
  was slower on median, or missed the Wonder on half the maps or more.
  `reinforce` without it missed every Wonder after 16 games but built all 8
  after 64 (median 67.6 min).
- `ac_gae` is unstable: with the head start it played the checklist after 8
  games, overrode 96% of decisions by 16 and built no Wonder, and by 64 its
  checklist bonus had gone to about -10,900 while it built 8 slow Wonders
  (median 90.4 min). The step size (0.03) is a likely cause; not tested.
- `q_tab` gave the same games as in the first run in both arms, which fits
  the fitness term on the last step not changing its tabular update here; I
  did not check that in the code.

What this does not show: what the tournament's own CPU-time training budget
(`anchor_cpu_s` 2,400) produced, more map seeds or repeat runs, or the methods
that are only on `wip/transfer-1v1-duel-and-handoff` (`natural_pg`, `trpo`,
`ppo`, the `pw`/`dpw`/`pomcp`/`despot` planners).
