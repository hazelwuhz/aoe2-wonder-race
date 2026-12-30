# Equal game budgets for the elimination tournament

Issue #136 (see also #23, #40, #105): the round-1 runs behind
`TOURNAMENT_24_SUMMARY.json` and `TOURNAMENT_32_SUMMARY.json` capped each algorithm
at about 2,400 CPU-seconds (`anchor_cpu_s`). Actual round-1 use ran from 2,154 to
14,059 CPU-seconds (24 algorithms) and from 821 to 9,592 CPU-seconds (32 algorithms),
and algorithms finished between 1 and 4 hyperparameter trials. CEM, the genetic
algorithm, Hooke–Jeeves and all six online planners finished one. The script that
ran those tournaments (`tournament_24_algos.py`) is not committed, so this folder
adds a new runner instead of patching it.

## What "equal" means here

* Every algorithm gets the same number of hyperparameter trials, `--trials K`. By
  default K is the size of the hyperparameter grid (4 settings for every algorithm),
  so every setting is tried once. Grids of different lengths are refused, because
  equal trials could not then try every setting of every algorithm. Fewer trials than settings is refused unless
  `--allow-partial-grid` is given (meant for tests).
* Every trial is long enough for at least `--min-iterations M` iterations (default 3),
  see "The iteration floor" below.
* Every trial gets the same number of full-length games (7,200 game seconds) on the
  round's training maps, `--games-per-trial G`. The games that score a trial's final
  policy, used to choose between trials, come out of the same `G`.
* CPU-seconds are measured for every trial (the engine process and its threads) and
  logged. They are not a cap.
* Trials are chosen on the training maps only, and algorithms are ranked on the
  evaluation maps, both by game metrics (see "How trials are chosen and algorithms
  ranked"). Evaluation maps never choose a trial.

## How it is enforced

The engine now keeps a **game ledger** (`src/game_ledger.hpp`). Every place that
starts a full game counts it, with its phase and configured horizon:

| phase | meaning |
|---|---|
| `train` | a game on a training map that the algorithm learns or tunes from |
| `select` | a game on a training map that scores a trial's final policy |
| `eval` | a game on an evaluation map |
| `replay` | a deterministic re-run of a game already counted in `train` (transfer replays the start and best vectors for its report) |
| `other` | a game in a command that set no phase |

New options, accepted by every `aoe2sim` command:

* `--ledger-out FILE` writes the counts, the shortest and longest horizon per phase,
  and the process CPU-seconds when the command ends.
* `--ledger-train-cap N` refuses any `train` or `select` game beyond `N`. A refused
  game is not played and the command exits with an error.
* `--ledger-phase P` labels games that the command does not label itself (used for
  `macroeval` and `evalvecs`).

`rl_train` also gained `--select-key KEY` (play the final policy greedily on the
tasks under `KEY`, counted as `select`) and `--final-eval-only` (skip the halfway
evaluation on the test tasks).

After every trial the runner compares the ledger with its plan and stops on any
difference: one game more or fewer, a refused game, an unlabelled game, or a horizon
other than 7,200 seconds.

## How each family spends G games (T = training tasks)

| family | engine command | games |
|---|---|---|
| parameter search: `ps_cem`, `ps_hill`, `ps_spsa`, `ps_diag_nes` | `transfer` | start vector + 8 candidates per generation, each on all T tasks: G = T(1 + 8k) |
| reinforcement and imitation learning: `rl_*`, `il_*` | `rl_train` | G − T training episodes, then the final policy on the T tasks |
| actor-critic MCTS: `plan_acmcts` | `macroeval --method acmcts` | G − T actor training episodes, then the planner on the T tasks |
| planners without training: `plan_mcts`, `plan_sampled_successors` | `macroeval` | G / T configurations of the planner's own settings, each on the T tasks |

So G must be T(1 + 8k); `--plan-only` prints the plan and refuses any other value.
With the tournament's 16 training maps that means 144, 272, 400, … games per trial.

The two planners without training are deterministic for a given task, so replaying
them would repeat the same games. They spend G on a search over their own settings
instead (`PLANNER_SPACES` in the runner): each configuration is played once on the T
training maps, a trial tries G / T configurations, the K trials never repeat one, and
the engine default comes first. For MCTS the space is simulations {16, 32, 64},
exploration constant c {0.1, 0.3, 1.0}, lookahead {60, 120, 240, 360} s, tree depth
{2, 3, 4} and decision interval {20, 30} s (216 combinations plus the default), the
settings named in issues #23 and #60. `macroeval` now takes `--mcts-c`,
`--lookahead`, `--depth` and `--interval`; before, it used only `--sims`. Sampled
successors has 24 combinations, too few to fill a budget of 25 per trial, so it is
listed under `budget_not_usable` with the games it could use.

Variants that are separate algorithms (progressive widening, double progressive
widening, POMCP, DESPOT) are not on `main` and are not covered here.

## How trials are chosen and algorithms ranked

No fitness score is used. For a trial's games on the training maps, and for an
algorithm's games on the evaluation maps, the comparison is, in order:

1. more Wonders finished within 2 hours (7,200 s);
2. faster median Wonder time, unfinished games counted at 7,200 s;
3. faster mean Wonder time on the same terms.

The comparison is lexicographic, and ages reached play no part in it. Full ties go to
the lower trial index (or the algorithm name). The summary
reports, per trial and per algorithm, Wonders and rate, median and mean Wonder time
among finishers and censored, and age-up counts and times.

Training uses no fitness score either:

* The parameter searches run with `transfer --objective wonders`: a candidate's score
  orders candidates the same way (more Wonders, then faster censored median, then
  faster censored mean; age reached only among candidates with no Wonder). The number
  is the Wonder count plus a fraction made from those times, so CEM, SPSA, hill
  climbing and ES can still use it. This is now the engine's default for every command.
* The learners run with `rl_train --reward-mode cpp`, now the engine's default: only
  the engine's per-decision reward, without the fitness term that `combined` added to
  the last step. That per-decision reward is the engine's own milestone reward (age-ups, and at
  the end a utility of economy, technology and exploration), kept at the owner's request.
  Since 23 Dec 2026 its last step keeps the age rewards paid during the game instead of
  taking back two thirds of them (`--reward-mode cpp_takeback` reproduces the old reward);
  the AC-MCTS actor trains on the same reward (`macroeval --actor-reward`).
* The engine no longer writes fitness in its output. `--legacy-fitness`, accepted by
  every `aoe2sim` command, brings back the old behaviour for reproducing earlier
  results: the fitness objective, the `combined` reward and the fitness fields.
  `--objective fitness` and `--reward-mode fitness|combined` are refused without it.
  The older Python search drivers (`analysis/search_driver.py`, `search_v11.py`,
  `cma_es.py`, `rl_suite.py`, `surrogate_v11.py`, the comparison scripts and
  `experiments/transfer_elo_2h/transfer_elo_runner.py`) now score games by Wonder
  results through `analysis/wonder_score.py` and no longer read a fitness field; an
  earlier commit reproduces runs made with them before 22 Dec 2026.

## The iteration floor

Equal games alone can leave a slow learner too few steps to show anything: the small
run below gave CEM and SPSA 36 games per trial, which is one batch of 8 candidates,
and neither moved from the start vector. So each trial must also allow at least
M iterations of every algorithm:

| family | one iteration | games per trial needed for M iterations |
|---|---|---|
| parameter search | one generation: 8 candidates, each on all T maps | T(1 + 8M) |
| reinforcement / imitation learning, AC-MCTS | one pass of training episodes over the T maps | T(1 + M) |
| planners without training | none (nothing is trained) | no floor |

The floor sets how big G is; it does not give anyone extra games. Every algorithm
still gets the same K trials of the same G games. If `--games-per-trial` is left out,
G is the smallest budget that every chosen algorithm can spend exactly and that meets
every floor. With 16 training maps and M = 3 that is G = 16 × 25 = 400 when a
parameter search is in the field (64 if only learners are). At G = 400 a parameter
search gets exactly 3 generations and a learner gets 24 passes. A G given on the
command line below the floor is refused with the floor it needs.

So the default round 1 is 4 trials × 400 full-length games = 1,600 budgeted games per
algorithm. At the per-game CPU of the small run (about 10 to 54 CPU-seconds a game,
depending on the algorithm) that is roughly 4 to 24 CPU-hours per algorithm in
round 1; this is an estimate from 12 trials on one cloud machine, not a measurement.

The round summary reports `all_settings_explored`, `settings_not_explored`,
`min_iterations` and `iteration_floor_met`, and every trial row has `iterations`.

## Not covered (no C++ version on `main` that the ledger can count)

`ps_genetic`, `ps_hooke_jeeves`, `ps_block_sgd`, `ps_hill_thompson` (Python loops in
the uncommitted script), `ps_cma_es`, `ps_iso_es` (`analysis/cma_es.py`),
`rl_trpo`, `rl_ppo`, `rl_natural_pg`, `rl_replay_q`, `plan_pomcp`, `plan_despot`,
`plan_mcts_dpw`, `plan_mcts_pw` (only on branch `wip/transfer-1v1-duel-and-handoff`).
The C++ `ps_cem` here is `transfer --method cem` (8 candidates, 2 elites, every
candidate on every training task). The tournament's own CEM is in the uncommitted
script; the committed cloud runner (`experiments/full_32_cloud/run_cloud_32.py` on
branch `results/factorial-30x10-new8-algos`) has a Python CEM with 3 elites that
plays each generation on 4 of the training tasks, so it gets more generations per
game than the C++ version.

## Running

```bash
cmake -S . -B build-local -DAOE2_REVISED_DIR=/path/to/aoe2_revised
cmake --build build-local -j4 --target aoe2sim
python3 experiments/equal_budget/equal_budget_tournament.py \
  --engine build-local/aoe2sim --split experiments/equal_budget/disjoint_seed0_split.json \
  --algos ps_cem,ps_spsa,rl_q_lin,rl_ac_gae,plan_acmcts,plan_mcts \
  --threads 8 --out-dir results_equal_budget
```

If a run stops partway, start the same command again with `--resume`: trials that have
a row in `OUT_DIR/trials.jsonl` with the same games per trial and hyperparameters are
read back, their saved engine ledgers are checked against the plan again, and only
trials without such a row are played. Two limits: the chosen trial of a parameter
search or planner is evaluated again on the evaluation maps (4 games per algorithm in
the runs here; RL trials reuse their saved evaluation games), and a row whose saved
ledger or files are gone stops the run instead of being played again.

This tries all 4 settings per algorithm with the smallest budget that gives every
algorithm 3 iterations per trial. Add `--plan-only` to print K, G and each
algorithm's games and iterations without playing.

`disjoint_seed0_split.json` is a copy of `experiments/tournament_24_seed0/disjoint_seed0_split.json`
from branch `results/tournament-24-seed0` (the 24-algorithm tournament's rounds).
Output: `trials.jsonl` (one row per trial: games by phase, horizons, CPU-seconds,
wall seconds, the training-map game metrics and the chosen setting) and `summary.json` (per round: the equality check,
the chosen trial, the ranking and every evaluation game).

Tests: `python3 -m unittest tests.test_equal_budget` (no engine needed) and
`AOE2SIM=build-local/aoe2sim python3 -m unittest tests.test_equal_budget_engine`.

`python3 experiments/equal_budget/report.py OUT_DIR/summary.json OUT_DIR/trials.jsonl`
prints the tables of a run.

## Full-length run with the iteration floor

`floor_run_2026-12-18/RESULTS.md`: the same 6 algorithms and maps as the small run,
with the defaults (4 settings each, 100 games per trial, at least 3 iterations), at the
full 7,200 s length. Every game count matched the plan, every setting was tried and
the floor was met.

## Small real run

`small_run_2026-12-11/RESULTS.md` has a 6-algorithm, 1-round test at the full 7,200 s
length (2 trials × 36 games per algorithm, 4 train and 4 evaluation maps), with
`summary.json` and `trials.jsonl`.
