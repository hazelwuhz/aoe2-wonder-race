# Small equal-budget run, 11 Dec 2026 (issue #136)

> Note (20 Dec 2026): this record was written with the engine's fitness score, which
> the runner no longer uses to pick or rank. Its Wonder times per game below stand;
> read the fitness columns as history only. The floor run in `../floor_run_2026-12-18/`
> is reported in Wonders and Wonder time.

This is a test of the equal-game-budget mode, not a tournament result. It checks that
every algorithm gets the same number of hyperparameter trials and the same number of
full-length games, and that the engine's own game ledger agrees with the plan.

## Setup

- Command (run from the repo root):
  `python3 experiments/equal_budget/equal_budget_tournament.py --engine /tmp/build-eb/aoe2sim --split experiments/equal_budget/disjoint_seed0_split.json --algos ps_cem,ps_spsa,rl_q_lin,rl_ac_gae,plan_acmcts,plan_mcts --trials 2 --games-per-trial 36 --rounds 1 --train-tasks 4 --eval-tasks 4 --threads 4 --out-dir /tmp/eb_run`
- Engine: `aoe2sim` built from commit 443b9c2 of branch `claude/project-thread-jkg4s0`,
  sha256 `e678c2527505ed2086e31fa0b2852413780835c88aef307e8ecba471cf381b90`.
- Game data: the cloud runs' copy of `data/mechanics.json` (sha256 `31bd6888…0f7d`) and
  `data/macro_actions.json` (sha256 `6e87678a…449f`, 67 macro actions) from commit 34f26f1
  (`experiments/full_32_cloud/data/` on `results/factorial-30x10-new8-algos`). It may differ
  from the copy on the owner's Mac. The game data is not committed here.
- Map cache: `results_v11/scenario_cache/named_map_cache_real.json.gz` on `main`, unzipped.
- Every game is a full 7,200 s (2 hour) game. The ledger recorded min and max horizon
  7,200 s in every phase of every trial. No game was refused.
- Round 1 of the disjoint seed-0 split, first 4 train and first 4 evaluation tasks:
  - Train: land_nomad#0 seed 0 Khmer, dunesprings#0 seed 0 Mongols, cenotes#0 seed 0 Franks, wade#0 seed 0 Goths.
  - Evaluation: baltic#0 seed 0 Britons, graupel#0 seed 0 Aztecs, arena#0 seed 0 generic civ, ghost_lake#0 seed 0 Mongols.
- Budget: K = 2 trials per algorithm, G = 36 games per trial, so 72 budgeted games per
  algorithm. 36 = 4 × (1 + 8 × 1): the parameter searches get the start vector plus one
  batch of 8 candidates on all 4 train maps.
- CPU-seconds are child-process CPU (user + system) of the engine runs on a shared
  4-thread cloud machine. They are recorded, not capped.

## Fitness

F = 1 + (7200 − t)/7200 when the Wonder finishes at t seconds, else 0.999 × (age progress)/4.
"Train fitness" is the mean F of the trial's policy on the 4 train maps (for the
parameter searches, the replay of the best vector; for RL and AC-MCTS, the 4 selection
games after training; for MCTS, the 4 selection games).

## Per-trial games and CPU

| Algorithm | Trial | Hyperparameters | Train games | Selection games | Train fitness | CPU s |
|---|---|---|---|---|---|---|
| ps_cem (C++ CEM) | 0 | step 0.08 | 36 | 0 | 1.4928 | 733.3 |
| ps_cem | 1 | step 0.05 | 36 | 0 | 1.4928 | 669.1 |
| ps_spsa | 0 | step 0.08 | 36 | 0 | 1.4928 | 625.8 |
| ps_spsa | 1 | step 0.05 | 36 | 0 | 1.4928 | 449.7 |
| rl_q_lin | 0 | lr 0.02, eps 0.1 | 32 | 4 | 0.3184 | 509.5 |
| rl_q_lin | 1 | lr 0.01, eps 0.05 | 32 | 4 | 1.1324 | 457.2 |
| rl_ac_gae | 0 | lr 0.03, lambda 0.95 | 32 | 4 | 1.1792 | 540.8 |
| rl_ac_gae | 1 | lr 0.01, lambda 0.9 | 32 | 4 | 1.0916 | 661.6 |
| plan_acmcts | 0 | sims 4, ac_lr 0.03 | 32 | 4 | 1.5182 | 1298.1 |
| plan_acmcts | 1 | sims 8, ac_lr 0.01 | 32 | 4 | 1.5115 | 1955.0 |
| plan_mcts | 0 | sims 4 | 0 | 4 | 1.5182 | 696.8 |
| plan_mcts | 1 | sims 8 | 0 | 4 | 1.5115 | 1470.2 |

Not charged to the budget, but counted by the ledger: the parameter searches replay the
start and best vectors on the 4 train maps (8 replay games per trial), and the RL runs
play the 4 evaluation maps once at the end of each trial (8 per algorithm; used only for
the evaluation of the chosen trial, never for choosing it).

Budget check from `summary.json`: equal_trials true, equal_games_trainable true,
budget_not_usable [plan_mcts]. Plain MCTS has no training step and is deterministic per
task, so it can use only the 4 selection games of each trial (8 of its 72).

Total CPU per algorithm over both trials: ps_cem 1,402 s; ps_spsa 1,076 s; rl_q_lin 967 s;
rl_ac_gae 1,202 s; plan_acmcts 3,253 s; plan_mcts 2,167 s. So equal games still means
up to about 3 times the CPU between algorithms.

## Evaluation of the chosen trial (4 evaluation maps, 1 game each)

| Algorithm (trial) | Wonders | Median Wonder time (s, unfinished = 7200) | Mean F | baltic Britons | graupel Aztecs | arena generic | ghost_lake Mongols |
|---|---|---|---|---|---|---|---|
| ps_cem (t0) | 4 of 4 | 3007.8 | 1.523 | 3229.5 | 5043.5 | 2786.0 | 2677.5 |
| ps_spsa (t0) | 4 of 4 | 3007.8 | 1.523 | 3229.5 | 5043.5 | 2786.0 | 2677.5 |
| plan_acmcts (t0) | 4 of 4 | 3386.5 | 1.502 | 3538.5 | 5002.5 | 2579.0 | 3234.5 |
| plan_mcts (t0) | 4 of 4 | 3386.5 | 1.502 | 3538.5 | 5002.5 | 2579.0 | 3234.5 |
| rl_ac_gae (t0) | 4 of 4 | 5807.0 | 1.231 | 6091.0 | 6704.5 | 3837.5 | 5523.0 |
| rl_q_lin (t1) | 1 of 4 | 7200 | 0.906 | none | none | 6543.5 | none |

Times are Wonder completion in game seconds.

## What this run does and does not show

- It shows that the ledger and the harness give every algorithm the same 2 trials and the
  same 72 budgeted full-length games, and that the engine's own counts match the plan.
- With G = 36 the parameter searches get one batch of 8 candidates. No candidate beat the
  start vector, so CEM and SPSA both returned the engine's built-in start vector and tie.
  A real tournament needs a larger G (for 16 train maps: 144, 272, 400 …).
- AC-MCTS and plain MCTS played identical games. After 32 training games the actor's
  weights are tiny (largest about 0.0015) next to its bonus for the checklist action
  (beta about 2.0), so the actor always picks the checklist action and AC-MCTS is plain
  MCTS here. This is a finding about short training, not a bug in the budget code.
- The ranking from 4 evaluation games is not meaningful, and it is not compared with the
  paper's numbers.
