# Full-length run with the iteration floor, 18–19 Dec 2026 (issue #136)

This run checks the equal budget with the two additions asked for: every algorithm
tries every hyperparameter setting, and every trial is long enough for at least 3
iterations. It is round 1 only, on 4 training and 4 evaluation maps, so the ranking
below is not a tournament result.

## Setup

- Command (from the repo root):
  `python3 experiments/equal_budget/equal_budget_tournament.py --engine /tmp/build-eb/aoe2sim --split experiments/equal_budget/disjoint_seed0_split.json --algos ps_cem,ps_spsa,rl_q_lin,rl_ac_gae,plan_acmcts,plan_mcts --rounds 1 --train-tasks 4 --eval-tasks 4 --threads 2 --out-dir OUT`
  (no `--trials`, no `--games-per-trial`: the defaults chose K = 4 trials and G = 100).
- The cloud machine restarted after 7 of the 24 trials. The same command with
  `--resume` read those 7 trials back, re-checked their ledgers, and played the rest.
- Machine: 4 cores, 16 GB. The run used 2 engine threads (2 cores left free) and at
  most about 2 GB of memory in total.
- Engine: `aoe2sim` from this branch after merging `main` at e2a9152 (engine source is
  the same at e57bf3f), sha256 `be7314517d41e94ca21dcbb36ce311d55a675f301a669a6a63703c48accc49a9`.
- Game data: the cloud runs' copy from commit 34f26f1 (`experiments/full_32_cloud/data/`),
  the same files as the 11 Dec run. It may differ from the owner's Mac copy. Not committed.
- Map cache: `results_v11/scenario_cache/named_map_cache_real.json.gz` on `main`.
- Every game was 7,200 s (min and max horizon 7,200 s in every phase of every trial).
  No game was refused.
- Train: land_nomad#0 seed 0 Khmer, dunesprings#0 seed 0 Mongols, cenotes#0 seed 0 Franks, wade#0 seed 0 Goths.
- Evaluation: baltic#0 seed 0 Britons, graupel#0 seed 0 Aztecs, arena#0 seed 0 generic civ, ghost_lake#0 seed 0 Mongols.

- `work/` holds every trial's engine ledger and output (engine logs are left out by the repo's `*.log` ignore rule): the searched vectors
  (`*.vec`), the AC-MCTS actors (`*.actor.json`) and the RL outputs (`*.rl.json`).
  `trials.jsonl` records them under the run's original folder
  (`/mnt/project-files/aoe2-wonder-race/equal_budget_floor_run_2026-12-18/work/`);
  `--resume` with `--out-dir` set to this folder finds them here by file name.

## Budget

- K = 4 trials per algorithm, one per hyperparameter setting.
- Floor M = 3 iterations. With T = 4 training maps: a parameter search needs
  4 × (1 + 8 × 3) = 100 games, a learner needs 4 × (1 + 3) = 16. So G = 100 for everyone.
- At G = 100: CEM and SPSA get exactly 3 generations of 8 candidates; linear Q,
  actor-critic and AC-MCTS get 96 training games (24 passes over the 4 maps) and 4
  selection games. Plain MCTS has nothing to train and uses 4 of its 100 games.
- Budget check in `summary.json`: equal_trials true, equal_games_trainable true,
  all_settings_explored true, iteration_floor_met true, budget_not_usable [plan_mcts].

## Training fitness per setting (mean F on the 4 training maps)

F = 1 + (7200 − t)/7200 when the Wonder finishes at t seconds, else 0.999 × (age progress)/4.
The start vector of the parameter searches scores 1.4928.

| Algorithm | Setting 1 | Setting 2 | Setting 3 | Setting 4 | CPU-s (4 trials) |
|---|---|---|---|---|---|
| ps_cem (step 0.08 / 0.05 / 0.12 / 0.16) | 1.4928 | 1.4928 | 1.4973 | **1.5809** | 8,216 |
| ps_spsa (step 0.08 / 0.05 / 0.12 / 0.16) | 1.4928 | 1.4928 | **1.5865** | 1.4928 | 8,383 |
| rl_q_lin (lr, eps: 0.02, 0.1 / 0.01, 0.05 / 0.05, 0.2 / 0.1, 0.3) | **1.3351** | 0.8387 | 1.3351 | 1.3351 | 4,762 |
| rl_ac_gae (lr, lambda: 0.03, 0.95 / 0.01, 0.9 / 0.1, 0.97 / 0.3, 0.8) | 1.3351 | 1.3351 | 1.1878 | **1.3831** | 3,454 |
| plan_acmcts (sims, ac_lr: 4, 0.03 / 8, 0.01 / 2, 0.1 / 16, 0.03) | 1.5182 | 1.5115 | **1.5217** | 1.4731 | 10,862 |
| plan_mcts (sims 4 / 8 / 2 / 16) | 1.5182 | 1.5115 | **1.5217** | 1.4731 | 4,254 |

Bold is the chosen trial (highest training fitness, ties to the lower index). Total
CPU for the 24 trials: 39,932 CPU-seconds (11.1 CPU-hours), plus 724 CPU-seconds for
evaluating the chosen trials.

## Evaluation of the chosen trial (4 evaluation maps, one game each)

| Algorithm (setting) | Wonders | Median Wonder time (s, unfinished = 7200) | Mean F | baltic Britons | graupel Aztecs | arena generic | ghost_lake Mongols |
|---|---|---|---|---|---|---|---|
| ps_spsa (step 0.12) | 4 of 4 | 3075.0 | 1.565 | 3518.5 | 3774.5 | 2631.5 | 2603.5 |
| plan_acmcts (sims 2) | 4 of 4 | 3335.2 | 1.499 | 3553.0 | 5132.0 | 2625.5 | 3117.5 |
| plan_mcts (sims 2) | 4 of 4 | 3335.2 | 1.499 | 3553.0 | 5132.0 | 2625.5 | 3117.5 |
| ps_cem (step 0.16) | 4 of 4 | 3373.8 | 1.551 | 3502.5 | 3306.0 | 3441.5 | 2690.5 |
| rl_ac_gae (lr 0.3, lambda 0.8) | 3 of 4 | 4675.2 | 1.193 | 6188.0 | none | 3162.5 | 3010.5 |
| rl_q_lin (lr 0.02, eps 0.1) | 3 of 4 | 5189.8 | 1.144 | 5667.5 | none | 2938.5 | 4712.0 |

Times are Wonder completion in game seconds.

## What this run shows

- The floor and the full grid matter. In the 11 Dec run (2 settings, 1 generation)
  CEM and SPSA never left the start vector. Here the best settings were ones that run
  had not tried (CEM step 0.16, SPSA step 0.12), and both beat the start vector on the
  training maps (1.5809 and 1.5865 against 1.4928).
- Even with equal games, CPU still differs by about 3 times between algorithms
  (3,454 to 10,862 CPU-seconds for the same 400 budgeted games).
- AC-MCTS again played exactly the same games as plain MCTS, now after 96 training
  games: the actor's bonus for the checklist action stays about 2.0 while its other
  weights reach at most about 0.012, so it always picks the checklist action.
- Linear Q and actor-critic scored exactly 1.3351 on the training maps in 5 of their
  8 trials; the 3 of those I compared game by game played identical games. At this
  budget their hyperparameters changed little.
- 4 evaluation games per algorithm are too few to rank algorithms, and nothing here is
  compared with the paper's numbers.
