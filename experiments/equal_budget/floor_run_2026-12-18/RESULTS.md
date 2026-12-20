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
  selection games. This run predates the MCTS settings search: plain MCTS varied only
  its simulation count (2, 4, 8, 16) and used 4 of its 100 games per trial. The runner
  in this pull request would spend all 100 on 25 MCTS settings per trial; that search
  has not been run at full length.
- Budget check in `summary.json` (written by the runner as it was on 18 Dec):
  equal_trials true, equal_games_trainable true, all_settings_explored true,
  iteration_floor_met true, budget_not_usable [plan_mcts].

## Each setting on the training maps

Rewritten on 20 Dec 2026 in game terms; no fitness score is used. Wonder times are in
minutes of game time on the 4 training maps (2-hour limit). "Censored" counts an
unfinished game as 120 minutes. The start settings (the engine's built-in vector)
finish all 4 with a median of 58.5 and a mean of 60.9 minutes.

| Algorithm | Setting | Games | Iterations | Wonders | Median (censored) | Mean (censored) | CPU-hours | Wall hours |
|---|---|---|---|---|---|---|---|---|
| CEM | step 0.08 | 100 | 3 rounds | 4/4 | 58.5 | 60.9 | 0.32 | 0.16 |
| CEM | step 0.05 | 100 | 3 rounds | 4/4 | 58.5 | 60.9 | 0.69 | 0.35 |
| CEM | step 0.12 | 100 | 3 rounds | 4/4 | 60.3 | 60.3 | 0.64 | 0.33 |
| CEM | **step 0.16** | 100 | 3 rounds | 4/4 | **48.5** | 50.3 | 0.63 | 0.34 |
| SPSA | step 0.08 | 100 | 3 rounds | 4/4 | 58.5 | 60.9 | 0.53 | 0.29 |
| SPSA | step 0.05 | 100 | 3 rounds | 4/4 | 58.5 | 60.9 | 0.35 | 0.18 |
| SPSA | **step 0.12** | 100 | 3 rounds | 4/4 | **48.7** | 49.6 | 0.27 | 0.14 |
| SPSA | step 0.16 | 100 | 3 rounds | 4/4 | 58.5 | 60.9 | 1.18 | 0.71 |
| Linear Q | **lr 0.02, eps 0.1** | 100 | 24 passes | 4/4 | **79.0** | 79.8 | 0.32 | 0.26 |
| Linear Q | lr 0.01, eps 0.05 | 100 | 24 passes | 1/4 | 120.0 | 102.3 | 0.27 | 0.20 |
| Linear Q | lr 0.05, eps 0.2 | 100 | 24 passes | 4/4 | 79.0 | 79.8 | 0.34 | 0.27 |
| Linear Q | lr 0.1, eps 0.3 | 100 | 24 passes | 4/4 | 79.0 | 79.8 | 0.38 | 0.31 |
| Actor-critic (GAE) | **lr 0.03, lambda 0.95** | 100 | 24 passes | 4/4 | **79.0** | 79.8 | 0.20 | 0.13 |
| Actor-critic (GAE) | lr 0.01, lambda 0.9 | 100 | 24 passes | 4/4 | 79.0 | 79.8 | 0.21 | 0.15 |
| Actor-critic (GAE) | lr 0.1, lambda 0.97 | 100 | 24 passes | 4/4 | 100.0 | 97.5 | 0.33 | 0.20 |
| Actor-critic (GAE) | lr 0.3, lambda 0.8 | 100 | 24 passes | 4/4 | 79.4 | 74.0 | 0.22 | 0.17 |
| AC-MCTS | **sims 4, ac_lr 0.03** | 100 | 24 passes | 4/4 | **57.8** | 57.8 | 0.56 | 0.31 |
| AC-MCTS | sims 8, ac_lr 0.01 | 100 | 24 passes | 4/4 | 58.4 | 58.6 | 0.71 | 0.39 |
| AC-MCTS | sims 2, ac_lr 0.1 | 100 | 24 passes | 4/4 | 58.0 | 57.4 | 0.52 | 0.29 |
| AC-MCTS | sims 16, ac_lr 0.03 | 100 | 24 passes | 4/4 | 62.6 | 63.2 | 1.22 | 0.69 |
| MCTS | **sims 4** | 4 of 100 | none | 4/4 | **57.8** | 57.8 | 0.15 | 0.08 |
| MCTS | sims 8 | 4 of 100 | none | 4/4 | 58.4 | 58.6 | 0.29 | 0.17 |
| MCTS | sims 2 | 4 of 100 | none | 4/4 | 58.0 | 57.4 | 0.08 | 0.05 |
| MCTS | sims 16 | 4 of 100 | none | 4/4 | 62.6 | 63.2 | 0.66 | 0.38 |

Bold is the setting that the game-metric rule now in this pull request picks: most
Wonders, then fastest censored median, then fastest censored mean, then the lower
trial. The run itself picked by fitness; that differed for actor-critic (it kept
lr 0.3, lambda 0.8) and for AC-MCTS and MCTS (they kept sims 2). Total CPU for the
24 trials: 11.1 CPU-hours.

## Held-out maps (4 maps, one game each)

| Algorithm (setting by the game-metric rule) | Wonders | Median (censored) | Baltic Britons | Graupel Aztecs | Arena generic | Ghost Lake Mongols |
|---|---|---|---|---|---|---|
| Start settings (no tuning) | 4/4 | 50.1 | 53.8 | 84.1 | 46.4 | 44.6 |
| SPSA (step 0.12) | 4/4 | 51.2 | 58.6 | 62.9 | 43.9 | 43.4 |
| CEM (step 0.16) | 4/4 | 56.2 | 58.4 | 55.1 | 57.4 | 44.8 |
| AC-MCTS (sims 4) | 4/4 | 56.4 | 59.0 | 83.4 | 43.0 | 53.9 |
| MCTS (sims 4) | 4/4 | 56.4 | 59.0 | 83.4 | 43.0 | 53.9 |
| Actor-critic (lr 0.03, lambda 0.95) | 4/4 | 86.5 | 94.5 | 104.4 | 49.0 | 78.5 |
| Linear Q (lr 0.02, eps 0.1) | 3/4 | 86.5 | 94.5 | not finished | 49.0 | 78.5 |

The start settings and the AC-MCTS and MCTS picks were played on 20 Dec with the same
engine source (files in `extra/`); the others are the run's own evaluation games.

## What this run shows

- Every candidate is played on the same 4 training maps, so the step at round 2 in
  `plots/1_cem_spsa_wonder_time_by_round.png` is a better candidate, not easier maps.
  Round 1 samples around the start; CEM then recentres on its 2 best, and SPSA moves
  along the slope it measured, so round 2 is the first that uses what round 1 found.
- On the training maps CEM and SPSA cut the median Wonder time by about 10 minutes
  (58.5 to 48.5 and 48.7). On the held-out maps neither beat the untuned start
  settings' median (50.1): SPSA 51.2, CEM 56.2. Four games are too few to say more.
- CEM step 0.12 shows why the engine's internal score is not the user's metric: the
  search kept the candidate with the best mean score, and its median Wonder time is
  slower than the start (60.3 against 58.5).
- The learners' final policies chose a single action at every decision in 6 of their 8
  settings: "do nothing" in 4 (linear Q three times, actor-critic once), another
  single action in 2. Always doing nothing skips the dozen build orders the checklist
  makes (it also says "do nothing" about 9 decisions in 10) and costs about 20 minutes
  per Wonder (median 79.0 against 58.5). Once one
  action takes every turn, every game on a map repeats exactly, so learning stops
  (`plots/4_learner_training_games.png`, from replays that reproduced the run's games
  exactly). All softmax learners start with a bonus of 2.0 toward the checklist's
  action, and nothing keeps their choices spread out.
- AC-MCTS played the same games as plain MCTS; at 2 to 16 simulations, fewer than the
  15 to 45 legal actions, the search barely changes the checklist's choice.
- Equal games still meant up to about 3 times the CPU between algorithms.
