# Where the paper's results came from, and what is still missing

Written 2026-12-11. The result files in this folder, in
`experiments/transfer_elo_2h/` (the JSON, PNG and `master_queue_runner.py`
files) and in `experiments/track_u4_panels_bc/` were copied byte for byte from
branch `wip/transfer-1v1-duel-and-handoff` at commit `2f73449`
(2026-12-05). That branch stays as it is.

## Code that produced them

- The runs used the code on `wip/transfer-1v1-duel-and-handoff` at `2f73449`,
  including the C++ `duel` command in `src/rl_train.cpp` and that branch's
  copies of `redesigned_suite_runner.py` and `transfer_elo_runner.py`.
- `main` does **not** have the C++ `duel` command. Bringing it over is the C++
  half of PR #167, which conflicts with #168 (8 conflicting hunks in
  `src/rl_train.cpp`, 2 in `src/main.cpp`, 1 each in `src/policy.cpp` and
  `src/rl_train.hpp`). That port is paused, so it is not part of this change.
- The two runner scripts on `main` are the later, verified versions from
  commit `a26be11` (Python half of #167). They differ from the versions that
  produced these results (23 and 24 conflicting hunks against the wip copies).
  To see the exact code used, check out `2f73449`.
- The runner scripts hard-code the run machine's folder (a Linux machine, not
  the Mac):
  `BASE = /home/w/academics/CGOE/AA228/final project/experiment visuals/wonder-v3/mini-script-priors/followup/equal_budget_arms`.
  `TOURNAMENT_32_SUMMARY.json` records its split file under
  `BASE/redesigned_suite/suite4_t32_2h_seed0/`, so the outputs were written to
  `BASE/redesigned_suite/` (the runner's `WONDER_REDESIGNED_OUT`).

## Files that exist only on the run machine

None of these are committed on any branch of this repository (checked with
`git log --all` on 2026-12-11).

### Python modules the runners import

| File (where the runner looks for it) | Imported by | What the call sites use |
|---|---|---|
| `BASE/common_upgraded.py` (or `BASE/upgraded_ablations/`) | `transfer_elo_runner.py`, `redesigned_suite_runner.py` (main and wip), `master_queue_runner.py`, `u4_panels_bc_24algos.py` | `ALL_24_ALGOS`, `TRAINABLE_18_ALGOS`, `PS_6_ALGOS`, `RL_12_ALGOS`, `ALL_10_CIVS`, `CIVS_10`, `to_task_tuples`, `build_stratified_ablation_split`, `get_live_cores`, `load_cluster_map_pools` |
| `BASE/tournament_24_algos.py` | same four scripts; `redesigned_suite_runner.py` also runs it as a subprocess for Suite 4 | `from_unit`, `to_unit`, `INT_FLOOR`, `ENV`, `SENS`, `CIVS_10`, `BROKEN_MAPS`, `_UID`, `eval_vectors_tasks`, `summarize_games`, `sample_prior_vectors`; reads env `T24_OUT_DIR`, `T24_TRAIN_HORIZON`, `T24_SPLIT_SEED`; flags `--cores`, `--anchor-s` |
| `BASE/u3_upgraded_arms.py` (or `upgraded_ablations/`) | `master_queue_runner.py` | `run_arm_suite` |

### Scripts with no committed version at all

- The **32-algorithm** tournament driver behind `suite4_t32_2h_seed0/`
  (the committed runner only knows a 24-algorithm Suite 4).
- The **32-algorithm** factorial driver (9,600 games, 32 x 30 maps x 10
  civilizations); the committed runner's Suite 1 covers 24 algorithms.
- The 8-player free-for-all runner and its Glicko-1 scoring
  (`FFA8_FINAL_336_GLICKO.json`, `FFA8_FINAL_360_GLICKO.json`).
- The analysis scripts that wrote `FACTORIAL_32_ANOVA_FULL.json`,
  `FACTORIAL_32_ANOVA_28CLEAN.json` and `SUITE3_TRANSFER_ANALYSIS.json`
  (including the Wilcoxon p = 0.8438 and the 1v1 Elo ratings).
- The plotting scripts for every PNG here, including
  `scatter_solo_time_vs_1v1_elo.png` and
  `paper_figures/scatter_solo_time_vs_ffa8_glicko_360.png`.

### Raw per-game files (paths the committed runner writes, under `BASE/redesigned_suite/`)

- `suite1_factorial_30x10x24/factorial_games*.jsonl` (and the 32-algorithm factorial's game file)
- `suite2_uniform_hp_24x4/uniform_hp_96trials.jsonl`
- `suite3_redesigned_transfer_1v1/redesigned_transfer_games.jsonl` (1,296 games; needed to recompute the 1v1 Elo)
- `suite4_t32_2h_seed0/disjoint_seed0_split.json` and the per-round game logs
- the 8-player match logs behind the 336- and 360-match Glicko files
- `REDESIGNED_SUITE_STATUS.json`

## Rebuilt figures

`plot_solo_vs_rating.py` rebuilds the solo-time vs. rating scatterplots from
committed JSONs. Solo time is each algorithm's median 2-hour Wonder time in
minutes over solved games in the 32-algorithm factorial (30 maps x 10
civilizations, seed-0 maps).

- **8-player FFA (n = 32, 360 scheduled matches, 346 valid):** Pearson
  r = -0.774 (p = 2.0e-07), matching the committed figure. Spearman
  rho = -0.711 (p = 5.1e-06, average ranks for ties); the committed figure
  prints -0.701. I could not reproduce -0.701 with any common tie rule.
  A likely cause is ties in the rounded medians (six algorithms share 53.76 min
  and five share 55.02 min), which the original script may have broken with
  unrounded values; that is unconfirmed. Output:
  `rebuilt_scatter_solo_time_vs_ffa8_glicko_360.png`,
  `rebuilt_solo_vs_ffa8_glicko_360_stats.json`.
- **1v1 Elo (n = 18):** cannot be rebuilt. No committed file holds the
  per-algorithm 1v1 Elo values, and the 1v1 game file is not committed. Once
  the Elo values are available as `{"algo_key": rating}`, run
  `python3 plot_solo_vs_rating.py ratings elo.json`.

Note: `FACTORIAL_32_ANOVA_FULL.json` and `..._28CLEAN.json` give identical
per-algorithm medians, so dropping `ctr_monsoon#0` and `land_madness#0` did not
change any solo median (those maps had no solved games counted in the medians).
