# Rerun without the fitness score (in progress, paused 2026-12-23)

Same comparison as `../results_16games_seed0` and `../results_64games_seed0`,
rerun on the branch after merging main (binary from 904eb81), where
`rl_train` trains with `--reward-mode cpp` by default and writes no fitness
field. Same 8 evaluation maps at map seed 0, 2-hour games, fixed reach, same
data copy.

Finished so far:
- `16games/`: all four RL methods in both arms and the checklist alone. The
  checklist's 8 games are identical to the earlier run.
- `64games/`: the checklist, `ac_gae` and `reinforce` in both arms, and `ac`
  with the head start.

Not yet run: `ac` without the head start and `q_tab` in both arms at 64
games, and `mcts`/`acmcts` in both arms. The run was stopped when cloud work
was paused; `run_override_comparison.py --skip-existing` picks it up.
`manifest_part*.json` keep the run records from each restart. When it is
finished, these results replace the two older folders, whose RL runs trained
with the fitness term.
