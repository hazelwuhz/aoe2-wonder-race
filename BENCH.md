# Benchmark

Same prior-rule game as `VALIDATION.md`: seed 7000, 600 game-seconds, tick 0.5, `legacy_gather_reach=True` (`MacroEnv.run_prior(600)`). The C++ command passes `--legacy 1`. Python's default for that flag is true.

One core (`taskset -c 13`), `nice -n 19`, three repeats, minimum wall time. The repeats were not run in parallel with each other.

C++ timer: `steady_clock` around map generation, `run_prior` or the search loop, and the short summary print.

Python prior timer: `time.perf_counter` around `MacroEnv(...)` and `run_prior(600)` only. Python search timer: `perf_counter` around the loop only. The score line is printed after that clock stops.

## Commands

```bash
taskset -c 13 nice -n 19 /home/w/strategy-games-ai/aoe2_cpp/build/aoe2sim prior --seed 7000 --seconds 600 --tick 0.5 --legacy 1
taskset -c 13 nice -n 19 python3 /home/w/strategy-games-ai/aoe2_cpp/tools/bench_prior.py 600 3
taskset -c 13 nice -n 19 /home/w/strategy-games-ai/aoe2_cpp/build/aoe2sim hill --seed 7000 --seconds 120 --tick 0.5 --legacy 1
taskset -c 13 nice -n 19 /home/w/strategy-games-ai/aoe2_cpp/build/aoe2sim cem --seed 7000 --seconds 120 --tick 0.5 --legacy 1
taskset -c 13 nice -n 19 /home/w/strategy-games-ai/aoe2_cpp/build/aoe2sim ac --seed 7000 --seconds 120 --tick 0.5 --legacy 1
taskset -c 13 nice -n 19 /home/w/strategy-games-ai/aoe2_cpp/build/aoe2sim mcts --seed 7000 --seconds 120 --tick 0.5 --legacy 1 --sims 4 --interval 30 --lookahead 240 --depth 3 --rng 0
taskset -c 13 nice -n 19 env PYTHONPATH=/home/w/strategy-games-ai python3 /home/w/strategy-games-ai/aoe2_cpp/tools/bench_ratios.py hill 120
```

`cem`, `ac`, and `mcts` use the same Python invocation with that word in place of `hill`.

## Prior, measured 2026-10-29

The 600 s event streams are the same game. Both hashes are `ba3b0d255b563bc97f8065bd10147313dfc716302e8984a2bb3ef14e4a61b3fa` (1506 events). Feudal is not clicked. Villagers 22, food 432.98999999999774, wood 270, gold 50, stone 200, age dark.

C++ had been keeping a last-seen position for a live deer that had left view. Python drops that deer from memory. The scout then pushed toward different deer, and the 600 s hashes diverged. C++ now drops an unseen live deer the same way. After that change the event files are identical.

| run | C++ wall_s | Python wall_s |
|---|---|---|
| 1 | 0.157237 | 1.3422741040121764 |
| 2 | 0.158943 | 1.5004620469990186 |
| 3 | 0.182197 | 1.4111334140179679 |
| **min** | **0.157237** | **1.3422741040121764** |

Minimum Python / minimum C++ = 1.3422741040121764 / 0.157237 ≈ 8.54.

## Shared search wrapper

Both languages use the same decision problem:

- Prior: `ActionEco` with the `boom_30` thresholds, `auto_macro` false, `prior_action` (loom, lumber camp, mill, age-up, barracks, age building, farm, mining camp, eco tech, dock, one fishing ship).
- Actions: the names in `aoe2_revised/data/macro_actions.json` (58 on this run: the earlier 45, plus twelve market orders for lots 500 and 1000, plus `stone_wall`).
- State for the actor: the 27 features from `MacroEnv.features`.
- Hill climbing: the start sheet `(6, 10, 16, 22)` and eight neighbors, ±2 on lumber, mill, barracks, and farm. Nine games. Score is villager count. No random draw.
- Cross-entropy: 8 samples from `random.Random.gauss` / `PyRandom::gauss` (CPython's cached Box-Muller, standard deviation 2), rounded half-even, clipped at 0. Same four triggers.
- Actor-critic: four episodes, decisions every 30 s, one masked linear update. Actor step 0.03, critic step 0.05. No Adam, no entropy bonus. The action is an inverse-CDF sample of `random()` over the legal actions, in index order.
- MCTS: `mcts.py`'s UCT. 4 simulations, exploration 0.3, lookahead 240 s, depth 3, a decision every 30 s, prior action expanded first, rollout is the prior. The shuffle is `random.Random.shuffle` / `PyRandom::shuffle`. Expansion seed argument 0.

Checked on seed 7000 before the timed search runs. The eight cross-entropy sheets matched:

`5 12 16 24`, `8 11 17 20`, `7 10 15 23`, `5 10 16 23`, `3 10 16 22`, `9 13 17 22`, `6 9 14 23`, `6 10 17 22`.

The 16 actor-critic action indices matched: `3 14 22 15 18 20 24 12 17 8 22 13 8 26 24 29`. The first MCTS untried list matched. The finished 120 s MCTS event hash matched on both sides: `fba12d891f1aee884f735c917c81ff79db9e6db7bd5622d4260af9f1bd1e332e` (105 events, 4 decisions, 7 villagers).

Hill's best villager count was 7 on both sides. Cross-entropy's best was 7. Actor-critic took 16 steps.

A fishing ship or trade cart can be queued once a dock or market exists; the C++ ship is not sent to fish, and boarding a transport is not simulated. `ferry_passengers` is 0, so boarding is illegal on both sides. Seed 7000 has no dock site, so the prior never orders a dock or a ship. These 120 s games stay in the Dark Age.

## Search times, measured 2026-10-29

Each number is the minimum of the three wall-clock runs above. 58 actions. Same draws, same 120 s MCTS event hash.

| algorithm | Python min (s) | C++ min (s) | Python / C++ |
|---|---:|---:|---:|
| hill climbing, 9 games | 3.789220 | 0.513994 | 7.37 |
| cross-entropy, 8 games | 3.241871 | 0.21763 | 14.90 |
| actor-critic, 4 episodes | 3.129934 | 0.135337 | 23.13 |
| MCTS, 4 simulations | 8.742418 | 0.599512 | 14.58 |

The other two Python hill times were 3.932930 and 3.939752. Cross-entropy 3.471084 and 3.854183. Actor-critic 3.410860 and 3.172068. MCTS 9.502859 and 9.043158.

The other two C++ hill times were 0.594052 and 0.528875. Cross-entropy 0.242943 and 0.280875. Actor-critic 0.141785 and 0.172359. MCTS 0.829081 and 0.643471.

## 2026-10-28 numbers, not this program

Those runs used 45 action names, and the 600 s hash was `7abfda7d216198bccb1a9d71c7083063b65e3b456993f6525b4ef81b49624b70`. Cross-entropy, actor-critic, and MCTS drew from NumPy's Generator on one side and `std::mt19937` on the other, so three of the four loops were not the same trajectories. Do not read the ratios below as the current comparison.

Prior minima that day: Python 2.325140747008845, C++ 0.12097, ratio ≈ 19.22.

| algorithm | Python min (s) | C++ min (s) | Python / C++ |
|---|---:|---:|---:|
| hill climbing, 9 games | 9.160659 | 0.308122 | 29.73 |
| cross-entropy, 8 games | 8.021963 | 0.136931 | 58.58 |
| actor-critic, 4 episodes | 3.704182 | 0.10696 | 34.63 |
| MCTS, 4 simulations | 28.864308 | 0.369886 | 78.04 |

## Solo and 1v1 policy transfer

Build the optional runner with `cmake --build build-local --target policy_match`.
Pass a generator seed, deadline in game seconds, and one policy vector per seat.

```bash
./build-local/policy_match 110101 4800 results_v11/vectors/hill_topk_b4.vec
./build-local/policy_match 110101 4800 results_v11/vectors/hill_topk_b4.vec results_v11/vectors/all_fixes.vec
./build-local/policy_match 110101 4800 results_v11/vectors/all_fixes.vec results_v11/vectors/hill_topk_b4.vec
```

The runner uses a 96-tile land generator, generic civilization, fog, and a
0.5-second tick. A finish time of `-1` means that player had yet to finish when
the run ended. Winner `-1` means no Wonder finished and winner `0` means a
same-tick draw. Both seats use the supplied frozen vectors. Repeat across the
same seeds in both seat assignments to account for seat effects.

## One-action checklist rollout

Run the checklist, one-action rollout, and MCTS on the same matches with
`aoe2sim macroeval --method prior,rollout_one,mcts --tasks MAP@SEED:CIV,...
--seconds S --sims N --out FILE.json`. Supply `--macro-vector FILE` to use one
frozen economic policy for all three methods. The results include per-match
wall time, decisions and departures from the checklist.

`rollout_one` simulates each legal first action for one 20-second decision
interval, follows the checklist for one further interval when time remains,
and ranks the resulting states by the existing Chapter 9 hand-written score.
It re-evaluates after every real decision. MCTS backs up the engine's macro
return, so the comparison varies both search and scoring. Treat this as a
solo benchmark on known maps. The copied simulator state contains the full
map even when the in-match checklist respects visibility.

## Incremental Wonder rollout cost

Build the optional `rollout_probe` target to compare a readiness score, short
rollouts, and full continuations from the same first-Imperial snapshot.

```bash
cmake --build build-local --target rollout_probe
./build-local/rollout_probe results_v11/vectors/hill_topk_b4.vec 120201 120202 120203 120204 > rollout.csv
```

Each candidate changes the Wonder crew limit and runs the same economy policy
from an independent copy of the snapshot. The CSV records completion,
Wonder readiness, and wall-clock microseconds including the copy and score.
Lookahead `4800` runs to the absolute game deadline at 4800 seconds. Sum
candidate times when comparing the cost of a full decision.

## Completion-classifier rollout

`analysis/fit_leaf_classifier.py` fits a standardized logistic completion
classifier from full-match JSONL snapshots. It requires explicit disjoint
training and test map names, checks their outcome labels and match horizons,
and exports the coefficients, exact feature order, map lists, file hashes,
and held-out AUC and Brier score. Fitting requires run provenance recording the
editor scenario keys and source hashes, simulator binary hash, imported map
data hash, and the hashes of the input files. The trainer verifies those
against its inputs and rejects unlisted maps and matches without an explicit
`played` status. This records and checks the supplied provenance; it does not
independently prove the simulator actually used the declared map data. NumPy
and scikit-learn are required to fit
the model. All matches are still simulated by the C++ engine.
The C++ model loader rejects models lacking the editor-map provenance fields.
It checks that the fields exist, not that their claims are authentic.
Each match has equal total weight during fitting and validation, so matches
with more frequent snapshots do not outweigh the others. Snapshots from the
same match remain correlated; their count is not an independent sample size.
The report also scores one snapshot per held-out match, choosing its first
snapshot at or after 600 game seconds. Matches that finish earlier are absent
from that particular check, and the time model includes only completions.

`analysis/evaluate_frozen_leaf.py` applies already-fitted models to a new
editor-map match file without retraining. It checks the recorded binary,
map-data, model and match-file hashes, chooses one snapshot per match at or
after the requested time, and reports probability error and completion-time
error separately for the model's fitting maps and held-out maps. Time errors
are limited to completed matches and use the same time clipping as the C++
rollout. The input must have explicit successful match status and full horizon.
This evaluation does not itself show that a model improves action selection.

`leaf_action_probe` makes a focused decision check on one saved editor map.
It follows the scripted policy to the requested game time, scores every legal
action after one scripted continuation step with the probability model, the
time model and the existing hand-written heuristic, and verifies those choices
against the actual rollout functions. It then continues the distinct choices
from the same starting state with the scripted policy until the Wonder or the
deadline. If all methods pick the same action it also tries the next-highest
probability action. Output includes every action's scores, the selected
actions, age times, resources, villagers and computer time. The simulation
uses copies of the complete world, so this is a full-information development
check, not a fog-safe POMDP test or a broad performance comparison.
The optional `--scores-only` flag skips full continuations. It can identify
positions where the scores recommend different actions before selecting
positions for a continuation check.
Alternatively, `--action ID` runs one specified legal action. Run each action
in a separate process with its own time limit to retain completed results if
another action is slow; a process timeout is not a failed Wonder outcome.
Food-source amounts are removed from sources after the decision, including
food still carried at the end; gathered resources are cumulative deliveries.

```bash
cmake --build build --target leaf_action_probe
./build/leaf_action_probe 'arabia#1' probability.json time.json 600 7200 > probe.json
```

```bash
python3 analysis/fit_leaf_classifier.py --input matches.jsonl \
  --provenance run.json --map-cache named_map_cache_real.json \
  --train-map training_map_name --test-map held_out_map_name --out leaf.json
aoe2sim macroeval --method rollout_one,rollout_completion --leaf-model leaf.json \
  --tasks 'evaluation_map#0@7000:aztecs' --seconds 7200 --out comparison.json
```

The model predicts completion by its recorded deadline. The benchmark rejects
a model with a different deadline or feature schema. Each rollout tries one
legal action, continues for one checklist step, and ranks the resulting state
by predicted completion probability. A completed Wonder scores one and an
unfinished terminal match scores zero. The hand-score and classifier
conditions use the same action search and continuation. Copied rollout states
contain the full map. Models fitted on old runs describe those policies and
maps, so evaluate calibration and action quality on new matches before drawing
conclusions about their value in planning.

To verify that the C++ leaf scorer and Python fitting script interpret a saved
snapshot identically, use `python3 analysis/check_leaf_features.py --binary
/path/to/aoe2sim --task 'arabia#0@7000:aztecs'`. The checker compares all 15
inputs from one C++ state against its emitted snapshot.

## Conditional completion-time rollout

`analysis/fit_leaf_time.py` fits ridge regression using snapshots from matches
that finished by the deadline. Its target is absolute Wonder completion time in
game seconds. It exports the same 15-feature schema as the classifier, training
and test map names, input hashes, held-out errors, and the number of completed
matches per map. Maps with no completion contribute no regression examples;
the output records the zero rather than treating an unfinished match as a
completion. Match failures and unfinished matches do not appear in the fit.

Use `macroeval --method rollout_one,rollout_completion,rollout_time
--leaf-model probability.json --time-model time.json --seconds 7200` to
compare the three leaf scores on the same actions and checklist continuation.
The time model's output is clipped between the current game time and deadline.
A completed terminal state uses the actual finish time, and an unfinished
terminal state receives the deadline. The model is conditional on finishing
and does not estimate the probability of completion. This is an explicit
limitation when comparing it with a completion classifier.
