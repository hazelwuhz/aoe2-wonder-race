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

## Linear SARSA trace comparison

Run `aoe2sim rl_train --algo sarsa_lin` with the same task file, training
settings and reward in both conditions. Use `--sarsa-lambda 0` for one-step
SARSA and `--sarsa-lambda 0.8` for accumulating eligibility traces. `--gamma`
sets the discount in both the SARSA target and the trace decay. It defaults
to `1` for this method. Evaluation uses the greedy policy with frozen weights.
The JSON records the discount, trace setting and checkpoint weights.

Earlier `sarsa_lin` benchmarks only decayed the currently selected action's
trace. Report those scores with their engine revision and rerun this method
before interpreting them as results for standard SARSA(λ).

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

## Paired CEM and Evolution Strategies comparison

Use `aoe2sim transfer --method cem` and `aoe2sim transfer --method es` with
the same `--init`, `--train`, `--test`, `--seconds`, `--step`, `--budget`,
`--threads`, and `--rng`. Use a separate `--out` file for each. The `#seed`
in an imported map name chooses the saved editor map. The `@seed` that follows
it sets the simulator's random seed. Use a budget that is a multiple of eight
candidate vectors. Each candidate plays every training match. The starting
vector is screened and replayed separately from that budget.

Both methods begin with the same independent Gaussian per active coordinate
in the unit box, with standard deviation `2 × --step` and the same first eight
perturbations. They select the best evaluated vector on training matches and
then replay it on the test matches. The CEM update refits its Gaussian to the
top two candidates. The ES update uses logarithmic rank weights from Equation
10.13 in *Algorithms for Decision Making*, averaging ranks on ties. It takes
a natural-gradient step for the mean (rate 0.2) and each coordinate's log
standard deviation (rate 0.1 with a Gaussian Fisher factor of 1/2). The
separate learned scales make this a diagonal Gaussian strategy. The existing
`reinforce` option uses the standardized search score as the update weight.

Every method compares candidates by the Wonder Race rule (`--objective wonders`, the
default): Wonders finished within the horizon, then a faster censored median Wonder time
(a game with no Wonder counts at the horizon), then a faster censored mean. The old fitness
score is used only with `--legacy-fitness --objective fitness`, to reproduce earlier runs.

The CLI reports candidate counts, the incumbent's Wonders and censored median at each generation,
the selected vector, both policies' results on each map, and wall time for
the invocation. Record the command alongside the JSON to retain the search
step and the identity of the starting vector. The older solo tournament had
its own CEM runner, so pair ES with the CEM result from this same entry point.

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

## Approximate iterated best response

`analysis/iterated_best_response.py` performs Gaussian policy-vector search
against a growing pool of frozen opponents. Every candidate plays each training
map against each opponent from both starting positions. Its score is mean
Wonder Race win rate, with draws worth half a point. Ties keep the current
policy when possible and otherwise use the recorded random seed. The selected
policy joins the opponent pool for the next round. This is an approximate
best-response procedure using finite candidate samples.

The script requires a C++ binary with the `duel` command. For example

```bash
python3 analysis/iterated_best_response.py --binary /path/to/aoe2sim \
  --tasks /path/to/train-tasks.json --start-vector /path/to/start.vec \
  --opponent-vector /path/to/opponent.vec --out-dir /path/to/new-output-dir \
  --rounds 2 --candidates 4 --seconds 7200 --seed 5
```

Training tasks are a JSON array of objects with `map`, `seed`, and `civ`.
An editor seed belongs in the map name, such as `arabia#0`. Match records,
candidates, seed, engine hash, CPU time, and wall time are saved. Failed or
timed-out matches stop the search and receive no score. Final evaluation on
held-out maps and opponents requires a separate experiment. The `duel` code
is currently in an unmerged development checkout and must be reviewed before
interpreting competitive results.

## Editor-scenario map belief prototype

`EditorScenarioPrior` in `src/editor_belief.hpp` loads an explicit list of saved
Scenario Editor maps and assigns equal weight to each entry. It filters that
fixed list using only a `MapSight` of explored terrain and remembered static
resources. An empty result means no candidate is supported; it must not be
replaced with the true hidden map. The caller is responsible for selecting
candidate scenarios without seeing the hidden seed and for keeping test maps
out of the prior when appropriate.

This is groundwork, not an integrated QMDP, calibrated posterior, or complete
game state. Filtering currently compares land/water and static wood, berries,
gold, and stone locations; it does not model hidden players, mobile animals,
resource amounts, or every terrain subtype. Exact matching can leave no
candidate even for a perfectly valid observation. Candidate weights are equal
per supplied map, not learned map-generation probabilities.

For a C++ wiring check against the editor exports, set `AOE_REAL_MAP_CACHE` to
the imported Scenario Editor data and run:

```bash
cmake --build build --target editor_belief_test
./build/editor_belief_test
```

The test uses saved Arabia #0 and Mediterranean #0. It checks revealed
terrain and resource filtering, invariance to changes in hidden terrain and
resources, an unsupported observation, and rejection of a non-editor key. It
does not measure gameplay performance or posterior accuracy.

`editor_belief_probe` measures exact-match support on four saved map families.
It observes editor seed 0 and compares only editor seeds 3–9 of the same
family, leaving seeds 1 and 2 unused. It records the number of explored tiles,
known static resources, and remaining candidates after 20, 60 and 200 game
seconds. This is a diagnostic of the candidate set, not a test of scouting
value or solver performance. Its fixed prior is selected without the observed
map seed; it does not solve the empty-support problem.

## Two-decision forward search

`aoe2sim macroeval --method forward_two` enumerates each legal macro action
and each legal next action. It scores the resulting state with the existing
Chapter 9 heuristic and chooses the first action in the highest-scoring pair.
It repeats that search at the next decision. Use the same tasks and
`--macro-vector` as `rollout_one` for a paired comparison. Both methods
use copied simulator states with full map information, and their costs depend
on the number of legal actions.

## Three-action open-loop search

`aoe2sim macroeval --method open_loop_three` enumerates fixed sequences of
three macro actions from the actions legal at the initial decision. It scores
the end state with the Chapter 9 heuristic, chooses the first action, and
replans at the next real decision. Subsequent actions in a simulated sequence
may no longer be legal. The engine handles them through its ordinary action
application rules. The copied simulation contains the full map.

The number of sequences grows cubically with the initial action count. In a
60-game-second generated-map smoke run, the search took 52.36 wall seconds
for three decisions while the checklist took 0.035 seconds. This single run
only measures wiring and local cost.

## Two-decision branch-and-bound search

`aoe2sim macroeval --method branch_bound_two` runs the existing depth-two
branch-and-bound planner with the Chapter 9 heuristic and its score ceiling.
Pair it with `forward_two` on the same match. The ceiling applies to that
heuristic after one remaining macro step. The benchmark has not established
that the ceiling bounds Wonder completion probability or other utilities.
The match output includes decision counts but does not count pruned branches.

## Sampled successor search

`aoe2sim macroeval --method sampled_successors --successor-samples K
--sample-depth D` evaluates all legal actions and averages K simulated
successors per action at each node to depth D. Each successor copies the
current simulator state and receives independent simulator random streams.
The cutoff uses the Chapter 9 heuristic, without accumulated step rewards.
K defaults to 1 and D defaults to 2. Both values are recorded in the output.

This samples transition randomness in the simulator. It uses the copied full
map and does not sample hidden maps or opponent strategies. If the simulator's
next state is effectively deterministic for a decision, increasing K can repeat
the same outcome. Branching grows rapidly with the number of legal actions,
K, and D, so measure the decision cost before a full run.

## Prioritized replay Q-learning

`aoe2sim rl --method prioritized_replay_q --map MAP --seed SEED --civ CIV
--seconds S` runs the Chapter 17 online learner. After its 32-transition
buffer fills, it performs eight replay updates. Transitions are sampled in
proportion to `(|TD error| + 1e-6)^0.6`, with normalized importance weights
using exponent 0.4. The existing linear gradient norm cap remains in effect.
Replay uses the legal actions stored for the successor state and does not
bootstrap terminal transitions. The output records the replay settings and
number of updates. The model is initialized anew for each invocation.

## Multi-match prioritized replay

`aoe2sim rl_train --algo prioritized_replay_lin --tasks tasks.json --test-key
test --episodes 128 --workers 2 --horizon 3600 --gamma 0.99 --out replay.json`
retains a linear Q function and replay buffer across the training matches,
then freezes the learned weights for test-map evaluation. The output includes
the checkpoint, training return, each training game's Wonder and age-up times, replay size and
update counts. It trains on the engine's per-step milestone reward (`--reward-mode cpp`, the default).

Use `--replay-seed`, `--replay-capacity`, `--replay-warmup`,
`--replay-updates`, `--priority-alpha`, and `--importance-beta` to record
and vary the replay configuration. Their defaults are 7100, 512, 32, 4, 0.6,
and 0.4. Alpha 0 gives uniform sampling. Transitions retain the legal
successor actions and terminal status. Importance weights are normalized by
the largest weight in the current buffer.

## Dyna-Q

`aoe2sim rl --method dyna_q --map MAP --seed SEED --civ CIV --seconds S`
runs tabular Q-learning on the Chapter 17 binned macro state. Each real
transition updates Q and replaces the stored latest transition for that
state-action pair. Five additional updates sample observed pairs uniformly
and use their stored reward, successor, legal actions, and terminal status.
The output counts simulated updates and stored state-action pairs. The model
is reset for each invocation. This is a tabular last-observation model, so its
ability to represent stochastic or partially observed transitions is limited.

`aoe2sim rl_train --algo dyna_q --tasks TASKS --test-key test --episodes N`
retains the Q table and transition model across training matches, then evaluates
the frozen table on the test tasks. `--planning-steps` sets the number of
model updates per observed transition (zero is the no-planning control), and
`--planning-seed` sets the sampling seed. `--gamma`, `--lr`, and `--eps` set
the discount, learning rate, and training exploration rate. The JSON includes
these settings, model size, update counts, and the frozen Q table. Parallel
workers in a training batch use the same Q table at the start of that batch;
updates occur after the batch finishes. Only the v1 observation schema is
supported by its 672-state aggregation.

The multi-match `rl_train` runner stops with a nonzero exit if any worker
throws, reports the phase and task, and does not write a new result file for
the interrupted run. All workers in the batch are joined first, and no partial
batch is passed to the learner. If the chosen output path already contains a
file from a previous run, that old file is not deleted: use a fresh output path
and check the exit status before consuming results.

## Full-covariance CMA-ES policy search

`analysis/cma_es.py` runs full-covariance CMA-ES and delegates every match
to `aoe2sim evalvecs`. Install NumPy, build the C++ simulator, and supply a
JSON file with nonempty `train` and `test` arrays containing `map`, `seed`,
and `civ`. An editor seed belongs in the map name, for example `arabia#0`.
The separate `seed` field controls simulator randomness.

```bash
AOE_REAL_MAP_CACHE=/path/to/editor-maps.json \
  python3 analysis/cma_es.py --binary /path/to/aoe2sim --split /path/to/split.json \
    --start-vector /path/to/start.vec --out /path/to/cma.json \
    --population 8 --generations 10 --sigma 0.16 --seconds 3600 \
    --eval-seconds 7200 --threads 2 --seed 5
```

All candidates play every training task. The initial vector also plays those
tasks, and the best observed vector is chosen on the training tasks alone, by Wonders finished, then
censored median and mean Wonder time (`analysis/wonder_score.py`).
After training, both the initial and selected vectors play the test tasks.
The JSON records all candidates, per-match outputs, actual child process CPU
time, elapsed time, and the binary hash. A failed or missing match aborts the
run. Test outcomes do not alter selection.

The method uses a full covariance matrix, rank-one and rank-mu adaptation,
and cumulative step-size adaptation as in Hansen's CMA-ES tutorial
(https://arxiv.org/abs/1604.00772). Proposals are clipped to the search
box before C++ evaluation and the unrounded proposal drives adaptation.
This boundary treatment is a design choice. Integer and category parameters
are converted by the simulator. The textbook's section 10.6 presents
isotropic evolution strategies, so identify CMA-ES as an additional method.
The benchmark must still measure runtime and account for the matrix overhead.

Pass `--method isotropic_es` to run fixed-scale isotropic Evolution
Strategies on the same training and evaluation interface. This uses an even
population of antithetic Gaussian perturbations, logarithmic rank weights and
a configurable `--learning-rate`. Its `--sigma` stays fixed. The output
records both settings. CMA-ES and isotropic ES use different random sampling
rules, so use independent repetitions as well as matching tasks and budgets.

## Behavioral cloning of the scripted policy

`aoe2sim rl_train --algo behavioral_cloning` collects decisions from the
scripted macro policy on the training maps. It fits a linear softmax policy to
predict those decisions, using only the actions legal in each recorded state.
The learned policy has zero scripted-action bonus and is evaluated greedily on
the requested test maps. This is a supervised imitation baseline for DAgger.

For example, with a task JSON containing `train` and `test` arrays, run

```bash
aoe2sim rl_train --algo behavioral_cloning --tasks tasks.json --test-key test \
  --episodes 16 --workers 2 --lr 0.03 --horizon 3600 --trace-inputs --out cloning.json
```

The output contains training cross-entropy and action agreement before each
batch update, a softmax checkpoint, and normal per-match evaluation records.
The demonstrator is the scripted macro policy. The method does not query an
expert at states visited by the learner, which is a separate DAgger experiment.

## Dataset aggregation

`aoe2sim rl_train --algo dagger` uses the same supervised model and CLI as
behavioral cloning. The first batch collects expert demonstrations. Later
batches play the current stochastic learner and label every visited state with
the scripted policy's legal action. Each update fits all accumulated labels.
The training curve records whether the latest states came from the expert or
learner and the current total number of labels. Evaluation freezes the learner
and uses greedy actions with zero scripted-action bonus.
The training curve also records `expert_action_counts` for the accumulated
dataset, indexed by the same action IDs used in evaluation. This makes it
possible to spot a dominant no-op label before interpreting agreement.

The multi-match `rl_train` runner stops with a nonzero exit if any worker
throws, reports the phase and task, and does not write a new result file for
the interrupted run. All workers in the batch are joined first, and no partial
batch is passed to the learner. If the chosen output path already contains a
file from a previous run, that old file is not deleted: use a fresh output path
and check the exit status before consuming results.
