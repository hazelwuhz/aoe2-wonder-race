# Building and running the code

This is a C++17 port of the Age of Empires II simulation in the Python package `aoe2_revised`. It is meant to reproduce that package on the same integer seeds. For the project itself, read the [report](../README.md).

The build needs `aoe2_revised`, which is a separate package and is not in this repository.

## Where things are

| Path | Contents |
| :-- | :-- |
| `src/` | C++ simulator, policies and learning algorithms |
| `analysis/` | Python drivers for policy search and reinforcement learning, and the analysis scripts |
| `tools/` | Map import, parity checks and small utilities |
| `tests/` | Tests |
| `experiments/`, `results_v11/`, `results_transfer/` | Experiment runners, saved results and logs |
| `docs/figures/` | Figures used in the report |

## Build

The `aoe2sim` executable uses LAPACK for LSPI. CMake discovers the library on both macOS and Linux. On Debian or Ubuntu, install `liblapack-dev` before configuring.

```bash
# Run from the repository root. Point this at the reference package directory.
cmake -S . -B build-local -DAOE2_REVISED_DIR=/path/to/aoe2_revised
cmake --build build-local -j2
./build-local/aoe2sim prior --seed 7000 --seconds 300 --tick 0.5 --legacy 1
```

The data directory must contain `mechanics.json` and `macro_actions.json`. [`WONDER_RACE_MDP.md`](../WONDER_RACE_MDP.md) records revision `wonder-race-mdp-1` of the Wonder Race decision process and those 59 actions, [`WONDER_RACE_POMDP.md`](../WONDER_RACE_POMDP.md) records revision `wonder-race-pomdp-1` of the partially observable formulation and paired scouting comparison, and [`SEARCH_SPACE.md`](../SEARCH_SPACE.md) records revision `search-space-119-1` of the 119-coordinate policy search space. Record the reference package revision or hashes of those two files with benchmark results. CMake defaults to a sibling `aoe2_revised` and resolves the package path at configure time. An existing `build/` may contain a cache from the older checkout.

Set the same package path in the environment when building without CMake or
running the Python checks. For example, from the repository root:

```bash
export AOE2_REVISED_DIR=/path/to/aoe2_revised
AOE2SIM="$PWD/build-local/aoe2sim" tools/parity.sh 7000
```

Mechanics are read from `aoe2_revised/data/mechanics.json` (parsed in-tree; no nlohmann dependency). CPython `random.Random` is implemented directly: `random()` is MT19937 `genrand_res53`, and `math.hypot` is CPython's fma-based `vector_norm`.

## Run experiments

Point the scripts at your build and at a train/test split of maps. The library is `libaoe2live.dylib` on macOS and `libaoe2live.so` on Linux.

```bash
export AOE_BIN="$PWD/build-local/aoe2sim"
export AOE_LIB="$PWD/build-local/libaoe2live.so"
export AOE_SPLIT="$PWD/results_v11/split_real.json"
export AOE_TASKS="$AOE_SPLIT" AOE_TEST_KEY=test
```

One reinforcement learning run:

```bash
python3 analysis/rl_suite.py ac --lr 0.3 --episodes 256 \
    --workers 8 --eval-every 64 --tag myrun
```

One policy search run:

```bash
python3 analysis/search_v11.py hill --select pool --pool 8 --block 4 \
    --threads 8 --budget 288 --start-from fixes --seed 5 --name myrun
```

`results_v11/run_master_real.sh` and `results_v11/run_extra_real.sh` are the queues used for the runs on Scenario Editor maps. They skip runs that are already complete. `tools/import_scenarios.py` rebuilds the map cache from saved Scenario Editor files.

The elimination tournament with equal game budgets has its own runner and instructions in [`experiments/equal_budget`](../experiments/equal_budget/README.md).

## What `aoe2sim prior` reproduces

`build/aoe2sim prior` runs the same headless prior-rule game as:

```python
from aoe2_revised.macro_actions import MacroEnv
env = MacroEnv(seed, horizon=max(1800.0, seconds), interval=20.0, tick=tick)
# MacroEnv always constructs Simulation(..., legacy_gather_reach=True)
env.run_prior(seconds)
```

`MacroEnv` uses `ActionEco(**PRESETS["boom_30"])`: boom_30 thresholds, `auto_macro=False`, `villager_goal_fixed=70`, `go_wonder=False`. Between the 20-second decisions the engine runs `ActionEco.update` (villagers, houses, scouting, boar lure, sheep, idle assignment, fight-or-flight). The decision itself is `ActionEco.prior_action`.

That is **not** `Simulation.run_until` with `MacroEco(**PRESETS["boom_30"])`. That controller has `auto_macro=True` and clicks ages itself. `aoe2sim boom` starts that controller, but the post-house part of `_buildings`, `_eco_techs`, and `_macro` is not ported, so `boom` is not a validated match.

`--legacy 1` is `legacy_gather_reach=True` (the `MacroEnv` setting). `--legacy 0` is the `Simulation` default of `False`.

## Intentionally left in Python

These do not change simulation outcomes and are not ported:

- pygame viewer (`viewer.py`)
- `graphics/`
- `export_video.py`
- Google docs / `build_docs.py`
- matplotlib analysis and hparam-study plots
- `random.Random` / `PyRandom`. `aoe2sim mcts`, `hill`, `cem`, and `ac` use the same prior, the same macro actions (`aoe2_revised/data/macro_actions.json`), and the same 27 features as `MacroEnv`. Cross-entropy uses `gauss`, the actor uses an inverse-CDF draw, and MCTS shuffles with Fisher-Yates. See [`BENCH.md`](../BENCH.md).

## Checks and specifications

- [`VALIDATION.md`](../VALIDATION.md) compares the C++ simulator with the Python package.
- [`BENCH.md`](../BENCH.md) has timings and method comparisons.
- [`WONDER_RACE_MDP.md`](../WONDER_RACE_MDP.md), [`WONDER_RACE_POMDP.md`](../WONDER_RACE_POMDP.md) and [`SEARCH_SPACE.md`](../SEARCH_SPACE.md) specify the decision process and the policy vector. The scripts `analysis/check_mdp_spec.py`, `analysis/check_pomdp_spec.py` and `analysis/check_search_space_spec.py` check them against the code.
- Reference dumps live in `tools/dump_ref.py` and only import `aoe2_revised`.

## Ferry landing parameters

In the current C++ policy vector, indices 119 and 120 are the minimum reachable gold and stone piles for a landing. Each is an integer from 1 to 12 and defaults to 4. This provisional search range matches the existing upper bound for minimum nearby mining-camp piles. A positive lower limit keeps an empty deposit from satisfying the ferry's test for any useful resource. A first Town Center landing checks the tree, gold, and stone counts and space for construction. A ferry from an established economy may qualify a shore through any one of those resource counts. The resource-based landing selector uses full-map information.

Existing 119-value policies retain their original thresholds of four each. Batch evaluation also accepts the optional 93 values for per-age settings after either base vector. The original C interface keeps its 119-value input. Call `aoe_macro_create_sized` to supply a 121-value vector explicitly.
