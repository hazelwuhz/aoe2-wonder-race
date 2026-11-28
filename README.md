# aoe2_cpp

C++17 port of the Age of Empires II **simulation** in `aoe2_revised` (the code that determines game outcomes). It is meant to reproduce that package on the same integer seeds.

## What this is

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

## Build

The `aoe2sim` executable uses LAPACK for LSPI. CMake discovers the library on both macOS and Linux. On Debian or Ubuntu, install `liblapack-dev` before configuring.

```bash
# Run from the repository root. Point this at the reference package directory.
cmake -S . -B build-local -DAOE2_REVISED_DIR=/path/to/aoe2_revised
cmake --build build-local -j2
./build-local/aoe2sim prior --seed 7000 --seconds 300 --tick 0.5 --legacy 1
```

The data directory must contain `mechanics.json` and `macro_actions.json`. `WONDER_RACE_MDP.md` records revision `wonder-race-mdp-1` of the Wonder Race decision process and those 59 actions, `WONDER_RACE_POMDP.md` records revision `wonder-race-pomdp-1` of the partially observable formulation and paired scouting comparison, and `SEARCH_SPACE.md` records revision `search-space-119-1` of the 119-coordinate policy search space. Record the reference package revision or hashes of those two files with benchmark results. CMake defaults to a sibling `aoe2_revised` and resolves the package path at configure time. An existing `build/` may contain a cache from the older checkout.

Set the same package path in the environment when building without CMake or
running the Python checks. For example, from the repository root:

```bash
export AOE2_REVISED_DIR=/path/to/aoe2_revised
AOE2SIM="$PWD/build-local/aoe2sim" tools/parity.sh 7000
```

Mechanics are read from `aoe2_revised/data/mechanics.json` (parsed in-tree; no nlohmann dependency). CPython `random.Random` is implemented directly: `random()` is MT19937 `genrand_res53`, and `math.hypot` is CPython's fma-based `vector_norm`.

## Intentionally left in Python

These do not change simulation outcomes and are not ported:

- pygame viewer (`viewer.py`)
- `graphics/`
- `export_video.py`
- Google docs / `build_docs.py`
- matplotlib analysis and hparam-study plots
- `random.Random` / `PyRandom`. `aoe2sim mcts`, `hill`, `cem`, and `ac` use the same prior, the same macro actions (`aoe2_revised/data/macro_actions.json`), and the same 27 features as `MacroEnv`. Cross-entropy uses `gauss`, the actor uses an inverse-CDF draw, and MCTS shuffles with Fisher-Yates. See `BENCH.md`.

## Checks

See `VALIDATION.md` and `BENCH.md`. Reference dumps live in `tools/dump_ref.py` and only import `aoe2_revised`.
