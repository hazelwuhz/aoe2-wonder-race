# CS 238 Wonder Race — Handoff Document

**Last updated:** 27 Nov 2026  
**Repo:** https://github.com/hazelwuhz/aoe2-wonder-race  
**Report artifact:** https://claude.ai/artifact/PfgwwZUJtP3U9aXwLHqPhG  
**Working directory:** `~/Desktop/CS 238/final project/aoe nov 12/aoe2_cpp/`

---

## Project Summary

A headless C++ simulation of Age of Empires II DE's Wonder Race mode. One AI player
aims to build a Wonder within 1 hour from the Feudal Age start. The simulation is
a port of `aoe2_revised` (Python), validated to match it on the same seeds.

The project has three axes:
1. **Engine fidelity** — close the gap between the sim and the real game (map
   interpreter fixes, civilization bonuses, building/villager logic).
2. **Policy search** — hill-climbing / CEM / SPSA / SGD on a 119-parameter
   build-order vector.
3. **RL algorithms** — Q-table, SARSA(λ), Q-lin, MC-lin, FQI, LSPI, Actor-Critic
   (and shaped/Dirichlet variants) choosing the macro build action every 20 s.

---

## Repository Layout

```
src/                   C++ simulation source
analysis/
  search_v11.py        Policy search driver (hill / random / CEM / SPSA / SGD)
  rl_suite.py          RL algorithm driver (q_tab / sarsa_lin / q_lin / mc_lin /
                       fqi_trees / lspi / ac / ac_shaped / ac_dirichlet)
tools/
  import_scenarios.py  Re-reads saved .aoe2scenario files → named_map_cache_real.json
  write_named_cache.py Rebuilds the map cache from scratch
build_real/            Production binary (aoe2sim + libaoe2live.dylib) used by all
                       results_v11 runs
results_v11/
  split_real.json      Train/test split (13 train games, 48 test games) on real maps
  master_real.log      Baselines + search + RL (all complete as of 25 Nov 2026)
  extra_real.log       Seed-varying runs + AC hyperparameter sweep (in progress)
  run_master_real.sh   Idempotent queue script for master_real
  run_extra_real.sh    Idempotent queue script for extra_real
  search/              One JSON per completed search run (final vector + curve)
  rl/                  .done touch-files for completed RL runs
results_v6/            JSON result files for every RL algorithm on real maps
                       (rl_<algo>_real_<tag>.json — evals[] array + metadata)
~/Desktop/CS 238/final project/
  gather_maps.py       pyautogui automation — saves scenario files from AoE2 editor
```

---

## Engine Versions

| Build          | Key change                                              | Test F  | Test W/30 |
|----------------|--------------------------------------------------------|---------|-----------|
| `build_v11x`   | v11 final (map fixes, standing-room, refuse+forget)    | 0.766   | 10        |
| `build_v12x`   | v12 (spawn fix, villager scout, builder reachability)  | 0.801   | 14        |
| `build_v13`    | Wonder site search, keep drop-offs, widen before delete| 0.811   | 14        |
| `build_v14`    | Walking collision (smooth detour model)                | 0.808   | –         |
| `build_v15`    | Game AI's Wonder Race rules (no farm in Imperial,      | 0.829   | 16        |
|                | every villager builds placed Wonder)                   |         |           |
| `build_v16d`   | Need-based market (M), unstick (U); N24 nondeterminism | 0.829+  | –         |
|                | fix (zero spending floors at game start)               |         |           |
| `build_real`   | The binary used for all results_v11 runs; maps to v16d | –       | –         |

The **best search result** (top-8 hill climbing from all-fixes vector, 3 seeds):
test F ≈ 1.06–1.09, 22–25 of 30 Wonders.

---

## Real-Map Split (`split_real.json`)

**20 named maps** from the AoE2 scenario editor; seeds are real editor seeds (not
generator seeds).

- **Training:** 8 maps × seeds 0–1 = 13 games  
- **Test:** 12 maps × seeds 2–5 = 48 games  
- **Civilizations:** drawn from 10 (generic, britons, franks, mongols, chinese,
  celts, goths, aztecs, huns, khmer)  

Baseline (all-fixes vector, no search): **F = 0.906, 30/48 Wonders**.

---

## Results Status (as of 27 Nov 2026)

### Completed (`master_real.log` — ALL_DONE_MASTER_REAL Wed 25 Nov)

| Algorithm     | Test F | Wonder rate | Notes                              |
|---------------|--------|-------------|-------------------------------------|
| prior (hand)  | 0.667  | 29%         | All-fixes vector, no learning       |
| random        | 0.403  | 4%          |                                     |
| q_tab         | 0.426  | 2%          | Tabular Q-learning                  |
| sarsa_lin     | 0.460  | 8%          | Linear SARSA(λ)                     |
| q_lin         | 0.460  | 8%          |                                     |
| mc_lin        | 0.460  | 8%          |                                     |
| fqi_trees     | —      | —           | 10 FQI iterations; eval not logged  |
| lspi          | 0.194  | 0%          | Policy collapsed                    |
| ac            | 0.234  | 0%          | Seed0 collapsed                     |
| ac_shaped     | 0.392  | 4%          | Potential-based shaping             |
| ac_dirichlet  | 0.460  | 8%          | Dirichlet action prior              |

Best search (hill pool8, seed 7, start=all-fixes): **test F = 1.087, 25/48 Wonders**.

### In Progress (`extra_real.log` — still running 27 Nov)

| Run                 | Status                     |
|---------------------|----------------------------|
| ac_seed1            | ✓ done (F=0.496, wr=15%)   |
| q_tab_seed1         | ✓ done (F=0.441, wr=8%)    |
| sarsa_lin_seed1     | Running round 27/32        |
| fqi_trees_seed1     | Queued                     |
| ac_seed2 … fqi_seed2| All queued                 |
| AC hyperparameter sweep | 24/24 complete            |

**Best single RL result so far:** ac_seed1 F=0.496 (15% wonder rate).

---

## Map Gathering (`gather_maps.py`)

**Goal:** Save 32 target maps × 9 seeds (seeds 1–9) = 288 `.aoe2scenario` files.

**Current state:** 2/288 saved (golden swamp seeds 1 and 2, done manually).

**Script location:** `~/Desktop/CS 238/final project/gather_maps.py`

### How the script works

1. `bring_game_forward()` — `osascript activate` switches macOS to AoE2's Space
   (waits 2 s for Space transition).
2. For each seed: click Seed Map radio → set seed value → click Generate → wait 5 s.
3. Press **Escape** to open the in-game Main Menu (replaces the old MENU_BTN click
   which never worked because pyautogui clicks don't fire across Spaces).
4. Click **Save As** at pyautogui(690, 433) — wait 12 s for the dialog to load.
5. Click filename field at (300, 262) → Ctrl+A → paste name → Enter.
6. Verify file exists; retry up to 3 times on failure.

### Key coordinates (pyautogui screen space, windowed mode, window at y=33)

| Element       | pyautogui coords | Notes                              |
|---------------|------------------|------------------------------------|
| Seed Map radio| (10, 823)        | Left panel                         |
| Seed field    | (50, 862)        |                                    |
| Generate btn  | (220, 859)       |                                    |
| Dropdown      | (214, 825)       | Random Map location selector       |
| Save As btn   | (690, 433)       | app(690,400)+33; in Escape menu    |
| Filename field| (300, 262)       | In Save As dialog; try (300,295)   |
|               |                  | if dialog appears offset           |

### Running the script

**Prerequisites:**
1. AoE2 is running in windowed mode (not full-screen).
2. Scenario Editor → Map tab is open.
3. No stuck Main Menu (press Escape to close if one is open, then Cancel).

```bash
cd ~/Desktop/CS\ 238/final\ project
nohup python3 gather_maps.py > /tmp/gather_maps.log 2>&1 &
tail -f /tmp/gather_maps.log
```

To kill: `pkill -f gather_maps.py`  
Failsafe: move mouse to top-left corner (0, 0).

### After gathering is complete

```bash
cd ~/Desktop/CS\ 238/final\ project/aoe\ nov\ 12/aoe2_cpp
python3 tools/import_scenarios.py
# → updates ../aoe2_revised/data/named_map_cache_real.json
```

Then re-run any RL/search experiments that need the new maps.

---

## Running Experiments

All experiment scripts are idempotent (skip completed runs). Run from the repo root.

### Restart a stalled queue

```bash
cd ~/Desktop/CS\ 238/final\ project/aoe\ nov\ 12/aoe2_cpp
# Check if still running:
pgrep -fl "run_extra_real\|run_master_real"

# Restart extra_real (seed-varying + AC hyp sweep):
nohup taskpolicy -b bash results_v11/run_extra_real.sh \
    >> results_v11/extra_real.log 2>&1 &
```

### Run a single RL algorithm

```bash
export AOE_BIN="$PWD/build_real/aoe2sim"
export AOE_SPLIT="$PWD/results_v11/split_real.json"
export AOE_LIB="$PWD/build_real/libaoe2live.dylib"
export AOE_TASKS="$AOE_SPLIT" AOE_TEST_KEY=test

python3 analysis/rl_suite.py ac --lr 0.3 --episodes 256 \
    --workers 8 --eval-every 64 --tag real_myrun \
    >> results_v11/extra_real.log 2>&1
```

### Run a search

```bash
python3 analysis/search_v11.py hill --select pool --pool 8 --block 4 \
    --threads 8 --budget 288 --start-from fixes --seed 5 \
    --name real_hill_pool8_repro \
    >> results_v11/master_real.log 2>&1
```

### Monitor progress

```bash
tail -f results_v11/extra_real.log   # live progress
grep "eval at 256\|done\|ALL_DONE" results_v11/extra_real.log | tail -20
```

---

## Known Issues & Constraints

1. **gather_maps.py SAVE_AS_BTN / FILENAME_FIELD** — coordinates were derived from
   app_screenshot mapping (viewport_y + 33 = pyautogui_y). If the first run fails
   with timeouts, verify Save As button position by screenshot and adjust
   SAVE_AS_BTN and FILENAME_FIELD in the script.

2. **macOS Spaces** — `bring_game_forward()` uses `osascript activate` which
   switches to the game's Space. pyautogui clicks and keypresses work once the
   game is frontmost. The 2 s wait is usually enough; increase to 3 s on a slow
   machine.

3. **sarsa_lin overflow warnings** — `RuntimeWarning: overflow in matmul` appears
   around round 9+. The algorithm keeps running; the warnings are benign (traced to
   unbounded weight growth without gradient clipping). Do not add clipping without
   re-running all prior sarsa_lin comparisons.

4. **N24 nondeterminism** — fixed in `build_v16d`. Always use `build_real` (which
   maps to v16d) for new experiments. Older `build_v11x` / `build_v12x` carry the
   bug; their results are still valid but carry small random noise across batches.

5. **Never delete user scenario files** — do not touch files whose names contain
   double-space `seed  N`, "default1", "dorothea quarry", or "graupel 1v1 seed  2/3".
   These are user-saved reference files.

6. **Equal episode budgets** — all RL algorithms must run 256 episodes before
   comparison. Never compare a 128-episode run against a 256-episode run.

---

## Pending Work

- [ ] Finish `extra_real.log` (sarsa_lin seed1, fqi_trees seed1, all seed2 variants;
      ~1–3 days at current rate)
- [ ] Gather remaining 286 scenario files via `gather_maps.py`
- [ ] Run `tools/import_scenarios.py` after gathering
- [ ] Update the report artifact with final seed-2 results when `ALL_DONE_EXTRA_REAL`
      appears
- [ ] Final paper write-up using results from report artifact

---

## Useful Commands

```bash
# Count scenario files saved so far
ls ~/Library/Application\ Support/Feral\ Interactive/Age\ Of\ Empires\ II/\
VFS/User/Games/Age\ of\ Empires\ 2\ DE/76561198603186953/\
resources/_common/scenario/ | grep "1v1 seed [1-9]" | wc -l

# Check extra_real completion
grep -c "done " results_v11/extra_real.log
grep "ALL_DONE_EXTRA_REAL" results_v11/extra_real.log

# See current RL run progress
tail -5 results_v11/extra_real.log

# List all completed RL JSON results
ls results_v6/rl_*real*.json | wc -l
```
