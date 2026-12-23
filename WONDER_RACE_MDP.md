# Wonder Race MDP, revision wonder-race-mdp-1

This document specifies and versions the C++ Markov decision process (`MacroEnv`) used for Wonder Race macro control, cross-checked against `src/policy.cpp`, `src/policy.hpp`, `src/rl_train.cpp`, and `aoe2_revised/data/macro_actions.json`. The POMDP formulation and the 119-parameter policy search space are specified separately in #18 and `SEARCH_SPACE.md` (#29).

- **Action catalog count:** 59 macro orders (`macro_actions.json`, in index order `0..58`)
- **Catalog newline-joined SHA-256:** `6b4bfcb60eef6f2c0be3028144a815ccfb294fc0a89fdc22b1bfc434e99b115a`
- **`macro_actions.json` file SHA-256:** `f548a8e00105c88f279ffac5eaea7d87c1df3220e210a108ede6f8964acd58f2`
- **`mechanics.json` file SHA-256:** `a0efd09ad3db50d7bffa2301e3ba9c6f257395913fd53cf821f6a76a3df9af3b`

`aoe2selftest mdp-actions` and `analysis/check_mdp_spec.py` pin the 59-action catalog, catalog SHA-256, observation schemas, 20-second decision interval, and terminal race returns.

## State

The underlying transition state is the C++ `Simulation` together with persistent `Policy` fields read by subsequent decisions and intra-interval updates:

- **`Simulation` state:** map dimensions and terrain/unbuildable/water masks, `ResourceNode` map, `Building` map (including progress, HP, garrison), `Villager` and `Unit` maps (positions, paths, carried loads, modes, `water_scout_attempts`), per-player `FogMap` and `KnownNode` memory, stockpiles (`food`, `wood`, `gold`, `stone`), primary `queue`, secondary `town_queues`, `side_queue`, `dock_queue`, researched `techs`, current `age`, `wonder_done_at`, `victory_mode`, `winner`, deterministic `PyRandom` state, and game clock (`time`, `tick`).
- **Persistent `Policy` state:** `player` seat (`1` in solo, `1` or `2` in 1v1), `priority` (`balanced`, `food`, `wood`, `gold`, `hunt`, `boar`, `berries`, `farm`, `fish`), `age_pending`, `wonder_started`, `scout_job` / `scout_phase`, `attempted_scout_tiles` / `attempted_explore_tiles`, boar-lure state (`lure_on`, `lure_boar`, `lure_lurer`), and transport settlement state. In two-player games (`n_players == 2`), player 2 runs its own `Policy` instance (`MacroEnv::opponent`) on the same simulation ticks.

## Observations

Policies read a versioned feature vector computed for `env.pol.player` (default player `1`), paired with the legal-action index mask `MacroEnv::legal_indices()`:

### Schema `v1` (`macro_features`, 27 features — default baseline)

| Index | Name | Scaling / Value |
| --- | --- | --- |
| 0 | `intercept` | `1.0` |
| 1–4 | `food_stock_over_500` .. `stone_stock_over_500` | `stock[i] / 500` |
| 5 | `villagers_over_60` | `owned_villagers / 60` |
| 6 | `free_pop_over_10` | `(pop_cap - pop_reserved) / 10` |
| 7–10 | `dark`, `feudal`, `castle`, `imperial` | `1` for current age, else `0` |
| 11 | `elapsed_fraction` | `time / horizon` |
| 12 | `hunt_workers_over_10` | `workers_on({sheep, boar, deer}) / 10` |
| 13 | `berry_workers_over_8` | `workers_on({berries}) / 8` |
| 14 | `wood_workers_over_20` | `workers_on({wood}) / 20` |
| 15 | `gold_workers_over_10` | `workers_on({gold}) / 10` |
| 16 | `farm_workers_over_15` | `workers_on({farm}) / 15` |
| 17 | `farms_over_10` | `owned_farms / 10` |
| 18–21 | `has_lumber_camp`, `has_mill`, `has_mining_camp`, `has_barracks` | `1` if any completed owned building exists |
| 22 | `loom` | `1` if Loom researched |
| 23 | `tc_queue_nonempty` | `1` if primary `queue` is nonempty |
| 24 | `tc_queued_age` | `1` if front of primary `queue` ends with `_age` |
| 25 | `idle_villagers_over_10` | `idle_villagers / 10` |
| 26 | `economy_priority` | `0` (`balanced`/other), `0.25` (`food`), `0.5` (`wood`), `0.75` (`gold`) |

### Extended Schemas (`macro_observation`, #37)

- **`v2` (32 features):** Replaces slot 12 with raw `sheep_workers`, slots 18–21 with completed owned counts (`completed_lumber_camps`, `completed_mills`, `completed_mining_camps`, `completed_barracks`), and slot 23 with `busy_town_centers` (across all completed owned TCs, updating `tc_queued_age` across active TC queues); removes ordinal `economy_priority`; appends `boar_workers`, `deer_workers`, `stone_workers`, `shore_fish_workers`, `active_fishing_ships`, and `completed_town_centers`.
- **`v2_priority` (36 features):** `v2` plus 4 one-hot categorical priority indicators (`priority_balanced`, `priority_food`, `priority_wood`, `priority_gold`).
- **`v3` (52 features) / `v3_priority` (56 features):** Appends the 20 fog-safe `dropoff_access_features` (`workers`, `unreachable`, `dropoff_mean`, `dropoff_median`, `dropoff_p90` for food, wood, gold, stone).

## Transition Timing

`MacroEnv` makes one macro decision every `interval = 20.0` game seconds. Without `enable_wonder`, the constructor sets `horizon = max(1800.0, seconds)`. Standard headless runs use `tick = 0.5` game seconds.

Each `MacroEnv::step(action)` call:
1. Applies the chosen action via `Policy::execute` (if in range `0..58`; illegal orders no-op).
2. Advances `Policy::update` (and `opponent.update` when `n_players >= 2`) followed by `Simulation::step` until `interval` seconds elapse, `time >= horizon`, or (when `play_to_wonder` is active) `sim.winner >= 0`.

Calling `MacroEnv::enable_wonder(horizon_s)` activates Wonder Race mode: `sim.victory_mode = "wonder_race"`, `play_to_wonder = true`, `pol.go_wonder = true`, `opponent.go_wonder = (n_players >= 2)`, and `horizon = horizon_s` (`3600.0` s in standard solo Wonder Race).

## Rewards and Terminal Returns

Three distinct return modes exist in C++ and must not be conflated across benchmarks:

1. **Competitive 1v1 Wonder Race (`enable_wonder`, `n_players >= 2`):**
   Per-step reward is `0` prior to termination. On the terminal step, player 1 receives `race_return`:
   - **`+1`** if player 1 completes a Wonder strictly earlier than player 2 (or is the only finisher),
   - **`-1`** if player 2 completes a Wonder strictly earlier than player 1 (or is the only finisher),
   - **`0`** on a same-tick Wonder tie or if neither player completes a Wonder by `horizon`.
2. **Solo Wonder Race (`enable_wonder`, `n_players == 1`):**
   - **Canonical `MacroEnv::step` (`scaled_sum_v1`, shared with Python `wonder_match_env` and `rl_train --reward-mode cpp`):** Intermediate steps track `age_return(p, H, false)` (`(H - t) / H` per completed age), and the terminal step adjusts cumulative `ret` to `training_utility(sim, H, include_wonder=true).total()` (`J_age / 3` including `(H - t_wonder) / H`, plus `explored_fraction` and `S_military`, `S_economy`, `S_technology_research`, `S_society` each divided by `0.2 * cost(wonder) = 600`; raw AoE2 `wiki_score` `S` is reported separately and never added into `ret`).
   - The terminal step of `MacroEnv::step` counts ages at `J_age / 3` while the intermediate steps paid the full `(H - t) / H` per age, so by default the last step takes back two thirds of the age rewards already paid, and the episode return is exactly `training_utility(...).total()`. Learners set `MacroEnv::keep_age_rewards` (23 Dec 2026): `rl_train --reward-mode cpp` (the default) and the AC-MCTS actor (`macroeval --actor-reward cpp`, the default) add `(2/3) × J_age` (ages only, not the Wonder term) to the terminal cumulative, so the last step keeps the age rewards and the return counts ages at full weight. `--reward-mode cpp_takeback` and `--actor-reward cpp_takeback` reproduce the earlier reward; planners' searches and the Python `wonder_match_env` parity path keep the default.
   - **Old graded fitness (`rl_train --legacy-fitness --reward-mode fitness|combined`):** Uses `0` on intermediate steps and `F = 1 + (H - t_wonder)/H` on completion (else `0.999 * (stage + frac)/4`) at termination; `combined` sums `cpp` + `fitness`. These modes are refused without `--legacy-fitness` and exist only to reproduce earlier runs. Parameter-space search (`transfer`, `search_v11.py` / `evalvecs`) compares candidates by Wonders finished, then censored median and mean Wonder time (documented in `SEARCH_SPACE.md`).
3. **General Non-Race Solo Economy (`play_to_wonder == false`, `n_players == 1`):**
   Intermediate steps emit age timing bonuses, and the terminal step adjusts the episode total to match Python `aoe2_revised`'s composite `training_utility` (`J_total` over age, exploration, military, economy, technology, and society; verified by `aoe2selftest utility` at `0.2774522569444444` at 20 s).

## 59 Macro Actions: Legality and Engine Execution

During a transport opening (`!legacy_gather_reach && start_transports > 0 && !have("town_center", complete=true)`), `Policy::legal` restricts legal actions to `[0]` (`noop`) so the settlement routine can land and complete the first Town Center. Outside that guard, `Policy::legal` defines the mask and `Policy::execute` dispatches the engine calls below (`execute` may still return `false` if placement or routing fails).

| # | Action | Legal when (`Policy::legal`) | Engine execution (`Policy::execute`) |
| --- | --- | --- | --- |
| 0 | `noop` | always | none (`return true`) |
| 1 | `lumber_camp` | `wood >= 100`, `< max_camps` lumber camps, no incomplete owned lumber camp, known `wood` | `build("lumber_camp", ...)` near known positive wood lacking a `<6`-tile drop-off (nearest TC tie-break) |
| 2 | `mill` | `wood >= 100` and (known `berries` or (`mills == 0` and `age != "dark"`)) | `build("mill", ...)` near nearest known berries, else TC |
| 3 | `mining_camp` | `wood >= 100` and known `gold` or `stone` | `build("mining_camp", ...)` near nearest known gold, else stone |
| 4 | `barracks` | `wood >= 175` and no owned barracks | `build("barracks", tc, 1)` |
| 5 | `farm` | `wood >= 60`, completed owned mill, no incomplete owned farm | `place_one_farm` alternating between completed mill and TC |
| 6 | `loom` | `gold >= 50` and `loom` not researched or queued | `research_if_ready("loom")` |
| 7 | `eco_tech` | `age != "dark"` and `double_bit_axe` or `wheelbarrow` is unqueued, affordable, with required building | `research_if_ready("double_bit_axe")` else `research_if_ready("wheelbarrow")` |
| 8 | `age_building` | `!next_age_building().empty()` (disabled for `no_age_buildings` civs; `<2` age buildings present; candidate unqueued, prerequisites present, wood affordable) | `build(kind, near, 1)` near known resource for camps/mill or near TC |
| 9 | `age_up` | `age != "imperial"`, `age_pending` empty, `age_requirements_met`, next age unqueued | `research_if_ready(next_age)`, else sets `age_pending = next_age` |
| 10 | `priority_food` | always (outside transport-opening guard) | sets `priority = "food"` and runs `rebalance(rebalance_count)` |
| 11 | `priority_wood` | same | sets `priority = "wood"` and runs `rebalance` |
| 12 | `priority_gold` | same | sets `priority = "gold"` and runs `rebalance` |
| 13 | `priority_balanced` | same | sets `priority = "balanced"` (`rebalance` is a no-op for `balanced`) |
| 14 | `priority_hunt` | same | sets `priority = "hunt"` and runs `rebalance` |
| 15 | `priority_boar` | same | sets `priority = "boar"` and runs `rebalance` |
| 16 | `priority_berries` | same | sets `priority = "berries"` and runs `rebalance` |
| 17 | `priority_farm` | same | sets `priority = "farm"` and runs `rebalance` |
| 18 | `priority_fish` | same | sets `priority = "fish"` and runs `rebalance` |
| 19 | `train_villager` | villager cost affordable and `pop_reserved < pop_cap` | `train_villager_if_ready` |
| 20 | `house` | `wood >= 25` | `build("house", tc, 1)` |
| 21 | `dock` | dock cost affordable and `find_dock_site` succeeds | `pick_builder` + `construct("dock", site)` |
| 22 | `scout` | living owned scout, `fog_enabled`, `explored_fraction() < 1.0` | `explore_chosen` and sets `scout_job = "explore"` |
| 23 | `water_scout` | living owned `fishing_ship` or `transport_ship` | `order_water_scout` (prefers fishing ship, lowest id) |
| 24 | `push_deer` | `deer_push` enabled, living scout, known live positive deer beyond `deer_push_distance` of TC | `push_distant_deer`, `scout_job = "push_deer"`, `scout_phase = "second"` |
| 25 | `sheep_scout` | owned live sheep | `move_sheep` toward `nearest_unexplored` |
| 26 | `sheep_to_tc` | owned live sheep | `move_sheep` to reachable walkable tile adjacent to completed TC (else TC center) |
| 27 | `sheep_away` | owned live sheep | `move_sheep` to `(tc.x + 8, tc.y)` |
| 28 | `garrison` | owned non-garrisoned villager | `pick_garrison` + `sim.garrison` |
| 29 | `ungarrison` | primary TC (`p.tc_id`) holds `>= 1` garrisoned unit | `sim.ungarrison` on front garrisoned villager |
| 30 | `attack_animal` | known `boar`, `deer`, or `wolf` resource node, or a `wolf` unit | first non-garrisoned villager calls `sim.attack` on first known `boar`, else first `wolf` unit (deer-only mask returns `false`) |
| 31 | `extra_tc` | Castle or Imperial Age and `building_cost("town_center")` affordable | `pick_builder` + `construct("town_center", {tc.x + 6, tc.y})` |
| 32 | `delete_building` | completed owned non-`town_center` building | `sim.delete_building` (prefers `farm`, lowest id) |
| 33 | `fishing_ship` | completed owned dock, ship cost affordable, `population + dock_queue.size() < pop_cap` | `queue_dock_unit("fishing_ship")` |
| 34 | `transport_ship` | `find_dock_site` succeeds and ship cost affordable (plus dock cost if no completed dock) | constructs dock if none completed, else `queue_dock_unit("transport_ship")` |
| 35 | `board_transport` | owned transport has `< min(ferry_passengers, capacity)` passengers (capped at `<= 20`), a non-aboard villager or live owned sheep exists, and if any TC exists: `ferry_passengers > 0` and `villagers >= ferry_wait_villagers` | `approach_transport` on nearest villagers up to seat limit + `approach_transport_unit` on living scout + `approach_transport_sheep` on reachable owned sheep if total capacity (`<= 20`) allows |
| 36 | `unload_transport` | owned transport has non-empty passengers (villagers, scouts, or herdables) | `order_unload` on first loaded transport |
| 37 | `trade_cart` | completed owned market and `trade_cart` cost affordable | `queue_dock_unit("trade_cart")` |
| 38 | `market_buy_food` | completed owned market and `food` market price defined | `market_if_ready("food", "buy", 1)` |
| 39 | `market_sell_food` | same (`food`) | `market_if_ready("food", "sell", 1)` |
| 40 | `market_buy_wood` | same (`wood`) | `market_if_ready("wood", "buy", 1)` |
| 41 | `market_sell_wood` | same (`wood`) | `market_if_ready("wood", "sell", 1)` |
| 42 | `market_buy_stone` | same (`stone`) | `market_if_ready("stone", "buy", 1)` |
| 43 | `market_sell_stone` | same (`stone`) | `market_if_ready("stone", "sell", 1)` |
| 44 | `market_buy_food_500` | same (`food`) | `market_if_ready("food", "buy", 5)` |
| 45 | `market_sell_food_500` | same (`food`) | `market_if_ready("food", "sell", 5)` |
| 46 | `market_buy_wood_500` | same (`wood`) | `market_if_ready("wood", "buy", 5)` |
| 47 | `market_sell_wood_500` | same (`wood`) | `market_if_ready("wood", "sell", 5)` |
| 48 | `market_buy_stone_500` | same (`stone`) | `market_if_ready("stone", "buy", 5)` |
| 49 | `market_sell_stone_500` | same (`stone`) | `market_if_ready("stone", "sell", 5)` |
| 50 | `market_buy_food_1000` | same (`food`) | `market_if_ready("food", "buy", 10)` |
| 51 | `market_sell_food_1000` | same (`food`) | `market_if_ready("food", "sell", 10)` |
| 52 | `market_buy_wood_1000` | same (`wood`) | `market_if_ready("wood", "buy", 10)` |
| 53 | `market_sell_wood_1000` | same (`wood`) | `market_if_ready("wood", "sell", 10)` |
| 54 | `market_buy_stone_1000` | same (`stone`) | `market_if_ready("stone", "buy", 10)` |
| 55 | `market_sell_stone_1000` | same (`stone`) | `market_if_ready("stone", "sell", 10)` |
| 56 | `stone_wall` | `stone >= stone_wall_cost` | `build("stone_wall", tc, 1)` |
| 57 | `closer_dropoff` | known positive `wood`/`berries`/`gold`/`stone`/`fish` at `dropoff_distance >= 8` with matching camp wood affordable | `build(best_camp, best_node, 0)` at farthest qualifying node |
| 58 | `wonder` | `age == "imperial"`, `!wonder_started`, and Wonder cost affordable | `start_wonder` |

Direct `build_<kind>` and `research_double_bit_axe` / `research_wheelbarrow` strings are handled inside `Policy::legal` / `Policy::execute` for internal callers, but are outside this 59-action catalog. In `wonder_race` mode, `Simulation::attack_impl` rejects attacks against another player's units, villagers, or owned resource nodes (#17).
