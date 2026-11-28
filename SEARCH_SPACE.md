# Wonder Race policy search space, revision search-space-119-1

This is the 119-coordinate vector applied by `apply_search_vector` in `src/search_space.hpp`. `analysis/check_search_space_spec.py` rebuilds this file from that header and the subset lists in `src/main.cpp`, `analysis/search_driver.py`, and `analysis/search_v11.py`. The start-vector literals are the current `start_vector` values after `clip_coord`. This revision does not change them.

Canonical row SHA-256: `0ae9fe322a4ff315c588b7ed36a7fb2449257bc88487aa176866b9eb42664e14`

A canonical row is index, name, unit, low, high, kind, default, and subsets, separated by tabs. Bump the revision id when those rows change.

## Issue status

Issue #29 stays open. This revision records every coordinate's index, name, unit, bounds, kind, search default, and the subsets named in code. It leaves the following uncatalogued:

- Search runs whose active coordinates come from a rank file, a top-k pool, a Thompson draw, a weighted draw, a uniform block, or a comma-separated list.
- The perturb draws that change 1, 4, or 16 random coordinates.
- `search_v11.py` phase set 4, which appends 93 numbers after this vector. Those numbers reuse the 31 `micro` bounds for Feudal, Castle, and Imperial.
- The v11 start file `results_v10/v8_vectors.txt`.
- Sampling probabilities, training budgets, map splits, and rewards.

## How a coordinate is applied

| Kind | `BOX_INT` | What `apply_search_vector` writes |
| --- | --- | --- |
| integer | 1 | `std::lround` of the clipped value |
| enum | 1 | `std::lround` of the clipped value, used as an index into the label table |
| flag | 1 | true when the clipped value is at least 0.5 |
| continuous | 0 | the clipped value |

Integer and enum coordinates are stored in the vector before rounding. Every integer, enum, and flag default below is already on a whole number, so rounding does not move the start vector.

Low and high are `BOX_LO` and `BOX_HI`, inclusive. The search default is the `start_vector` literal after `clip_coord`. `aoe2sim` search and `analysis/search_driver.py` use that default when no init file is passed.

Age wood, food, gold, and age-research staffing takes the larger of the minimum and `floor(villagers × fraction)`.

Wood, gold, and stone camp minimums count known nodes in one clump. Two nodes share a clump when their tiles are at most 2 apart in Chebyshev distance.

## Subsets

Every coordinate is varied by `aoe2sim --coords all`, `search_driver.py` `all` and `rank`, and `search_v11.py` `rank` and `--select all`. The table names the smaller subsets.

| Token | Count | Where it is selected |
| --- | --- | --- |
| micro | 31 | `aoe2sim --coords micro`; `search_driver.py` `micro`, `micro_fix`, and `micro_fix7`; `search_v11.py` `MICRO` and phase set 1; `PHASE_MICRO_IDX`; macroeval `--micro` through `apply_micro` |
| macro | 88 | `aoe2sim --coords macro` and `search_driver.py` `macro`: every coordinate outside `micro`, including `fix` and `v7` |
| fix | 5 | indices 103–107; `search_driver.py` `fix`, `micro_fix`, and `micro_fix7` |
| v7 | 11 | indices 108–118; `search_driver.py` `micro_fix7` |
| live | 45 | `copy_micro`, used by `aoe_macro_create` when `micro_only` is set |

`param_guide.py` uses the same `micro`, `fix`, and `v7` groups. Its `macro` group is the complement of those three, which is smaller than `aoe2sim --coords macro`.

## Coordinates

| Index | Name | Unit | Low | High | Kind | Default | Subsets |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | feudal_villager_count | villagers | 14 | 34 | integer | 14 | macro |
| 1 | lumber_at | villagers | 4 | 14 | integer | 6 | macro |
| 2 | mill_at | villagers | 6 | 18 | integer | 10 | macro |
| 3 | barracks_at | villagers | 8 | 40 | integer | 16 | macro |
| 4 | house_margin | free population slots | 0 | 4 | integer | 1 | macro |
| 5 | food_before_wood | villagers | 3 | 12 | integer | 6 | macro |
| 6 | boar_retreat_distance | tiles | 0.8 | 4 | continuous | 3 | micro, live |
| 7 | boar_lure_at | villagers | 6 | 16 | integer | 9 | micro, live |
| 8 | berry_villagers | villagers | 0 | 8 | integer | 5 | macro |
| 9 | wood_stage[0] | villagers | 2 | 12 | integer | 5 | macro |
| 10 | wood_stage[1] | villagers | 4 | 24 | integer | 12 | macro |
| 11 | wood_stage[2] | villagers | 6 | 30 | integer | 16 | macro |
| 12 | gold_at[1] | villagers | 0 | 10 | integer | 3 | macro |
| 13 | gold_at[2] | villagers | 0 | 16 | integer | 8 | macro |
| 14 | loom_at | villagers | 4 | 30 | integer | 18 | macro |
| 15 | farm_at | villagers | 12 | 40 | integer | 22 | macro |
| 16 | farm_count | farms | 0 | 24 | integer | 10 | macro |
| 17 | castle_villager_count | villagers | 20 | 50 | integer | 40 | macro |
| 18 | imperial_villager_count | villagers | 30 | 70 | integer | 60 | macro |
| 19 | sheep_at_tc_count | sheep | 0 | 8 | integer | 4 | micro, live |
| 20 | per_boar | villagers | 2 | 10 | integer | 7 | micro, live |
| 21 | dba_at | villagers | 3 | 16 | integer | 6 | macro |
| 22 | ferry_wait_villagers | villagers | 0 | 8 | integer | 0 | macro |
| 23 | ferry_passengers | villagers | 0 | 8 | integer | 3 | macro |
| 24 | extra_town_centers | Town Centers | 0 | 3 | integer | 0 | macro |
| 25 | market_at | villagers | 0 | 40 | integer | 18 | macro |
| 26 | sell_food_above | food | 0 | 4000 | integer | 0 | macro |
| 27 | sell_wood_above | wood | 0 | 4000 | integer | 600 | macro |
| 28 | sell_stone_above | stone | 0 | 4000 | integer | 800 | macro |
| 29 | buy_food_below | food | 0 | 2000 | integer | 450 | macro |
| 30 | buy_wood_below | wood | 0 | 2000 | integer | 80 | macro |
| 31 | buy_stone_below | stone | 0 | 2000 | integer | 0 | macro |
| 32 | villagers_kept_at_main | villagers | 0 | 40 | integer | 0 | macro |
| 33 | villagers_to_new_island | villagers | 0 | 10 | integer | 0 | macro |
| 34 | villagers_per_other_island | villagers | 0 | 10 | integer | 0 | macro |
| 35 | builder_busy_weight | tiles | 0 | 12 | continuous | 3 | micro, live |
| 36 | builder_carry_weight | tiles per carried unit | 0 | 5 | continuous | 0.5 | micro, live |
| 37 | boar_lure_max_distance | tiles | 12 | 40 | continuous | 24 | micro, live |
| 38 | boar_lure_count | boars | 0 | 6 | integer | 2 | micro, live |
| 39 | lure_max_carry | carried resource | 0 | 20 | integer | 5 | micro, live |
| 40 | hunt_max_carry | carried resource | 0 | 20 | integer | 5 | micro, live |
| 41 | boar_extra_hunters | villagers | 0 | 12 | integer | 4 | micro, live |
| 42 | lure_include_returning | 0 or 1 | 0 | 1 | integer | 0 | micro, live |
| 43 | age_farm_cap | farms | 0 | 30 | integer | 4 | macro |
| 44 | max_villagers_per_node | villagers | 0 | 12 | integer | 0 | micro, live |
| 45 | age_wood_min | villagers | 0 | 40 | integer | 6 | macro |
| 46 | age_wood_fraction | share of villagers | 0 | 1 | continuous | 2.0/3.0 | macro |
| 47 | age_food_min | villagers | 0 | 40 | integer | 4 | macro |
| 48 | age_food_fraction | share of villagers | 0 | 1 | continuous | 0.5 | macro |
| 49 | age_gold_min | villagers | 0 | 40 | integer | 2 | macro |
| 50 | age_gold_fraction | share of villagers | 0 | 1 | continuous | 0.2 | macro |
| 51 | age_research_wood_min | villagers | 0 | 40 | integer | 4 | macro |
| 52 | age_research_wood_fraction | share of villagers | 0 | 1 | continuous | 1.0/3.0 | macro |
| 53 | ferry_take_builders | 0 or 1 | 0 | 1 | integer | 1 | macro |
| 54 | rebalance_count | villagers per decision | 0 | 20 | integer | 3 | micro, live |
| 55 | rebalance_carry_limit | carried resource | 0 | 20 | continuous | 2 | micro, live |
| 56 | recent_hit_seconds | seconds | 0 | 30 | continuous | 3 | micro, live |
| 57 | pull_builders_when_wood_short | 0 or 1 | 0 | 1 | integer | 1 | macro |
| 58 | no_tc_wood_fraction | share of villagers | 0 | 1 | continuous | 0.5 | macro |
| 59 | tc_farm_radius | tiles | 0 | 16 | continuous | 0 | macro |
| 60 | mill_farm_radius | tiles | 0 | 16 | continuous | 0 | macro |
| 61 | farm_max_distance | tiles | 0 | 12 | continuous | 0 | macro |
| 62 | wood_camp_distance | tiles | 0 | 24 | continuous | 0 | macro |
| 63 | wood_camp_min_trees | known wood nodes in a clump | 0 | 30 | integer | 0 | macro |
| 64 | wood_vills_per_camp | villagers | 0 | 20 | integer | 0 | macro |
| 65 | gold_camp_distance | tiles | 0 | 24 | continuous | 0 | macro |
| 66 | gold_camp_min_piles | known gold nodes in a clump | 0 | 12 | integer | 0 | macro |
| 67 | gold_vills_per_camp | villagers | 0 | 20 | integer | 0 | macro |
| 68 | stone_camp_distance | tiles | 0 | 24 | continuous | 0 | macro |
| 69 | stone_camp_min_piles | known stone nodes in a clump | 0 | 12 | integer | 0 | macro |
| 70 | stone_vills_per_camp | villagers | 0 | 20 | integer | 0 | macro |
| 71 | wonder_builders | villagers | 5 | 60 | integer | 25 | macro |
| 72 | wonder_stone_miners | villagers | 0 | 20 | integer | 8 | macro |
| 73 | wonder_gold_miners | villagers | 0 | 20 | integer | 8 | macro |
| 74 | gold_at[3] | villagers | 0 | 16 | integer | 8 | macro |
| 75 | stone_at[1] | villagers | 0 | 10 | integer | 0 | macro |
| 76 | stone_at[2] | villagers | 0 | 10 | integer | 0 | macro |
| 77 | stone_at[3] | villagers | 0 | 10 | integer | 0 | macro |
| 78 | house_lead | houses under construction | 1 | 4 | integer | 1 | macro |
| 79 | max_camps | camps | 1 | 8 | integer | 4 | macro |
| 80 | villager_goal_fixed | villagers | 0 | 100 | integer | 0 | macro |
| 81 | per_sheep | villagers | 1 | 6 | integer | 5 | micro, live |
| 82 | per_deer | villagers | 1 | 4 | integer | 3 | micro, live |
| 83 | sheep_herd_distance | tiles | 2.5 | 8 | continuous | 3 | micro, live |
| 84 | sheep_min_distance | tiles | 0 | 4 | continuous | 1 | micro, live |
| 85 | deer_push_distance | tiles | 1 | 12 | continuous | 5.5 | micro, live |
| 86 | scout_duration | seconds | 0 | 400 | continuous | 150 | micro, live |
| 87 | hunt_vs_berry | threshold | 0 | 1 | continuous | 0.5 | micro, live |
| 88 | flee_hp_fraction | share of maximum hit points | 0 | 1 | continuous | 0.5 | micro, live |
| 89 | sheep_scouting_count | sheep | 0 | 8 | integer | 0 | micro, live |
| 90 | mill_first | boolean | 0 | 1 | flag | 0 | macro |
| 91 | eco_techs | boolean | 0 | 1 | flag | 1 | macro |
| 92 | fight_back | boolean | 0 | 1 | flag | 0 | micro, live |
| 93 | flee_if_faster | boolean | 0 | 1 | flag | 1 | micro, live |
| 94 | deer_push | boolean | 0 | 1 | flag | 1 | micro, live |
| 95 | scout_mode | enum index | 0 | 2 | enum | 0 | micro, live |
| 96 | scout_then | enum index | 0 | 3 | enum | 0 | micro, live |
| 97 | idle_rule | enum index | 0 | 2 | enum | 0 | micro, live |
| 98 | priority | enum index | 0 | 3 | enum | 0 | macro |
| 99 | fish_villagers | villagers | 0 | 10 | integer | 0 | macro |
| 100 | dock_at | villagers | 0 | 40 | integer | 0 | macro |
| 101 | sell_food_for_age_gold | 0 or 1 | 0 | 1 | integer | 0 | macro |
| 102 | fishing_ships | ships | 0 | 20 | integer | 0 | macro |
| 103 | wonder_reserve | 0 or 1 | 0 | 1 | integer | 0 | macro, fix, live |
| 104 | age_bank | age-ups | 0 | 3 | integer | 0 | macro, fix, live |
| 105 | market_gold_floor | 0 or 1 | 0 | 1 | integer | 0 | macro, fix, live |
| 106 | prospect_needed | 0 or 1 | 0 | 1 | integer | 0 | macro, fix, live |
| 107 | farm_when_no_food | 0 or 1 | 0 | 1 | integer | 0 | macro, fix, live |
| 108 | node_choice | 0 or 1 | 0 | 1 | integer | 0 | macro, v7, live |
| 109 | node_pool | nodes | 2 | 30 | integer | 6 | macro, v7, live |
| 110 | ts_tau | tiles | 2 | 40 | continuous | 8 | macro, v7, live |
| 111 | max_drop_distance | tiles | 0 | 40 | continuous | 0 | macro, v7, live |
| 112 | fish_radius | tiles | 0 | 60 | continuous | 0 | macro, v7, live |
| 113 | max_farms | farms | 0 | 60 | integer | 0 | macro, v7 |
| 114 | max_houses | houses | 0 | 60 | integer | 0 | macro, v7 |
| 115 | landing_samples | shore positions | 4 | 128 | integer | 64 | macro, v7, live |
| 116 | landing_min_trees | trees | 5 | 80 | integer | 25 | macro, v7, live |
| 117 | landing_explore_s | seconds | 0 | 300 | continuous | 0 | macro, v7, live |
| 118 | landing_backoff | multiplier | 1 | 3 | continuous | 2 | macro, v7, live |

## Notes

These are the effective choices the bounds alone do not state.

- **0 feudal_villager_count.** feudal_trigger uses this count when it is positive and villager_cap when it is 0. The search box starts at 14.
- **23 ferry_passengers.** 0 skips the planned ferry. A house site that cannot be placed still boards one villager.
- **24 extra_town_centers.** 0 builds no extra Town Center.
- **25 market_at.** 0 does not build the early Market.
- **26 sell_food_above.** 0 does not sell food from market_desk.
- **27 sell_wood_above.** 0 does not sell wood from market_desk.
- **28 sell_stone_above.** 0 does not sell stone from market_desk.
- **29 buy_food_below.** 0 does not buy food from market_desk. The v16 market path still keeps a food buffer of at least 200.
- **30 buy_wood_below.** 0 does not buy wood from market_desk. The v16 market path still keeps a wood buffer of at least 200.
- **31 buy_stone_below.** 0 does not buy stone from market_desk.
- **33 villagers_to_new_island.** 0 does not cap the first ferry.
- **34 villagers_per_other_island.** 0 does not cap later ferries.
- **35 builder_busy_weight.** task_score adds this once for a busy villager, on top of Euclidean distance.
- **36 builder_carry_weight.** task_score adds this times the carried amount, on top of Euclidean distance.
- **39 lure_max_carry.** A villager carrying at least this much is not chosen as the lurer.
- **40 hunt_max_carry.** A villager carrying at least this much is not pulled onto a hunt.
- **42 lure_include_returning.** 0 does not take villagers who are walking home to drop off resources.
- **43 age_farm_cap.** 0 keeps the old age-food trigger: hunt once every existing farm is busy, instead of building farms up to a cap.
- **44 max_villagers_per_node.** 0 adds no extra cap on a resource node.
- **53 ferry_take_builders.** 0 does not board builders to fill empty ferry seats.
- **55 rebalance_carry_limit.** A villager carrying at least this much is not rebalanced.
- **57 pull_builders_when_wood_short.** 0 leaves builders in place when wood for the next age is short.
- **58 no_tc_wood_fraction.** With no Town Center and no money for one, this share of eligible villagers is sent to wood, at least one when the share is positive.
- **59 tc_farm_radius.** 0 leaves the Town Center farm clearance off.
- **60 mill_farm_radius.** 0 leaves the Mill farm clearance off.
- **61 farm_max_distance.** 0 keeps the old alternation between Mill and Town Center.
- **62 wood_camp_distance.** 0 uses the 7-tile legacy lumber rule when this resource's minimum and villagers-per-camp are also 0. Otherwise the distance threshold is 7 tiles.
- **63 wood_camp_min_trees.** 0 does not require a clump size.
- **64 wood_vills_per_camp.** 0 does not cap wood villagers per drop-off.
- **65 gold_camp_distance.** 0 uses the 7-tile legacy mining rule when this resource's minimum and villagers-per-camp are also 0. Otherwise the distance threshold is 7 tiles.
- **66 gold_camp_min_piles.** 0 does not require a clump size.
- **67 gold_vills_per_camp.** 0 does not cap gold villagers per drop-off.
- **68 stone_camp_distance.** 0 uses the 7-tile legacy mining rule when this resource's minimum and villagers-per-camp are also 0. Otherwise the distance threshold is 7 tiles.
- **69 stone_camp_min_piles.** 0 does not require a clump size.
- **70 stone_vills_per_camp.** 0 does not cap stone villagers per drop-off.
- **80 villager_goal_fixed.** 0 trains up to current housing.
- **85 deer_push_distance.** The scout push uses this distance. assign_meat skips a live deer beyond 6 tiles while deer_push is on, and beyond 16 tiles in either case.
- **87 hunt_vs_berry.** group_order reads only whether the value is greater than 0.5.
- **90 mill_first.** True when the clipped value is at least 0.5. BOX_INT is 1, so integer steps and effective rounding also treat it as an integer.
- **91 eco_techs.** True when the clipped value is at least 0.5. BOX_INT is 1, so integer steps and effective rounding also treat it as an integer.
- **92 fight_back.** True when the clipped value is at least 0.5. BOX_INT is 1, so integer steps and effective rounding also treat it as an integer.
- **93 flee_if_faster.** True when the clipped value is at least 0.5. BOX_INT is 1, so integer steps and effective rounding also treat it as an integer.
- **94 deer_push.** True when the clipped value is at least 0.5. BOX_INT is 1, so integer steps and effective rounding also treat it as an integer.
- **95 scout_mode.** Labels: 0 spiral, 1 sweep, 2 stay. spiral adds rings every 9 tiles around the Town Center. sweep adds rows every 8 tiles from y=4, nearest the Town Center first, with columns every 12 tiles from x=2 and the direction reversed on alternate rows. stay skips that opening. The points use the map size and Town Center, not hidden terrain.
- **96 scout_then.** Labels: 0 push_deer, 1 herd_sheep, 2 harass, 3 idle. The only read is scout_then != push_deer inside distant_deer. herd_sheep, harass, and idle are the same behavior.
- **97 idle_rule.** Labels: 0 balanced, 1 wood_first, 2 food_first.
- **98 priority.** Labels: 0 balanced, 1 food, 2 wood, 3 gold. group_order also recognizes the names hunt and boar. Those strings are not labels of this coordinate.
- **99 fish_villagers.** 0 does not request shore-fishing villagers.
- **100 dock_at.** 0 does not build a Dock from this villager count.
- **101 sell_food_for_age_gold.** 0 does not sell food for age-up gold. A nonzero value sells one food lot when gold is below 200 and food is at least 200.
- **102 fishing_ships.** 0 trains no fishing ships.
- **103 wonder_reserve.** 0 does not reserve the Wonder cost.
- **104 age_bank.** 0 does not bank an age-up cost. 1, 2, and 3 bank the last that many age-ups once the villager quota for the next age is met.
- **105 market_gold_floor.** 0 does not keep a gold floor on market buys.
- **106 prospect_needed.** 0 prospects only from the idle-villager rule.
- **107 farm_when_no_food.** 0 waits for farm_at when no natural food is known.
- **108 node_choice.** 0 chooses the nearest node by straight-line distance. 1 runs Thompson sampling over node_pool.
- **110 ts_tau.** Thompson sampling multiplies by exp(-walking distance / tau). The sampler also floors tau at 0.5. The 0.5 floor is below this box.
- **111 max_drop_distance.** 0 does not skip distant nodes. The cap is Euclidean distance to a completed drop-off. Thompson sampling uses walking distance.
- **112 fish_radius.** 0 does not limit fishing ships by distance to a Dock. The limit is Euclidean distance from a completed Dock to the fish.
- **113 max_farms.** 0 does not cap farms.
- **114 max_houses.** 0 does not cap houses.
- **115 landing_samples.** The landing selector samples this many reachable shore positions, and fewer when the map has fewer.
- **116 landing_min_trees.** The landing test counts reachable trees that have an open neighbour.
- **117 landing_explore_s.** 0 settles on the first landing without an explore wait.
- **118 landing_backoff.** The explore wait is landing_explore_s times max(1, backoff) to the power of (landings already made). The first landing has exponent 0. max(1, backoff) does not change a value inside this box.

## Settings outside the vector

These values are fixed on the policy or the match setup. A comparison that changes them is a different experiment.

| Setting | Value in this revision | Role |
| --- | --- | --- |
| `landing_rule` | 1 | `Policy` default and `aoe2sim` `g_landing_rule`. 1 samples shore positions. 0 uses the older landfall. |
| `landing_min_gold` | 4 | Gold nodes required by the landing test. The tree count is coordinate 116. |
| `landing_min_stone` | 4 | Stone nodes required by the landing test. |
| `prospect_rule` | 1 | Idle prospecting switch. |
| `prospect_every` | 15 seconds | Minimum time between idle prospecting orders. |
| `wood_stage[3]` | member initializer 14; prior_rule 18 | Imperial wood villagers. No search coordinate. |
| `gold_at[0]` | member initializer 0 | Dark Age gold villagers. No search coordinate. |
| `stone_at[0]` | member initializer 0 | Dark Age stone villagers. No search coordinate. |

## Baselines that differ from the search default

Search games construct `boom_rule()` and then overwrite all 119 fields from the vector. The search default is the column in the coordinate table. `prior_rule()` is the baseline for macroeval and for `aoe_macro_create`. A partial vector leaves the coordinates in the last column at that prior baseline.

The Policy member initializer is included in `prior_rule` when `prior_rule()` does not assign the field. `boom_rule()` starts from `prior_rule()` and then applies its own assignments.

| Index | Name | Search default | prior_rule | boom_rule | Left unchanged by |
| --- | --- | --- | --- | --- | --- |
| 0 | feudal_villager_count | 14 | 0 | 0 | macroeval --micro, live micro_only |
| 25 | market_at | 18 | 0 | 18 | macroeval --micro, live micro_only |
| 27 | sell_wood_above | 600 | 0 | 600 | macroeval --micro, live micro_only |
| 28 | sell_stone_above | 800 | 0 | 800 | macroeval --micro, live micro_only |
| 29 | buy_food_below | 450 | 0 | 450 | macroeval --micro, live micro_only |
| 30 | buy_wood_below | 80 | 0 | 80 | macroeval --micro, live micro_only |
| 32 | villagers_kept_at_main | 0 | 6 | 6 | macroeval --micro, live micro_only |
| 33 | villagers_to_new_island | 0 | 4 | 4 | macroeval --micro, live micro_only |
| 34 | villagers_per_other_island | 0 | 2 | 2 | macroeval --micro, live micro_only |
| 80 | villager_goal_fixed | 0 | 70 | 0 | macroeval --micro, live micro_only |

## Divergences from comments and older guides

- `read_vector_file` says it reads 103 numbers. The loop reads `NCOORD` (119). A short file keeps the start-vector tail and still returns true when at least one number was read.
- The `start_vector` comment says the feudal villager literal is 0 and then clipped to 14. The literal is already 14, the low end of the box.
- `analysis/search_driver.py` still describes the perturb sets as micro (31), macro (72), and all (103). `coord_list("all")` and `MACRO` use the parsed length, which is 119, so the macro complement is 88 coordinates.
- `aoe_macro_create` says micro_only matches macroeval `--micro`. `apply_micro` copies the 31 `micro` coordinates. `copy_micro` also copies `wonder_reserve`, `age_bank`, `market_gold_floor`, `prospect_needed`, `farm_when_no_food`, `node_choice`, `node_pool`, `ts_tau`, `max_drop_distance`, `fish_radius`, `landing_samples`, `landing_min_trees`, `landing_explore_s`, `landing_backoff`.
- `analysis/param_guide.py` describes `hunt_vs_berry` as a preference from berries to hunt. The engine reads only whether the value is greater than 0.5.
- `analysis/param_guide.py` describes `herd_sheep` as bringing sheep home and `harass` and `idle` as other jobs. Those three labels share the single non-`push_deer` branch.
- `analysis/param_guide.py` calls `gold_camp_min_piles` and `stone_camp_min_piles` tile counts. Camp placement counts known nodes whose tiles lie within Chebyshev distance 2. The wood minimum uses that same clump count.
- The header says the index order follows `experiments.SEARCH_SPACE`, plus coordinates 101 and 102. That module is not in this repository, so this revision checks the C++ mapping and does not re-derive a Python list for indices 0–100.
- Every `start_vector` literal already lies inside its box. Loading the start vector does not change a coordinate.
- `analysis/search_v11.py` starts from `results_v10/v8_vectors.txt` when that command is used with the default start, from the second line of that file with `--start-from fixes`, or from a uniform point with `--random-start`. The vector file is not in this revision, so those baselines are not numbers in this spec.

## Batches

The header records the order in which the coordinates were appended. The names are the fields this revision maps.

| Indices | Count | Recorded addition |
| --- | --- | --- |
| 0–70 | 71 | Original block |
| 71–100 | 30 | 13 Nov 2026 |
| 101–102 | 2 | 15 Nov 2026, `sell_food_for_age_gold` and `fishing_ships`, described as C++-only |
| 103–107 | 5 | 16 Nov 2026 v6 stall fixes |
| 108–118 | 11 | 16 Nov 2026 v7 gather-node, cap, and landing coordinates |
