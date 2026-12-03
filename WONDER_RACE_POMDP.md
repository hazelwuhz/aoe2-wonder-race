# Wonder Race POMDP, revision wonder-race-pomdp-1

This document specifies the partially observable Wonder Race process for scouting decisions, reconciled against `src/pomcp_scout.hpp`, `src/map_particles.hpp`, `MacroEnv`, `macro_observation_names("v1")`, `race_return`, `WONDER_RACE_MDP.md`, and `SEARCH_SPACE.md`. Root-sampled POMCP on the two-route fixture is the merged solver from #74, map-particle conditioning (`MapSight`, `MapParticlePrior`, `MapBelief`) is #20, and fog-safe destination selection is #63, #72, and #33. `tools/scouting_eval.cpp` runs the paired four-arm evaluation on held-out commercial Scenario Editor maps (`results_v11/scouting_pomdp_eval.csv`), while issue #18 stays open for unseen-opponent distributions, private-vs-contested 1v1 controls, and treaty rules.

`analysis/check_pomdp_spec.py` checks this file against those sources. The 119-coordinate start vector in `src/search_space.hpp` is unchanged, and `ScoutModel::west_probability` stays 0.5.

```pins
revision: wonder-race-pomdp-1
scout_actions: West East Wait Scout
scout_observations: None HintWest HintEast
west_probability: 0.5
scout_accuracy: 0.9
both_routes_work: false
wait_cost: 0.01
scout_cost: 0.05
exploration: 0.7
commit_success: 1
commit_failure: 0
legal_horizon_nonpositive: none
legal_horizon_1: West East
legal_horizon_more: West East Wait Scout
macro_action_count: 59
macro_action_sha256: 6b4bfcb60eef6f2c0be3028144a815ccfb294fc0a89fdc22b1bfc434e99b115a
feature_count: 27
decision_interval_seconds: 20
```

## State and belief

The transition state is the C++ `Simulation` plus the controller memory that later decisions read.

The simulation holds terrain and the movement maps on `WorldMap` (water, blocked tiles, regions, amphibious tiles, unbuildable tiles, and no-farm tiles), resource nodes, buildings, villagers, units, and each player's fog, known-resource list, stockpile, queues, technologies, age, and `wonder_done_at`. It also holds the clock, the tick length, `winner`, `victory_mode`, and `seed`. Stockpiles are food, wood, gold, and stone. An unfinished Wonder time is negative; the field starts at −1.

Controller memory that changes later transitions includes the economy priority, a pending age research, whether a Wonder has been started, and the scout assignment, including tiles already attempted. In a two-player `MacroEnv` the second seat is `opponent`, built with `Policy::prior_rule()` and `player = 2`. Both policies update on the same ticks. On each macro decision the opponent also plays `prior_action`.

### Fixture belief

`ScoutPomcp` stores a list of `ScoutParticle` values. The hidden bit `west` is the route that can finish the Wonder. `sample_prior` draws each bit independently with probability `west_probability` from the planner RNG. The default probability is 0.5. When `both_routes_work` is set, both commitments succeed and the bit does not change the reward.

`observe` reweights the particles by `scout_likelihood` and makes the history node for that action and observation the new root. A missing node starts empty. A wait, or a scout hint whose matching and mismatching likelihoods are equal, keeps the current list when that list already has the requested length. If every current particle has likelihood 0, replacement particles are drawn from the same prior and kept only when they can emit the observation. If the prior cannot emit it, the list is empty and the unexpanded root action is west.

### Game belief

On editor maps the belief is a distribution, given the observation history, over hidden terrain, unseen resource nodes, and, in a 1v1, the opponent economy and policy type. `src/map_particles.hpp` (#20) defines `MapSight`, `map_consistent`, `MapParticlePrior`, and `MapBelief` over explored tiles and seen static resource clusters. In `tools/scouting_eval.cpp`, held-out editor map `map#0` is evaluated against a sibling commercial Scenario Editor particle bank `map#1 .. map#9` (never including `map#0`), reweighted strictly on explored tiles. Opponent future actions in `scouting_eval` use a fixed `prior_rule` rollout policy; a fitted distribution over opponent types and unseen opponent policies remain open experiments. An opponent that adapts during the game is a separate game-theoretic evaluation outside this revision.

## Inputs excluded from the policy

A deployable policy reads neither the engine seed nor the opponent bank nor the unseen map.

The engine seed is `Simulation::seed`, and the same exclusion covers the scenario seed and the generator seed. The opponent bank is the other player's `stock`, together with that player's queues, technologies, and policy parameters. The unseen map is every tile that this player's fog has not explored, and every resource node that has never been visible to this player.

`macro_features` (`macro_observation` schema `v1`) reads the acting player's own stock, counts, age, clock, workers, buildings, technologies, queue, idle villagers, and economy priority. It does not read the opponent stock, the seed, or the unseen map.

These current readers take inputs excluded above. Deployable arms of `tools/scouting_eval.cpp` overwrite `clone.seed`, `clone.rng`, `clone.market_price`, unexplored terrain, unseen resources, and non-visible opponent state before simulating any rollout. This revision does not change the underlying engine functions below:

- `Policy::choose_landing` seeds its shuffle from `Simulation::seed` and calls `WorldMap::sail_at` on water it has not required to be explored.
- `sparse_sampling` in `src/online_ch9.cpp` mixes `env.sim.seed` into its shuffle of the legal actions.
- Market orders read the global `market_price` table. A deployable policy uses a price only when the run configuration states that prices are public in that game mode. This revision does not add that visibility check inside `Simulation`.

## Hidden information the belief tracks

Unexplored terrain stays hidden: walkability, water, sail squares, buildability, and region ids on tiles whose explored flag is clear.

A resource node is written into that player's `known` list when its tile is visible. The record holds id, kind, position, amount, `visible`, `last_seen`, owner, and `alive`. When the tile leaves vision, `visible` becomes false and the last sighting remains, except a live deer, which is dropped while it is not visible. With fog disabled, `update_fog` copies every remaining resource into `known` and marks every tile explored and visible. That is the full-information condition.

Enemy villagers appear in `observation_units` only while visible and not garrisoned. Enemy units appear only while visible. Own villagers and units are included either way.

## Legal macro actions

`macro_action_names()` loads `macro_actions.json` in this order. Joining the names with newlines and taking SHA-256, with no extra trailing newline, yields `6b4bfcb60eef6f2c0be3028144a815ccfb294fc0a89fdc22b1bfc434e99b115a`.

| # | Action |
| --- | --- |
| 0 | noop |
| 1 | lumber_camp |
| 2 | mill |
| 3 | mining_camp |
| 4 | barracks |
| 5 | farm |
| 6 | loom |
| 7 | eco_tech |
| 8 | age_building |
| 9 | age_up |
| 10 | priority_food |
| 11 | priority_wood |
| 12 | priority_gold |
| 13 | priority_balanced |
| 14 | priority_hunt |
| 15 | priority_boar |
| 16 | priority_berries |
| 17 | priority_farm |
| 18 | priority_fish |
| 19 | train_villager |
| 20 | house |
| 21 | dock |
| 22 | scout |
| 23 | water_scout |
| 24 | push_deer |
| 25 | sheep_scout |
| 26 | sheep_to_tc |
| 27 | sheep_away |
| 28 | garrison |
| 29 | ungarrison |
| 30 | attack_animal |
| 31 | extra_tc |
| 32 | delete_building |
| 33 | fishing_ship |
| 34 | transport_ship |
| 35 | board_transport |
| 36 | unload_transport |
| 37 | trade_cart |
| 38 | market_buy_food |
| 39 | market_sell_food |
| 40 | market_buy_wood |
| 41 | market_sell_wood |
| 42 | market_buy_stone |
| 43 | market_sell_stone |
| 44 | market_buy_food_500 |
| 45 | market_sell_food_500 |
| 46 | market_buy_wood_500 |
| 47 | market_sell_wood_500 |
| 48 | market_buy_stone_500 |
| 49 | market_sell_stone_500 |
| 50 | market_buy_food_1000 |
| 51 | market_sell_food_1000 |
| 52 | market_buy_wood_1000 |
| 53 | market_sell_wood_1000 |
| 54 | market_buy_stone_1000 |
| 55 | market_sell_stone_1000 |
| 56 | stone_wall |
| 57 | closer_dropoff |
| 58 | wonder |

A catalog index is legal when `Policy::legal` returns true for that name (`WONDER_RACE_MDP.md`). On a transport start with legacy gather reach off, while the player has no completed Town Center, the only legal action is `noop`. `MacroEnv::legal_indices` yields `noop` when that mask would otherwise be empty, and `apply_action` replaces an illegal index with `noop`.

`MacroEnv::interval` is 20 seconds. `step` applies one catalog action, then runs `Policy::update` and `Simulation::step` until the interval elapses. In Wonder Race the loop also stops when `winner >= 0`. The tick length is the constructor argument; the headless Wonder Race entry points use 0.5 seconds. The constructor horizon is at least 1800 seconds. `enable_wonder` replaces the horizon, sets `victory_mode` to `wonder_race`, and allows both policies to start a Wonder.

### Fixture actions

The fixture actions are separate from the catalog. Their order is west, east, wait, scout.

| Horizon | Legal actions |
| --- | --- |
| less than 1 | none |
| 1 | west, east |
| greater than 1 | west, east, wait, scout |

Each action consumes one interval of the remaining horizon. West and east commit and end the episode. The reward is `commit_success` (1) when the chosen route is the hidden route, or when `both_routes_work` is set, and `commit_failure` (0) otherwise. Wait reveals nothing, costs `wait_cost` (0.01), and leaves the belief unchanged under the rule above. Scout costs `scout_cost` (0.05) and emits one hint. The hint names the true route with probability `scout_accuracy` (0.9).

## Observations

A deployable policy may use the following.

The v1 vector `macro_features` (`macro_observation_names("v1")` in `src/policy.cpp`) for the acting player. Extended schemas (`v2`, `v2_priority`, `v3`, `v3_priority`, #37) are versioned separately in `WONDER_RACE_MDP.md`.

| Index | Name |
| --- | --- |
| 0 | intercept |
| 1 | food_stock_over_500 |
| 2 | wood_stock_over_500 |
| 3 | gold_stock_over_500 |
| 4 | stone_stock_over_500 |
| 5 | villagers_over_60 |
| 6 | free_pop_over_10 |
| 7 | dark |
| 8 | feudal |
| 9 | castle |
| 10 | imperial |
| 11 | elapsed_fraction |
| 12 | hunt_workers_over_10 |
| 13 | berry_workers_over_8 |
| 14 | wood_workers_over_20 |
| 15 | gold_workers_over_10 |
| 16 | farm_workers_over_15 |
| 17 | farms_over_10 |
| 18 | has_lumber_camp |
| 19 | has_mill |
| 20 | has_mining_camp |
| 21 | has_barracks |
| 22 | loom |
| 23 | tc_queue_nonempty |
| 24 | tc_queued_age |
| 25 | idle_villagers_over_10 |
| 26 | economy_priority |

The legal-action mask from `Policy::legal`.

That player's fog: the explored mask, the visible mask, and `explored_fraction`. Explored terrain on tiles the mask marks explored (`MapSight` in `src/map_particles.hpp`).

That player's `KnownNode` records, as updated by `update_fog`.

`observation_units` for that player, under the visibility rule above.

Own buildings, own stockpile, own queue, own age, own technologies, the clock, the horizon, and the public `victory_mode`.

In the fixture, the discrete `ScoutObs` value: `None`, `HintWest`, or `HintEast`. The route bit is not an observation. `aoe2selftest pomcp-scout` checks that one hint value produces the same plan whichever hidden route emitted it.

## Terminal utility

### Fixture return

A commitment ends the episode with 1 or 0 as above. Wait and scout add their negative costs and continue. There is no discount. The `ScoutPomcp` rollout always commits west, which is legal at every positive horizon. UCT uses exploration constant 0.7. The first simulation expands the node and returns that rollout without adding a visit, so a budget of N simulations backs up N − 1 visits.

### Race returns

Wonder Race evaluation is the two-player setting after `enable_wonder`. `MacroEnv::step` returns 0 on every decision before the episode ends. On the terminal decision, player 1's cumulative return is `race_return(sim)`, which reads `players[1].wonder_done_at` and `players[2].wonder_done_at`:

| own | other | return |
| --- | --- | --- |
| -1 | -1 | 0 |
| 100 | 100 | 0 |
| 100 | 200 | 1 |
| 200 | 100 | -1 |
| -1 | 100 | -1 |
| 100 | -1 | 1 |

Equal times are a draw, including a horizon reached with neither Wonder finished. `check_victory` sets `winner` to 0 when the recorded finish times are equal. Completion time is reported beside this return and is not added into it.

### Solo training score

A one-player non-race macro episode ends on Imperial Age or at the horizon, returning `training_utility(...).total()`. Solo Wonder Race evaluation uses deadline completion and censored Wonder time (`3600` s deadline).

## Paired scouting comparison

`tools/scouting_eval.cpp` evaluates the four arms below on held-out commercial Scenario Editor maps from `results_v11/scenario_cache/named_map_cache_real.json.gz` (uncompressed SHA-256 `82f210df627c19e0c8ca4d12bef28ba42a9feb8c306511159520591902020ed2`). Solo games and seat-balanced 1v1 games are scored separately, with ties preserved (`winner == 0`).

| Arm | Information | Decision rule | Deployable |
| --- | --- | --- | --- |
| scripted scout | fog on | `all_fixes` checklist, including its scout orders, with no tree search | yes |
| particle QMDP | fog on | root action maximizes belief-weighted lookahead value over sibling editor layouts `map#1..#9` with `clone.fog_enabled = false` after the root action | yes |
| POMCP | fog on | root-sampled UCT (`c = 0.7`) over the same sibling editor-layout belief with `clone.fog_enabled = true` during lookahead | yes |
| full-map oracle | fog off, true map available | `Simulation::fog_enabled = false` control with full map revealed at `t = 0` | no |

On 6 held-out commercial editor maps spanning all 4 map classes of `split_v11.json` (`socotra#0`, `salt_marsh#0`, `bog_islands#0`, `crater_lake#0`, `volcanic_island#0`, `mired#0`; seed `7200`, `3600` s deadline, `budget = 8` particle rollouts of `80` s at `t = 0..240` s, planner seed `424242`; saved in `results_v11/scouting_pomdp_eval.csv`):

| Mode | Arm | Wonders | Finished mean (s) | Censored mean (s) | 1v1 W/D/L | Mean changed decisions | Mean sim calls | Mean decision (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| solo | scripted_scout | 2/6 | 3286.0 | 3495.3 | n/a | 0.00 | 0.0 | 0.02 |
| solo | particle_qmdp | 5/6 | 3224.8 | 3287.3 | n/a | 4.17 | 52.0 | 6823.2 |
| solo | pomcp | 6/6 | 3117.5 | 3117.5 | n/a | 4.50 | 52.0 | 4888.0 |
| solo | full_map_oracle | 4/6 | 3211.8 | 3341.2 | n/a | 0.00 | 0.0 | 0.02 |
| 1v1 | scripted_scout | 2/12 | 3358.0 | 3559.7 | 2/8/2 | 0.00 | 0.0 | 0.02 |
| 1v1 | particle_qmdp | 3/12 | 2971.0 | 3442.8 | 3/5/4 | 3.58 | 52.0 | 7196.6 |
| 1v1 | pomcp | 3/12 | 3241.2 | 3510.3 | 3/5/4 | 4.25 | 52.0 | 5631.2 |
| 1v1 | full_map_oracle | 4/12 | 3262.4 | 3487.5 | 4/4/4 | 0.00 | 0.0 | 0.03 |

### Fixture decisions

`aoe2selftest pomcp-scout` compares `ScoutPomcp` with the exact finite-horizon value on these four particle sets. Ties in that value stay with the earlier action, and west is first. Each search uses 4000 simulations. The backed-up visit count is 3999.

| Case | Horizon | West probability | Accuracy | Both routes | West particles | East particles | Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| useful scouting | 2 | 0.5 | 0.9 | no | 100 | 100 | scout |
| both routes | 2 | 0.5 | 0.9 | yes | 10 | 10 | west |
| commit now | 1 | 0.8 | 0.9 | no | 80 | 20 | west |
| strong prior | 2 | 0.97 | 0.9 | no | 97 | 3 | west |

## Treaty rules

The built-in mode is `victory_mode == "wonder_race"`. `race_protects_target` refuses an attack on another player's villager, unit, or owned resource node. Treaty-expiry play, with contested deposits, market access, route blockage, visible expansion, and Wonder progress as observations, is a separate ruleset outside this comparison.

## Already implemented

- #74, merged. `src/pomcp_scout.hpp` plans the fixture from the particle belief and the discrete hint. `aoe2selftest pomcp-scout` covers the west rollout, equal plans for one shared hint from either route, opposite commitments after a perfect west hint and a perfect east hint, subtree reuse, particle depletion, and the four decisions in the table above.
- #20, merged. `src/map_particles.hpp` defines `MapSight`, `map_sight_from`, `map_consistent`, `MapParticlePrior`, and `MapBelief`, verified by `aoe2selftest map-particles`.
- #63 and #33, merged. Land scout orders and `order_water_scout` choose destinations from the explored mask under fog and reachable sailable BFS under full visibility (`aoe2selftest scout-fog`, `water-scout-fog`).
- #72, merged. Sheep, villager, and prospect targets come from `nearest_unexplored`, which ranks tiles by the explored mask and does not read the walkability of unexplored tiles.
- `tools/scouting_eval.cpp` + `results_v11/scouting_pomdp_eval.csv`: paired C++ evaluation of `scripted_scout`, `particle_qmdp`, `pomcp`, and `full_map_oracle` on held-out commercial Scenario Editor maps in solo and seat-balanced 1v1 modes.

## Still an experiment

Issue #18 stays open for the fitted distribution over opponent policy types, unseen opponent policy evaluation, the private-vs-shared 1v1 resource-contention control, per-player asymmetrical fog (`fog_enabled` per seat so `full_map_oracle` does not simultaneously lift fog for player 2 in 1v1), a visibility check for `market_price`, and the treaty-expiry ruleset.
