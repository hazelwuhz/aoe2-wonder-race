# Wonder Race MDP, revision wonder-race-mdp-1

This is the C++ decision process used for Wonder Race macro control. It is a proposal for review against `src/policy.cpp`, `src/policy.hpp`, and `aoe2_revised/data/macro_actions.json`. The POMDP and the 119-parameter search space stay in #18 and #29.

The action catalog is the 59 strings in `macro_actions.json`, in that order. Joining those names with newlines and taking SHA-256 yields `6b4bfcb60eef6f2c0be3028144a815ccfb294fc0a89fdc22b1bfc434e99b115a`. `aoe2selftest mdp-actions` pins the names, the 27-feature observation, the 20-second decision interval, and the 1v1 terminal returns.

## State

The transition state is the C++ `Simulation` plus the controller memory that later decisions read.

The simulation holds terrain, resources, buildings, villagers, units, each player's fog and known resource list, stockpiles, production queues, technologies, age, Wonder completion time, and the game clock. Stockpiles are food, wood, gold, stone.

Controller memory that changes later transitions includes the economy priority, a pending age research, whether a Wonder has been started, and the scout assignment. In a two-player game the second player has its own policy and updates on the same ticks.

## Observations

Linear policies read `macro_features`, version v1, 27 numbers, always for player 1:

| Index | Name | Value |
| --- | --- | --- |
| 0 | intercept | 1 |
| 1–4 | food, wood, gold, stone | stock / 500 |
| 5 | villagers | count / 60 |
| 6 | free population | (cap − reserved) / 10 |
| 7–10 | dark, feudal, castle, imperial | 1 for the current age |
| 11 | elapsed | time / horizon |
| 12 | hunt workers | sheep + boar + deer workers / 10 |
| 13 | berry workers | / 8 |
| 14 | wood workers | / 20 |
| 15 | gold workers | / 10 |
| 16 | farm workers | / 15 |
| 17 | farms | count / 10 |
| 18–21 | lumber camp, mill, mining camp, barracks | 1 if a completed building of that kind exists |
| 22 | loom | 1 if researched |
| 23 | town-center queue | 1 if the player queue is nonempty |
| 24 | age queued | 1 if the front queue item is an age |
| 25 | idle villagers | count / 10 |
| 26 | economy priority | 0, 0.25 food, 0.5 wood, 0.75 gold |

The legal-action mask is a separate input. Names outside the catalog are not actions. The v2 observation schema is a different contract and is not this revision.

## Transition timing

`MacroEnv` decides every `interval` seconds. The revision uses 20. The constructor sets the horizon to at least 1800 seconds. The simulation tick is the value passed into the constructor; the usual headless run uses 0.5 seconds.

One decision applies the chosen catalog action, then runs `Policy::update` and `Simulation::step` until the interval elapses. In Wonder Race the loop also stops when `winner >= 0`. A two-player game updates the opponent policy on those same ticks. Building costs, research times, and movement come from `mechanics.json`.

`enable_wonder` is the Wonder Race switch: `victory_mode` becomes `wonder_race`, both policies may start a Wonder, and the horizon argument replaces the constructor horizon.

## Terminal return

Wonder Race evaluation is the two-player setting after `enable_wonder`. The return is 0 on every decision before the episode ends. When it ends, player 1's return is:

| Outcome | Return |
| --- | --- |
| Player 1's Wonder time is strictly earlier | +1 |
| Player 2's Wonder time is strictly earlier, or only player 2 has finished | −1 |
| Equal finish times, or neither Wonder is finished | 0 |

An unfinished Wonder time is negative. Equal recorded times are a draw, including a game that reaches the horizon with no Wonder. Completion time is not part of this return.

A one-player macro episode is a different objective. Before the terminal decision its cumulative score is the sum of age timing bonuses. At the terminal decision that score is replaced by `training_utility`: age bonuses divided by 3, explored fraction, military, economy, technology, and society, scaled by the Wonder's resource cost. The `utility` self-test pins one 20-second total at 0.2774522569444444. That solo score is not the Wonder Race return.

## Action legality and engine calls

On a transport start with legacy gather reach off, while the player has no completed Town Center, the only legal action is `noop`.

`Policy::legal` is the mask. `Policy::execute` runs the calls below and can still return false when placement or a path fails. Costs named below are the gates in `Policy::legal`. Execution spends the amounts in `mechanics.json`.

| # | Action | Legal when | Engine call |
| --- | --- | --- | --- |
| 0 | noop | always, outside the transport-opening mask | none |
| 1 | lumber_camp | 100 wood, known wood, fewer than the camp cap, no unfinished lumber camp | `build` a lumber camp at the preferred known wood |
| 2 | mill | 100 wood and known berries, or 100 wood, no mill, and age after Dark | `build` a mill at the nearest berries, or at the Town Center |
| 3 | mining_camp | 100 wood and known gold or stone | `build` a mining camp at the nearest gold, else stone |
| 4 | barracks | 175 wood and no barracks | `build` a barracks at the Town Center |
| 5 | farm | 60 wood, a completed mill, no unfinished farm | `place_one_farm` |
| 6 | loom | 50 gold and Loom not already researched or queued | `research_if_ready("loom")` |
| 7 | eco_tech | after Dark, and Double-Bit Axe or Wheelbarrow is affordable at its building | `research_if_ready` for Double-Bit Axe, else Wheelbarrow |
| 8 | age_building | the next missing age building from the age-requirement list is affordable in wood | `build` that building |
| 9 | age_up | the next age is available, requirements are met, and it is not queued | `research_if_ready` for that age, or record it pending |
| 10 | priority_food | always, outside the transport-opening mask | set priority `food` and `rebalance` |
| 11 | priority_wood | same | set priority `wood` and `rebalance` |
| 12 | priority_gold | same | set priority `gold` and `rebalance` |
| 13 | priority_balanced | same | set priority `balanced`. `rebalance` then leaves villager assignments unchanged |
| 14 | priority_hunt | same | set priority `hunt` and `rebalance` |
| 15 | priority_boar | same | set priority `boar` and `rebalance` |
| 16 | priority_berries | same | set priority `berries` and `rebalance` |
| 17 | priority_farm | same | set priority `farm` and `rebalance` |
| 18 | priority_fish | same | set priority `fish` and `rebalance` |
| 19 | train_villager | villager cost is affordable and reserved population is below the cap | `train_villager_if_ready` |
| 20 | house | 25 wood | `build` a house at the Town Center |
| 21 | dock | dock cost is affordable and a dock site exists | `construct` a dock |
| 22 | scout | a living scout, fog on, and the map is not fully explored | `explore_chosen` |
| 23 | water_scout | a living fishing ship or transport | `order_water_scout` on the preferred ship |
| 24 | push_deer | deer pushing is enabled, a living scout, and a known live deer beyond the push distance | `push_distant_deer` |
| 25 | sheep_scout | an owned live sheep | `move_sheep` toward the nearest unexplored tile from `nearest_unexplored` |
| 26 | sheep_to_tc | an owned live sheep | `move_sheep` to a walkable tile beside the Town Center |
| 27 | sheep_away | an owned live sheep | `move_sheep` eight tiles east of the Town Center |
| 28 | garrison | a villager is outside a building | `garrison` the villager chosen by `pick_garrison` |
| 29 | ungarrison | the Town Center holds a villager | `ungarrison` the first garrisoned villager |
| 30 | attack_animal | a known boar, deer, or wolf, or a wolf unit | `attack` the first known boar, otherwise the first wolf unit. A deer-only mask entry does not choose a target |
| 31 | extra_tc | Castle or Imperial, and a Town Center is affordable | `construct` a Town Center six tiles east of the current center |
| 32 | delete_building | a completed owned building other than a Town Center | `delete_building`, preferring a farm |
| 33 | fishing_ship | a completed dock, the ship is affordable, and population has room for the dock queue | `queue_dock_unit("fishing_ship")` |
| 34 | transport_ship | a dock site exists; the ship is affordable, and the dock as well when no dock is complete | `construct` a dock, or `queue_dock_unit("transport_ship")` |
| 35 | board_transport | a transport has room under the ferry seat limit, and a villager is ashore. With a Town Center, the villager count must also meet the ferry wait | `approach_transport` for nearby villagers and `approach_transport_unit` for the scout |
| 36 | unload_transport | an owned transport has passengers | `order_unload` |
| 37 | trade_cart | a completed market and the cart is affordable | `queue_dock_unit("trade_cart")` |
| 38–43 | market buy/sell food, wood, stone | a completed market and a price for that resource | `market_if_ready` for one click |
| 44–49 | the same orders with `_500` | same | `market_if_ready` for five clicks |
| 50–55 | the same orders with `_1000` | same | `market_if_ready` for ten clicks |
| 56 | stone_wall | stone stock covers the stone-wall cost | `build` a stone wall at the Town Center |
| 57 | closer_dropoff | wood covers a camp, and a known wood, berry, gold, stone, or fish pile is at least 8 tiles from its drop-off | `build` the matching camp at the farthest such pile |
| 58 | wonder | Imperial Age, no Wonder started, and the Wonder is affordable | `start_wonder` |

Market resources are only food, wood, and stone. Gold is the price, not a traded side. `attack_animal` is wildlife. Wonder Race rejects an attack on another player's villager, unit, or owned resource node. `build_*` names are accepted by the policy functions and are not part of this 59-action catalog.
