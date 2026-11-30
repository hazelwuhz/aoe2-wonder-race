# Action Frequencies, State Variable Importance & Policy Parameter Sensitivity Tables

## 1. Macro-Action Usage & Impact Ranking Across All 12 Reinforcement Learning Algorithms

| Rank (by \|Correlation\|) | Macro-Action | Plain-English Meaning | Mean Taken / Game | Mean Legal / Game | Selection Rate When Legal | Top-6 Advancing RL | Bottom-6 Eliminated RL | Round 4 Tabular Q-Learning (3rd) | Spearman $\rho$ vs. Wonder Speed |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `eco_tech` | Research economic upgrade (Double-Bit Axe, Horse Collar, Wheelbarrow, etc.) | 1.40 | 26.0 | 5.4% | 2.00 | 0.79 | 1.75 | +0.77 |
| 2 | `loom` | Research Loom at Town Center for villager hit points and armor | 0.67 | 95.3 | 0.7% | 1.00 | 0.33 | 1.00 | +0.71 |
| 3 | `priority_food` | Override villager job allocation to prioritize general food gathering | 14.87 | 207.4 | 7.2% | 0.00 | 29.73 | 0.00 | -0.64 |
| 4 | `priority_boar` | Override villager allocation to hunt boars | 16.59 | 207.4 | 8.0% | 0.00 | 33.19 | 0.00 | -0.57 |
| 5 | `fishing_ship` | Train a Fishing Ship at an existing Dock | 0.30 | 23.4 | 1.3% | 0.50 | 0.10 | 0.50 | +0.56 |
| 6 | `age_building` | Construct required qualifying building for next Age advancement | 0.19 | 0.5 | 35.9% | 0.25 | 0.12 | 1.50 | +0.49 |
| 7 | `noop` | Defer to underlying base policy script with no macro override | 137.98 | 208.6 | 66.1% | 164.27 | 111.69 | 144.25 | +0.44 |
| 8 | `dock` | Construct a Dock on nearby shoreline water | 0.40 | 47.4 | 0.8% | 0.50 | 0.29 | 0.62 | +0.37 |
| 9 | `mill` | Construct a Mill near food patches or farms | 0.64 | 18.9 | 3.4% | 0.00 | 1.27 | 0.12 | -0.36 |
| 10 | `age_up` | Trigger Feudal, Castle, or Imperial Age research at Town Center | 0.93 | 125.9 | 0.7% | 0.60 | 1.27 | 0.25 | +0.35 |
| 11 | `wonder` | Place and assign builders to construct the Wonder (Imperial Age) | 0.01 | 0.0 | 24.5% | 0.00 | 0.02 | 0.12 | -0.33 |
| 12 | `market_buy_stone_1000` | Buy Stone at the Market using stockpiled Gold (large batch) | 0.50 | 101.0 | 0.5% | 1.00 | 0.00 | 0.00 | +0.28 |
| 13 | `stone_wall` | Construct Stone Wall segments around base perimeter | 0.84 | 206.1 | 0.4% | 0.00 | 1.69 | 0.00 | -0.23 |
| 14 | `delete_building` | Delete an existing building to clear space or free upkeep | 0.08 | 205.4 | 0.0% | 0.00 | 0.17 | 0.00 | -0.23 |
| 15 | `priority_farm` | Override villager allocation toward farming | 0.02 | 207.4 | 0.0% | 0.00 | 0.04 | 0.00 | -0.23 |
| 16 | `train_villager` | Force-queue a new villager at the Town Center | 3.03 | 122.6 | 2.5% | 0.00 | 6.06 | 0.00 | -0.20 |
| 17 | `lumber_camp` | Construct a Lumber Camp adjacent to forest tiles | 1.26 | 69.6 | 1.8% | 0.88 | 1.65 | 1.12 | -0.14 |
| 18 | `priority_gold` | Override villager allocation toward Gold mining | 2.04 | 207.4 | 1.0% | 0.00 | 4.08 | 0.00 | -0.14 |
| 19 | `mining_camp` | Construct a Mining Camp next to Gold or Stone deposits | 3.48 | 96.7 | 3.6% | 0.62 | 6.33 | 0.88 | +0.12 |
| 20 | `farm` | Construct a new Farm near Town Center or Mill | 8.82 | 106.0 | 8.3% | 7.27 | 10.38 | 30.50 | +0.07 |
| 21 | `market_sell_wood_1000` | Sell stockpiled Wood at the Market for Gold | 5.75 | 101.0 | 5.7% | 0.00 | 11.50 | 0.00 | -0.05 |
| 22 | `priority_fish` | Override villagers to shore-fish or prioritize water food | 4.44 | 207.4 | 2.1% | 0.00 | 8.88 | 0.00 | -0.05 |

## 2. State Variable Summary & Importance Ranking (1-Hour State -> 2-Hour Wonder Outcome, 480 Games)

| Importance Rank | 1-Hour State Variable | Mean (Completed Wonder) | Mean (Did Not Complete) | Random Forest Classifier Importance | Permutation Importance | Random Forest Time-Regressor Importance | Spearman $\rho$ vs. 2-Hour Wonder Speed |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Age Milestones Reached (0-4) | 3.44 | 2.17 | 15.8% | 4.33% | 71.1% | +0.79 |
| 2 | Log Food Gathered | 8.72 | 7.82 | 14.7% | 3.83% | 3.3% | +0.52 |
| 3 | Farms Built Count | 21.48 | 13.77 | 10.6% | 3.18% | 1.9% | +0.52 |
| 4 | Distance Walked per Villager | 755.29 | 1286.82 | 9.9% | 2.33% | 3.2% | -0.68 |
| 5 | Villager Count | 59.55 | 41.95 | 9.4% | 1.76% | 2.4% | +0.50 |
| 6 | Town Center Idle Seconds | 1169.93 | 1995.62 | 6.4% | 1.78% | 5.3% | -0.68 |
| 7 | Log Stone Gathered | 5.69 | 3.14 | 6.1% | 2.26% | 2.0% | +0.40 |
| 8 | Idle Seconds per Villager | 48.62 | 209.61 | 5.6% | 1.65% | 2.5% | -0.68 |
| 9 | Log Wood Gathered | 8.62 | 7.43 | 5.0% | 1.43% | 2.0% | +0.31 |
| 10 | Log Gold Gathered | 7.76 | 6.52 | 4.9% | 1.15% | 2.1% | +0.19 |
| 11 | Log Total Resource Stockpile | 8.02 | 7.58 | 4.3% | 0.96% | 1.6% | +0.20 |
| 12 | Map Explored Fraction | 0.69 | 0.53 | 4.1% | 1.53% | 1.6% | +0.21 |
| 13 | Town Centers Built Count | 1.35 | 1.80 | 1.9% | 0.43% | 1.0% | -0.33 |
| 14 | Technologies Researched Count | 5.77 | 4.43 | 1.4% | -0.07% | 0.1% | +0.46 |

## 3. Top 25 Most Impactful Policy Parameters (out of 119) & Values Across Top Policy Search Algorithms

| Impact Rank | Index | Policy Parameter | Plain-English Meaning | Sensitivity Weight | Round 1 Mutations | Default Start | Round 4 Init Winner | Champion `ps_cem` (R4) | Runner-Up `ps_spsa` (R5) | `ps_genetic` (R3) | `ps_hooke_jeeves` (R2) | CEM Unit Shift |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 101 | `sell_food_for_age_gold` | Binary flag: sell excess Food at Market to afford Age-up Gold | 0.322 | 6 | 0.00 | 1.00 | **0.00** | 1.00 | 0.00 | 0.00 | -1.00 |
| 2 | 111 | `max_drop_distance` | Maximum walking tile distance before building a closer drop-off camp | 0.395 | 43 | 0.00 | 7.59 | **6.77** | 2.62 | 33.77 | 25.43 | -0.02 |
| 3 | 36 | `builder_carry_weight` | Preference weight for choosing villagers carrying less resource as builders | 0.267 | 63 | 0.50 | 2.49 | **2.87** | 0.00 | 1.33 | 0.57 | +0.08 |
| 4 | 105 | `market_gold_floor` | Binary flag: enforce a minimum Gold floor before selling other resources | 0.137 | 3 | 0.00 | 1.00 | **0.00** | 1.00 | 0.00 | 1.00 | -1.00 |
| 5 | 97 | `idle_rule` | Rule selector controlling how idle villagers pick their next gathering task | 0.246 | 44 | 0.00 | 0.19 | **0.03** | 0.13 | 0.90 | 0.56 | -0.08 |
| 6 | 60 | `mill_farm_radius` | Maximum tile radius around Mills for placing new Farms | 0.197 | 42 | 0.00 | 7.39 | **11.11** | 14.95 | 10.59 | 13.61 | +0.23 |
| 7 | 59 | `tc_farm_radius` | Maximum tile radius around Town Centers for placing new Farms | 0.215 | 42 | 0.00 | 2.62 | **2.00** | 6.98 | 11.18 | 11.48 | -0.04 |
| 8 | 91 | `eco_techs` | Binary flag: enable automatic economic technology research | 0.064 | 6 | 1.00 | 1.00 | **0.00** | 0.00 | 1.00 | 1.00 | -1.00 |
| 9 | 81 | `per_sheep` | Target number of villagers assigned simultaneously to a single sheep | 0.198 | 5 | 5.00 | 5.00 | **3.00** | 2.00 | 5.00 | 3.00 | -0.40 |
| 10 | 96 | `scout_then` | Behavior mode for Scout after initial base exploration completes | 0.168 | 46 | 0.00 | 1.80 | **1.61** | 1.00 | 2.95 | 1.42 | -0.06 |
| 11 | 85 | `deer_push_distance` | Maximum distance from Town Center to lure deer instead of hunting in place | 0.165 | 45 | 5.50 | 10.83 | **11.68** | 7.63 | 1.55 | 6.46 | +0.08 |
| 12 | 114 | `max_houses` | Upper cap on total Houses constructed across the game | 0.160 | 42 | 0.00 | 45.00 | **37.00** | 46.00 | 43.00 | 37.00 | -0.13 |
| 13 | 48 | `age_food_fraction` | Fraction of villagers redirected to Food while saving for Age advancement | 0.294 | 0 | 0.50 | 0.00 | **0.00** | 1.00 | 0.00 | 0.00 | +0.00 |
| 14 | 9 | `wood_stage[0]` | Target number of Dark Age lumberjacks before Feudal transition | 0.191 | 22 | 5.00 | 6.00 | **8.00** | 11.00 | 3.00 | 7.00 | +0.20 |
| 15 | 56 | `recent_hit_seconds` | Time window (seconds) to treat recently attacked villagers/animals as active combat | 0.159 | 44 | 3.00 | 11.53 | **13.73** | 10.22 | 3.34 | 12.71 | +0.07 |
| 16 | 107 | `farm_when_no_food` | Binary flag: force immediate Farm placement when natural food patches run dry | 0.039 | 3 | 0.00 | 0.00 | **1.00** | 0.00 | 1.00 | 1.00 | +1.00 |
| 17 | 41 | `boar_extra_hunters` | Extra villagers pulled from nearby tasks to harvest a lured boar | 0.119 | 23 | 4.00 | 4.00 | **9.00** | 8.00 | 11.00 | 4.00 | +0.42 |
| 18 | 0 | `feudal_villager_count` | Target villager count before clicking Feudal Age | 0.180 | 27 | 14.00 | 30.00 | **32.00** | 23.00 | 24.00 | 26.00 | +0.10 |
| 19 | 43 | `age_farm_cap` | Maximum Farms built before completing Age-up transition | 0.188 | 31 | 4.00 | 9.00 | **9.00** | 17.00 | 19.00 | 16.00 | +0.00 |
| 20 | 19 | `sheep_at_tc_count` | Number of sheep queued directly under the Town Center at once | 0.194 | 16 | 4.00 | 3.00 | **4.00** | 2.00 | 3.00 | 0.00 | +0.12 |
| 21 | 78 | `house_lead` | Population headroom threshold (unused housing slots) before starting next House | 0.088 | 6 | 1.00 | 2.00 | **4.00** | 3.00 | 2.00 | 3.00 | +0.67 |
| 22 | 5 | `food_before_wood` | Initial number of villagers assigned to Food before sending first woodcutter | 0.184 | 20 | 6.00 | 7.00 | **8.00** | 10.00 | 8.00 | 8.00 | +0.11 |
| 23 | 52 | `age_research_wood_fraction` | Fraction of economy shifted to Wood while an Age research is actively progressing | 0.000 | 8 | 0.33 | 0.00 | **1.00** | 0.00 | 1.00 | 1.00 | +1.00 |
| 24 | 88 | `flee_hp_fraction` | Hit-point fraction below which a villager flees from predators or attackers | 0.000 | 8 | 0.50 | 1.00 | **0.00** | 1.00 | 0.00 | 0.00 | -1.00 |
| 25 | 106 | `prospect_needed` | Binary flag: dispatch villager to scout specifically for missing Gold or Stone | 0.001 | 7 | 0.00 | 1.00 | **0.00** | 0.00 | 0.00 | 1.00 | -1.00 |

## 4. Complete Reference Table: All 119 Policy Parameters (Ordered by Parameter Index 0–118)

| Index | Policy Parameter | Sensitivity Weight | Round 1 Mutations | Default Start | Round 4 Init Winner | Champion `ps_cem` (R4) | Runner-Up `ps_spsa` (R5) | `ps_genetic` (R3) | `ps_hooke_jeeves` (R2) | CEM Unit Shift |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `feudal_villager_count` | 0.180 | 27 | 14.00 | 30.00 | 32.00 | 23.00 | 24.00 | 26.00 | +0.10 |
| 1 | `lumber_at` | 0.040 | 15 | 6.00 | 11.00 | 12.00 | 12.00 | 9.00 | 6.00 | +0.10 |
| 2 | `mill_at` | 0.000 | 16 | 10.00 | 17.00 | 16.00 | 7.00 | 13.00 | 15.00 | -0.08 |
| 3 | `barracks_at` | 0.040 | 21 | 16.00 | 27.00 | 31.00 | 9.00 | 27.00 | 32.00 | +0.12 |
| 4 | `house_margin` | 0.138 | 4 | 1.00 | 4.00 | 4.00 | 1.00 | 2.00 | 3.00 | +0.00 |
| 5 | `food_before_wood` | 0.184 | 20 | 6.00 | 7.00 | 8.00 | 10.00 | 8.00 | 8.00 | +0.11 |
| 6 | `boar_retreat_distance` | 0.087 | 44 | 3.00 | 0.91 | 0.93 | 0.95 | 1.91 | 3.21 | +0.01 |
| 7 | `boar_lure_at` | 0.128 | 18 | 9.00 | 15.00 | 15.00 | 11.00 | 7.00 | 7.00 | +0.00 |
| 8 | `berry_villagers` | 0.062 | 19 | 5.00 | 7.00 | 7.00 | 3.00 | 6.00 | 8.00 | +0.00 |
| 9 | `wood_stage[0]` | 0.191 | 22 | 5.00 | 6.00 | 8.00 | 11.00 | 3.00 | 7.00 | +0.20 |
| 10 | `wood_stage[1]` | 0.169 | 26 | 12.00 | 24.00 | 24.00 | 16.00 | 5.00 | 13.00 | +0.00 |
| 11 | `wood_stage[2]` | 0.073 | 32 | 16.00 | 30.00 | 30.00 | 7.00 | 8.00 | 29.00 | +0.00 |
| 12 | `gold_at[1]` | 0.101 | 24 | 3.00 | 1.00 | 0.00 | 4.00 | 2.00 | 9.00 | -0.10 |
| 13 | `gold_at[2]` | 0.064 | 30 | 8.00 | 11.00 | 9.00 | 1.00 | 13.00 | 7.00 | -0.12 |
| 14 | `loom_at` | 0.105 | 33 | 18.00 | 11.00 | 13.00 | 27.00 | 19.00 | 21.00 | +0.08 |
| 15 | `farm_at` | 0.075 | 32 | 22.00 | 21.00 | 22.00 | 18.00 | 19.00 | 18.00 | +0.04 |
| 16 | `farm_count` | 0.075 | 32 | 10.00 | 19.00 | 11.00 | 8.00 | 4.00 | 22.00 | -0.33 |
| 17 | `castle_villager_count` | 0.000 | 38 | 40.00 | 36.00 | 36.00 | 50.00 | 26.00 | 32.00 | +0.00 |
| 18 | `imperial_villager_count` | 0.000 | 34 | 60.00 | 57.00 | 55.00 | 33.00 | 43.00 | 40.00 | -0.05 |
| 19 | `sheep_at_tc_count` | 0.194 | 16 | 4.00 | 3.00 | 4.00 | 2.00 | 3.00 | 0.00 | +0.12 |
| 20 | `per_boar` | 0.054 | 12 | 7.00 | 3.00 | 2.00 | 6.00 | 5.00 | 3.00 | -0.12 |
| 21 | `dba_at` | 0.054 | 21 | 6.00 | 9.00 | 10.00 | 9.00 | 11.00 | 7.00 | +0.08 |
| 22 | `ferry_wait_villagers` | 0.000 | 14 | 0.00 | 1.00 | 0.00 | 1.00 | 3.00 | 1.00 | -0.12 |
| 23 | `ferry_passengers` | 0.055 | 17 | 3.00 | 7.00 | 5.00 | 6.00 | 7.00 | 5.00 | -0.25 |
| 24 | `extra_town_centers` | 0.067 | 6 | 0.00 | 3.00 | 3.00 | 2.00 | 1.00 | 2.00 | +0.00 |
| 25 | `market_at` | 0.000 | 34 | 18.00 | 12.00 | 14.00 | 4.00 | 26.00 | 1.00 | +0.05 |
| 26 | `sell_food_above` | 0.069 | 45 | 0.00 | 1132.00 | 1217.00 | 1368.00 | 718.00 | 1234.00 | +0.06 |
| 27 | `sell_wood_above` | 0.073 | 40 | 600.00 | 1323.00 | 1353.00 | 1327.00 | 1216.00 | 582.00 | +0.02 |
| 28 | `sell_stone_above` | 0.003 | 42 | 800.00 | 184.00 | 59.00 | 1444.00 | 1454.00 | 19.00 | -0.08 |
| 29 | `buy_food_below` | 0.059 | 43 | 450.00 | 1538.00 | 1564.00 | 1178.00 | 1810.00 | 495.00 | +0.01 |
| 30 | `buy_wood_below` | 0.078 | 35 | 80.00 | 1540.00 | 1490.00 | 338.00 | 1490.00 | 1264.00 | -0.03 |
| 31 | `buy_stone_below` | 0.000 | 43 | 0.00 | 188.00 | 146.00 | 1070.00 | 1226.00 | 1110.00 | -0.02 |
| 32 | `villagers_kept_at_main` | 0.000 | 39 | 0.00 | 11.00 | 13.00 | 11.00 | 30.00 | 26.00 | +0.05 |
| 33 | `villagers_to_new_island` | 0.063 | 26 | 0.00 | 9.00 | 7.00 | 4.00 | 8.00 | 5.00 | -0.20 |
| 34 | `villagers_per_other_island` | 0.000 | 20 | 0.00 | 3.00 | 2.00 | 1.00 | 5.00 | 9.00 | -0.10 |
| 35 | `builder_busy_weight` | 0.096 | 45 | 3.00 | 11.32 | 11.74 | 3.05 | 7.57 | 9.95 | +0.04 |
| 36 | `builder_carry_weight` | 0.267 | 63 | 0.50 | 2.49 | 2.87 | 0.00 | 1.33 | 0.57 | +0.08 |
| 37 | `boar_lure_max_distance` | 0.000 | 46 | 24.00 | 14.33 | 15.10 | 35.37 | 17.41 | 12.08 | +0.03 |
| 38 | `boar_lure_count` | 0.086 | 7 | 2.00 | 0.00 | 0.00 | 3.00 | 5.00 | 4.00 | +0.00 |
| 39 | `lure_max_carry` | 0.079 | 29 | 5.00 | 13.00 | 11.00 | 13.00 | 5.00 | 14.00 | -0.10 |
| 40 | `hunt_max_carry` | 0.000 | 20 | 5.00 | 0.00 | 0.00 | 10.00 | 5.00 | 2.00 | +0.00 |
| 41 | `boar_extra_hunters` | 0.119 | 23 | 4.00 | 4.00 | 9.00 | 8.00 | 11.00 | 4.00 | +0.42 |
| 42 | `lure_include_returning` | 0.000 | 6 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | +1.00 |
| 43 | `age_farm_cap` | 0.188 | 31 | 4.00 | 9.00 | 9.00 | 17.00 | 19.00 | 16.00 | +0.00 |
| 44 | `max_villagers_per_node` | 0.022 | 25 | 0.00 | 7.00 | 10.00 | 0.00 | 8.00 | 8.00 | +0.25 |
| 45 | `age_wood_min` | 0.000 | 28 | 6.00 | 6.00 | 6.00 | 10.00 | 27.00 | 6.00 | +0.00 |
| 46 | `age_wood_fraction` | 0.061 | 1 | 0.67 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | +0.00 |
| 47 | `age_food_min` | 0.029 | 30 | 4.00 | 5.00 | 7.00 | 6.00 | 1.00 | 8.00 | +0.05 |
| 48 | `age_food_fraction` | 0.294 | 0 | 0.50 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | +0.00 |
| 49 | `age_gold_min` | 0.019 | 39 | 2.00 | 11.00 | 10.00 | 3.00 | 23.00 | 32.00 | -0.03 |
| 50 | `age_gold_fraction` | 0.167 | 5 | 0.20 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | +0.00 |
| 51 | `age_research_wood_min` | 0.000 | 29 | 4.00 | 25.00 | 34.00 | 11.00 | 19.00 | 16.00 | +0.22 |
| 52 | `age_research_wood_fraction` | 0.000 | 8 | 0.33 | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | +1.00 |
| 53 | `ferry_take_builders` | 0.000 | 4 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | +0.00 |
| 54 | `rebalance_count` | 0.000 | 29 | 3.00 | 15.00 | 16.00 | 10.00 | 17.00 | 13.00 | +0.05 |
| 55 | `rebalance_carry_limit` | 0.000 | 41 | 2.00 | 17.10 | 16.30 | 3.47 | 9.17 | 14.93 | -0.04 |
| 56 | `recent_hit_seconds` | 0.159 | 44 | 3.00 | 11.53 | 13.73 | 10.22 | 3.34 | 12.71 | +0.07 |
| 57 | `pull_builders_when_wood_short` | 0.003 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | -1.00 |
| 58 | `no_tc_wood_fraction` | 0.000 | 6 | 0.50 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | -1.00 |
| 59 | `tc_farm_radius` | 0.215 | 42 | 0.00 | 2.62 | 2.00 | 6.98 | 11.18 | 11.48 | -0.04 |
| 60 | `mill_farm_radius` | 0.197 | 42 | 0.00 | 7.39 | 11.11 | 14.95 | 10.59 | 13.61 | +0.23 |
| 61 | `farm_max_distance` | 0.064 | 46 | 0.00 | 8.88 | 9.84 | 4.36 | 7.50 | 4.01 | +0.08 |
| 62 | `wood_camp_distance` | 0.021 | 52 | 0.00 | 14.59 | 11.69 | 18.67 | 18.21 | 14.49 | -0.12 |
| 63 | `wood_camp_min_trees` | 0.110 | 34 | 0.00 | 13.00 | 18.00 | 25.00 | 15.00 | 3.00 | +0.17 |
| 64 | `wood_vills_per_camp` | 0.062 | 30 | 0.00 | 17.00 | 16.00 | 13.00 | 7.00 | 10.00 | -0.05 |
| 65 | `gold_camp_distance` | 0.008 | 48 | 0.00 | 20.31 | 18.11 | 19.49 | 13.76 | 21.29 | -0.09 |
| 66 | `gold_camp_min_piles` | 0.025 | 21 | 0.00 | 5.00 | 3.00 | 1.00 | 10.00 | 10.00 | -0.17 |
| 67 | `gold_vills_per_camp` | 0.087 | 31 | 0.00 | 1.00 | 0.00 | 17.00 | 7.00 | 10.00 | -0.05 |
| 68 | `stone_camp_distance` | 0.053 | 46 | 0.00 | 17.57 | 16.66 | 0.90 | 2.83 | 7.61 | -0.04 |
| 69 | `stone_camp_min_piles` | 0.043 | 16 | 0.00 | 4.00 | 3.00 | 3.00 | 11.00 | 6.00 | -0.08 |
| 70 | `stone_vills_per_camp` | 0.017 | 32 | 0.00 | 15.00 | 13.00 | 3.00 | 15.00 | 7.00 | -0.10 |
| 71 | `wonder_builders` | 0.008 | 34 | 25.00 | 53.00 | 50.00 | 29.00 | 29.00 | 16.00 | -0.05 |
| 72 | `wonder_stone_miners` | 0.060 | 29 | 8.00 | 17.00 | 18.00 | 8.00 | 15.00 | 15.00 | +0.05 |
| 73 | `wonder_gold_miners` | 0.064 | 22 | 8.00 | 7.00 | 5.00 | 1.00 | 17.00 | 8.00 | -0.10 |
| 74 | `gold_at[3]` | 0.003 | 30 | 8.00 | 6.00 | 4.00 | 10.00 | 8.00 | 5.00 | -0.12 |
| 75 | `stone_at[1]` | 0.044 | 9 | 0.00 | 3.00 | 5.00 | 5.00 | 8.00 | 8.00 | +0.20 |
| 76 | `stone_at[2]` | 0.000 | 13 | 0.00 | 4.00 | 5.00 | 9.00 | 6.00 | 9.00 | +0.10 |
| 77 | `stone_at[3]` | 0.000 | 12 | 0.00 | 7.00 | 8.00 | 5.00 | 2.00 | 7.00 | +0.10 |
| 78 | `house_lead` | 0.088 | 6 | 1.00 | 2.00 | 4.00 | 3.00 | 2.00 | 3.00 | +0.67 |
| 79 | `max_camps` | 0.000 | 17 | 4.00 | 5.00 | 4.00 | 6.00 | 8.00 | 3.00 | -0.14 |
| 80 | `villager_goal_fixed` | 0.011 | 31 | 0.00 | 92.00 | 84.00 | 64.00 | 54.00 | 97.00 | -0.08 |
| 81 | `per_sheep` | 0.198 | 5 | 5.00 | 5.00 | 3.00 | 2.00 | 5.00 | 3.00 | -0.40 |
| 82 | `per_deer` | 0.062 | 6 | 3.00 | 3.00 | 4.00 | 3.00 | 3.00 | 3.00 | +0.33 |
| 83 | `sheep_herd_distance` | 0.113 | 47 | 3.00 | 7.29 | 7.27 | 5.64 | 6.06 | 3.07 | -0.00 |
| 84 | `sheep_min_distance` | 0.137 | 45 | 1.00 | 3.63 | 3.58 | 2.75 | 0.81 | 1.51 | -0.01 |
| 85 | `deer_push_distance` | 0.165 | 45 | 5.50 | 10.83 | 11.68 | 7.63 | 1.55 | 6.46 | +0.08 |
| 86 | `scout_duration` | 0.119 | 51 | 150.00 | 323.18 | 324.10 | 301.95 | 246.83 | 178.44 | +0.00 |
| 87 | `hunt_vs_berry` | 0.250 | 2 | 0.50 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | +0.00 |
| 88 | `flee_hp_fraction` | 0.000 | 8 | 0.50 | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 | -1.00 |
| 89 | `sheep_scouting_count` | 0.000 | 8 | 0.00 | 4.00 | 6.00 | 7.00 | 7.00 | 1.00 | +0.25 |
| 90 | `mill_first` | 0.000 | 3 | 0.00 | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 | -1.00 |
| 91 | `eco_techs` | 0.064 | 6 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | -1.00 |
| 92 | `fight_back` | 0.139 | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 |
| 93 | `flee_if_faster` | 0.000 | 3 | 1.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | +0.00 |
| 94 | `deer_push` | 0.179 | 2 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | +0.00 |
| 95 | `scout_mode` | 0.036 | 46 | 0.00 | 0.38 | 0.38 | 0.45 | 0.98 | 0.90 | +0.00 |
| 96 | `scout_then` | 0.168 | 46 | 0.00 | 1.80 | 1.61 | 1.00 | 2.95 | 1.42 | -0.06 |
| 97 | `idle_rule` | 0.246 | 44 | 0.00 | 0.19 | 0.03 | 0.13 | 0.90 | 0.56 | -0.08 |
| 98 | `priority` | 0.091 | 37 | 0.00 | 0.37 | 0.31 | 0.32 | 1.17 | 0.50 | -0.02 |
| 99 | `fish_villagers` | 0.063 | 21 | 0.00 | 9.00 | 10.00 | 7.00 | 2.00 | 2.00 | +0.10 |
| 100 | `dock_at` | 0.000 | 34 | 0.00 | 17.00 | 12.00 | 0.00 | 6.00 | 30.00 | -0.12 |
| 101 | `sell_food_for_age_gold` | 0.322 | 6 | 0.00 | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 | -1.00 |
| 102 | `fishing_ships` | 0.013 | 36 | 0.00 | 15.00 | 13.00 | 8.00 | 6.00 | 7.00 | -0.10 |
| 103 | `wonder_reserve` | 0.077 | 5 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +0.00 |
| 104 | `age_bank` | 0.000 | 13 | 0.00 | 3.00 | 2.00 | 1.00 | 2.00 | 2.00 | -0.33 |
| 105 | `market_gold_floor` | 0.137 | 3 | 0.00 | 1.00 | 0.00 | 1.00 | 0.00 | 1.00 | -1.00 |
| 106 | `prospect_needed` | 0.001 | 7 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | -1.00 |
| 107 | `farm_when_no_food` | 0.039 | 3 | 0.00 | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | +1.00 |
| 108 | `node_choice` | 0.007 | 6 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | +0.00 |
| 109 | `node_pool` | 0.000 | 37 | 6.00 | 30.00 | 29.00 | 19.00 | 2.00 | 15.00 | -0.04 |
| 110 | `ts_tau` | 0.000 | 43 | 8.00 | 37.95 | 35.29 | 34.87 | 15.00 | 6.18 | -0.07 |
| 111 | `max_drop_distance` | 0.395 | 43 | 0.00 | 7.59 | 6.77 | 2.62 | 33.77 | 25.43 | -0.02 |
| 112 | `fish_radius` | 0.000 | 43 | 0.00 | 5.18 | 10.43 | 13.53 | 55.44 | 60.00 | +0.09 |
| 113 | `max_farms` | 0.083 | 36 | 0.00 | 56.00 | 57.00 | 14.00 | 20.00 | 14.00 | +0.02 |
| 114 | `max_houses` | 0.160 | 42 | 0.00 | 45.00 | 37.00 | 46.00 | 43.00 | 37.00 | -0.13 |
| 115 | `landing_samples` | 0.000 | 46 | 64.00 | 105.58 | 101.56 | 128.00 | 64.77 | 4.38 | -0.03 |
| 116 | `landing_min_trees` | 0.000 | 34 | 25.00 | 5.00 | 6.00 | 45.00 | 59.00 | 6.00 | +0.01 |
| 117 | `landing_explore_s` | 0.000 | 45 | 0.00 | 140.51 | 108.25 | 264.05 | 240.65 | 291.31 | -0.11 |
| 118 | `landing_backoff` | 0.000 | 43 | 2.00 | 1.41 | 2.04 | 2.27 | 2.43 | 1.52 | +0.31 |
