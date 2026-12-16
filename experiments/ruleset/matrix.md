# Supported units and technologies: engine mechanics.json (f1f8ac0aaf14) vs DE 188329 (74154ff37d88)

123 compared values match and 1 differ. Differences are listed as engine value vs DE value. Values are generic DE data with no civilization bonus; the engine applies its civilization table separately.

## Units in the engine

| Engine name | DE id | Status | Same | Differs (engine vs DE) |
|---|---|---|---|---|
| fishing_ship | 13 | same | hp, cost, train_time, speed, los |  |
| monk | 125 | same | hp, cost, train_time, speed, armor_melee, armor_pierce |  |
| scout | 448 | same | hp, speed, los, reload, attack, armor_melee, armor_pierce |  |
| trade_cart | 128 | same | hp, cost, train_time, speed |  |
| transport_ship | 545 | same | hp, cost, train_time, speed, los |  |
| villager | 83 | same | hp, cost, train_time, speed, los, reload, attack, armor_melee, armor_pierce |  |
| wolf | 126 | not in reference |  |  |

## Buildings in the engine

| Engine name | DE id | Status | Same | Differs (engine vs DE) |
|---|---|---|---|---|
| archery_range | 87 | same | hp, cost, build_time, los |  |
| barracks | 12 | same | hp, cost, build_time, los |  |
| blacksmith | 103 | same | hp, cost, build_time, los |  |
| dock | 45 | same | hp, cost, build_time, los |  |
| farm | 50 | same | hp, cost, build_time, los |  |
| house | 70 | same | hp, cost, build_time, los |  |
| lumber_camp | 562 | same | hp, cost, build_time, los |  |
| market | 84 | same | hp, cost, build_time, los |  |
| mill | 68 | same | hp, cost, build_time, los |  |
| mining_camp | 584 | same | hp, cost, build_time, los |  |
| monastery | 104 | same | hp, cost, build_time, los |  |
| palisade_wall | 72 | same | hp, cost, build_time, los |  |
| stable | 101 | same | hp, cost, build_time, los |  |
| stone_wall | 117 | same | hp, cost, build_time, los |  |
| town_center | 109 | 1 differ | hp, cost, los, range, reload, attack, garrison | build_time 150 vs 100 |
| university | 209 | same | hp, cost, build_time, los |  |
| wonder | 276 | same | hp, cost, build_time, los |  |

## Techs in the engine

| Engine name | DE id | Status | Same | Differs (engine vs DE) |
|---|---|---|---|---|
| castle_age | 102 | same | cost, research_time |  |
| double_bit_axe | 202 | same | cost, research_time |  |
| feudal_age | 101 | same | cost, research_time |  |
| fishing_lines | 906 | same | cost, research_time |  |
| gillnets | 65 | same | cost, research_time |  |
| imperial_age | 103 | same | cost, research_time |  |
| loom | 22 | same | cost, research_time |  |
| wheelbarrow | 213 | same | cost, research_time |  |

## Needed by the reference cases but not in the engine

| Kind | Name | DE id | In reference |
|---|---|---|---|
| unit | Archer | 4 | yes |
| unit | Knight | 38 | yes |
| unit | Spearman | 93 | yes |
| unit | Militia | 74 | yes |
| building | Castle | 82 | yes |
| tech | Fletching | 199 | yes |
| tech | Forging | 67 | yes |
| tech | Scale Barding Armor | 81 | yes |
