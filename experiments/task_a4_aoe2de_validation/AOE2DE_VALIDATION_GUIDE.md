# Task A4 — Real Age of Empires II: Definitive Edition `.per` / `.ai` Validation & Sim-to-Real Verification Kit

## 1. Static & Semantic Audit Summary (`tools/make_per.py` vs. Hardened `WR_Validated_*.per`)
Auditing all 8 exported Age of Empires II: Definitive Edition AI scripts against the built-in scripting vocabulary extracted from the 52 installed game `.per` files (`C:/Program Files (x86)/Steam/steamapps/common/AoE2DE/resources/_common/ai/`) uncovered **8 reproducible defects** in the unpatched `tools/make_per.py` exporter — including one **fatal compile/load error** on the real game engine:

| Audit Check | Raw `tools/make_per.py` (Baseline) | Hardened `WR_Validated_*.per` (Installed) | Impact in Real Age of Empires II: Definitive Edition |
|---|---|---|---|
| **Actions per `defrule` (DE cap: 16)** | **23 actions in Rule 1 (FAIL)** | **13 actions max (PASS)** | Real AoE2:DE rejects rules exceeding 16 actions on script load; split setup across 2 initialization rules. |
| **Initial civilian builder share** | `sn-percent-civilian-builders 0` | `85% gatherers / 15% builders` | Setting builders to 0% starves multi-villager construction outside the Wonder rule. |
| **Wonder builder/gatherer sum** | Raised builders without lowering gatherers (`>100%` total) | Balanced `sn-percent-civilian-builders` + `sn-percent-civilian-gatherers = 100` | Prevents builder starvation when constructing the Wonder before the full-builder surge triggers. |
| **Huns (`no_houses`) guard** | Missing | `(not (civ-selected huns))` + `(up-pending-objects c: house < 1)` | Prevents redundant house checks on Huns and prevents simultaneous multi-house spam. |
| **Khmer (`no_age_buildings`) bypass** | Missing | Dedicated Khmer age-up rules + skip Barracks/Blacksmith/University/Monastery | Matches Khmer civilization bonus (`no_age_buildings`) in both simulator and real game. |
| **Nomad / transport opening Town Center** | Missing | Top-priority `(building-type-count-total town-center < 1) => (build town-center)` | Prevents immediate Dark Age deadlock on Nomad and Pilgrims starts. |
| **Separated gold/stone mining camps** | Capped at 1 Mining Camp total | Up to 3 Mining Camps triggered by `dropsite-min-distance gold/stone > 5` | Eliminates cross-map stone walking in Imperial Age when saving 1,000 Stone for the Wonder. |
| **Imperial Age farm freeze** | Built farms even after food gatherers set to 0% | Guarded with `(current-age < imperial-age)` | Eliminates wasted Wood on unused Farms while saving 1,000 Wood for the Wonder. |

All 8 validated scripts (`WR_Validated_<policy>.per` + `.ai`) have **0 static or semantic audit issues**, `de_compile_safe = true` (`45 defrules`, maximum `13 actions/rule`), and are installed non-destructively in:
`C:/Users/hongz/Games/Age of Empires 2 DE/76561198603186953/resources/_common/ai/`

## 2. Local Real-Client Replay Forensics (`Nov 26–29, 2026`)
Scanning `C:/Users/hongz/Games/Age of Empires 2 DE/76561198603186953/savegame/` identified **61 recorded Age of Empires II: Definitive Edition replays** (`59` single-player, `2` multiplayer, `59` containing built-in `PromiDE` Wonder Race trade/economy rules, including `24` 8-player free-for-all replays). Because this machine runs AoE2:DE build `v101.103.57257.0` (October 2026 patch), standard `mgz 1.8.51` fails header player parsing (`RangeError: expected 8 to 8, found 1`); our custom binary DE replay decoder (`parse_local_replays.py`) reads both the zlib-compressed header and DE `op=5` binary body stream cleanly.

## 3. Five-Map Sim-to-Real Smoke Benchmark Protocol & C++ Reference Baseline
To measure the exact sim-to-real calibration gap inside the real Age of Empires II: Definitive Edition client, play or observe these 5 standardized Wonder Race maps (`Tiny` 2-player or solo skirmish, Standard resources, Dark Age start, Victory: Wonder Race, Game Speed: Fast 2.0x) selecting any `WR_Validated_*` AI from the Skirmish AI dropdown. Each script prints exact game-second timestamps for Feudal Age, Castle Age, Imperial Age, Wonder Placed, and Wonder Completed to in-game chat, which `compare_sim_vs_real.py` automatically extracts from the resulting `.aoe2record` file and aligns against the C++ simulator baseline below:

| Policy Script (`WR_Validated_*`) | Role | Simulator 2-Hour Completion Rate | Simulator Median Wonder Time | Simulator Interquartile Range | Per-Map Simulator Wonder Times (5-Map Smoke Set) |
|---|---|---|---|---|---|
| `v16b_hill_s5` | Trained policy | 100% (5/5) | 46.1 min | 9.9 min | arabia: 42.9 min, meadow: 52.8 min, city_of_lakes: 46.1 min, golden_swamp: 40.9 min, sacred_springs: 53.3 min |
| `v16b_hill_s6` | Trained policy | 100% (5/5) | 49.0 min | 8.4 min | arabia: 41.0 min, meadow: 49.0 min, city_of_lakes: 49.4 min, golden_swamp: 40.5 min, sacred_springs: 55.9 min |
| `v15_fixes_s5` | Trained policy | 100% (5/5) | 55.6 min | 5.3 min | arabia: 56.1 min, meadow: 62.3 min, city_of_lakes: 47.2 min, golden_swamp: 55.6 min, sacred_springs: 50.9 min |
| `v15_hill_pool8` | Trained policy | 100% (5/5) | 47.0 min | 5.6 min | arabia: 42.6 min, meadow: 48.2 min, city_of_lakes: 47.0 min, golden_swamp: 41.2 min, sacred_springs: 62.2 min |
| `hill_topk_b4` | Trained policy | 100% (5/5) | 53.5 min | 2.5 min | arabia: 43.9 min, meadow: 52.1 min, city_of_lakes: 53.5 min, golden_swamp: 54.7 min, sacred_springs: 62.4 min |
| `hill_weighted_b4` | Trained policy | 80% (4/5) | 46.7 min | 8.3 min | arabia: 44.3 min, meadow: No completion, city_of_lakes: 48.3 min, golden_swamp: 45.0 min, sacred_springs: 67.8 min |
| `all_fixes` | Baseline control | 100% (5/5) | 57.8 min | 3.5 min | arabia: 60.5 min, meadow: 56.2 min, city_of_lakes: 59.8 min, golden_swamp: 57.8 min, sacred_springs: 53.5 min |
| `start_vector` | Baseline control | 100% (5/5) | 59.4 min | 0.9 min | arabia: 59.1 min, meadow: 55.5 min, city_of_lakes: 59.4 min, golden_swamp: 60.0 min, sacred_springs: 65.2 min |

### Quick-Start Sim-to-Real Comparison Command
After running one or more games in Age of Empires II: Definitive Edition with `WR_Validated_*` scripts:
```powershell
python experiments/task_a4_aoe2de_validation/compare_sim_vs_real.py --policy v16b_hill_s5
```
