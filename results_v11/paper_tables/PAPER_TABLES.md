# Paper tables (generated 28 Nov 2026 from repo data)

## Table 1. Map families by type

Source: `results_v11/scenario_cache/named_map_cache_real.json.gz` (imported from the saved Scenario Editor files), summarised in `results_v11/paper_tables/map_types.csv`.

| Type | Families | Rule |
|---|---|---|
| Land | 60 | water tiles under 2% of the map |
| Mixed | 18 | water tiles 2–10% |
| Water | 65 | water tiles over 10% |
| Total | 143 | |

The water-share rule is a rough proxy. Only **8** families give the player a transport ship at the start: graupel, nile_delta, nomad, northern_isles, pacific_islands, pilgrims, river_divide, stranded. Those are the maps where the water problem actually starts at turn 0.

## Table 2. Benchmark results

Test fitness is the mean over test games (higher is better). Wonder rate is the share of games that finished the Wonder. The v2 benchmark uses 65 games with 128 training episodes. The real-map split uses 48 test games with 256 episodes. The two sets differ, so compare rows within a block, not across blocks.

| Benchmark | Algorithm | Test fitness | Wonder rate | Games |
|---|---|---|---|---|
| v2 | fqi_trees | 0.656 | 13.8% | 65 |
| v2 | sarsa_lin | 0.521 | 4.6% | 65 |
| v2 | mc_lin | 0.509 | 12.3% | 65 |
| v2 | prior | 0.471 | 13.8% | 65 |
| v2 | ac | 0.471 | 13.8% | 65 |
| v2 | ac_shaped | 0.471 | 13.8% | 65 |
| v2 | reinforce | 0.471 | 13.8% | 65 |
| v2 | q_tab | 0.443 | 0.0% | 65 |
| v2 | lspi | 0.404 | 3.1% | 65 |
| v2 | q_lin | 0.385 | 3.1% | 65 |
| v2 | ac_dirichlet | 0.381 | 0.0% | 65 |
| v2 | random_legal | 0.374 | 1.5% | 65 |
| v2 | ac_gae | 0.328 | 0.0% | 65 |
| real split | ac_dirichlet_ac_dirichlet | 0.460 | 8.3% | 48 |
| real split | ac_ac | 0.234 | 0.0% | 48 |
| real split | ac_shaped_ac_shaped | 0.392 | 4.2% | 48 |
| real split | lspi_lspi | 0.194 | 0.0% | 48 |
| real split | mc_lin_mc_lin | 0.460 | 8.3% | 48 |
| real split | prior_prior | 0.667 | 29.2% | 48 |
| real split | q_lin_q_lin | 0.460 | 8.3% | 48 |
| real split | q_tab_q_tab | 0.426 | 2.1% | 48 |
| real split | random_random | 0.403 | 4.2% | 48 |
| real split | sarsa_lin_sarsa_lin | 0.460 | 8.3% | 48 |

Excluded: `transfer_reinforce` (no games recorded, so not a result), and `batch` and `fit_potential` on the real split (both zero, placeholder runs).

## Table 3. Policy vector (119 coordinates)

Source: `SEARCH_SPACE.md` on main (revision `search-space-119-1`), also in `results_v11/paper_tables/policy_vector_119.csv`.

| Kind | Count |
|---|---|
| integer | 82 |
| continuous | 28 |
| flag | 5 |
| enum | 4 |

| Subset | Count | Meaning |
|---|---|---|
| micro | 31 | villager behaviour (boar lure, retreat, etc.) |
| macro | 88 | build order, staffing, age timing; includes fix and v7 (119 minus micro) |
| fix | 5 | the five stall-fix flags (indices 103–107) |
| v7 | 11 | indices 108–118, used in the micro+fix search |

An extra 93 per-age numbers are appended in phase-set 4 searches (not in the 119 count).

## Table 4. Scenario coverage on disk

| Seed files per family | Families |
|---|---|
| 3 (seeds 0–2) | 112 |
| 4 | 1 |
| 7 | 1 |
| 10 (seeds 0–9) | 30 |
| Total | 144 |

Counts are on disk. Seeds 0–2 cover all 143 families, which is the set Codex's Friday design asks for. The 429-key selection (three seeds per family) is in `results_v11/scenario_key_hashes.json`.
