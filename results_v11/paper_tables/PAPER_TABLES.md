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

Restated in Wonder Race terms on 22 Dec 2026 by `benchmark_wonder_table.py` (also written to `benchmark_results.csv`); the old fitness column is gone, and the table as first generated is kept in `benchmark_results_fitness_era.csv`. All games are 1 hour. Rows are ranked by Wonders finished, then censored median Wonder time (a game with no Wonder counts as 3,600 s), then censored mean, then the share reaching the Imperial Age. The censored median is 3,600 s for every row, because fewer than half the games finish, so the censored mean (in seconds, lower is better) is what separates rows with the same Wonder count. The v2 benchmark uses 65 test games with 128 training episodes, recomputed game by game from `results_v11/rl_benchmark_v2/`. The real-map split uses 48 test games with 256 episodes; its per-game files are not in the repository, so only its Wonder rate can be shown. The two sets differ, so compare rows within a block, not across blocks.

| Benchmark | Algorithm | Wonders | Wonder rate | Mean Wonder time, finished games (min) | Censored mean (s) | Reached Imperial |
|---|---|---|---|---|---|---|
| v2 | ac | 9/65 | 13.8% | 53.3 | 3544 | 16.9% |
| v2 | ac_shaped | 9/65 | 13.8% | 53.3 | 3544 | 16.9% |
| v2 | prior | 9/65 | 13.8% | 53.3 | 3544 | 16.9% |
| v2 | reinforce | 9/65 | 13.8% | 53.3 | 3544 | 16.9% |
| v2 | fqi_trees | 9/65 | 13.8% | 53.6 | 3547 | 46.2% |
| v2 | mc_lin | 8/65 | 12.3% | 50.1 | 3527 | 21.5% |
| v2 | sarsa_lin | 3/65 | 4.6% | 58.1 | 3595 | 23.1% |
| v2 | q_lin | 2/65 | 3.1% | 56.6 | 3594 | 7.7% |
| v2 | lspi | 2/65 | 3.1% | 57.9 | 3596 | 9.2% |
| v2 | random_legal | 1/65 | 1.5% | 54.1 | 3595 | 12.3% |
| v2 | q_tab | 0/65 | 0.0% | n/a | 3600 | 1.5% |
| v2 | ac_dirichlet | 0/65 | 0.0% | n/a | 3600 | 0.0% |
| v2 | ac_gae | 0/65 | 0.0% | n/a | 3600 | 0.0% |
| real split | prior_prior | 14/48 | 29.2% | n/a | n/a | n/a |
| real split | ac_dirichlet_ac_dirichlet | 4/48 | 8.3% | n/a | n/a | n/a |
| real split | mc_lin_mc_lin | 4/48 | 8.3% | n/a | n/a | n/a |
| real split | q_lin_q_lin | 4/48 | 8.3% | n/a | n/a | n/a |
| real split | sarsa_lin_sarsa_lin | 4/48 | 8.3% | n/a | n/a | n/a |
| real split | ac_shaped_ac_shaped | 2/48 | 4.2% | n/a | n/a | n/a |
| real split | random_random | 2/48 | 4.2% | n/a | n/a | n/a |
| real split | q_tab_q_tab | 1/48 | 2.1% | n/a | n/a | n/a |
| real split | ac_ac | 0/48 | 0.0% | n/a | n/a | n/a |
| real split | lspi_lspi | 0/48 | 0.0% | n/a | n/a | n/a |

Ranked by the old fitness score, `fqi_trees` led the v2 block (0.656 against 0.471 for the prior), but it finished 9 Wonders, as many as the prior, `ac`, `ac_shaped` and `reinforce`, and was a little slower on average (censored mean 3,547 s against 3,544 s). Its higher fitness came from partial credit for games that reached the Imperial Age without finishing: 46.2% of its games reached Imperial, against 16.9% for the prior. Only 4 of its 9 Wonders were on the same games as the prior's. `ac`, `ac_shaped`, `prior` and `reinforce` finished the same 9 games.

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
