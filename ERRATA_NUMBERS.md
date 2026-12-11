# Errata: numbers and specs that disagree (2026-12-11)

This file checks the numbers that the paper draft, issue #169 and the 2026-12-11 handoff review disagree on. Each row says what the claim refers to, what the committed code or data says, and where. Issue comments are treated as pointers, never as sources. Nothing here reruns an experiment.

Branches cited:
- `main` at `a26be11`
- `wip` = `wip/transfer-1v1-duel-and-handoff` at `2f73449`
- `t24` = `results/tournament-24-seed0`
- `fac` = `results/factorial-30x10-new8-algos` at `422cf08`
- `abl` = `results/upgraded-ablations-10civ`
- `pca` = `results/map-pca-138`

Verdicts: **confirmed** (a committed file gives the same value for the same quantity), **wrong** (a committed file gives a different value, or the claim names the wrong algorithm, setting or unit), **partial** (right number, wrong description), **unsourced** (no committed file has it).

---

## 1. Macro-action count: 59 or 67

**Answer: the code that runs today pins 59. The 67 is an older catalog that is still in circulation, and at least some paper-era cloud runs used it.**

How the count is set:
- The C++ engine has no built-in list. `macro_action_names()` (`src/policy.cpp`, around line 5372) reads `AOE2_REVISED_DIR/data/macro_actions.json` at run time, and `rl_train.cpp:192` sets `A` from that list's length. So the count is whatever that JSON file holds on the machine that ran the job.
- Since commit `ed28875` (2026-11-28, issue #28), `aoe2selftest mdp-actions` (`src/selftest.cpp`, `test_mdp_actions`) fails unless the file holds exactly 59 names in a pinned order with catalog SHA-256 `6b4bfcb6…b115a`. `WONDER_RACE_MDP.md` documents the same 59.

Where 67 comes from:
- The 67-entry catalog is the same 59 names in the same order, with 8 more appended at indices 59–66: `research_double_bit_axe`, `research_wheelbarrow`, `build_market`, `build_blacksmith`, `build_university`, `build_monastery`, `build_stable`, `build_archery_range`. Source: `fac:experiments/full_32_cloud/data/macro_actions.json` (committed 2026-12-02 in `34f26f1` "Include mechanics.json/macro_actions.json for cloud runners"; file SHA-256 `6e87678a…449f`, not the pinned `f548a8e0…58f2`).
- `WONDER_RACE_MDP.md` line 143 says these `build_*` and `research_*` strings still work inside `Policy::legal` / `Policy::execute` but are outside the 59-action catalog.

Which runs used which:

| Run | Catalog size | Evidence |
|---|---|---|
| `results_v11/rl_benchmark_v2/{q_lin,q_tab,sarsa_lin,mc_lin,fqi_trees}.json` (committed 2026-11-27) | 67 | `action_counts` vectors have length 67 |
| `results_v11/rl_benchmark_v2/{ac,ac_dirichlet,ac_gae,ac_shaped,lspi,prior,random_legal,reinforce}.json` (2026-11-28) | 59 | `action_counts` length 59; `checkpoint_params.n_actions` = 59 |
| Cloud 32-algorithm runs, TRPO (`fac:experiments/full_32_cloud/results/_rl_o_12.json`, 2026-12-02) | 67 | `n_actions` = 67, `action_counts` length 67 |
| Windows build on 2026-12-02 (issue #136 comment, pointer only) | 59 | says the selftests passed with the pinned SHA |
| Redesigned suite on `wip` (factorial, tournament 32, transfer, FFA) | not recorded | no result file stores the catalog size or hash |

So the draft's "59 macro actions" matches the specification, but the committed results do not show that every paper-era run used it. The handoff's 67 was read from the copy of `aoe2_revised` on the Mac, which looks like the older catalog.

What it changes: direct policy search and the scripted prior don't use the catalog index, so their results are unaffected. RL, imitation and planning methods choose among catalog entries. With 67 entries they can also order the six age buildings and the two economy techs directly, so their action spaces differed between machines. The tabular Q table size is 672 × 59 = 39,648 with the 59 catalog and 672 × 67 = 45,024 with the 67 catalog.

To settle it for the paper: on each machine that produced paper results, run `sha256sum aoe2_revised/data/macro_actions.json` and `aoe2selftest mdp-actions <mechanics.json>`. Going forward, the runners should write the catalog SHA into every result file. That is experiment code, so this PR doesn't change it.

---

## 2. Issue #169's factual corrections

| #169 item | Verdict | Committed source and value |
|---|---|---|
| Market orders trade 100-resource lots, not single units | **confirmed** | `fac:experiments/full_32_cloud/data/mechanics.json`, `extensions.market_trade`: `lot` 100, `fee` 0.3, `buy_multiplier` 1.3, `sell_multiplier` 0.7, `step` 2. Its `_label` says the values come from the Age of Empires Series Wiki Market page pasted on 2026-10-27, not from a game data dump. Engine: `Simulation::market_exchange_impl` (`src/engine.cpp:1325`) moves one `lot` per click; `market_*_500` and `market_*_1000` are 5 and 10 clicks (`WONDER_RACE_MDP.md` rows 44–55). Policy search clicks one lot at a time (`src/policy.cpp:3294`, `3316`, `3344–3354`). |
| "11 lots = 1,100 resources" | **partial** | Holds only when each counted trade is one click. The counts below are executed market commands; for policy search each is one lot. |
| "11.1 buys and 16.2 sells/game was CMA-ES, not CEM" | **confirmed, and the setting is also wrong in the draft** | Recomputed from `fac:experiments/full_32_cloud/results/_out_ps_cma_es_3.json`, `history[7]` (generation 8, 128 solo training games): CMA-ES averaged **11.05 buys and 16.15 sells** over the 59 games that finished a Wonder (16.41 and 22.91 over all 128). These are **solo training games**, not the 8-player FFA, and the algorithm is **CMA-ES**, not CEM. |
| Isotropic ES "64.9 buys + 36.3 sells" | **confirmed, same caveat** | Same file type, `_out_ps_iso_es_10.json`, generation 8: **64.86 buys, 36.29 sells** over the 7 finished games (33.57 and 31.21 over all 128). Solo training games. |
| Draft: "Isotropic ES and SARSA ... over 20 resource units" in the FFA | **unsourced** | No committed file has per-algorithm FFA trade counts, and none has linear SARSA trade counts. |
| Market price inflation "1.4× food / 1.5× stone" | **wrong as stated** | Mean final FFA prices in `wip:experiments/redesigned_suite/ffa8_real_32algos/FFA8_REAL_32ALGOS_SUMMARY.json` (`market_final_prices_summary`): food 140.1, wood 92.2, stone 151.5. Starting rates in the committed `mechanics.json` are food **115**, wood 100, stone **130**, so the rises are 1.22× (food) and 1.17× (stone). The 1.4× and 1.5× assume every resource starts at 100, as the figure `ffa8_final_336_market_inflation.png` labels it. The FFA run's own `mechanics.json` isn't committed, so confirm which start rates it used. |
| "REINFORCE 19.7% → 5.3%" | **unsourced** | Appears in no committed file. Committed REINFORCE FFA first-place rate: 8.5% in the 336-match file, 10.2% in the 360-match file. |
| CMA-ES 42.2 min vs sequential methods > 53 min | **confirmed** | `wip:…/suite1_factorial_30x10x24/FACTORIAL_32_ANOVA_28CLEAN.json`, `by_algorithm`: CMA-ES median 42.17 min (280/280). Fastest RL, imitation or planning method: 53.76 min (AC-GAE, natural PG, REINFORCE, TRPO and tabular Q all share it). Factorial, 28 maps × 10 civs, 2-hour horizon. |
| CMA-ES searches R^119 (parameter space) | **confirmed for the paper runs** | `src/search_space.hpp:15–16`: `LEGACY_NCOORD = 119`, current `NCOORD = 121` (two coordinates appended later). The nine committed policy-search vectors in `fac:experiments/full_32_cloud/results/*.vec` have 119 values each. |
| CEM adapts a per-coordinate (diagonal) standard deviation | **confirmed for the C++ CEM** | `src/main.cpp:440`: `sd[i]` is set per coordinate from the elites. The tournament's Python CEM (`tournament_24_algos.py`) isn't committed, so it can't be checked. |
| Tabular Q uses 672 states and falls back to the prior | **confirmed** | `src/rl_train.cpp:192`: `S = 672` (4 × 7 × 2 × 6 × 2). Ties and unvisited states go to the prior: `choose_scored_action(legal, scores, prior, 1e-12)` (`rl_train.cpp:628`, `639`). |
| "Progressive widening" is an MCTS variant, not policy gradient; "Linear MCTS" should be Linear Monte Carlo control | **confirmed** | `wip:experiments/redesigned_suite/table_32_algorithms_params.md` lists MCTS (Progressive Widening) under Online Tree & Belief Planning and `rl_mc_lin` as Linear Monte Carlo Control. |
| K = 6 clusters; 4 or 5 principal components | **partial** | `pca:experiments/map_pca_138/kmeans_clusters.json`: `chosen_k` 6. Cumulative variance: 4 PCs 88.84%, 5 PCs 92.58%. The number of PCs fed to k-means isn't recorded. K = 6 isn't the best silhouette (0.296; k = 3 gives 0.369). Cluster sizes 45, 35, 24, 17, 15, 2. |
| "AoE II does save replay files" | **not checkable here** | A fact about the game, with no file in this repo. Check it against the game itself. |
| Horizon "up to two hours" | **confirmed for the 2-hour experiments** | The factorial, tournament 32 and FFA files report 2-hour (`w2h`) completion. The 24-algorithm tournament trained with 1-hour games. |

---

## 3. Numbers the handoff review found no source for

| Draft claim | Verdict | Committed value and what it measures |
|---|---|---|
| FFA median Wonder time 50 min; best-of-8 solo order statistic 46 min | **unsourced** | `FFA8_REAL_32ALGOS_SUMMARY.json` has 297 Wonder-decided matches of 322 valid, and only per-algorithm medians (CMA-ES 41.34, CEM 45.89 min). The pooled 49.74 and 46.52 min appear only in an issue #136 comment. |
| Random prior policy: 4.9% (1 h), 91.6% (2 h), 92.3% (3 h), 93.0% (6 h); median 1 h 17 min | **unsourced and contradicted** | No committed run has a 3-hour or 6-hour horizon. The 91.64% in `wip:…/FACTORIAL_ANOVA_FULL.json` (`overall_w2h_pct`) is 24 *trained* algorithms × 30 maps × 10 civs, not random draws. Committed random draws: 18.3% at 2 h (U1 Part B, 50 draws) and 0% at 1 h (U1 Part A). |
| 3× more maps 73.3% vs 3× more rollouts 72.2% | **partial** | `abl:experiments/upgraded_ablations_10civ/arms/arm1_map_diversity_SUMMARY.json`: `6_maps_x2` 0.7333, `2_maps_x6` 0.7222. Both arms use 12 games, so "3× more" means 6 maps × 2 vs 2 maps × 6 on an equal budget. |
| RL 74.2% → 87.5%, policy search 43.3% → 35.0% | **partial, from a different experiment** | These come from the 2-hour arm (`wip:experiments/transfer_elo_2h/arm1_2h_map_diversity.png`, read off per-algorithm bars; its JSON gives only the means 0.6389 and 0.7000). The draft pairs them with the 10-civ arm's headline. In the 10-civ arm's own report, policy search is 43.3 → 43.3 and RL 86.7 → 88.3. |
| Tripling initial vectors 71.7% vs 68.9% | **confirmed, wording off** | `abl:…/arm2_multistart_SUMMARY.json`: `multistart_3x4` 0.7167, `single_1x12` 0.6889. The control is one start with 12 games, not "tripled rollouts". |
| Curriculum lowered completion "by 0.56%" | **partial** | `abl:…/arm4_curriculum_SUMMARY.json`: easy-to-hard 0.6389 vs flat 0.6444, a drop of 0.56 **percentage points** (about 1 game in 180). The split has difficulty ranks 0–5 over 12 tasks, not four stages. Hard-to-easy: 0.6278. |
| 1-hour tournament round 1 SDs: SPSA 3.6, hill climbing (Thompson) 3.8, Hooke–Jeeves 4.2 min | **confirmed** | Population SD over the 8 held-out evaluation maps, one game each, from `t24:experiments/tournament_24_seed0/TOURNAMENT_24_FULL_METRICS.md` §2: 3.55, 3.80, 4.16 min (sample SD 3.80, 4.06, 4.45). Not SD across training rollouts. |
| 1-hour tournament: "TRPO and PPO won more often than CEM on land maps (up to 5 minutes faster)" | **wrong** | Same table. Land maps: arena, TRPO 42.3 vs CEM 46.1 min; valley, 53.0 vs 44.5; sacred_springs, 76.6 vs 49.6. RL was faster on 1 of 3 land maps and 2 of 8 maps overall; the largest margin, 6.0 min, was on a water map (glacis). TRPO, REINFORCE, PPO, natural PG and AC-GAE have identical round-1 per-map times. |
| Best-of-N CI table, N = 1–10 | **partial** | `wip:…/overnight_variance_reduction/STAGE2_UNIFORM_50X16_SUMMARY.json` has `best_of_n_curve` only at N = 1, 2, 3, 5, 10, 20, 50 (N = 1: mean 106.6 min, 95% CI 72.1–120.0; N = 10: 82.3, CI 68.3–100.1). 50 random vectors × 16 maps = 800 games; 120 min is the 2-hour cap. No generating script is committed. |
| "138 map types" | **partial** | `pca:…/pca_summary.json`: `n_maps` 138. They are 138 maps (the `#0` layout of each map script), not types. The editor cache holds 143 map names. |
| Wilcoxon p = 0.8438, transfer correlations, 1v1 r = −0.677 | not rechecked here | Covered by the handoff review §4.3; the plotting scripts aren't committed. |

---

## 4. Why `ctr_monsoon#0` and `land_madness#0` were dropped

**Finding: both are broken map imports, not slow maps.** The user's rule against dropping slow maps doesn't apply to them. The right fix is to re-import and rerun them, not to drop them.

Evidence:
- **No trees.** In the committed map cache (`results_v11/scenario_cache/named_map_cache_real.json.gz`, identical on `main`, `wip` and `fac`), `land_madness#0` has **0** wood tiles and `ctr_monsoon#0` has **2**. Every other map in the 30-map factorial has at least 549 (glacis#0) and most have over 1,000. `ctr_monsoon#0` also has no Town Center and 7 starting villagers. A Wonder costs 1,000 wood, so these games can't finish except through the market.
- **The cache predates the forest-import fix.** The cache was committed on 2026-11-27 (`f7b7a7e`). The fix that imports bamboo forest painted as terrain (`48e8882`, 2026-11-28, `tools/import_scenarios.py`) came a day later. The cloud runner reads this cache (`run_cloud_32.py`, `MAP_CACHE_GZ`). The fix handles terrain 18 (bamboo) only. Whether these two maps use bamboo or another painted forest terrain needs the original scenario files to check.
- **No game finished, at any speed.** In the committed cloud factorial rows (`fac:experiments/full_32_cloud/results/factorial_32_games.jsonl`, 27 algorithms × 10 civs), each map has 0 Wonders in 270 games, and no game failed. On `ctr_monsoon#0`, 177 of 270 games ended in the Dark Age (median 14 villagers). On `land_madness#0`, 243 of 270 did (median 9 villagers). A slow map would show Wonders late in the 2 hours; these show economies that never start.
- The exclusion is recorded only as a list (`FACTORIAL_32_ANOVA_28CLEAN.json`, `excluded_defective_maps`), committed in `34f5d25` (2026-12-03). The reason ("only 3–4 trees", "broken import", 0/320 completions) appears only in an issue #136 comment of 2026-12-04.

Both maps also appear in the seed-0 split that the tournaments used (`t24:experiments/tournament_24_seed0/disjoint_seed0_split.json`). `land_madness#0` is a round-1 training task there, so round-1 training included a game no algorithm could finish.

What a rerun would take:
1. Re-import the two maps from the user's own scenario files with the current `tools/import_scenarios.py`, and check that the trees appear. If they're painted with a forest terrain other than bamboo, the importer needs that terrain added first, with a test.
2. Play the 2 maps × 10 civs × 32 algorithms = 640 games with the same trained policies and the 2-hour horizon. At the rate quoted for the 9,600-game factorial (about 10–12 hours on 8 cores, issue #136, pointer only), that is roughly 40–50 minutes on 8 cores, more if these games run to the full 2 hours.
3. It needs the trained policies for all 32 algorithms and the runner scripts (`tournament_24_algos.py`, `common_upgraded.py`), which aren't committed. Only the 9 policy-search vectors are (`fac:…/results/*.vec`).
4. Then refit the ANOVA on all 30 maps.

No game was rerun for this file.

### Related: duplicated layouts in the same cache

The same cache has 647 entries but only 545 distinct layouts. 33 seed-1 maps (for example `dingos#1`, `dunesprings#1`, `enclosed#1`, `eruption#1`) share one identical layout with 60 wood tiles, and 32 seed-2 maps share another with 63. The tournament-32 and 60-map runs use only `#0` layouts, so they are unaffected, but any experiment that uses seeds 1 or 2 from this cache is. This belongs with the map-import work (gap 6).

---

## 5. What couldn't be checked

- Which macro catalog, `mechanics.json` and map cache the `/home/w` workstation used for the redesigned suite. No result file records them.
- `aoe2_revised` isn't on GitHub, so its history (when the catalog went from 67 to 59) can't be read here.
- The tournament runner and its Python CEM (`tournament_24_algos.py`, `common_upgraded.py`) aren't committed.
- The raw FFA match logs, so the pooled 50-minute median and per-algorithm FFA trades can't be recomputed.
- Whether AoE II saves replays, and the real game's market start prices. The committed `mechanics.json` cites a pasted wiki page, not a game data dump.

## 6. Changes in this branch

- This file.
- Two stale comments that described the current code as having 67 actions: `src/main.cpp` (the `ac` command) and the `analysis/rl_suite.py` docstring. They now say the catalog is 59 since 2026-11-28 and was 67 before. The older report generators (`analysis/build_report_v5.py`, `build_report_v11.py`) and `results_v11/answers_sections.html` are left as they are, because they describe runs that did use 67.
- No experiment code, result file or scenario file was changed.
