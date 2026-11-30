# Master Session Handoff & Complete Context Summary (2026-11-30)

This issue and branch (`wip/transfer-1v1-duel-and-handoff`) archive **all unsubmitted analyses, diagnostic Q&A, uncommitted C++ 1v1/`duel` source changes, completed Track U4 data, and exact resumption instructions** so any future agent or session can pick up seamlessly with zero lost context.

---

## Part 1 — Inventory of Published GitHub Issues & Branches (Already Complete)

| Milestone / Topic | GitHub Issue | Results Branch | Status |
| :--- | :---: | :--- | :--- |
| **138-Playable-Map PCA, $k$-Means Clustering ($k=6$), & Disjoint Seed-0 Split** | **#123** | `results/map-pca-138` | Complete & published |
| **Section 4 Value Models & 11-Method Predictor Comparison** | **#124** | `results/section4-value-models` | Panel A upgraded (Track U1); **Track U4 480-game data now DONE — ready to regenerate Panels B & C!** |
| **Seed 0 24-Algorithm Successive-Halving Tournament (`ps_cem` Champion)** | **#125** | `results/tournament-24-seed0` | Complete & published (incl. training curves fix `bab3c24`, redesigned action plot `ef2169a`, state/param tables, Top-6 deep dive, Top-8 AoE2 DE `.per` scripts, & 3 PyGame MP4/GIF clips) |
| **Solo $\leftrightarrow$ 1v1 Transfer-of-Learning & Cross-Algorithm Elo Proposal + Planning Log** | **#126** | `wip/transfer-1v1-duel-and-handoff` | **Currently RUNNING (`task-1101`)** on 14 cores (Stage 1 Pilot at 120/162 Seed-2 eval -> Stage 2 -> Stage 3) |
| **Upgraded Full-Rigor Methodology Suite (Tracks U1, U2, & All 6 Arms of Track U3)** | **#135** | `results/upgraded-ablations-10civ` | Complete & published (`55f0ccd`, all 6 arms + 2 publication figures + full tables) |
| **Unified Kochenderfer + Codex Top-12 Method Ranking** | **#23** | — | Cross-posted (`#issuecomment-7269421938`) |
| **Codex Pull Requests Reviewed & Merged** | #118–#122, #127, #129 | `main` | Merged cleanly onto `origin/main` (legacy conflicting #69/#78 reviewed; Draft #128 awaiting Codex pilot) |

---

## Part 2 — All Diagnostic Q&A Analyses Not Previously Posted to GitHub

### A. Exact Reconciliation of the Solo $\leftrightarrow$ 1v1 Transfer-of-Learning & Elo Design (`transfer_elo_runner.py`)
- **Two distinct held-out Seed 2 evaluation phases** run after training all trainable algorithms twice on Seeds 0 and 1 (2-hour horizon `TRAIN_HORIZON = 7200`, `EVAL_HORIZON = 7200`):
  1. **Phase A — Full 2×2 Held-Out Transfer Matrix (no elimination):** Every trained policy (`24 algo__solo` + `24 algo__1v1` + `5` un-shifted baseline online planners + `init_mini_winner` before-training control = `54` agents) is evaluated on Seed 2 in **solo rollouts** (`solo_to_solo` control & `1v1_to_solo` transfer) AND in **side-swapped 1v1 matches** (`solo_to_1v1` transfer & `1v1_to_1v1` control) against a distinct held-out opponent (Round 4 Cross-Entropy Method champion from Issue #125).
  2. **Phase B — Cross-Algorithm 1v1 Single-Elimination Elo Tournament (simultaneous decisions):** Runs in **1v1 mode only** (because Elo requires pairwise win/draw/loss outcomes), with **ALL 48 trained entrants (`24 algo__solo` + `24 algo__1v1`) competing together in the same bracket** (2 side-swapped games per pairing updating carried Elo at $K = 32$). This puts solo-trained and 1v1-trained algorithms on one shared Elo scale so we can correlate `algo__solo` and `algo__1v1` 1v1 Elo rankings against Issue #125's solo rankings AND directly measure whether 1v1 training beats solo training head-to-head. Meanwhile, `1v1 -> solo` transfer is ranked directly by solo completion rate and median Wonder time in Phase A.
- **Three queued stages:**
  - **Stage 1 (`stage1_pilot`):** 1 pair (`mediterranean#0`, Celts), 1 Elo bracket (`47` side-swapped pairings = `94` games).
  - **Stage 2 (`stage2_joint_6pairs`):** Joint 6-pair stratified batch across all 6 $k$-means clusters (`meadow#0` Goths, `city_of_lakes#0` Generic, `mangrove_jungle#0` Celts, `golden_swamp#0` Celts, `sacred_springs#0` Goths, `ctr_monsoon#0` Aztecs; excluding Codex's 16 previously listed seed-2 layouts + 5 `br_*` + 18 Seed-0 holdout maps), with **`3` carried-Elo brackets** (`--stage2-rounds 3`, rotating map order = `141` pairings / `282` games).
  - **Stage 3 (`stage3_independent_6pairs`):** Independent per-pair specialists across those same 6 pairs, carrying Elo across all **`6` brackets** (`282` pairings / `564` games), directly comparing multi-map generalists (Stage 2) vs. single-map specialists (Stage 3).

### B. Why Simultaneous Perturbation Stochastic Approximation (`ps_spsa`) Showed Lower Wonder-Time Variance
1. **Small parameter displacement (implicit trust region around `init_vector`):** In Round 1 (8/8 maps completed), `ps_spsa` had the lowest standard deviation of all 24 algorithms (`3.55 min`, median `56.6 min`) because its normalized Euclidean parameter shift from the safe starting vector was only **`L2 = 0.48`** (`0/119` parameters shifted $> 0.15$; `0.94–1.20` in Rounds 2–5). By contrast, Champion Cross-Entropy Method (`ps_cem`) moved **`L2 = 3.12–4.02`** (`24–43` parameters shifted $> 0.15$), slashing median Wonder time by ~8–10 minutes (`46.8 min`) while exposing 1–2 extreme outlier maps—though `ps_cem`'s Round 1 **Interquartile Range (`2.44 min`) was actually tighter than `ps_spsa` (`3.48 min`)**.
2. **Smooth continuous script vs. discrete macro-action overrides (3–4× family variance gap):** Round 1 Wonder-time standard deviations: Direct Policy Search (`3.55–6.12 min`) vs. Online Planners (`13.72 min`) vs. Policy-Gradient RL (`14.15 min`) vs. Tabular Q-Learning (`18.39 min`) vs. Linear Q-Learning / Replay Q (`23.20–23.89 min`). Discrete overrides rocket to `36–42 min` on rich land maps (`glacis`, `budapest`) but cascade to `75–93+ min` when an ill-timed override fires on sparse/hybrid layouts.
3. **Age of Empires II economy trade-off:** `ps_spsa` retained a conservative Market safety net (`sell_food_for_age_gold = 1`, `market_gold_floor = 1`, `feudal_villager_count = 23`), cushioning bad gold/stone layouts at the cost of Market fees and slower Imperial booms. `ps_cem` ran a greedier 32-villager boom (`sell_food_for_age_gold = 0`, `boar_extra_hunters = 9`).
4. **Right-censoring (survivorship bias) in Round 4:** `ps_cem` finished `8/8` maps (including a `116.7 min` grind on the hardest map, giving `std = 24.15 min`), whereas `ps_spsa` failed that 8th map (`7/8`), censoring the hardest outlier out of its completed-map standard deviation (`4.63 min`).

### C. Why Khmer and Huns Looked Most Consistent While Aztecs and Franks Looked Least Consistent
1. **Primary cause in the Tournament boxplot (sample-size & map-assignment confound):** Because Rounds 1–5 each evaluated 8 maps cycling through the first 8 civilizations, **Khmer (`n = 5`) and Huns (`n = 5`) never appeared in Rounds 1–5**—all 5 games for each came from **one single Global Validation map** (`team_glaciers` for Khmer, `megarandom` for Huns) played solely by Champion `ps_cem` checkpoints! Meanwhile, **Aztecs (`n = 52`, IQR `33.41 min`)** and **Franks (`n = 53`, IQR `20.80 min`)** played across all 24 algorithms and drew the two hardest Round 1 maps (`graupel`: `57.7–111.8 min` for Aztecs; `sacred_springs`: `49.6–117.2 min` for Franks) alongside easy `44–49 min` land maps. Within mild maps, Aztecs were actually very tight (`std = 1.05–2.87 min`).
2. **Direct proof from Track U4 (`n = 48` per civ across all 24 algorithms, 2 maps each):** Once Khmer (`nomad`, `frigid_lake`) and Huns (`canals`, `cenotes`) played across all 24 algorithms on tough maps, their spreads opened right up (`Khmer std = 13.72 min`, `Huns std = 9.06 min`), wider than Franks (`6.76 min` on `qs_black_forest`, `wade`).
3. **Real causal civilization reliability bonus (`src/model.hpp`):** Even after removing the confound, **Khmer** (`no_age_buildings = true`, `farm_drop_in_place = true`) and **Huns** (`no_houses = true`, `nomad_scout = true`) genuinely eliminate discrete script deadlocks (Age-up building stalls, Mill/Farm drop-off failures, and population-cap housing blocks)—both hit **96% completion (`46/48`)** in Track U4 even on `nomad` and `canals`, and Khmer reached Castle Age **3× more often** (`25.0%` vs. `8.3%`) in controlled Track U1 Part A. Aztecs (`+3 carry`, `+50 gold`) and Franks (faster berries, free Mill upgrades) accelerate smooth economies without deadlock immunity.

### D. Why Least-Squares Policy Iteration (`rl_lspi`), SPSA (`ps_spsa`), and Linear Monte Carlo (`rl_mc_lin`) Showed High Hyperparameter Sensitivity
- **`rl_lspi` (spread `0.714`: `0.653` vs. `1.367`, 3 trials):** Sparse/milestone rewards (`cpp = 1.367`, `fitness = 1.296`) worked cleanly (`noop` ~100/game), whereas dense step shaping (`combined = 0.653`) caused its global linear least-squares inversion ($A w = b$) to extrapolate constant positive gold-gathering slope without diminishing returns—spamming `priority_gold` (`208.4`/game) and `mining_camp` (`45.1`/game). Control proof: nonlinear **Fitted Q-Iteration with Extra-Trees (`rl_fqi_trees`)** swept the exact same 3 rewards with spread only **`0.030`**.
- **`ps_spsa` (spread `0.412`: `0.728` vs. `1.140`, 4 trials):** Small perturbation radius (`c0 = 0.07, lr0 = 0.05 -> 0.728`) failed to cross integer/binary build-order thresholds and amplified $1/c_k^2$ finite-difference noise; doubling to `c0 = 0.14, lr0 = 0.12` cut noise variance 4× and reached `1.140`.
- **`rl_mc_lin` (spread `0.233`: `0.499` vs. `0.732`, 2 trials):** Raising exploration from `eps = 0.05` (`cpp`) to `eps = 0.08` (`combined`) injected destructive random actions into high-variance 45-minute unbootstrapped full-episode returns ($G_t$), crediting **`delete_building` (`27.2`/game)** via linear cross-state generalization.
- **Budget caveat:** Under Round 1's equal CPU-second cap (`~2,350 CPU-s`), `ps_cem`, `ps_genetic`, `ps_hooke_jeeves`, and all 6 Online Planners fit only `n_trials = 1`, so their `0.00` spread reflects 1 configuration tested rather than zero grid sensitivity.

### E. Top-6 vs. Bottom-6 RL Action Split: Policies vs. Algorithmic Properties (`src/rl_train.cpp`)
- **Top 5 Advancing RL (`rl_trpo`, `rl_reinforce`, `rl_ppo`, `rl_natural_pg`, `rl_ac_gae`):** All 5 softmax policy-gradient methods initialize with an explicit additive logit bonus **`prior_bonus_init = +2.0`** (`rl_train.cpp:653, 2049`) on the hand-crafted checklist's `prior` action—protecting them under 16 episodes so all 5 executed the safe prior (`noop: 164.0`, `farm: 7.1`, `eco_tech: 2.0`, `loom: 1.0`, `56.2 min` median).
- **6th Advancing RL / 3rd Overall (`rl_q_tab`):** Had **no** `+2.0` bonus (`prior_bonus_init = 0.0`) yet succeeded via **local state isolation** + safe prior fallback on unvisited states.
- **Bottom 6 Eliminated RL (`rl_lspi`, `rl_mc_lin`, `rl_fqi_trees`, `rl_replay_q`, `rl_q_lin`, `rl_sarsa_lin`):** All 6 were **global function-approximation value methods (`argmax_a Q_hat(s,a)`)**; tiny spurious weights on always-legal overrides (`priority_food`, `priority_boar`, `priority_fish`, `market_sell_wood_1000`) generalized globally across all states and overrode `noop`, causing severe villager walking thrash.

### F. Exact State/Action Space Sizes & How Tabular Q-Learning Handled Them
- **Raw simulator:** Effectively infinite continuous hybrid space (`120 × 120` grid + ~100+ units + ~40+ buildings + queues/timers).
- **Macro-MDP (`v1`):** **`27` continuous/binary observation features** (`phi`) × **`59` discrete macro-actions** (temporally extended options with per-step legality mask). Policy Search uses **`119` continuous/integer/binary policy parameters**.
- **Tabular Q-Learning (`rl_q_tab`, `rl_train.cpp:208-209, 271-283, 591-600`):**
  - Compresses `phi` into **`S = 672` coarse economic buckets** (`4 Ages × 7 Villager bins × 2 Can-afford-next-Age × 6 Elapsed-time bins × 2 Idle-villager flag`), yielding **`672 × 59 = 39,648`** table entries.
  - **Extreme sparsity in saved checkpoints:** Only **`23–63 / 672` states (`3.4%–9.4%`)** and **`60–132 / 39,648` entries (`0.15%–0.33%`)** were ever non-zero (concentrated along the reachable Imperial/Castle corridor, e.g., states `658`, `659`, `491`).
  - **Prior fallback (`choose_scored_action`):** Initializes `Q = 0.0` everywhere and falls back to the hand-crafted checklist `prior` on unvisited/tied states (`1e-12` tolerance), combining zero-risk fallback on 91%–96% of states with strictly localized value updates on the ~25–60 visited late-game states.

---

## Part 3 — Active & Completed Experiments Ready for the Next Agent

### 1. Track U4 (COMPLETED — Ready to Plot & Post to Issue #124!)
- **Status:** **100% COMPLETE (`480/480` games in `5,080.9 s`; `1h = 60.6%`, `2h = 81.2%`)**
- **Data archived on this branch:** `experiments/track_u4_panels_bc/u4_panels_bc_480games.jsonl` and `u4_panels_bc_SUMMARY.json` (also locally at `/home/w/academics/CGOE/AA228/final project/experiment visuals/wonder-v3/mini-script-priors/followup/equal_budget_arms/upgraded_ablations/`).
- **Next action for picking-up agent (~5 min):** Regenerate `predictor_families_comparison.png` so **Panels B and C** use `u4_panels_bc_480games.jsonl` (all 24 algorithms × 20 random `(map, civ)` pairs, 14 economy/milestone features at 1h snapshot predicting 2h outcome — keeping Panel A from Track U1's 50 multi-civ draws; **NO Robson–Whitlock imputation and NO Harrell's C-index!**), push to branch `results/section4-value-models`, and post an update comment on **Issue #124**.

### 2. Staged 2-Hour Solo $\leftrightarrow$ 1v1 Transfer-of-Learning & Elo Suite (RUNNING NOW!)
- **Status as of 2026-11-30 01:21 PST:** **Running cleanly on 14 CPU cores** (`transfer_elo_runner.py --stage all --stage2-rounds 3`).
  - **Stage 1 (`stage1_pilot`):** All 38 training runs complete (zero errors); Seed-2 transfer evaluation at `120/162` games; Stage 1 Elo bracket next, then **Stage 2 (`stage2_joint_6pairs`, 3 carried-Elo brackets)**, then **Stage 3 (`stage3_independent_6pairs`, 6 carried-Elo brackets)**.
- **Local workspace & resumability:**
  - Script & frozen pairs: `/home/w/academics/CGOE/AA228/final project/experiment visuals/wonder-v3/mini-script-priors/followup/equal_budget_arms/transfer_elo/` (backed up in `experiments/transfer_elo_2h/` on this branch).
  - C++ Release binary used: `/home/w/aoe2-wonder-race-clone/build-transfer/aoe2sim` (source edits backed up on this branch; passed all 7 `verify_transfer_duel.py` checks).
  - **Fully checkpointed & resumable:** Every training run (`training_results.jsonl`), every Seed-2 transfer game (`seed2_transfer_eval.jsonl`), and every Elo match (`elo_matches*.jsonl`) appends incrementally—if interrupted, simply re-run the exact same command (`python3 .../transfer_elo_runner.py --stage all --stage2-rounds 3`) to resume without losing completed games.
- **Next action when Transfer-of-Learning completes:**
  1. Synthesize Stage 1, Stage 2 (generalists, 3 carried-Elo brackets), and Stage 3 (specialists, 6 carried-Elo brackets): 2×2 transfer matrix (`solo_to_solo`, `solo_to_1v1`, `1v1_to_solo`, `1v1_to_1v1`), paired win/draw/loss scores, carried Elo rankings for `algo__solo` and `algo__1v1`, and Spearman rank correlation vs. Issue #125 solo rankings.
  2. **Audit 1v1 vs. solo replays for competitive / anti-cooperative behavior** (resource stealing, contested neutral gold/stone/wood/deer/boar/fish, Market price swings, and physical build-site blocking; note that `stone_wall` is currently defensive-only near own TC).
  3. Generate publication figures & copyable Markdown tables, push to a clean results branch, and post to **Issue #126** (or open a dedicated final Transfer-of-Learning results issue).

### 3. Optional Follow-Up Experiments Already Scoped (Ranked Fastest First)
1. **3-Way Map × Civilization × Algorithm ANOVA (~20–25 min on 14 cores):** Top-6 finalists × all 10 civs × exact same 6 cluster-representative maps = 360 games (cleanly resolves the Tournament civ-map confound).
2. **8-Way Free-For-All (FFA) Tiny-Map Pilot (~60–80 lines C++):** Widen `gathering_stats[3]` and `first_wood_delivery[3]` in `src/sim.hpp` to `std::vector`, use procedural `80×80` / `96×96` maps (`gen`) with 8 radial starts, and add an `ffa8` runner sampling 8 algorithms per match.
3. **Top New Candidate Algorithms from Kochenderfer + Codex (#23):** #1 **CMA-ES** (§10.6–10.7), #2 **Learned Completion-Probability Rollout Cutoff** (§§8.1, 9.2), #3 **Iterated Best Response / Fictitious Play** (§§24.6–24.7), #4 **DAgger** (§§18.1–18.2), #5 **QMDP with Particle Beliefs** (§§19.6, 21.1).

---

## Part 4 — Standing Conventions for Any Picking-Up Agent
- **Communication:** Never use cryptic abbreviations or terse shorthand; define internal identifiers in plain English on first mention; clearly separate baseline controls from experimental conditions.
- **Terminology:** Follow Kochenderfer, Wheeler & Wray (*Algorithms for Decision Making*), reserving "population" strictly for in-game AoE II units/housing (use "samples per iteration $m$" / "elite samples $m_{\text{elite}}$" for Cross-Entropy Method; "options / temporally extended actions" for macro-actions). Never call a heuristic prior an "upper bound" on $V^*$.
- **Metrics:** Never use Robson–Whitlock imputation or Harrell's C-index.
- **Private repo images on GitHub:** Always embed with `https://github.com/hazelwuhz/aoe2-wonder-race/blob/<branch>/<path>?raw=true`.
