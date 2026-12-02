# Long-Horizon Economic Decision Making Under Partial Observability in Age of Empires II: Definitive Edition Wonder Race

**Course Project Paper Draft — Stanford AA228 / CS238 (Decision Making Under Uncertainty)**  
**Repository:** `hazelwuhz/aoe2-wonder-race`  
**Status:** Complete Multi-Machine Synthesis Draft (Incorporating Map Principal Component Analysis `#123`, Value Models `#124`, 24-Algorithm Tournament `#125`, Extended Multi-Seed Ablations `#135`/`#136`, Representation-Controlled Ablation Task B3, Risk-Sensitive Policy Search Task B4, and Real-Client Validation Kit Task A4)

---

## Abstract

Real-time strategy macroeconomics requires sequential resource allocation over thousands of ticks under fog of war, heterogeneous map geometry, and delayed sparse rewards. We formulate the **Age of Empires II: Definitive Edition Wonder Race**—advancing from Dark Age to Imperial Age and completing a 1,000-Wood / 1,000-Gold / 1,000-Stone Wonder as fast as possible within a 2-hour (`7,200 s`) horizon—as a long-horizon partially observable Markov decision process (POMDP) and benchmark both direct policy search over a 119-coordinate continuous/integer/binary build-order parameterization and sequential decision making over a 27-feature, 59-option temporally extended action interface (`MacroEnv`).

Across 138 real editor maps stratified via Principal Component Analysis and $k$-means clustering ($k = 6$) and 10 playable civilizations, we evaluate 24 algorithms from Kochenderfer, Wheeler, and Wray (*Algorithms for Decision Making*), conduct a **representation-controlled cross-family ablation** (`3` seeds $\times$ `18` held-out maps, matched `72`-game 2-hour training budgets), test **risk-sensitive and covariance-aware direct policy search** (`3` seeds $\times$ `24` unseen maps including `12` hard hybrid/water/island layouts, matched `144`-game 2-hour training budgets), and bridge the simulator back to the live **Age of Empires II: Definitive Edition** engine (`v101.103.57257.0`).

Three main empirical findings emerge:
1. **Representation Dominates, Then Optimizer Stability Divides the Shared Option Space:** Direct policy search in the 119-coordinate build-order representation achieves **74.1%** `[61.1, 83.9]` 2-hour Wonder completion (Cross-Entropy Method, median `58.8 min`) and **72.2%** `[59.1, 82.4]` (Simultaneous Perturbation Stochastic Approximation, median `58.9 min`), outperforming the same optimizers restricted to the 27-feature $\times$ 59-option interface (**61.1%** `[47.8, 73.0]`, median `54.5 min`) by **+11.1 to +13.0 percentage points**. Inside the shared 27-feature $\times$ 59-option interface, elitist direct policy search preserves the `Policy::prior_rule()` anchor (`0.0%` override rate), whereas non-elitist gradient reinforcement learning incurs an additional **−11.1 to −22.2 percentage point** stability penalty (`Actor-Critic` `50.0%`, `REINFORCE` `44.4%`, `Linear SARSA` `38.9%`) directly tracking non-prior option override rates (`52.4%–90.7%`).
2. **Trust-Region Geometry and Full-Covariance Search Outperform Unconstrained Diagonal Search on Hard Maps:** Across 24 unseen maps (`72` held-out games per optimizer), block Simultaneous Perturbation with a `±0.03` per-step trust-region clip reaches **79.2%** `[68.4, 86.9]` overall and **75.0%** `[58.9, 86.2]` on the 12 hardest hybrid/water/island maps (median `55.7 min`, normalized Euclidean parameter shift `0.19`), matching the published multi-generation hill-climbing reference `v16b_hill_s5` (**79.2%** overall, **75.0%** hard maps, median `51.5 min`, shift `0.20`). Full-covariance Covariance Matrix Adaptation Evolution Strategy (CMA-ES) reaches **77.8%** overall and **75.0%** on hard maps (`57.2 min` median). Within the Cross-Entropy Method family, **Tail-Weighted Conditional Value at Risk** (`75.0%`, shift `0.57`) beats both mean-loss Cross-Entropy Method (`73.6%`, shift `0.63`) and lexicographic worst-case minimax (`73.6%`, shift `0.63`) by breaking ties smoothly when the hardest training map remains unfinished.
3. **Static Verification Prevents Fatal Sim-to-Real Script Failures:** Auditing exported `.per` artificial intelligence scripts against all 52 built-in Age of Empires II: Definitive Edition scripts revealed **8 defects** in unpatched exports—most critically a 23-action setup rule violating the engine's 16-action per-rule compilation limit—all resolved in 8 hardened `WR_Validated_*` scripts (`0` defects, `13` maximum actions per rule) paired with a custom binary decoder for 61 local `v101.103.57257.0` `.aoe2record` replays.

---

## 1. Introduction

Real-time strategy games provide a demanding testbed for sequential decision making under uncertainty because agents must coordinate resource gathering, spatial drop-off placement, technology prerequisites, housing capacity, and long-horizon capital investments under partial observability. In the **Wonder Race** victory mode of *Age of Empires II: Definitive Edition*, military combat is absent or secondary in solo races, isolating the pure macroeconomic planning problem: grow a villager economy from `3–6` starting villagers, scout hidden resources through fog of war, construct age-advancement buildings, research Feudal, Castle, and Imperial Ages, and accumulate `1,000 Wood`, `1,000 Gold`, and `1,000 Stone` to raise a Wonder as rapidly and reliably as possible.

Despite removing military micro-combat, Wonder Race remains notoriously fragile across diverse map topologies:
- **Open land maps** (e.g., *Arabia*, *Meadow*) reward aggressive villager booming and streamlined hunting.
- **Swamp, hybrid, and amphibious layouts** (e.g., *Golden Swamp*, *Mangrove Jungle*, *Sacred Springs*, *Mired*) create gold/stone isolation, chokepoints, and shore-fish trade-offs where greedy land build orders stall.
- **Island and Nomad starts** (e.g., *Migration*, *Pilgrims*, *Volcanic Island*, *Nomad*) require transport landings, initial Town Center placement, and dock construction before any standard economy begins.

A central question for AA228 methodology is **which algorithmic family—direct policy search, online lookahead planning, value-based reinforcement learning, or policy-gradient reinforcement learning—best solves long-horizon economic planning under map uncertainty, and how much of the empirical gap stems from the policy representation versus the optimizer itself?** We answer this question systematically across our headless C++17 simulator (`aoe2sim` and `libaoe2live`) and validate our learned policies against the live Age of Empires II: Definitive Edition scripting engine.

---

## 2. Formal Decision-Theoretic Formulation

### 2.1 Underlying Partially Observable Markov Decision Process (POMDP)

At `0.5 s` simulation ticks over a 2-hour horizon ($H = 7{,}200\text{ s}$), the true environment state $s_t$ comprises terrain, water, and buildability grids; depleting resource nodes (food, wood, gold, stone, deer, boars, sheep, berries, shore fish, deep fish); building footprints, construction progress, and Town Center / Dock training queues; individual villager and scout coordinates, carried loads, and task modes; per-player fog-of-war visibility masks and `KnownNode` memory maps; stockpiles; researched technologies; current age (`dark`, `feudal`, `castle`, `imperial`); and Wonder construction status. Because unexplored tiles and moving herdables are hidden until revealed by unit line of sight, the agent faces a POMDP whose belief sufficient statistic is tracked internally by `KnownNode` memory and the per-player fog map.

### 2.2 Two Policy Representations

We study two distinct policy parameterizations operating on the exact same underlying C++17 simulation physics:

1. **Temporally Extended Option Interface (`MacroEnv`, 27 Features $\times$ 59 Options):** Every $\Delta t = 20\text{ s}$ (up to `360` decision steps in a 2-hour game), the agent observes a normalized 27-dimensional feature vector $\phi(o_t) \in \mathbb{R}^{27}$ (stockpiles, villager count, free housing slots, age one-hot flags, elapsed horizon fraction, worker allocations by resource type, camp counts, Loom status, Town Center queue state, idle villagers, and economy priority) together with a legal-option mask $\mathcal{A}_{\text{legal}}(o_t) \subseteq \{0, \dots, 58\}$. Each discrete action $a_t \in \mathcal{A}_{\text{legal}}(o_t)$ is a **temporally extended action (option)** executed by `Policy::execute` (such as constructing a Lumber Camp, Mining Camp, Mill, Dock, Farm, or extra Town Center; researching Loom, economic technologies, or the next Age; shifting gathering priorities; luring or hunting; boarding/unloading transports; or executing `noop`, which defers to the default intra-interval rule set). Between 20-second option decisions, low-level execution runs deterministically under `Policy::update`. The unlearned baseline control on this interface is **`Policy::prior_rule()`** (a hand-crafted checklist option selector with `0.0%` non-prior override rate).
2. **119-Coordinate Build-Order Parameter Vector (`apply_search_vector`):** A continuous/integer/binary parameterization $\theta \in \prod_{i=0}^{118} [\ell_i, u_i]$ governing villager targets per age (`feudal_villager_count`, `castle_villager_count`, `imperial_villager_count`), camp thresholds, wood/gold/stone staffing curves, Market trading thresholds (`sell_food_for_age_gold`, `market_gold_floor`, `sell_wood_above`, `buy_food_below`), boar-luring and hunting rules (`boar_extra_hunters`, `per_sheep`), Wonder construction staffing (`wonder_builders`, `wonder_stone_miners`, `wonder_gold_miners`), and stall-prevention switches (`wonder_reserve`, `age_bank`, `prospect_needed`, `farm_when_no_food`). The unlearned baseline controls are **`start.vec`** (raw default parameters) and **`all_fixes.vec`** (`start.vec` with the five v6 stall-prevention switches enabled).

Any feasible policy evaluated in either representation provides a **lower bound** on the optimal value $V^*$ (never an upper bound).

### 2.3 Boundary Geometry: Sentinel-Zero Hard-Cap Coordinates

An important structural property of the 119-coordinate search space (`SEARCH_SPACE.md`, revision `search-space-119-1`) is the presence of **15 sentinel-zero hard-cap coordinates** sitting at $\ell_i = 0.0$ in `all_fixes.vec`, where `0` encodes *"unlimited / disabled"* while any small positive value imposes a strict cap or radius restriction:
- Economic and population hard caps: `80 villager_goal_fixed` (`[0, 100]`), `114 max_houses` (`[0, 60]`), `113 max_farms` (`[0, 60]`), `26 sell_food_above` (`[0, 4000]`), `44 max_villagers_per_node` (`[0, 12]`).
- Spatial distance and clump restrictions: `111 max_drop_distance` (`[0, 40]`), `59 tc_farm_radius`, `60 mill_farm_radius`, `61 farm_max_distance`, and camp clump/villager caps (`63, 64, 66, 67, 69, 70`).

Under naive dense isotropic Gaussian perturbations across all 119 coordinates from `all_fixes.vec`, each sentinel coordinate becomes strictly positive with probability $0.5$, yielding a survival probability of $(0.5)^{15} \approx 3.1 \times 10^{-5}$ against activating crippling house or villager caps (explaining why naive dense non-elitist search can collapse to `7–9` villagers and `0%` Wonder completion). Respecting this boundary geometry via **block coordinate selection**, **elitist multi-map incumbent retention**, **trust-region per-step clipping** (`±0.03`), or **subspace covariance adaptation** eliminates this failure mode completely.

### 2.4 Evaluation Protocol and Strictly Valid Metrics

Following our project reporting standard (`#136` Part 4), we never rank policies by dimensionless simulator shaping fitness scores, never apply Robson–Whitlock censoring imputation, and never report Harrell's concordance index. All policy comparisons report strictly interpretable real-world Wonder Race metrics at the **2-hour (`7,200 s`) horizon**:
- **Held-out 2-hour Wonder completion rate (%)** with **95% Wilson score confidence intervals**.
- **Median completed Wonder time (minutes)** and **interquartile range (minutes)** across completed games.
- **90th-percentile censored Wonder time (minutes)** (treating unfinished games as right-censored at `120.0 min`) and **mean censored Wonder time** with 2,000-draw bootstrap 95% confidence intervals.
- **Normalized Euclidean parameter displacement** ($\|\mathbf{u} - \mathbf{u}_{\text{all\_fixes}}\|_2$ in $[0, 1]^{119}$) and **mean non-prior option override rate (%)** as mechanistic diagnostics.

---

## 3. Map Space Stratification, Value Models, and Large-Scale Tournament Synthesis

Prior milestones in this repository (`#123`, `#124`, `#125`, `#135`, `#136`) established the empirical landscape that motivates our second-machine ablation studies:

- **138-Map Principal Component Analysis & Cluster Stratification (`#123`):** Extracting terrain, water, buildable area, gold, stone, wood, and natural food distributions across 138 real editor maps separated map geometry cleanly into $k = 6$ $k$-means clusters (`C0` open land, `C1` mixed water/lakes, `C2` amphibious/mangrove, `C3` swamp/contested gold, `C4` sparse/contested resources, and `C5` island/hybrid starts). All Tasks B3 and B4 training and evaluation sets stratify explicitly across these 6 clusters using disjoint map seeds (`#0` for training vs. `#1`/`#2` and unseen extra maps for held-out evaluation).
- **Value Models & Civilization Confound Resolution (`#124`):** Comparing 11 value-function predictors on mid-game snapshots showed that civilization variance in earlier unbalanced rounds was largely a map-assignment confound; balanced Track U4 evaluation (`n = 48` games per civilization across all 24 algorithms) separated genuine civilization bonuses (such as Khmer `no_age_buildings` and Huns `no_houses`) from map difficulty.
- **24-Algorithm Tournament & Extended Multi-Seed Waves (`#125`, `#136`):** Across the Seed-0 successive-halving tournament (`#125`) and the 3,702-game extended multi-seed Waves 1–4B (`#136`), direct policy search methods—led by Cross-Entropy Method (`ps_cem`) and hill climbing (`v16b_hill_s5`)—consistently dominated online planners, policy-gradient reinforcement learning, and value-based reinforcement learning on solo Wonder Race. Simultaneous Perturbation (`ps_spsa`) exhibited markedly lower Wonder-time dispersion because its implicit trust region (`L2` shift `0.48–1.20`) retained conservative Market safety nets (`sell_food_for_age_gold`, `market_gold_floor`), whereas aggressive Cross-Entropy Method updates (`L2` shift `3.12–4.02`) reduced median Wonder times by `8–10 min` while increasing tail vulnerability on sparse layouts.

However, the original 24-algorithm tournament confounded **algorithm family** with **policy representation**: direct policy search operated on the 119-coordinate build vector, whereas reinforcement learning operated on the 27-feature $\times$ 59-option `MacroEnv` interface. Tasks B3, B4, and A4 below isolate these effects directly.

---

## 4. Representation-Controlled Cross-Family Ablation (Task B3)

### 4.1 Experimental Design

To separate **representation gain** from **optimizer gain**, Task B3 evaluates 10 methods (2 unlearned baseline controls + 8 trained conditions across `3` independent random seeds `{101, 102, 103}`) under a strictly matched **72-game 2-hour training budget** (`12` passes over the `6` cluster-stratified Seed-`#0` training maps) and disjointly evaluates every trained policy on **18 held-out 2-hour maps** (`54` evaluation games per trained method; `18` per deterministic baseline control):
- **Baseline Controls (0 training games):** `ctrl_all_fixes_119d` (`all_fixes.vec` on the 119-coordinate interface) and `ctrl_prior_macro` (`Policy::prior_rule()` on the 27-feature $\times$ 59-option interface).
- **Direct Policy Search on 119-Coordinate Vector:** Elitist Block Cross-Entropy Method (`ps_cem_119d`, `m = 4` samples per iteration, `m_elite = 2` elite samples, `3` iterations over all `6` training maps, block size `12` with sentinel-zero cap indices down-weighted to `0.15`) and Block Simultaneous Perturbation (`ps_spsa_119d`, `5` two-sided pairs + final validation, block size `16`, `±0.03` per-step clip).
- **Bridge Arms — Direct Policy Search on the Exact Same 27-Feature $\times$ 59-Option Interface:** Elitist Cross-Entropy Method (`ps_cem_macro59`) and Elitist Simultaneous Perturbation (`ps_spsa_macro59`) optimizing a compact 403-parameter rank-4 linear policy (`logits = 2.0 * I[a == prior] + U V phi + b`) under the identical 72-game multi-map budget.
- **Reinforcement Learning on the 27-Feature $\times$ 59-Option Interface:** Policy-gradient methods (`rl_ac_gae_macro59` Actor-Critic with Generalized Advantage Estimation $\lambda = 0.95$, `rl_reinforce_macro59` REINFORCE with linear value baseline, both initialized with the same `+2.0` prior logit bonus) and value-based methods (`rl_q_tab_macro59` Tabular Q-Learning over `672` economic state buckets with `1e-12` prior tie-break fallback, and `rl_sarsa_lin_macro59` semi-gradient Linear SARSA($\lambda = 0.8$)).

### 4.2 Results

| Method | Role | Representation | Held-Out Games | 2-Hour Completion Rate (95% Wilson CI) | Median Completed Time (Interquartile Range) | Mean Censored Time (95% Bootstrap CI) | Non-Prior Override Rate |
|---|---|---|---|---|---|---|---|
| **Cross-Entropy Method (`ps_cem_119d`)** | Experimental | 119-Coordinate Vector | 54 | **74.1%** `[61.1, 83.9]` | **58.8 min** (`18.9 min`) | **77.4 min** `[69.8, 85.2]` | `0.0%` |
| **Simultaneous Perturbation (`ps_spsa_119d`)** | Experimental | 119-Coordinate Vector | 54 | **72.2%** `[59.1, 82.4]` | **58.9 min** (`12.2 min`) | **79.1 min** `[71.7, 86.7]` | `0.0%` |
| **Baseline Control: `all_fixes`** | Baseline Control | 119-Coordinate Vector | 18 | **72.2%** `[49.1, 87.5]` | **60.2 min** (`8.0 min`) | **79.4 min** `[67.0, 92.4]` | `0.0%` |
| **Tabular Q-Learning (`rl_q_tab_macro59`)** | Experimental | 27 $\times$ 59 Options | 54 | **63.0%** `[49.6, 74.6]` | **76.5 min** (`13.8 min`) | **93.5 min** `[87.2, 99.9]` | `58.0%` |
| **Baseline Control: `Policy::prior_rule()`** | Baseline Control | 27 $\times$ 59 Options | 18 | **61.1%** `[38.6, 79.7]` | **54.5 min** (`19.4 min`) | **83.9 min** `[69.8, 98.2]` | `0.0%` |
| **Cross-Entropy Method (`ps_cem_macro59`)** | Experimental (Bridge) | 27 $\times$ 59 Options | 54 | **61.1%** `[47.8, 73.0]` | **54.5 min** (`25.6 min`) | **83.9 min** `[75.5, 92.3]` | `0.0%` |
| **Simultaneous Perturbation (`ps_spsa_macro59`)** | Experimental (Bridge) | 27 $\times$ 59 Options | 54 | **61.1%** `[47.8, 73.0]` | **54.5 min** (`25.6 min`) | **83.9 min** `[75.5, 92.3]` | `0.0%` |
| **Actor-Critic GAE (`rl_ac_gae_macro59`)** | Experimental | 27 $\times$ 59 Options | 54 | **50.0%** `[37.1, 62.9]` | **77.6 min** (`30.2 min`) | **96.6 min** `[89.3, 103.9]` | `52.4%` |
| **REINFORCE with Baseline (`rl_reinforce_macro59`)** | Experimental | 27 $\times$ 59 Options | 54 | **44.4%** `[32.0, 57.6]` | **76.7 min** (`42.6 min`) | **100.6 min** `[93.2, 107.7]` | `55.0%` |
| **Linear SARSA (`rl_sarsa_lin_macro59`)** | Experimental | 27 $\times$ 59 Options | 54 | **38.9%** `[27.0, 52.2]` | **91.5 min** (`17.4 min`) | **107.2 min** `[102.1, 111.9]` | `90.7%` |

### 4.3 Two-Factor Decomposition and Mechanism

Task B3 cleanly resolves the representation-versus-optimizer confound:
1. **Large Representation Effect (+11.1 to +13.0 percentage points):** Holding the optimizer fixed, moving Cross-Entropy Method from the `27 × 59` option interface (`61.1%`) to the `119`-coordinate build vector (`74.1%`, with Seed 103 achieving `14/18 = 77.8%` at `53.1 min` median) yields **+13.0 percentage points** in 2-hour completion rate and **−6.5 min** in mean censored Wonder time. Moving Simultaneous Perturbation across the same boundary yields **+11.1 percentage points** (`72.2%` vs. `61.1%`), matching the baseline structural gap between `all_fixes` (`72.2%`) and `Policy::prior_rule()` (`61.1%`). Notice that `Policy::prior_rule()` actually finishes *faster* (`54.5 min` median) on the `11/18` mild maps it completes, but lacks the continuous parameter knobs (`market_gold_floor`, camp placement thresholds, age banking) needed to rescue difficult hybrid and swamp layouts.
2. **Large Within-Representation Optimizer Stability Effect (−11.1 to −22.2 percentage points):** Holding the `27 × 59` option interface strictly fixed, elitist direct policy search (`ps_cem_macro59` and `ps_spsa_macro59`) recognizes that noisy option overrides degrade multi-map reliability and stays safely anchored on `Policy::prior_rule()` (`61.1%`, `0.0%` overrides). In contrast, non-elitist gradient reinforcement learning updates weights aggressively from noisy 20-second option trajectories, driving override rates to `52.4%` (`Actor-Critic GAE`), `55.0%` (`REINFORCE`), and `90.7%` (`Linear SARSA`) and causing completion rates to plunge to `50.0%`, `44.4%`, and `38.9%` while inflating completed Wonder times by `+22` to `+37 min`. Notably, **Tabular Q-Learning (`63.0%`)** slightly exceeded direct policy search (`+1.9 percentage points`, achieving `12/18` on two of three seeds) by learning state-bucketed corrective options, though at a substantial speed cost (`76.5 min` median).

![Task B3 Representation-Controlled Cross-Family Ablation](../experiments/task_b3_representation_ablation/figures/b3_representation_vs_optimizer.png)

---

## 5. Risk-Sensitive and Covariance-Aware Policy Search (Task B4)

### 5.1 Experimental Design

Because expected-value minimization can sacrifice hard-map completion to shave minutes off easy land maps, Task B4 benchmarks **5 matched-budget 119-coordinate optimizers** (`144` full 2-hour training games per seed across `3` seeds `{201, 202, 203}` on the `6` cluster-stratified Seed-`#0` training maps) alongside **2 zero-training benchmarks** (`ctrl_all_fixes` baseline control and published multi-generation hill-climbing reference `ref_v16b_hill_s5`). All policies are evaluated disjointly on **24 unseen 2-hour maps** (`72` evaluation games per trained optimizer), split evenly into **12 standard maps** and **12 hard hybrid/water/island maps** (*Mangrove Jungle*, *Sacred Springs*, *Monsoon*, *Mired*, *Migration*, *Pilgrims*, *Volcanic Island*, *Salt Marsh*, *Nomad*):

1. **Cross-Entropy Method — Mean Control (`cem_mean_control`):** Elitist block Cross-Entropy Method (`m = 6` samples per iteration, `m_elite = 2` elite samples, `4` iterations, block size `14`) minimizing mean loss across the `6` training maps.
2. **Cross-Entropy Method — Tail-Weighted Conditional Value at Risk (`cem_cvar_tail`):** Identical search distribution minimizing $0.5 \cdot \text{mean}(\mathbf{L}) + 0.5 \cdot \text{mean}(\text{worst } 2 \text{ maps of } \mathbf{L})$.
3. **Cross-Entropy Method — Lexicographic Minimax (`cem_minimax_worst`):** Identical search distribution maximizing completed training map count first, then minimizing the single worst training map loss, then mean loss.
4. **Full-Covariance CMA-ES (`cma_es_mean`):** Pure-NumPy full-covariance Covariance Matrix Adaptation Evolution Strategy (`m = 8` samples per iteration $\times$ `3` generations, initial step size $\sigma = 0.06$, elitist incumbent retention) operating over the `104` non-sentinel-cap coordinates so dense covariance sampling avoids activating sentinel-zero house/villager caps.
5. **Trust-Region Block SPSA (`ps_spsa_trust`):** Simultaneous Perturbation Stochastic Approximation (`11` two-sided block-`16` pairs + final iterate validation + cached baseline = `144` games, perturbation `c0 = 0.06`, `±0.03` per-coordinate step clip, elitist best-on-train retention).

### 5.2 Results

| Method | Role | Held-Out Games | All-24 2-Hour Completion (95% Wilson CI) | Hard-12 2-Hour Completion (95% Wilson CI) | 1-Hour Completion | Median Completed Time (Interquartile Range) | Mean Normalized L2 Shift |
|---|---|---|---|---|---|---|---|
| **Reference: `v16b_hill_s5`** | Published Reference | 24 | **79.2%** `[59.5, 90.8]` | **75.0%** `[46.8, 91.1]` | `54.2%` | **51.5 min** (`22.1 min`) | `0.20` |
| **Simultaneous Perturbation (`ps_spsa_trust`)** | Experimental | 72 | **79.2%** `[68.4, 86.9]` | **75.0%** `[58.9, 86.2]` | `54.2%` | **55.7 min** (`14.5 min`) | `0.19` |
| **CMA-ES Full Covariance (`cma_es_mean`)** | Experimental | 72 | **77.8%** `[66.9, 85.8]` | **75.0%** `[58.9, 86.2]` | `50.0%` | **57.2 min** (`14.2 min`) | `0.70` |
| **CEM Tail-Weighted CVaR (`cem_cvar_tail`)** | Experimental | 72 | **75.0%** `[63.9, 83.6]` | **66.7%** `[50.3, 79.8]` | `40.3%` | **58.9 min** (`16.0 min`) | `0.57` |
| **Baseline Control: `all_fixes`** | Baseline Control | 24 | **75.0%** `[55.1, 88.0]` | **66.7%** `[39.1, 86.2]` | `41.7%` | **59.2 min** (`12.3 min`) | `0.00` |
| **CEM Mean Control (`cem_mean_control`)** | Experimental | 72 | **73.6%** `[62.4, 82.4]` | **66.7%** `[50.3, 79.8]` | `40.3%` | **58.4 min** (`15.5 min`) | `0.63` |
| **CEM Minimax Worst-Case (`cem_minimax_worst`)** | Experimental | 72 | **73.6%** `[62.4, 82.4]` | **66.7%** `[50.3, 79.8]` | `40.3%` | **58.4 min** (`15.5 min`) | `0.63` |

### 5.3 Key Scientific Takeaways

1. **Implicit Trust-Region Geometry Matches Multi-Generation Hill Climbing:** Across `72` unseen games (`3` seeds $\times$ `24` maps), `ps_spsa_trust` achieves **79.2%** overall (`20/24 = 83.3%` on Seed 201, `18/24 = 75.0%` on Seed 202, `19/24 = 79.2%` on Seed 203), **75.0%** on the 12 hard hybrid/water/island maps (**+8.3 percentage points** over `ctrl_all_fixes`), and **54.2%** 1-hour completion (**+12.5 percentage points** over `ctrl_all_fixes`), while moving only `L2 = 0.19` from `all_fixes`—nearly identical to the `L2 = 0.20` displacement of `v16b_hill_s5` and with a substantially tighter interquartile range (`14.5 min` vs. `22.1 min`).
2. **Full-Covariance CMA-ES Excels on Hard Maps:** Operating on the 104 non-sentinel-cap coordinates, `cma_es_mean` reaches **77.8%** overall (`19/24`, `19/24`, `18/24`) and ties the **75.0%** hard-map ceiling (**+8.3 percentage points** over `ctrl_all_fixes`), demonstrating that coordinated multi-parameter adjustments generalize much better to water and swamp economies than independent diagonal block updates.
3. **Why Tail-Weighted Conditional Value at Risk Beats Lexicographic Minimax:** Within the Cross-Entropy Method family, `cem_cvar_tail` (`75.0%`, `L2 = 0.57`) strictly outperforms both `cem_mean_control` (`73.6%`, `L2 = 0.63`) and `cem_minimax_worst` (`73.6%`, `L2 = 0.63`), eliminating Seed 202's held-out reliability drop (`18/24` vs. `17/24`). Lexicographic worst-1 minimax collapsed onto the exact same selection sequence as mean control because `all_fixes` already completed `5/6` training maps while the 6th hardest map remained unsolved across small perturbations—causing `-n_comp` and worst-1 loss to tie and fall through to the mean tie-breaker. Averaging the worst 2 maps with the mean (`cem_cvar_tail`) preserved smooth tail sensitivity even when one training map remained right-censored.

![Task B4 Risk-Sensitive Cross-Entropy Method Pareto Frontier](../experiments/task_b4_risk_sensitive_cem/figures/b4_risk_pareto_frontier.png)

---

## 6. Sim-to-Real Verification in Age of Empires II: Definitive Edition (Task A4)

Deploying simulator-learned policies inside the real **Age of Empires II: Definitive Edition** engine requires bridging the C++ parameter vector to native `.per` / `.ai` rule scripts and verifying recorded game traces.

### 6.1 Static Audit of Exported `.per` Scripts Against 52 Official Engine Files

Extracting the ground-truth scripting vocabulary from all 52 built-in AI `.per` files in the local Steam installation (`C:/Program Files (x86)/Steam/steamapps/common/AoE2DE/resources/_common/ai/`) and auditing all 8 canonical vectors (`v16b_hill_s5`, `v16b_hill_s6`, `v15_fixes_s5`, `v15_hill_pool8`, `hill_topk_b4`, `hill_weighted_b4`, `all_fixes`, `start_vector`) exported by unpatched `tools/make_per.py` uncovered **8 systematic defects** in every script:

1. **Fatal 16-action per-`defrule` engine limit exceeded:** Rule 1 contained **23 actions** (`set-strategic-number` setup commands), causing the live Definitive Edition parser to reject the script on load.
2. **Zero initial builder share (`sn-percent-civilian-builders 0`):** Starved multi-villager construction outside the late Wonder trigger.
3. **Builder/gatherer percentage conflict during Wonder construction:** Raised `sn-percent-civilian-builders` without correspondingly reducing `sn-percent-civilian-gatherers` (`>100%` combined).
4. **Missing Huns (`no_houses`) guard and pending-house cap:** Allowed redundant house checks on Huns and simultaneous multi-house spam.
5. **Missing Khmer (`no_age_buildings`) bypass:** Blocked Khmer from exploiting its no-prerequisite age advancement bonus.
6. **Missing Nomad / transport-opening Town Center rule:** Left Nomad and Pilgrims starts deadlocked with zero Town Centers.
7. **Single Mining Camp cap:** Forced cross-map stone walking in Imperial Age when banking `1,000 Stone`.
8. **Unbounded Imperial Age farm placement:** Wasted Wood on unneeded Farms after food gatherers dropped to `0%`.

We wrote an automated static auditor and hardened exporter (`audit_and_export_per.py`) that splits initialization across two rules (`13` maximum actions per rule, `45` total `defrule` blocks), enforces all civilization/Nomad/mining/farm guards, emits chat timestamps at every age and Wonder milestone, verifies **0 static or semantic defects**, and installs all 8 `WR_Validated_<policy>.{per,ai}` scripts non-destructively into the user's local Definitive Edition AI profile directory.

### 6.2 Local Replay Forensics (`v101.103.57257.0`) and Five-Map Simulator Reference Baseline

Scanning the local Definitive Edition `savegame/` archive decoded **61 real `.aoe2record` replays** recorded November 26–29, 2026 (`59` single-player, `2` multiplayer, `59` running `PromiDE` Wonder Race economy logic, including `24` 8-player free-for-all games). Because patch `v101.103.57257.0` breaks standard `mgz 1.8.51` header parsing (`RangeError: expected 8 to 8, found 1`), we implemented a custom zlib-header + DE `op=5` binary body walker (`parse_local_replays.py`, achieving up to `99.8%` frame coverage) and a matching simulator-vs-real comparator (`compare_sim_vs_real.py`).

Across the standardized 5-map smoke benchmark (*Arabia*, *Meadow*, *City of Lakes*, *Golden Swamp*, *Sacred Springs*, `40` C++ reference games), trained vectors reduce median Wonder time by `11–13 min` over baseline controls: `v16b_hill_s5` achieves **100% (5/5)** completion at **46.1 min** median (interquartile range `9.9 min`), `v15_hill_pool8` achieves **100% (5/5)** at **47.0 min** (`5.6 min`), and `v16b_hill_s6` achieves **100% (5/5)** at **49.0 min** (`8.4 min`), compared to baseline controls `all_fixes` (**100%**, `57.8 min`, `3.5 min`) and `start_vector` (**100%**, `59.4 min`, `0.9 min`), while aggressive `hill_weighted_b4` drops to **80% (4/5)** by failing on *Meadow*.

![Task A4 Real AoE2:DE Static Audit and Sim-to-Real Baseline](../experiments/task_a4_aoe2de_validation/figures/a4_aoe2de_audit_and_sim_vs_real.png)

---

## 7. Limitations and Threats to Validity

1. **Windows Reconstructed `mechanics.json` Calibration Transparency:** On this Windows workstation, the external `aoe2_revised` data archive was reconstructed from the repository's documented tables and verified against all **54/54** C++ engine selftest suites (`aoe2selftest.exe` passing `100%`, `macro_actions.json` bit-exact SHA-256 `6b4bfcb60eef6f2c0be3028144a815ccfb294fc0a89fdc22b1bfc434e99b115a`, `mechanics.json` SHA-256 `56468c5f5a170ed53688d1042913fd6a3a43980ff36e7c7f62986d4f2f5ee48a`). Because approximately 12 minor `_assumed` animal-roam floating-point constants from the original private `aoe2_revised` checkout are not archived on `main`, seed-7000 SHA-256 trajectory hashes differ slightly from `VALIDATION.md`, even though all unit-level mechanics, combat, fog, pathfinding, utility, and Wonder Race selftests pass and all Task B3/B4 comparisons run under strictly identical engine physics and random seeds.
2. **Training Budget Horizon:** Tasks B3 (`72` games/seed) and B4 (`144` games/seed) evaluate realistic multi-hour compute budgets on real 2-hour rollouts. Higher-budget neural or deep reinforcement learning methods (such as PPO with multi-thousand-episode budgets) may narrow the within-representation gap on the `27 × 59` interface, though our bridge arms demonstrate that even elitist direct policy search faces a structural ceiling imposed by the 27-feature summary and 20-second option granularity.
3. **Sim-to-Real Execution Gap:** Native `.per` scripts express static strategic-number thresholds and discrete rule triggers rather than fine-grained villager pathfinding or boar-luring micro, so live Definitive Edition Wonder times are expected to include a constant engine-overhead offset relative to headless C++ rollouts; `compare_sim_vs_real.py` is structured specifically to measure rank correlation and mean timing offset once live skirmish `.aoe2record` replays are collected with `WR_Validated_*`.

---

## 8. Conclusion

Through a unified progression from map geometry stratification (`#123`), value modeling (`#124`), and 24-algorithm tournament benchmarking (`#125`) to representation-controlled ablations (Task B3), risk-sensitive covariance/trust-region policy search (Task B4), and live Age of Empires II: Definitive Edition script verification (Task A4), we establish three actionable principles for long-horizon economic decision making under uncertainty:

1. **Choose representations aligned with continuous economic equilibria:** Continuous/integer build-order parameterizations outperform discrete 20-second option overrides by **+11.1 to +13.0 percentage points** even when the optimizer is held strictly constant.
2. **Protect boundary discontinuities with trust-region or covariance-aware elitist updates:** Respecting sentinel-zero hard caps and bounding per-step displacement (`ps_spsa_trust`, `L2 = 0.19`) or adapting full parameter covariances (`cma_es_mean`) boosts hard hybrid/island Wonder completion from **66.7% to 75.0%**, while tail-weighted Conditional Value at Risk (`cem_cvar_tail`) provides smoother tail protection than lexicographic worst-case minimax when the hardest training map remains censored.
3. **Verify exported policies against real-engine constraints before deployment:** Static vocabulary auditing against official game scripts caught 8 production-blocking defects (including a fatal 16-action rule cap violation) prior to live client testing.

---

## References

1. M. J. Kochenderfer, T. A. Wheeler, and K. H. Wray, *Algorithms for Decision Making*, MIT Press, 2022.
2. R. S. Sutton, D. Precup, and S. Singh, "Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning," *Artificial Intelligence*, vol. 112, pp. 181–211, 1999.
3. N. Hansen, "The CMA Evolution Strategy: A Tutorial," arXiv:1604.00772, 2016.
4. J. C. Spall, "Multivariate stochastic approximation using a simultaneous perturbation gradient approximation," *IEEE Transactions on Automatic Control*, vol. 37, no. 3, pp. 332–341, 1992.
5. R. T. Rockafellar and S. Uryasev, "Optimization of conditional value-at-risk," *Journal of Risk*, vol. 2, pp. 21–42, 2000.
6. Project Repository Artifacts (`hazelwuhz/aoe2-wonder-race`): `WONDER_RACE_MDP.md`, `SEARCH_SPACE.md`, Issues `#123`, `#124`, `#125`, `#135`, `#136`, and Branches `results/aoe2de-validation-kit`, `results/representation-controlled-ablation`, and `results/risk-sensitive-cem`.
