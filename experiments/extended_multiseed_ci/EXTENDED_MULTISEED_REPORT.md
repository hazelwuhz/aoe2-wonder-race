# Extended Multi-Seed & Multi-Iteration Confidence-Interval Synthesis (`#136` Follow-Up)

**Branch:** `results/extended-multiseed-ci` (built in `aoe2_exp_wt` from `wip/transfer-1v1-duel-and-handoff` `6805ddb`)  
**Total New 2-Hour Simulations Executed Locally (Waves 2–4):** `3,702` full 2-hour simulations (plus `480` Track U4 games analyzed in Wave 1 and `11` DESPOT timeout probes) across all `6` PCA map clusters and all `10` built-in civilizations, reporting `95%` Wilson proportion confidence intervals and `95%` bootstrap confidence intervals without Robson–Whitlock imputation or Harrell's C-index.

---

## Executive Takeaways

1. **Map geometry dominates civilization identity once confounded pairing is removed (Wave 2, `1,440` games):** Across identical map layouts and RNG streams (`144` matched games per civilization), civilization choice explains only **`0.14%`** of censored Wonder-time variance (`eta^2 = 0.0014`, spread `81.71m` to `85.11m` with overlapping 95% CIs), whereas map cluster accounts for **`54.31%`** (`eta^2 = 0.5431`, fitness `eta^2 = 0.5519`) and policy choice accounts for **`5.65%`**.
2. **`v16b_hill_s5` is the clear champion in both Solo play and 1v1 Head-to-Head competition (Waves 2, 4A, 4B):** Across `360` matched solo games per policy (`6` seeds), `v16b_hill_s5` reaches **`73.59m`** mean censored 2-hour Wonder time (`95% CI [70.64, 76.73]`, `48.1%` 1h Wonder rate, `76.9%` 2h rate), beating `all_fixes` (`82.63m [79.88, 85.34]`, `27.5%` 1h rate) and Tournament Champion `t24_ps_cem` (`85.21m [82.09, 88.26]`, `66.7%` 2h rate) with non-overlapping 95% CIs. In `672` side-swapped inter-policy 1v1 duels, `v16b_hill_s5` dominates at **`1672.4` Bradley–Terry Elo (`[1627.9, 1721.9]`, `75.0%` score)** with zero CI overlap over every runner-up.
3. **Online tree search scales compute linearly without improving over `1` rollout (Wave 3, `360` games):** Across `1, 4, 8, 16` rollout iterations per decision (`60s` lookahead, depth `3`), Standard UCT, Progressive Widening, Double Progressive Widening (`MCTS-DPW`), and Particle-Belief `POMCP` stay completely flat under default micro settings (`66.7%` 2h rate, `16.7%` 1h rate, `85.10m` censored mean), trailing the `0-sim` Checklist Prior (`72.2%` 2h rate, `33.3%` 1h rate, `84.94m`, `22.02s` wall time — `15.6x` faster than 16-sim POMCP's `343.25s`). Sparse Age-transition step rewards leave ~95% of short-horizon lookaheads tied at `0.0`. Meanwhile `DESPOT` (`src/policy.cpp:despot_search`) timed out in `11/11` probes (`>150s–240s`) due to recursive full `run_prior()` lower-bound rollouts at every tree node.
4. **Narrow-training policy optimization overfits reliably (Wave 4A, `12` runs × `64` evals + `270` eval games):** Initializing from `all_fixes.vec` and searching over `64` candidates (`8` solver iterations) on two fixed training maps improves training fitness for Cross-Entropy Method (`1.3344 -> 1.3804`), Hill Search (`-> 1.4061`), SPSA (`-> 1.3593`), and REINFORCE/PGPE (`-> 1.4121`), yet `11/12` runs regress on `16` unseen cluster/layout tasks relative to `all_fixes` (`81.41m`, fitness `1.1808`), except single best run `cem_s103` (`80.30m`, fitness `1.1822`).
5. **Balanced Solo speed strongly predicts 1v1 Elo once seat bias is controlled (Wave 4B, `864` games):** Across `8` top policies evaluated on identical cluster/layout grids, Solo Wonder speed (`Spearman rho = +0.833, p = 0.010`) and Solo fitness (`rho = +0.857, p = 0.0065`) correlate tightly with 1v1 Elo. Seat-swapping cancels strong single-map spawn asymmetry (`C0: mountain_pass` favors Player 1 vs `C3/C5` favoring Player 2), yielding near-exact symmetry (`51.2%` overall P1 score; `49.5%` across `96` clone self-play games).

---

## Wave 1 — Upgraded Censoring-Honest Value Predictor Comparison (`Track U4` Section 4)

- **Script / Data:** [`wave1_u4_section4.py`](./wave1_u4_section4.py), [`wave1_u4_section4_report.json`](./wave1_u4_section4_report.json)
- **Design:** `480` games (`24` algorithms × `20` stratified `(map, civ)` pairs across `10` civilizations and `6` PCA clusters; `186/480` games still running at the 1-hour snapshot). Panel B computes `200` `10 -> 10` map-cluster splits with `n_boot = 500` bootstrap 95% CIs; Panel C computes `n_boot = 1000` map-cluster bootstrap 95% CIs over the `186` unfinished trajectories; Panel A reproduces the Track U1 `50`-draw zero-1h-completion reference.

| Predictor Family | Panel B (Trained `24` Algos, `95%` CI) | Panel C (`186/480` Still Running at 1h, `95%` CI) | Panel A (Track U1, `0.0%` 1h) |
| :--- | :---: | :---: | :---: |
| Direct 1-hour Wonder time (censored) | **`+0.434 [-0.451, +0.957]`** | `0.000 [0.000, 0.000]` | `0.00` |
| Ridge Regression (`-E[Time \| Wonder]`) | `+0.357 [-0.487, +0.932]` | **`+0.880 [+0.766, +0.908]`** | `+0.06` |
| Promisory milestones (`4.3 / 6.6 / 41 / 257`) | `+0.342 [-0.524, +0.912]` | **`+0.880 [+0.765, +0.956]`** | **`+0.48`** |
| Random Forest Classifier (`P(Wonder)`) | `+0.161 [-0.654, +0.874]` | `+0.876 [+0.761, +0.908]` | `+0.05` |
| Logistic Regression (`P(Wonder)`) | `+0.267 [-0.497, +0.825]` | `+0.862 [+0.735, +0.898]` | `+0.27` |
| Promisory + denser shaping (log resources) | `+0.329 [-0.475, +0.893]` | `+0.861 [+0.742, +0.921]` | `+0.37` |
| Direct 1-hour Wonder completion rate | `+0.305 [-0.473, +0.915]` | `0.000 [0.000, 0.000]` | `0.00` |

![Wave 1 Value Predictors](https://github.com/hazelwuhz/aoe2-wonder-race/blob/results/extended-multiseed-ci/experiments/extended_multiseed_ci/u4_predictor_families_comparison.png?raw=true)

---

## Wave 2 — Multi-Seed 3-Way Map × Civilization × Policy ANOVA (`1,440` Games)

- **Script / Summary:** [`wave2_multiseed_anova.py`](./wave2_multiseed_anova.py), [`wave2_anova_summary.json`](./wave2_anova_summary.json)
- **Design:** `4` policies × `6` PCA cluster maps × `10` built-in civilizations × `6` random seeds (`3` distinct editor layouts `#0, #1, #2` × `2` simulator RNG streams each) = `1,440` full 2-hour simulations (`n = 360` per policy, `n = 144` per civilization, `n = 240` per cluster).

| Policy (`n = 360` games each) | 2h Wonder Rate (`95%` Wilson CI) | 1h Wonder Rate (`95%` Wilson CI) | Censored Mean (`95%` Boot CI) | Completed Mean (`95%` CI) | Mean Fitness (`95%` CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v16b_hill_s5`** (Hill Pool-8 Seed 5) | **`76.9% [72.3%, 81.0%]`** | **`48.1% [42.9%, 53.2%]`** | **`73.59m [70.64, 76.73]`** | **`59.69m [57.96, 61.55]`** | **`1.2594 [1.2123, 1.3076]`** |
| **`all_fixes`** (Baseline Vector) | `76.7% [72.0%, 80.7%]` | `27.5% [23.1%, 32.3%]` | `82.63m [79.88, 85.34]` | `71.25m [68.96, 73.45]` | `1.1808 [1.1370, 1.2254]` |
| **`t24_ps_cem`** (`#125` Champion) | `66.7% [61.6%, 71.3%]` | `28.1% [23.7%, 32.9%]` | `85.21m [82.09, 88.26]` | `67.82m [65.50, 70.07]` | `1.0527 [0.9937, 1.1094]` |
| **`hill_weighted_b4`** (v11 Hill B=4) | `50.8% [45.7%, 56.0%]` | `30.0% [25.5%, 34.9%]` | `93.33m [90.15, 96.41]` | `67.54m [64.27, 70.70]` | `0.9563 [0.9023, 1.0098]` |

- **Balanced Type-I ANOVA Variance Explained:** Map Cluster `eta^2 = 0.5431` (censored min) / `0.5519` (fitness); Policy `eta^2 = 0.0565` / `0.0516`; Civilization `eta^2 = 0.0014` / `0.0012`; Layout/Interaction/Residual `0.3990` / `0.3953`.
- **Deconfounded Civilization Spread (`n = 144` matched games per civ):** Fastest `Huns` (`81.71m [76.49, 86.80]`, `63.9%` 2h) and `Aztecs` (`82.09m [77.22, 86.82]`, `68.8%`) vs `Britons` (`85.11m [80.14, 89.67]`, `68.1%`) and `Khmer` (`85.11m [80.17, 89.96]`, `62.5%`). CI half-widths narrowed from `6.2–8.0m` (1 seed) to `2.73–3.13m` (6 seeds).

![Wave 2 Multi-Seed 3-Way ANOVA](https://github.com/hazelwuhz/aoe2-wonder-race/blob/results/extended-multiseed-ci/experiments/extended_multiseed_ci/wave2_anova_multiseed_ci.png?raw=true)

---

## Wave 3 — Online Planner Rollout-Iteration Scaling (`360` Games, Zero Timeouts)

- **Script / Summary / Timeouts:** [`wave3_rollout_scaling.py`](./wave3_rollout_scaling.py), [`wave3_rollout_summary.json`](./wave3_rollout_summary.json), [`wave3_despot_timeouts.json`](./wave3_despot_timeouts.json)
- **Design:** `6` PCA-cluster-stratified `(map, civ)` pairs × `3` random seeds / editor layouts (`#0, #1, #2`) = `18` games per setting (`900s` per-game timeout cap, `0/360` timeouts).

| Algorithm / Rollout Budget (`n = 18` per setting) | 2h Rate (`95%` Wilson CI) | 1h Rate | Censored Mean (`95%` Boot CI) | Mean Fitness | Mean Wall Time (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`0-sim` Checklist Prior (Default micro)** | **`72.2% [49.1%, 87.5%]`** | **`33.3%`** | **`84.94m [72.13, 97.44]`** | **`1.0872`** | **`22.02s`** |
| Standard UCT (`1 / 4 / 8` sims) | `66.7% [43.8%, 83.7%]` | `16.7%` | `85.10m [72.46, 97.49]` | `1.0754` | `37.34s / 81.73s / 136.78s` |
| Progressive Widening (`4 / 8` sims) | `66.7% [43.8%, 83.7%]` | `16.7%` | `85.10m [72.46, 97.49]` | `1.0754` | `95.30s / 177.88s` |
| `MCTS-DPW` (`1 / 4 / 8 / 16` sims) | `66.7% [43.8%, 83.7%]` | `16.7%` | `85.10m [72.56, 97.54]` | `1.0754` | `37.88s / 82.36s / 136.15s / 275.07s` |
| `POMCP` (`1 / 4 / 8 / 16` sims) | `66.7% [43.8%, 83.7%]` | `16.7%` | `85.10m [72.56, 97.54]` | `1.0754–1.0755` | `37.88s / 83.19s / 178.40s / 343.25s` |
| `t24_cem` micro: `0-sim` -> `4-sim` DPW / POMCP | `66.7%` -> `72.2%` | `16.7%` -> `11.1%` | `87.78m` -> `86.97m` | `1.0392` -> `1.0564` | `21.98s` -> `80.99s / 80.75s` |
| `v16b_hill_s5` micro: `0-sim` -> `4-sim` DPW / POMCP | `72.2%` -> `66.7%` | `22.2%` -> `22.2%` | `85.71m` -> `84.87m` | `1.0808` -> `1.0774` | `21.80s` -> `81.97s / 83.12s` |

![Wave 3 Rollout Scaling](https://github.com/hazelwuhz/aoe2-wonder-race/blob/results/extended-multiseed-ci/experiments/extended_multiseed_ci/wave3_rollout_scaling_ci.png?raw=true)

---

## Wave 4A — Multi-Seed Solver Iteration Curves & Overfitting vs. Generalization (`12` Opt Runs + `270` Eval Games)

- **Script / Summary:** [`wave4a_optimizer_iterations.py`](./wave4a_optimizer_iterations.py), [`wave4a_optimizer_summary.json`](./wave4a_optimizer_summary.json)
- **Design:** `4` parameter-space optimizers (`cem`, `hill`, `spsa`, `reinforce`) × `3` random seeds (`101, 102, 103`) × `64` candidate evaluations (`8` iterations × `8` samples) initialized from `all_fixes.vec` on `{mountain_pass#0:mongols, mired#0:goths}`, then evaluated jointly with `all_fixes`, `v16b_hill_s5`, and `t24_ps_cem` across `6` clusters × `3` layouts (`18` tasks total, `16` unseen).

| Optimizer / Control | Final Train Mean (`0 -> 64` Evals) | Unseen `16`-Task Censored Mean (`95%` Boot CI) | Unseen 2h Rate (`95%` Wilson CI) | Unseen Fitness (`95%` CI) |
| :--- | :---: | :---: | :---: | :---: |
| **`v16b_hill_s5`** (Multi-Map Reference, `n=16`) | `—` | **`76.70m [63.37, 92.04]`** | **`75.0% [50.5%, 89.8%]`** | **`1.2201 [0.9619, 1.4438]`** |
| **`all_fixes`** (Starting Point, `n=16`) | `1.3344` | `81.41m [68.90, 95.37]` | `75.0% [50.5%, 89.8%]` | `1.1808 [0.9353, 1.3943]` |
| **`cem`** (`3` seeds, `n=48`) | `1.3344 -> 1.3804` | `81.53m [73.05, 89.63]` | `68.8% [54.7%, 80.1%]` | `1.1684 [1.0338, 1.3069]` |
| **`reinforce`** (`3` seeds, `n=48`) | `1.3344 -> 1.4121` | `82.80m [74.47, 90.95]` | `70.8% [56.8%, 81.8%]` | `1.1610 [1.0343, 1.2968]` |
| **`hill`** (`3` seeds, `n=48`) | `1.3344 -> 1.4061` | `84.57m [76.24, 92.19]` | `64.6% [50.4%, 76.6%]` | `1.1292 [0.9975, 1.2652]` |
| **`spsa`** (`3` seeds, `n=48`) | `1.3344 -> 1.3593` | `85.12m [77.16, 93.23]` | `68.8% [54.7%, 80.1%]` | `1.1203 [0.9841, 1.2532]` |
| **`t24_ps_cem`** (`#125` Reference, `n=16`) | `—` | `87.18m [71.69, 102.01]` | `62.5% [38.6%, 81.5%]` | `1.0217 [0.7424, 1.2965]` |

Best single held-out policy discovered in Wave 4A: `cem_s103` (`80.30m`, fitness `1.1822`, saved to [`w4a_champion.vec`](./w4a_champion.vec)).

![Wave 4A Optimizer Scaling and Generalization](https://github.com/hazelwuhz/aoe2-wonder-race/blob/results/extended-multiseed-ci/experiments/extended_multiseed_ci/wave4a_optimizer_iterations_ci.png?raw=true)

---

## Wave 4B — Side-Swapped 1v1 Head-to-Head Elo Tournament & Solo-to-1v1 Transfer (`864` Games)

- **Script / Summary:** [`wave4b_duel_elo_ci.py`](./wave4b_duel_elo_ci.py), [`wave4b_duel_elo_summary.json`](./wave4b_duel_elo_summary.json)
- **Design:** Complete side-swapped 8-policy 1v1 Round-Robin across `6` PCA clusters × `2` editor layouts (`#0, #1`) = `672` inter-policy duels (`168` per policy, `24` per pair) + `96` clone self-play checks + `96` matched Solo games (`n = 12` per policy).
- **Rank Correlation & Symmetry:** Solo Speed vs 1v1 Elo **`Spearman rho = +0.8333` (`p = 0.0102`)**; Solo Fitness vs 1v1 Elo **`Spearman rho = +0.8571` (`p = 0.0065`)**; overall Player-1 score = `51.19%` (`49.48%` on clone self-play).

| Rank | Policy | 1v1 Bradley–Terry Elo (`95%` Paired Boot CI) | 1v1 Score (`n=168`) | Solo Mean Censored Time (`95%` CI, `n=12`) | Solo Fitness |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | **`v16b_hill_s5`** (Wave 2 #1) | **`1672.4 [1627.9, 1721.9]`** | **`75.00%`** | **`67.49m [52.91, 83.63]`** | **`1.3334`** |
| 2 | **`v15_fixes_s5`** (v15 Search) | `1579.3 [1536.4, 1625.9]` | `62.20%` | `69.14m [55.06, 84.60]` | `1.3196` |
| 3 | **`w4a_champion`** (`cem_s103`) | `1541.6 [1499.1, 1591.5]` | `56.55%` | `77.72m [64.69, 91.66]` | `1.2473` |
| 4 | **`t24_ps_cem`** (`#125` Champ) | `1510.6 [1461.3, 1557.9]` | `51.79%` | `85.51m [69.92, 99.78]` | `1.1238` |
| 5 | **`all_fixes`** (Baseline) | `1464.3 [1422.1, 1505.4]` | `44.64%` | `76.78m [62.26, 90.97]` | `1.2560` |
| 6 | **`v15_hill_pool8`** | `1436.9 [1389.2, 1480.1]` | `40.48%` | `92.12m [73.81, 109.73]` | `0.8739` |
| 7 | **`hill_topk_b4`** (v11) | `1412.9 [1373.6, 1451.4]` | `36.90%` | `90.59m [70.66, 108.81]` | `0.8541` |
| 8 | **`hill_weighted_b4`** (v11) | `1382.0 [1335.6, 1423.9]` | `32.44%` | `87.87m [69.53, 104.26]` | `1.0468` |

![Wave 4B Side-Swapped 1v1 Elo](https://github.com/hazelwuhz/aoe2-wonder-race/blob/results/extended-multiseed-ci/experiments/extended_multiseed_ci/wave4b_duel_elo_ci.png?raw=true)
