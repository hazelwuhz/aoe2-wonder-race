# Upgraded Full-Rigor Methodology Suite Report (Tracks U1, U2, and U3)

All evaluations use **10 distinct Age of Empires II civilizations** (`generic`, `aztecs`, `britons`, `celts`, `chinese`, `franks`, `goths`, `huns`, `khmer`, `mongols`) stratified across **all 6 PCA map clusters** and evaluated at the full **2-hour (`7,200 s`) Wonder horizon**.

## Track U1 — Multi-Civilization Variance Control & 50-Draw Uniform Baseline

- **Part A (10 Civilizations × 6 Cluster-Representative Maps = 60 Pairs, 1-hour horizon, 2 random probes):** Variance in Imperial Age arrival rate was equal across maps (`0.00146`) and across civilizations (`0.00146`); 1-hour Wonder completion remained `0.0%` for unoptimized random probes, confirming that informative evaluation requires either optimization or a 2-hour horizon.
- **Part B (50 Uniform Policy Draws across 6 Stratified Map × Civ Pairs, 2-hour evaluation):** Mean 2-hour Wonder completion rate across random vectors was **`18.3%`** (median `0.0%`), while the best random vector reached **`83.3%` (5/6 maps)** with a completed median time of **`72.78` minutes**.

## Track U2 — Online & POMDP Planners Across 10 Water/Nomad Maps × 10 Civilizations (2-Hour Evaluation)

| Planner Algorithm | 2-Hour Wonder Completion | Median Wonder Time (Completed) | Mean Wall Time / Game | Compute Timeouts (480s Cap) |
| :--- | :---: | :---: | :---: | :---: |
| MCTS Double Prog. Widening (`plan_mcts_dpw`) | **90.0%** (9/10) | 60.37 min | 144.3 s | 0/10 |
| POMCP (`plan_pomcp`) | **90.0%** (9/10) | 60.37 min | 163.6 s | 0/10 |
| Standard MCTS (`plan_mcts`) | **90.0%** (9/10) | 60.37 min | 165.6 s | 0/10 |
| MCTS Progressive Widening (`plan_mcts_pw`) | **90.0%** (9/10) | 60.37 min | 196.8 s | 0/10 |
| DESPOT (`plan_despot`) | **10.0%** (1/10) | 50.05 min | 469.5 s | 9/10 |
| Action-Clustered MCTS (`plan_acmcts`) | **10.0%** (1/10) | 52.49 min | 540.9 s | 9/10 |

*(Every fast tree/belief planner completed 9/10 water/nomad maps—failing only `nile_delta#0` with Celts—with MCTS with Double Progressive Widening fastest at `144.3 s`/game. DESPOT and Action-Clustered MCTS timed out on 9/10 maps under the 480-second cap.)*

## Track U3 — Master Summary Across All 6 Upgraded Methodology Arms

| Methodology Arm | Condition (Control vs. Experimental) | Algorithm Scope | Mean 2-Hour Completion | Median Wonder Time (Completed) |
| :--- | :--- | :---: | :---: | :---: |
| Arm 5: Training Horizon (1h vs 2h) | 1h Train (12 games) Policy Search + RL | 18 algorithms | **48.9%** | 76.14 min |
| Arm 5: Training Horizon (1h vs 2h) | 2h Train (6 games) Policy Search + RL | 18 algorithms | **66.7%** | 61.71 min |
| Arm 5: Training Horizon (1h vs 2h) | Fast Tree Budget Online Planners | 6 algorithms | **88.3%** | 58.80 min |
| Arm 5: Training Horizon (1h vs 2h) | Deep Tree Budget Online Planners | 6 algorithms | **60.0%** | 58.80 min |
| Arm 1: Map Diversity (2x6 vs 6x2) | 2 Maps x 6 Repeats (Control) | 18 algorithms | **72.2%** | 72.00 min |
| Arm 1: Map Diversity (2x6 vs 6x2) | 6 Diverse Maps x 2 | 18 algorithms | **73.3%** | 65.00 min |
| Arm 2: Multi-Start (3x4 vs 1x12) | Single Run 1x12 (Control) | 18 algorithms | **68.9%** | 70.16 min |
| Arm 2: Multi-Start (3x4 vs 1x12) | Multi-Start 3x4 | 18 algorithms | **71.7%** | 76.85 min |
| Arm 4: Curriculum Order | Flat Shuffled (Control) | 18 algorithms | **64.4%** | 73.33 min |
| Arm 4: Curriculum Order | Easy to Hard Curriculum | 18 algorithms | **63.9%** | 70.52 min |
| Arm 4: Curriculum Order | Hard to Easy Curriculum | 18 algorithms | **62.8%** | 70.83 min |
| Arm 8: Maps per Step k | k = 1 map (PS + RL) | 18 algorithms | **55.0%** | 78.65 min |
| Arm 8: Maps per Step k | k = 2 maps (PS + RL) | 18 algorithms | **62.8%** | 76.14 min |
| Arm 8: Maps per Step k | k = 4 maps (PS + RL) | 18 algorithms | **55.0%** | 72.97 min |
| Arm 8: Maps per Step k | k = 6 maps (PS + RL) | 18 algorithms | **55.6%** | 78.96 min |
| Arm 8: Maps per Step k | 2 sims (Planners) | 6 algorithms | **90.0%** | 58.80 min |
| Arm 8: Maps per Step k | 4 sims (Planners) | 6 algorithms | **90.0%** | 58.80 min |
| Arm 8: Maps per Step k | 6 sims (Planners) | 6 algorithms | **78.3%** | 58.80 min |
| Arm 8: Maps per Step k | 8 sims (Planners) | 6 algorithms | **60.0%** | 58.80 min |
| Arm 6: Coordinate Selectors (Policy Search) | Uniform Random | 6 algorithms | **43.3%** | 76.35 min |
| Arm 6: Coordinate Selectors (Policy Search) | Sensitivity Weighted | 6 algorithms | **21.7%** | 70.90 min |
| Arm 6: Coordinate Selectors (Policy Search) | Thompson Bandit | 6 algorithms | **21.7%** | 85.66 min |
| Arm 6: Coordinate Selectors (Policy Search) | UCB1 Bandit | 6 algorithms | **18.3%** | 77.49 min |
| Arm 6: Coordinate Selectors (Policy Search) | EXP3 Bandit | 6 algorithms | **21.7%** | 69.62 min |
| Arm 6: Coordinate Selectors (Policy Search) | Block Round-Robin | 6 algorithms | **21.7%** | 69.62 min |

## Track U3 — Breakdown by Algorithm Family (Policy Search vs. Reinforcement Learning vs. Online Planners)

| Methodology Arm | Condition | Policy Search Mean Completion | Reinforcement Learning Mean Completion | Online Planners Mean Completion |
| :--- | :--- | :---: | :---: | :---: |
| Arm 5: Training Horizon (1h vs 2h) | 1h Train (12 games) Policy Search + RL | 8.3% | 69.2% | — |
| Arm 5: Training Horizon (1h vs 2h) | 2h Train (6 games) Policy Search + RL | 33.3% | 83.3% | — |
| Arm 5: Training Horizon (1h vs 2h) | Fast Tree Budget Online Planners | — | — | 88.3% |
| Arm 5: Training Horizon (1h vs 2h) | Deep Tree Budget Online Planners | — | — | 60.0% |
| Arm 1: Map Diversity (2x6 vs 6x2) | 2 Maps x 6 Repeats (Control) | 43.3% | 86.7% | — |
| Arm 1: Map Diversity (2x6 vs 6x2) | 6 Diverse Maps x 2 | 43.3% | 88.3% | — |
| Arm 2: Multi-Start (3x4 vs 1x12) | Single Run 1x12 (Control) | 45.0% | 80.8% | — |
| Arm 2: Multi-Start (3x4 vs 1x12) | Multi-Start 3x4 | 61.7% | 76.7% | — |
| Arm 4: Curriculum Order | Flat Shuffled (Control) | 28.3% | 82.5% | — |
| Arm 4: Curriculum Order | Easy to Hard Curriculum | 30.0% | 80.8% | — |
| Arm 4: Curriculum Order | Hard to Easy Curriculum | 23.3% | 82.5% | — |
| Arm 8: Maps per Step k | k = 1 map (PS + RL) | 40.0% | 62.5% | — |
| Arm 8: Maps per Step k | k = 2 maps (PS + RL) | 38.3% | 75.0% | — |
| Arm 8: Maps per Step k | k = 4 maps (PS + RL) | 30.0% | 67.5% | — |
| Arm 8: Maps per Step k | k = 6 maps (PS + RL) | 26.7% | 70.0% | — |
| Arm 8: Maps per Step k | 2 sims (Planners) | — | — | 90.0% |
| Arm 8: Maps per Step k | 4 sims (Planners) | — | — | 90.0% |
| Arm 8: Maps per Step k | 6 sims (Planners) | — | — | 78.3% |
| Arm 8: Maps per Step k | 8 sims (Planners) | — | — | 60.0% |
| Arm 6: Coordinate Selectors (Policy Search) | Uniform Random | 43.3% | — | — |
| Arm 6: Coordinate Selectors (Policy Search) | Sensitivity Weighted | 21.7% | — | — |
| Arm 6: Coordinate Selectors (Policy Search) | Thompson Bandit | 21.7% | — | — |
| Arm 6: Coordinate Selectors (Policy Search) | UCB1 Bandit | 18.3% | — | — |
| Arm 6: Coordinate Selectors (Policy Search) | EXP3 Bandit | 21.7% | — | — |
| Arm 6: Coordinate Selectors (Policy Search) | Block Round-Robin | 21.7% | — | — |

## Arm 6 Detailed Matrix — Coordinate Selector × Policy Search Algorithm (2-Hour Wonder Completion %)

| Policy Search Algorithm | Uniform Random | Sensitivity Weighted | Thompson Bandit | UCB1 Bandit | EXP3 Bandit | Block Round-Robin |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cross-Entropy Method (`ps_cem`) | **90%** | 40% | 0% | 10% | 10% | 0% |
| Genetic Algorithm (`ps_genetic`) | **90%** | 30% | 30% | 60% | 30% | 10% |
| Hooke-Jeeves Pattern (`ps_hooke_jeeves`) | 40% | 40% | **70%** | 20% | **70%** | 30% |
| SPSA (`ps_spsa`) | 20% | 0% | 10% | 10% | 10% | **70%** |
| Hill Climbing (Thompson) (`ps_hill_thompson`) | **10%** | **10%** | **10%** | 0% | **10%** | **10%** |
| Block-Coordinate SGD (`ps_block_sgd`) | **10%** | **10%** | **10%** | **10%** | 0% | **10%** |

## Arm 5 (Training Horizon) & Arm 2 (Multi-Start) Detailed Per-Algorithm Table

| Algorithm | Family | Arm 5: 1h Train (Control) | Arm 5: 2h Train | Arm 5 Delta | Arm 2: Single 1×12 (Control) | Arm 2: Multi-Start 3×4 | Arm 2 Delta |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Hill Climbing (Thompson) (`ps_hill_thompson`) | Policy Search | 10% | 10% | +0 percentage points | 10% | 90% | +80 percentage points |
| Cross-Entropy Method (`ps_cem`) | Policy Search | 0% | 0% | +0 percentage points | 30% | 20% | -10 percentage points |
| SPSA (`ps_spsa`) | Policy Search | 10% | 90% | +80 percentage points | 20% | 30% | +10 percentage points |
| Block-Coordinate SGD (`ps_block_sgd`) | Policy Search | 0% | 0% | +0 percentage points | 80% | 90% | +10 percentage points |
| Hooke-Jeeves Pattern (`ps_hooke_jeeves`) | Policy Search | 10% | 10% | +0 percentage points | 50% | 50% | +0 percentage points |
| Genetic Algorithm (`ps_genetic`) | Policy Search | 20% | 90% | +70 percentage points | 80% | 90% | +10 percentage points |
| Tabular Q-Learning (`rl_q_tab`) | Reinforcement Learning | 90% | 90% | +0 percentage points | 90% | 90% | +0 percentage points |
| Linear Q-Learning (`rl_q_lin`) | Reinforcement Learning | 0% | 10% | +10 percentage points | 90% | 0% | -90 percentage points |
| Linear SARSA (`rl_sarsa_lin`) | Reinforcement Learning | 20% | 90% | +70 percentage points | 90% | 30% | -60 percentage points |
| Linear Monte Carlo (`rl_mc_lin`) | Reinforcement Learning | 80% | 90% | +10 percentage points | 70% | 90% | +20 percentage points |
| Replay Q-Learning (`rl_replay_q`) | Reinforcement Learning | 90% | 90% | +0 percentage points | 90% | 90% | +0 percentage points |
| Actor-Critic (GAE) (`rl_ac_gae`) | Reinforcement Learning | 90% | 90% | +0 percentage points | 90% | 90% | +0 percentage points |
| REINFORCE (`rl_reinforce`) | Reinforcement Learning | 90% | 90% | +0 percentage points | 90% | 90% | +0 percentage points |
| Natural Policy Gradient (`rl_natural_pg`) | Reinforcement Learning | 90% | 90% | +0 percentage points | 90% | 90% | +0 percentage points |
| TRPO (`rl_trpo`) | Reinforcement Learning | 90% | 90% | +0 percentage points | 90% | 90% | +0 percentage points |
| PPO (`rl_ppo`) | Reinforcement Learning | 90% | 90% | +0 percentage points | 80% | 90% | +10 percentage points |
| Fitted Q-Iteration (Trees) (`rl_fqi_trees`) | Reinforcement Learning | 80% | 90% | +10 percentage points | 80% | 90% | +10 percentage points |
| LSPI (`rl_lspi`) | Reinforcement Learning | 20% | 90% | +70 percentage points | 20% | 80% | +60 percentage points |
