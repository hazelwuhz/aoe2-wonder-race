# Seed 0 24-Algorithm Tournament — Full Metrics, Economy, Per-Map & Per-Civilization Breakdown

## 1. All 24 Algorithms x Full Round 1 Held-Out Economy & Timing Metrics

| Rank | Algorithm | Paradigm | 2-Hour Wonder Rate | 1-Hour Wonder Rate | Median Wonder | Median Feudal | Median Castle | Median Imperial | Mean Villagers | Mean Food Gathered | Mean Wood Gathered | Mean Gold Gathered | Mean Stone Gathered | Mean Map Explored | Mean Techs | CPU Seconds | Hyperparameter Trials |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 | Cross-Entropy Method (`ps_cem`) | Direct Policy Search | 100% | 88% | 46.8m | 21.3m | 34.5m | 42.1m | 76.1 | 5,032 | 8,010 | 6,031 | 422 | 81.2% | 6.0 | 2356 s | 1 |
| #2 | Genetic Algorithm (`ps_genetic`) | Direct Policy Search | 100% | 75% | 55.2m | 20.4m | 31.4m | 49.9m | 80.0 | 5,132 | 8,583 | 9,396 | 706 | 80.6% | 4.0 | 2391 s | 1 |
| #3 | Hooke-Jeeves (`ps_hooke_jeeves`) | Direct Policy Search | 100% | 75% | 55.5m | 21.9m | 32.9m | 52.4m | 78.1 | 4,243 | 6,903 | 11,273 | 413 | 79.7% | 4.0 | 2430 s | 1 |
| #4 | POMCP (`plan_pomcp`) | Online / POMDP Planning | 100% | 75% | 56.1m | 27.9m | 42.2m | none | 69.8 | — | — | — | — | — | — | 5664 s | 1 |
| #5 | Double Prog. Widening MCTS (`plan_mcts_dpw`) | Online / POMDP Planning | 100% | 75% | 56.1m | 27.9m | 42.2m | none | 69.8 | — | — | — | — | — | — | 6594 s | 1 |
| #6 | TRPO (`rl_trpo`) | Reinforcement Learning | 100% | 62% | 56.2m | 28.0m | 42.0m | 51.1m | 69.8 | 6,427 | 5,376 | 2,000 | 1,015 | 73.0% | 6.0 | 2474 s | 2 |
| #7 | REINFORCE (`rl_reinforce`) | Reinforcement Learning | 100% | 62% | 56.2m | 28.0m | 42.0m | 51.1m | 69.8 | 6,427 | 5,376 | 2,000 | 1,015 | 73.0% | 6.0 | 2313 s | 2 |
| #8 | PPO (`rl_ppo`) | Reinforcement Learning | 100% | 62% | 56.2m | 28.0m | 42.0m | 51.1m | 69.8 | 6,427 | 5,376 | 2,000 | 1,015 | 73.0% | 6.0 | 2322 s | 2 |
| #9 | Natural Policy Gradient (`rl_natural_pg`) | Reinforcement Learning | 100% | 62% | 56.2m | 28.0m | 42.0m | 51.1m | 69.8 | 6,427 | 5,376 | 2,000 | 1,015 | 73.0% | 6.0 | 2319 s | 2 |
| #10 | Advantage Actor-Critic GAE (`rl_ac_gae`) | Reinforcement Learning | 100% | 62% | 56.2m | 28.0m | 42.0m | 51.1m | 69.8 | 6,427 | 5,376 | 2,000 | 1,015 | 73.0% | 6.0 | 2154 s | 2 |
| #11 | Tabular Q-Learning (`rl_q_tab`) | Reinforcement Learning | 100% | 62% | 56.2m | 28.0m | 42.0m | 51.1m | 69.8 | 7,211 | 7,187 | 2,655 | 965 | 73.0% | 6.0 | 2703 s | 3 |
| #12 | SPSA (`ps_spsa`) | Direct Policy Search | 100% | 88% | 56.6m | 21.3m | 33.8m | 51.5m | 76.4 | 4,602 | 6,921 | 10,282 | 364 | 79.7% | 4.0 | 2978 s | 4 |
| #13 | Thompson Hill Climbing (`ps_hill_thompson`) | Direct Policy Search | 100% | 62% | 56.9m | 22.1m | 35.1m | 52.0m | 79.6 | 4,827 | 7,900 | 9,988 | 505 | 79.8% | 4.0 | 2393 s | 4 |
| #14 | Block Finite-Diff SGD (`ps_block_sgd`) | Direct Policy Search | 100% | 50% | 59.9m | 21.4m | 35.4m | 55.3m | 76.5 | 4,425 | 6,929 | 12,710 | 421 | 79.4% | 4.0 | 4092 s | 3 |
| #15 | Actor-Critic MCTS (`plan_acmcts`) | Online / POMDP Planning | 100% | 38% | 60.9m | 25.0m | 37.9m | 54.7m | 0.0 | 6,310 | 5,159 | 2,721 | 1,048 | — | — | 14059 s | 1 |
| #16 | LSPI (`rl_lspi`) | Reinforcement Learning | 100% | 25% | 66.3m | 20.4m | 47.9m | 60.8m | 70.0 | 6,410 | 6,061 | 3,916 | 1,150 | 76.0% | 5.9 | 2249 s | 3 |
| #17 | Linear Monte Carlo (`rl_mc_lin`) | Reinforcement Learning | 100% | 12% | 69.4m | 30.1m | 47.9m | 60.4m | 72.6 | 6,521 | 5,827 | 3,296 | 1,914 | 79.4% | 3.9 | 2262 s | 2 |
| #18 | Fitted Q-Iteration Trees (`rl_fqi_trees`) | Reinforcement Learning | 100% | 0% | 75.0m | 15.8m | 43.2m | 69.8m | 69.6 | 6,247 | 6,492 | 2,134 | 955 | 74.9% | 6.0 | 2670 s | 3 |
| #19 | Experience-Replay Q (`rl_replay_q`) | Reinforcement Learning | 100% | 25% | 90.4m | 50.3m | 65.2m | 83.2m | 70.0 | 6,197 | 4,787 | 2,144 | 1,093 | 75.0% | 3.0 | 2847 s | 2 |
| #20 | Linear Q-Learning (`rl_q_lin`) | Reinforcement Learning | 88% | 25% | 91.0m | 53.5m | 70.7m | 82.6m | 70.0 | 6,137 | 8,992 | 1,871 | 876 | 76.0% | 2.9 | 2922 s | 2 |
| #21 | Linear SARSA (`rl_sarsa_lin`) | Reinforcement Learning | 62% | 50% | 57.1m | 32.8m | 41.0m | 49.6m | 69.0 | 6,648 | 5,014 | 1,665 | 769 | 84.4% | 2.2 | 4178 s | 2 |
| #22 | DESPOT (`plan_despot`) | Online / POMDP Planning | 50% | 50% | 49.0m | 18.4m | 35.8m | none | 34.8 | — | — | — | — | — | — | 6022 s | 1 |
| #23 | Progressive Widening MCTS (`plan_mcts_pw`) | Online / POMDP Planning | 0% | 0% | none | none | none | none | 0.0 | — | — | — | — | — | — | 8083 s | 1 |
| #24 | Standard MCTS (`plan_mcts`) | Online / POMDP Planning | 0% | 0% | none | none | none | none | 0.0 | — | — | — | — | — | — | 7401 s | 1 |

## 2. All 24 Algorithms x 8 Round 1 Held-Out Maps (Wonder Completion Time in Minutes)

| Algorithm | glacis (chinese) | arena (generic) | ghost_lake (mongols) | valley (celts) | baltic (britons) | bog_islands (goths) | sacred_springs (franks) | graupel (aztecs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cross-Entropy Method (`ps_cem`) | 47.8m | 46.1m | 46.6m | 44.5m | 45.1m | 47.0m | 49.6m | 63.3m |
| Genetic Algorithm (`ps_genetic`) | 52.5m | 56.2m | 54.2m | 61.4m | 51.5m | 50.2m | 56.2m | 68.4m |
| Hooke-Jeeves (`ps_hooke_jeeves`) | 54.3m | 55.5m | 55.4m | 55.0m | 53.8m | 58.7m | 66.2m | 62.3m |
| POMCP (`plan_pomcp`) | 43.3m | 42.3m | 55.0m | 54.7m | 59.0m | 57.3m | 75.4m | 85.0m |
| Double Prog. Widening MCTS (`plan_mcts_dpw`) | 43.3m | 42.3m | 55.0m | 54.7m | 59.0m | 57.3m | 75.4m | 85.0m |
| TRPO (`rl_trpo`) | 41.8m | 42.3m | 51.1m | 53.0m | 59.4m | 65.0m | 76.6m | 83.0m |
| REINFORCE (`rl_reinforce`) | 41.8m | 42.3m | 51.1m | 53.0m | 59.4m | 65.0m | 76.6m | 83.0m |
| PPO (`rl_ppo`) | 41.8m | 42.3m | 51.1m | 53.0m | 59.4m | 65.0m | 76.6m | 83.0m |
| Natural Policy Gradient (`rl_natural_pg`) | 41.8m | 42.3m | 51.1m | 53.0m | 59.4m | 65.0m | 76.6m | 83.0m |
| Advantage Actor-Critic GAE (`rl_ac_gae`) | 41.8m | 42.3m | 51.1m | 53.0m | 59.4m | 65.0m | 76.6m | 83.0m |
| Tabular Q-Learning (`rl_q_tab`) | 41.8m | 42.3m | 51.1m | 53.0m | 59.4m | 65.0m | 89.3m | 92.7m |
| SPSA (`ps_spsa`) | 56.9m | 53.0m | 54.5m | 58.7m | 54.2m | 56.4m | 65.2m | 57.7m |
| Thompson Hill Climbing (`ps_hill_thompson`) | 53.1m | 62.0m | 60.3m | 55.4m | 52.2m | 52.5m | 61.1m | 58.3m |
| Block Finite-Diff SGD (`ps_block_sgd`) | 55.2m | 71.8m | 54.4m | 64.7m | 58.5m | 56.6m | 69.4m | 61.3m |
| Actor-Critic MCTS (`plan_acmcts`) | 60.1m | 46.9m | 51.1m | 47.6m | 61.7m | 63.0m | 101.6m | 98.1m |
| LSPI (`rl_lspi`) | 57.3m | 64.3m | 81.2m | 66.0m | 66.7m | 56.0m | 105.8m | 110.5m |
| Linear Monte Carlo (`rl_mc_lin`) | 57.3m | 60.3m | 67.4m | 71.3m | 73.4m | 67.2m | 90.0m | 89.6m |
| Fitted Q-Iteration Trees (`rl_fqi_trees`) | 64.6m | 73.5m | 63.1m | 63.8m | 78.6m | 76.5m | 77.0m | 86.7m |
| Experience-Replay Q (`rl_replay_q`) | 44.9m | 49.0m | 78.5m | 86.3m | 94.5m | 96.0m | 117.2m | 104.4m |
| Linear Q-Learning (`rl_q_lin`) | 53.0m | 50.5m | 80.4m | 91.0m | 103.5m | 105.8m | None | 111.8m |
| Linear SARSA (`rl_sarsa_lin`) | None | 48.9m | 53.0m | 58.5m | 75.0m | 57.1m | None | None |
| DESPOT (`plan_despot`) | 43.3m | 42.3m | 55.0m | 54.7m | None | None | None | None |
| Progressive Widening MCTS (`plan_mcts_pw`) | None | None | None | None | None | None | None | None |
| Standard MCTS (`plan_mcts`) | None | None | None | None | None | None | None | None |

## 3. Performance by Civilization Across All Tournament Rounds (Rounds 1-5 Held-Out Games)

| Civilization | Games | 2-Hour Wonder Completion Rate | Median Wonder Time | Mean Wonder Time |
| :--- | :---: | :---: | :---: | :---: |
| Khmer | 5 | 100.0% | 40.6 min | 46.6 min |
| Huns | 5 | 100.0% | 49.7 min | 50.4 min |
| Mongols | 53 | 96.2% | 52.5 min | 54.3 min |
| Chinese | 53 | 94.3% | 53.1 min | 51.0 min |
| Generic | 58 | 96.6% | 53.2 min | 52.1 min |
| Celts | 53 | 96.2% | 54.7 min | 55.7 min |
| Goths | 52 | 94.2% | 56.0 min | 58.4 min |
| Aztecs | 52 | 92.3% | 57.9 min | 64.1 min |
| Britons | 58 | 72.4% | 58.7 min | 60.3 min |
| Franks | 53 | 90.6% | 61.1 min | 65.2 min |
