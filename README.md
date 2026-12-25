# Analysis and Comparison of Sequential Decision Making Algorithms in Age of Empires II Economy

To build the simulator or rerun the experiments, see [Building and running the code](docs/BUILDING.md).

<p align="center"><a href="#figure-9"><img src="docs/figures/figure-09.png" width="75%" alt="Dot plot of median Wonder completion time and 2-hour finish rate for 32 algorithms, grouped by type"></a></p>

<details>
<summary>Contents</summary>

- [Abstract](#abstract)
- [1 Introduction](#1-introduction)
- [2 Methodology](#2-methodology)
  - [2.1 Model](#21-model)
  - [2.2 Experimental Setup](#22-experimental-setup)
- [3 Results and Discussion](#3-results-and-discussion)
  - [3.1 Comparison of algorithms](#31-comparison-of-algorithms)
  - [3.2 Decision-making](#32-decision-making)
  - [3.3 Insights from optimization](#33-insights-from-optimization)
  - [3.4 Analysis of variance](#34-analysis-of-variance)
  - [3.5 Transfer of learning](#35-transfer-of-learning)
- [4 Conclusion](#4-conclusion)
  - [4.1 Summary of findings and caveats](#41-summary-of-findings-and-caveats)
  - [4.2 Future work](#42-future-work)
- [References](#references)
- [5 Appendix](#5-appendix)
  - [5.1 Author contributions and subjective reflections](#51-author-contributions-and-subjective-reflections)
  - [5.2 AI usage disclosure](#52-ai-usage-disclosure)
  - [5.3 Methodology](#53-methodology)
  - [5.4 Results and Discussion](#54-results-and-discussion)

</details>

## Abstract

In this paper, we analyse policy optimization and decision-making algorithms in the Age of Empires II game mode "Wonder Race", managing units and resources to fulfill a series of objectives. We propose a POMDP model and set up multi-stage tournaments for comparing algorithms to minimise overall objective completion time, evaluating our approaches considered based on numerical benchmarks with empirical reasoning.

## 1 Introduction

Real-time strategy games involve complex decision-making, as players strategically direct units to perform a variety of tasks to achieve certain long-term goals [[2](#ref-2)]. In this paper, we focus on the economic aspect of Age of Empires II (AoE II) by analysing agents playing "Wonder Race" mode, which involves expending resources to create villagers and buildings and using these units to collect more resources, fulfilling intermediate objectives before unlocking the final goal of building a Wonder. In the single-player version, the agent tries to complete the final objective in as little time as possible, while the multiplayer version involves several agents competing to win by finishing first. Apart from the large time scale and wide range of possible actions available during each game, AoE II is further complicated by being played on pseudorandomly seeded maps, creating uncertainty about the locations of resources. While AI agents for AoE II exist, they rely on rules-based scripts and have trouble with special scenarios. Alternatively, the reinforcement algorithm AlphaStar has achieved impressive performance playing Starcraft, another real-time strategy game with incomplete information, by learning from human players and other agents [[7](#ref-7)]. Since AoE II does not natively store game states, we developed a custom gameplay simulator and visualization tool that enables AI agents to play matches on game-generated map files, allowing us to train, test, and analyse agent performance.

## 2 Methodology

### 2.1 Model

We model this game as a POMDP, with the state space containing all units, buildings, player resource stockpiles, and their current economic level — starting from Dark Age, then Feudal, Castle, and finally Imperial Age ([5.3.3](#533-pomdp-model)). Each game plays out on a map consisting of tiles which are either water (requiring travel by ship), impassable obstacles, depletable resources, or walkable and buildable. The main actions involve assigning villagers to collect food, wood, gold, and stone and store them at drop-off buildings, and spending resources to produce villagers, construct buildings, and research productive economic technologies including advancing to the next age. Players complete a sequence of age progression milestones before the final objective of constructing a building called a Wonder (which is only available in the Imperial Age).

"Fog of War" allows observations of only map tiles seen by a player's nearby units or buildings, leading to uncertainty about the locations of resources, especially for maps largely covered by water, where a player's ships can only reveal a limited distance onto shorelines before disembarking and scouting landmasses to update one's belief about whether migration to an island is worthwhile. Transitions are largely deterministic, except for pseudo-random movement of wild animals and uncertainty about the map.

Due to the complexity of the game playing out over approximately one hour on an extended map with many possible actions at each time-step, we had to modify our POMDP to make it possible to train agents on it. We compressed the state into a vector consisting mainly of resource stockpiles, villager population and assignments, and building and objective completion flags, with further quantisation for tabular methods.

Because objective completion is long-term and outside of reasonable horizons limited by computational constraints, we introduce surrogate rewards per objective. We also train two types of supervised learning models to estimate our value functions: classification for predicting the likelihood of completing a wonder, and regression to estimate the expected completion time ([5.3.2](#532-value-estimation)).

We develop a two-layer hierarchical policy, with a lower level policy running every 0.5s in simulation time to micromanage individual unit tasking and an upper level policy handling discrete macroeconomic actions such as spending resources to complete the intermediate objectives of advancing to successive ages. While direct policy search methods directly tune the parameter vector, online methods also take into account the compressed state vector to suggest macro action every 20s.

### 2.2 Experimental Setup

#### Map clustering

Rather than using all maps on every iteration, we speed up training by clustering the maps into different types and picking one from each cluster per model selection step. The input features include the rates of reaching Feudal, Castle, and Imperial Age and completing the Wonder, the amount of resources spent, the number of transport ship landings, and the percent of the map explored over a sample of rollouts. After transforming these features and applying PCA, we choose just 5 top principal components to explain over 90% of variance, and run K-means to find K clusters ([5.3.4](#534-unsupervised-clustering-of-maps)).

#### 2.2.1 Multi-Stage Tournament

##### Dataset split across map seeds

AoE II names 138 map types from which we seed 3 map instances each:

- Seed 0 is used for tuning hyperparameters and training a policy vector across maps,

- Seed 1 is then used for refining a hyperparameter set and policy vector per named map,

- Seed 2 is the hold-out set used in our final evaluation (to prevent data snooping bias).

##### Training and evaluation

To evaluate a larger number of hyperparameters, we start with the full set of algorithms, then perform successive halving based on validation scores per sample of maps to filter out the bottom half of algorithms at each step. As such, every algorithm has a fair chance on each sample of maps, but we also allow larger samples to be used in the training and validation rounds of subsequent iterations for lower standard errors when choosing between top contenders. Consequently, we are penalizing variance because the chosen algorithm's performance must be stable enough to rank in the top 50% of each iteration.

##### Execution plan

- From our map pool, 120 of the maps are split into 5 rounds of 24: 16 training maps and 8 hold-out evaluation maps. To initialize a round, we randomly draw 50 initial vectors from a uniform distribution for each map in the training set, then pick the best initial vector on the training set to use across all algorithms that enter the round.

- Each algorithm receives equal time allocation for tuning hyperparameters ([5.4.4](#544-optimization-insights)) before entering the hold-out stage. Only the top 50% of algorithms advance to each subsequent round, with a single winner determined after 5 rounds.

- The winner takes the remaining $138 - 120 = 18$ maps split into 12 validation and 6 test maps, picking one global policy vector from the 5 rounds that performs best on the validation set, after which we evaluate this single global policy on the test set.

- For each map on seed 1, we find the algorithm's best initial policy among vectors from seed 0, running R rollouts for a fine-tuned policy vector per seed 1 map.

- Finally, we perform a final evaluation on each seed 2 map using the single iterated policy from seed 1 and report on various metrics that reveal differences across maps.

##### Consideration of alternate methodologies

The following meta-strategies for improving performance were also attempted, with judgment on how they affected overall outcome metrics given equalized running time allocated by wall clock time ([5.3.5](#535-detailed-description-of-methodological-alternatives)).

1.  Randomly sample 100 weak vectors from a uniform prior at pre-screening stage to pick the best one — some algorithms struggled to improve from a badly chosen starting point, so this strategy was crucial.

2.  Run each training match for a longer period of time — 2 hours was helpful for slow-start algorithms.

3.  Running an algorithm on more maps versus more rollouts per map — reinforcement learning necessitated more maps, but policy search desired more rollouts.

4.  More randomized initial policy vectors versus longer rollouts — more initial vectors avoids local optima, but linear Q-learning needed more rollouts.

5.  Four-stage curriculum rollout from Feudal to Castle to Imperial Age to Wonder — unfruitful.

6.  Weighted sampling of parameters — Hook-Jeeves benefited from Thompson sampling, while SPSA improved with block round-robin.

7.  More actions sampled per policy decision step (for planning algorithms) — no improvement found.

## 3 Results and Discussion

### 3.1 Comparison of algorithms

#### 1-hour training solo tournament

Originally, we ran an experiment with 1 hour training and 1 hour test in game time. Although the training time was insufficient, we gathered information that was useful in preparing for the second run, where we increased the time limit to 2 hours and added 8 more algorithms to the evaluation pool based on what we learned from the first trial ([5.4.1](#541-first-single-player-tournament-strict-time-limit-of-1-hour-in-training)).

#### 2-hour training solo tournament

Although we did not have enough time to cover all topics introduced in this course, we strove to cover at least a few prominent algorithms from each general paradigm for the sake of representation and comparative discussion ([5.4.2](#542-second-single-player-tournament-increased-time-limit-of-2-hours-in-training)).

Our best-performing algorithms ran direct policy search over a 119-coordinate vector, including categorical, discrete, and continuous parameters, thus taking a macro approach on policy whose unbiased reward is decided at the end of a match. On the other hand, reinforcement learning and online planning algorithms made micro decisions from a set of 59 actions every 20 seconds (or chose to stick with the default policy) with a 1-minute lookahead rollout which must infer which of its actions contribute to rewards realized only much later, thus struggling to clear the 50-minute barrier.

The top algorithm in this experiment was the Covariance Matrix Adaptation Evolution Strategy (CMA-ES), which is known to excel on large state spaces where the objective function is high-dimensional, non-convex, and exhibiting strong covariance structure [[4](#ref-4)], which is evident among our mutually-dependent economic variables. Figures [10](#figure-10) and [11](#figure-11) show how CMA-ES both rotates and re-shapes its ellipse around the elite samples, taking an anisotropic path where the axes get stretched. Second was the Cross Entropy Method (CEM) which updates a posterior distribution from resampled elite candidates, but lacks the anisotropic step sizes and isotropic paths of CMA-ES that allow for adaptive direction and learning rate from the latter's covariance matrix. The bottom half of policy search algorithms do not account for covariance.

Tabular Q-learning faced too large a (compressed) state space and did not deviate much from the initial policy vector, while Dyna-Q suffered worse by training on noisy transitions over too small of a sample relative to the number of state-action pairs.

The policy-gradient approaches also made minimal changes on their prior and were benign, whereas linear approximation of value estimates and imitation learning upon the prior faced extrapolation error on noisy rollouts over greedy argmax of the Q-value function (i.e. "one buy/sell order at the market yielded a positive reward, so more must be better") that falsely assumed monotonicity.

Tree-based and online algorithms found optimal decisions over the short-run, but became computationally less tractable for planning at greater depths before allowing a smart prior to take over rollouts.

### 3.2 Decision-making

Recognizing that the uniform random policy was relatively unoptimized, strong-performing algorithms avoided selling food for gold (a sub-optimal action due to market trading costs), built additional farms when out of food, built more farms per mill to reduce wood costs (which was deemed a worthwhile trade-off against slightly increased dropoff distance at the cost of villager walking time), prevented too many villagers crowding around a sheep, assigned more villagers to hunt boars (from which food is gathered at faster rates), constructed more houses in advance of getting stalled in villager production by the population limit, and trained more villagers in the Feudal age early before aging up (during which no villagers can be trained) in order to accelerate faster advancement through the later Castle and Imperial Ages.

For empirical policy parameter sensitivity and action frequencies along with impacts, see [5.4.3](#543-decisions-made).

### 3.3 Insights from optimization

Least-Squares Policy Iteration (LSPI) and Simultaneous Perturbation Stochastic Approximation (SPSA) were the most sensitive to the choice of hyperparameters ([5.4.4](#544-optimization-insights)). In terms of rewards, comparing LSPI against Fitted Q-Iteration (FQI) with Extra Trees reveals that LSPI's linear approximation hacks shaped rewards by building excessive amounts of mining camps for extracting unnecessarily large amounts of gold, while FQI's decision trees inherently handle diminishing marginal returns.

For SPSA, the most influential hyperparameter was perturbation radius due to numerical error, since too small of a value on the gradient step failed to alter integer-valued parameters after rounding.

Monte Carlo with Linear Function Approximation faced instability issues with the epsilon hyperparameter for random exploration, since after deleting a building, it still received a high reward coincidentally on an easy map, but this spurious gain was carried forward; this issue could have been mitigated had we instead taken a bottom-quartile approach on rewards taken from the worst-case across multiple rollouts (e.g. four maps), although at four times the computational cost.

For juxtaposition, state-local optimization methods such as tabular Q-learning did not over-generalize across too many state-action pairs, by virtue of restricting updates to one (compressed) state at a time. This has the added benefit of localizing choice of policy per age from Dark Age to Imperial Age.

This is the reason why in the first round of our solo algorithm tournament, all softmax policy-gradient (Natural Policy Gradient, PPO, REINFORCE, TRPO) and actor-critic with GAE finished ahead, with tabular Q-learning to follow, while global function approximation (Experience Replay, FQI-trees, Linear Monte Carlo, Linear Q-Learning, Linear SARSA, LSPI) trailed by being too brittle to overfitting when their greedy extrapolation (e.g. selling more wood to buy more stone, or re-assigning villagers from other tasks to prioritize fishing and boar hunting) struggled with the small sample sizes allocated to accommodate for the large initial roster of algorithms.

Random permutation-based feature importance scores ([5.4.4](#figure-16)) we extracted from Random Forest showed that as expected, reaching previous age milestones were evinced as the best indicators of wonder completion (which can only take place after reaching the final Imperial Age). Building more farms to gather food for training additional villagers that produce economic resources and researching economic-boosting technologies also predicted completing a wonder sooner, while idle town centers and villagers (not actively producing units and collecting resources) and villagers that had to walk far distances slowed down progress.

### 3.4 Analysis of variance

Running ANOVA on a batch containing one map drawn from each cluster, we observe that for wonder completion rate, the interaction between choice of algorithm and the map explained 31% of variance while the algorithm alone explained 28%, and the civilization explained less than 1%. In terms of completion time, the percentage of variance explained was 42% for the algorithm alone, 23% between map and algorithm, 21% on the map alone, and less than 1% from the civilization picked. The joint combination of these three variables explains 71% of variance in 2-hour completion rate and 88% of variance in the completion time ([5.4.5](#545-anova)). Therefore, running all algorithms per chosen batch of maps (instead of independently choosing a random map per rollout) was essential in controlling for the confounding noise and obtaining a higher signal-to-noise ratio under limited computational constraints.

### 3.5 Transfer of learning

#### Between solo (single-player) and 1v1 (two-player) mode

A separate single-elimination tournament was carried out in which each round of the tournament updates every remaining algorithm's Elo rating. For each algorithm we have two modes, one trained in the single-player Wonder Race (solo) with a 2-hour time limit, and another trained in a two-player competition (1v1) to see which algorithm-player finished first.

1.  A batch of maps contains one map randomly sampled from each of the 6 clusters found by k-means, and a random civilization is chosen for each map; then each algorithm is trained on seeds 0 and 1 for those maps in two modes (solo and 1v1).

2.  Using seed 2 for the 6 maps per batch, we then evaluate the solo–trained algorithm in 1v1 mode against a new opponent (i.e. hold-out), as well as the 1v1-trained algorithm in a solo mode rollout.

3.  Finally, we use the 1v1 match outcomes to update the Elo rating per algorithm that was evaluated in 1v1 mode, and compare the resulting rankings with the solo-mode rankings from the previous tournament to see how closely they correlate.

4.  Note that both players decide their action simultaneously based on the current state.

At first glance ([5.4.6](#546-transfer-of-learning-1-player-mode-vs-2-player-1v1-competition)), there was no difference in median wonder completion time on 1v1 test matches between algorithms trained solo (52.5 minutes) versus those trained in the 1v1 setting (52.3 minutes), using Wilcoxon's non-parametric paired sign rank test (p=0.844, n=432). Both Pearson's linear correlation coefficient and Spearman's nonparametric rank coefficient were moderately negative as expected.

Across groups of algorithms, SPSA's gradients and CEM's distribution estimates did not transfer well from solo training (where continuous wonder completion time was measured) to the 1v1 test matches' zero-sum environment (where the response variable is binary). In particular, SPSA's median wonder completion time was highly affected by the algorithm's policy gradient sensitivity to noisy rewards in 1v1 mode.

#### 8-player free-for-all on one map versus best-of-8 solo mode outcomes

For evaluation of eight players on a single map ([5.4.7](#547-transfer-of-learning-1-player-vs-8-player-free-for-all-competition)), we compared two different scenarios: in an eight-way match where players contended for space and resources, the median Wonder completion time was 50 minutes, while for the sake of counterfactual analysis we also drew random samples of size 8 from the solo mode times and took the best-of-eight order statistic which took only 46 minutes due to lack of competition. Algorithms that adapted the best include CEM which bought only 11 resource units on average per match and sold 16 units, along with CMA-ES, whereas Isotropic Evolution and SARSA with linear approximation inefficiently wasted over 20 resource units per match by trading at the market. Amid a change in circumstances (i.e. competitive pressure), players who do not adapt their policy must suffer.

## 4 Conclusion

### 4.1 Summary of findings and caveats

In this study, we built a POMDP model on the partially observable stochastic game AoE II, showing that classical MDP algorithms for finding approximate policy solutions through optimization and online planning were able to solve an economic-only game mode that required a sequence of intermediate milestones to be completed under time constraints and limited resources.

The algorithms trained were able to take a baseline policy drawn from a uniform prior, and mutate either the parameter vector or override the default build order of actions taken, choosing commands in a simulated engine to control units, research productive technologies, and eventually reach the final objective.

The main challenge we faced was that the state and action spaces in the raw game were exponential with respect to map (environment) size and number of objects (units, buildings, natural resources), which we handled by compressed representation using features extracted from subject matter knowledge.

Unlike other real-time strategy games such as Dota and Starcraft, AoE II randomizes the initial state, and we show that while there are different roadblocks faced across maps, certain algorithms are able to handle the stochastic seeding of starting conditions at varying levels of success.

Techniques we adopted for the sake of evaluation include introducing surrogate rewards, supervised learning of classification and regression models for value estimation, running a multi-stage elimination tournament and continuing optimization only on the most promising methods, Thompson sampling of parameters, and stratified sampling of maps after PCA and K-means clustering.

Our results show insights on comparative performance of algorithms given equalized CPU-time per hyperparameter search (as a measure of optimization efficiency under limited computational budget), how the choice of policies and actions affect utility, and how different algorithms navigate the game's partially-observable state with transfer of learning across AoE civilizations, maps, and number of opponents.

### 4.2 Future work

#### 4.2.1 Scope of generalizability under computational budget constraints

Given limited computing capacity, we did not have time to cover all variants, such as map sizes larger than $120\times120$ cells, other game modes, different starting ages, and scaling the learning curve to orders of magnitude more iterations to make slower learning rates more effective. Although we rank algorithms by efficiency in our specific problem space, the No Free Lunch Theorem implies there is no "universal best" [[8](#ref-8)].

#### 4.2.2 Multi-agent adversarial games (diplomatic team games, including military combat)

Certain anti-cooperative actions such as stealing another player's resources (including both static resource nodes and herdable animals), dumping resources in the market (which affects shared prices), and building buildings or walls to block opponents are worth investigating, particularly in multiplayer team-based settings where one player's personal sacrifice can be justified if their reward is shaped to the team's overall success.

## References

1. <a id="ref-1"></a>H. Chan, A. Fern, S. Ray, N. Wilson, and C. Ventura, "Online planning for resource production in real-time strategy games," in *Proc. 17th Int. Conf. Automated Planning and Scheduling (ICAPS)*, pp. 65–72, 2007.
2. <a id="ref-2"></a>D. Churchill and M. Buro, "Build order optimization in StarCraft," in *Proc. 7th AAAI Conf. Artificial Intelligence and Interactive Digital Entertainment (AIIDE)*, vol. 7, no. 1, pp. 14–19, 2011. doi: [10.1609/aiide.v7i1.12435](https://doi.org/10.1609/aiide.v7i1.12435).
3. <a id="ref-3"></a>V. Gabillon, M. Ghavamzadeh, and B. Scherrer, "Approximate dynamic programming finally performs well in the game of Tetris," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 26, pp. 1754–1762, 2013.
4. <a id="ref-4"></a>N. Hansen, A. Auger, R. Ros, S. Finck, and P. Pošík, "Comparing results of 31 algorithms from the black-box optimization benchmarking BBOB-2009," in *Proc. 12th Annu. Conf. Companion on Genetic and Evolutionary Computation (GECCO '10)*, 2010.
5. <a id="ref-5"></a>T. Salimans, J. Ho, X. Chen, S. Sidor, and I. Sutskever, "Evolution strategies as a scalable alternative to reinforcement learning," *arXiv preprint*, 2017. arXiv: [1703.03864](https://arxiv.org/abs/1703.03864).
6. <a id="ref-6"></a>I. Szita and A. Lőrincz, "Learning Tetris using the noisy cross-entropy method," *Neural Computation*, vol. 18, no. 12, 2006.
7. <a id="ref-7"></a>O. Vinyals et al., "Grandmaster level in StarCraft II using multi-agent reinforcement learning," *Nature*, vol. 575, no. 7782, pp. 350–354, 2019. doi: [10.1038/s41586-019-1724-z](https://doi.org/10.1038/s41586-019-1724-z).
8. <a id="ref-8"></a>D. H. Wolpert and W. G. Macready, "No free lunch theorems for optimization," *IEEE Transactions on Evolutionary Computation*, vol. 1, no. 1, pp. 67–82, 1997. DOI: [10.1109/4235.585893](https://doi.org/10.1109/4235.585893).

## 5 Appendix

### 5.1 Author contributions and subjective reflections

Both authors contributed equally to this project, starting from high-level discussion of class materials (including the course textbook, in addition to lectures, problem sessions, homework assignments, and quizzes) as it relates to our topics of interest for this project to early-stage exploration of feasibility before planning out the execution and timelines. Within the collaboration, the first author in the listed order provided a more critical perspective on troubleshooting simulator bugs to ensure that our home-built version of the game engine was a reasonably authentic approximation of the commercial Age of Empires II: Definitive Edition release to the extent that is contained within our POMDP model; the second listed author was more involved in identifying gaps of coverage on scope, including the alternatives considered for the sake of methodological setup in the experiments we presented. In particular, in the article-writing process, the former contributed with a larger number of papers cited from the literature, although this was complemented by the latter's breadth of statistical techniques to bolster our rigor in the framework design. We are happy to say that we greatly enjoyed this part of the class because it allowed us to find time for collaborating on a computer science problem involving optimization with no known perfect solution, with sufficiently broad of an allowable subject matter range that we could take this back to the very game that we applied to as it shaped the way we re-considered our strategy (e.g. in cooperative campaigns and multiplayer games). All in all, each of us engaged considerably in the analysis, implementation, debugging, writing, and revision of this joint work, which was driven by self-motivation as we declare no conflict of interest or legal relationship with the Age of Empires series (which was developed by Ensemble Games and published by Microsoft Studios).

### 5.2 AI usage disclosure

We, the human authors, drove problem formulation, consideration of alternative approaches, judgement in planning the project, experimental design, choice of metrics, validation and evaluation, as well as interpretation of results; we used tools for automation of collecting maps from the commercial game (automating repetitive mouse clicks with PyAutoGUI) and generation of graphical plots (though the ideas are our original thoughts, and many manual revisions were needed even on mundane tasks as we could not rely on LLMs to make sensible figures for us, with countless bugs in the code that we had to investigate through observation — using our visualization tool, in addition to porting our trained policies into the original game engine for the sake of testing that what we've built is a reasonably close approximation of the actual, commercial Age of Empires II: Definitive Edition game — and intervene for the sake of maintaining a sane level of scientific rigor and human-guided statistical sensibility in the contextual setting of the game environment).

### 5.3 Methodology

#### 5.3.1 Reward shaping

Simple hand-crafted heuristics with coefficients based roughly on Promisory AI's Extreme level from AoE II Definitive Edition:

```math
\begin{aligned}
R_{\text{surrogate}}
  &= 257\,I(\text{Wonder completed})
     + 41\,I(\text{Imperial Age reached}) \\
  &\quad {}+ 6.6\,I(\text{Castle Age reached})
     + 4.3\,I(\text{Feudal Age reached}).
\end{aligned}
```

**Table 1:** Wonder Race objectives, typical times, and assigned surrogate rewards. Successes count how many of the 138 maps reached each objective within one hour.

| Objective | Typical Time (seconds) | Successes (out of 138) | Surrogate Reward |
| :-- | --: | --: | --: |
| *Final Objective* | | | |
| Wonder Completion | 1,800 | 7 | 257 |
| *Intermediate Milestones* | | | |
| Reach Imperial Age | 1,200 | 29 | 41 |
| Reach Castle Age | 840 | 128 | 6.6 |
| Reach Feudal Age | 600 | 138 | 4.3 |

If the agent doesn't fulfill a milestone objective within our fixed time limit (1 hour), that term carries 0 reward (effectively, time to completion is treated as infinity).

A denser PBRS of $\gamma\phi(s') - \phi(s)$ as a difference between discounted future reward and present reward, can be taken with a weighted combination of intermediate rewards, where resource amounts are weighted as $(\text{Food}) + (\text{Wood}) + 1.5(\text{Gold}) + 2(\text{Stone})$ in the following expression:

```math
\begin{aligned}
 \phi(s) =&\;0.05(\text{Number of villagers}) + 5(\text{Proportion of map explored})\\
 &+ 0.5\log(1 + \text{Total research expenditure}) + 0.3\log(1 + \text{Total resources gathered})
\end{aligned}
```

To note, the percentage of the map explored is particularly important on water-based maps requiring migration across islands, and vital to economic progress when the starting island is extremely resource-limited.

There are roughly two classes of unintended negative consequences from reward hacking:

- by producing massive amounts of villagers and gathering resources non-stop in earlier ages without ever building a wonder, mitigated by monotone transforms (log, sqrt),

- by rushing prematurely to subsequent ages while reaching wonder late, which we prevent through down-scaling earlier ages by ease of reaching them (inversely proportional to success odds).

#### 5.3.2 Value estimation

Models we considered for estimation of value and the rewards between states:

- Official game score as naive heuristic (not suitably optimized for Wonder Race),

- Age-up milestone rewards plus dense rewards from villager count and transformed features of resources collected, though we would rather not hand-tune coefficients by trial and error,

- Fitted classification and regression models, our preferred approach ([5.4.4](#figure-16)).

By training supervised learning algorithms, we also fit two models useful for predicting the value of a state:

- Classification predicts the likelihood of completing a wonder (more useful for comparing algorithms that fail to reach an end state by achieving the final objective),

- Regression estimates the mean time of completing a wonder, conditional on games where the objective was accomplished (more useful for comparing algorithms that show a high rate of wonder completion).

Ideas we considered for reward shaping include:

- Difference in expected time until wonder completion between players,

- Predicting likelihood of winning as a function of this difference.

**In 1v1 mode,** we assign a reward of $+1$ for being first to finish the wonder, $-1$ if the other player finishes first, and 0 if neither player finishes. We used a difference of completion probabilities for 1v1 instead of a ratio, because the latter would thrash under numerical stability near 0.

#### 5.3.3 POMDP model

**Table 2:** The POMDP we formulated and a breakdown of our hierarchical policy representation for Wonder Race

| Component | Mathematical Specification in Wonder Race |
| :-- | :-- |
| State space, $\mathcal{S}$ | Our game engine simulates states $s_t$ on maps between $80 \times 80$ to $120 \times 120$ tiles, encoding terrain and water passability (shallow waters by foot and ship, deep water by ship only), natural resource nodes (animals, berry bushes, and fishing spots for food; trees for wood; gold mines for gold; and stone mines for stone), each player's unit positions and remaining health (as they can be attacked by aggressive wild animals such as wolves), buildings (including resource drop-offs such as the Town Center and Mill for food; Lumber Camp for wood; Mining Camp for gold and stone; Market for trading; Dock for constructing ships; Farms as renewable food sources that cost wood to build), task queues of buildings producing units or researching economic technologies (only one can be handled at a time), resource stockpiles (food, wood, gold, and stone independently), researched technologies (which affect resource gathering rates and villager carrying capacities and unblock further economic actions), and their current age. |
| Observation space, $\mathcal{O}$ | A player's Fog-of-War observations $o_t \sim O(\cdot \mid s_t)$ are based on visible, explored (seen before but without present visibility), and unexplored grid tiles that change upon being seen within the line-of-sight radius of a player's unit (including villagers, a scout, or ships) or buildings (for instance, the Town Center has a line-of-sight that can be increased by researching certain technologies). The space is compressed into a 27-dimensional continuous feature vector for reinforcement learning algorithms and quantized into $\lvert\hat{\mathcal{S}}\rvert = 672$ discrete states for tabular methods (i.e. Tabular Q-Learning and Dyna-Q). |
| Actions $\mathcal{A}$ | Here we have a two-layer hierarchy: (i) direct Policy Search optimizes a $119$-dimensional vector with both discrete (including binary and categorical) and continuous parameters controlling a closed-loop microeconomic script for translating policy to call function hooks in the game engine at 0.5-second simulation ticks; (ii) Reinforcement Learning, Imitation Learning, and Online Planning select among 59 macroeconomic options (such as the proportion of villagers we assign to each type of task) every 20 seconds. |
| Transition model, $T(s' \mid s, a)$ | We use deterministic physics modeling coupled with pseudo-random map seeding and stochastic movement of wild animals (including huntable boar, deer, and wolves — note that boars retaliate by charging at the hunter in a straight line when attacked, deer attempt to flee away from villagers and scout when attacked, and wolves are always aggressive and chase any human unit — which return to random wandering as soon as no humans are in their proximity). |
| Reward $R$, discount $\gamma$, horizon $H$ | The primary objective is to minimize Wonder completion time within a time limit $H$ of 1 hour in our first iteration, later increased to 2 hours in our second iteration after the initial experimental tournament, with a non-discounted $\gamma = 1$ for policy search and $\gamma \in [0.95, 0.99]$ over intermediate milestones and dense surrogate rewards (for temporal-difference and actor-critic updates). |

<p align="center"><a id="figure-1"></a><img src="docs/figures/figure-01.png" width="80%" alt="Three bar charts ranking 11 one-hour predictors by Spearman correlation, for unoptimized policies, trained policies, and matches unfinished at one hour"></p>

**Figure 1:** Comparing the forecast accuracy of value estimators at the 1-hour mark based on correlation with final outcome after 2-hour completion

##### Findings

For unoptimized policies, logistic regression (Spearman correlation of 0.65) and the hand-crafted function with intermediate rewards shaped on the completion of each age-up milestone (0.63) were the best predictors of wonder completion rate in the 2-hour evaluation, as they allowed us to predict the objective on incomplete information even when a match never managed to reach a terminal state. However, for trained policies, the wonder completion rate at the 1-hour mark was itself the best predictor of out-of-sample wonder completion time (0.91). For matches still unfinished at the 1-hour mark, the random forest and gradient boosting classification models were the best predictors (0.46), while wonder completion rate and wonder completion time at 1 hour could not tell these matches apart (0.00), as none of them had completed a wonder yet.

#### 5.3.4 Unsupervised clustering of maps

In order to speed up training, instead of using all maps on every iteration, we cluster the maps into a few different types and pick one from each cluster per model selection step. The input features are rates of reaching feudal age, castle age, and imperial age; wonder completion rate; amounts of food, wood, gold, and stone spent; number of transport ship landings, and percent of map explored over a sample of rollouts.

<p align="center"><a id="figure-2"></a><img src="docs/figures/02-pca_variance_explained_138maps.png" width="100%" alt="Line and bar chart of variance explained by the principal components across 138 maps"></p>

**Figure 2:** Choosing principal components based on percentage of variance explained

##### Principal components analysis

After transforming these features and applying PCA, we chose just 5 top principal components to explain over 90% of variance, and run K-means to find K clusters.

<p align="center"><a id="figure-3"></a><img src="docs/figures/03-pca_feature_loadings_top5.png" width="90%" alt="Heatmap of standardized feature loadings for the first five principal components"></p>

**Figure 3:** The first principal component indicates general economic progress, the second principal component shows resource investment, the third principal component is map exploration through scouting (which reveals information hidden from Fog-of-War), the fourth principal component focuses on late-game status, and the fifth principal component represents an early rush into feudal age at lower diversification of resource gathering (less stone) which may stall the overall objective.

##### K-means clusters

A subjective choice of 4 clusters appears to clearly separate C0, C1, C2, C4, C3 and C5 (overlapping); the silhouette score increases after k=4.

<p align="center"><a id="figure-4"></a><img src="docs/figures/23-pca_kmeans_clusters.png" width="100%" alt="Scatter plot of 138 maps colored by k-means cluster, next to silhouette score and inertia by number of clusters"></p>

**Figure 4:** Roughly four distinct clusters can be visually identified, as the silhouette score declines up to 4 clusters before it increases beyond 5. However, for sake of having up to 6 round of elimination in the tournament, we still keep 6 clusters.

#### 5.3.5 Detailed description of methodological alternatives

1.  Elimination of weak initial vectors as a pre-screening stage

    We show the following 95% confidence intervals on the average wonder completion times after taking the best-of-N parameter vectors during pre-training.

    **Table 3:** 95% confidence intervals on wonder time over the top N parameter vectors

    | $N$ | 95% CI Lower Bound | 95% CI Upper Bound |
    | --: | --: | --: |
    | 1 | 41 minutes | 64 minutes |
    | 2 | 48 minutes | 65 minutes |
    | 3 | 50 minutes | 61 minutes |
    | 5 | 55 minutes | 63 minutes |
    | 10 | 65 minutes | 78 minutes |

    Notice that in the table above, we are taking an average over the best $K$ after training, whereas in the figure below, we are examining the policy vector before training.

    <p align="center"><a id="figure-5"></a><img src="docs/figures/figure-04.png" width="75%" alt="Line chart of held-out Wonder completion time against the number of random initial policies screened"></p>

    **Figure 5:** How the number of random parameter vectors drawn from an uninformed prior before we choose a best initial policy affects the average wonder completion time, evaluated out-of-sample.

2.  Running each trial match for a longer amount of time (between 2 to 6 hours)

    - Median wonder completion time conditional upon finishing was 1 hour and 17 minutes, while completion rate on a randomly drawn policy from the prior increased from 4.9% with a 1-hour limit, to 91.6% with 2 hours, to 92.3% with 3 hours, 93.0% with 6 hours; thus, we fix this setting to a 2-hour limit across all future experimental batches.

    - Relatively speaking, the genetic algorithm and SPSA benefited the most (improving eventual wonder completion rates by over +50% after training) with a 2-hour limit because of their slow learning rates that depend heavily on denser rewards across rollouts, in contrast to LSPI and SARSA with Linear Approximation.

3.  Running each algorithm on more maps in training and eval (e.g. 4-8 training maps, 2-4 evaluation) with varying rollouts but fixed number of total iterations across configurations

    1.  2 maps $\times$ 2 rollouts per map $\times$ 24 iterations

    2.  6 maps $\times$ 2 rollouts $\times$ 24 iterations, where each rollout picks 2 out of 6 maps randomly in a stochastic batch

    3.  6 maps $\times$ 6 rollouts per map $\times$ 8 iterations

    - Only a slight difference in wonder completion rates were found between 3 times more maps (73.3%) vs. 3 times more rollouts per map (72.2%), after controlling for the other variable.

    - For reinforcement learning algorithms, wonder completion rate increased from 74.2% to 87.5% with more maps but fewer rollouts, while policy search algorithms dropped from 43.3% to 35.0% due to not getting enough updates.

4.  More randomized initial policy vectors to choose an initial set vs. longer rollouts over a smaller set of initial vectors

    - Overall, tripling the number of initial vectors improved wonder completion rates to 71.7% relative to tripling the number of rollouts (68.9%), especially for Least-Squares Policy Iteration which quadrupled from being less prone to getting stuck in local optima. The same was true for Hill-Climbing, also prone to the same issue and greatly benefiting from more random draws.

    - The reverse was found for Q-learning with linear approximation, which is not as sensitive to overfitting and instead needs more rollouts to fit its weight coefficients.

5.  Four training maps at increasing milestones (first stage optimizing the policy to reach Feudal Age, next optimizing to reach Castle Age, then Imperial Age, and finally Wonder completion)

    - This four-stage rollout curriculum was unsuccessful, lowering wonder completion rates by 0.56%.

    - Although it reduced the training time per iteration and hereby enabled us to train on more trials, the side-effect is that we end up limiting long-term planning through myopic optimization toward shorter-term milestone objectives.

6.  Weighted sampling of parameters chosen

    - For CEM which already smoothes out policy value perturbations through distribution parameters, neither Thompson sampling, UCB1, nor sensitivity-weighted sampling and policy parameters improved policy search effectiveness over uniform random sampling. Both CEM and the genetic algorithm were hindered by Thompson sampling, which does not scale well to combinations of multi-cointegrated economic policy parameters.

    - For Hook-Jeeves, however, Thompson sampling was preferred through biased weighting of the parameters to mutate in proportion to posterior improvement frequencies.

    - With SPSA, we found that block round-robin reduced noisy interference via parameter subset selection and allowed it to isolate contributing factors for wonder completion.

7.  More actions (e.g. 2 to 8) sampled per policy decision step For planning algorithms, no improvement was found with a larger number of actions simulated.

### 5.4 Results and Discussion

#### 5.4.1 First single-player tournament (strict time limit of 1 hour in training)

<p align="center"><a id="figure-6"></a><img src="docs/figures/figure-05.png" width="100%" alt="Heatmap of Wonder completion times for 24 algorithms on 8 held-out maps"></p>

**Figure 6:** First run of the solo tournament on 24 algorithms with a 1-hour time limit in training

CEM performed well in our experimental settings due to its relative efficiency given limited samples and ability to tolerate noisy data, showing gradual monotonic improvement. It was especially effective at transporting units across islands, the critical bottleneck on water maps. That said, we noticed that (perhaps ironically) migration isn't always necessary, as both CEM and SPSA figured that it is more efficient to simply stay put on the starting island if it already has enough resources and space to gather resources and construct a wonder without having to invest in a dock and transport ship. While SPSA showed the lowest standard deviation (3.6 minutes) across rollouts compared to all other algorithms in round 1, followed by Hill-Climbing with Thompson sampling (3.8 minutes) and Hook-Jeeves (4.2 minutes), the former's gradient perturbation is smaller in magnitude and with decaying step size than CEM, so it does not make as much progress relative to the initial policy vector. Concretely, it is also worth examining the decisions made by the algorithms — while SPSA kept the default policy to keep a modest number of villagers of 23 in the Feudal Age (similar to standard build orders) and sell food for gold at the market when necessary to ensure stable advancement, CEM keeps resource management lean and refuses to trade at the market (which carries commission fees), increases Feudal Age villager count, and assigns more villagers per boar hunt, thus yielding better times overall.

<p align="center"><a id="figure-7"></a><img src="docs/figures/figure-06.png" width="75%" alt="Line chart of running 1-hour Wonder completion rate for six policy search algorithms over eight training batches"></p>

**Figure 7:** Average wonder completion rate of the direct policy search algorithms across map batches

However, we found that RL algorithms (such as Actor-Critic with GAE) improve the fastest with increased sample sizes and tend to plateau later, as apparent from training curves. In particular, TRPO and PPO won more often than CEM on land maps (up to 5 minutes faster). We cannot extrapolate based on limited data.

Between Q-learning techniques, linear approximation and experience replay showed the most variance in wonder completion times and over-farmed resources in Feudal Age and Castle Age by over-extrapolating further rewards instead of quickly clicking up to the next age, while tabular Q-learning only learned what it observed on the state itself, beating all policy-gradient methods; and although naive tabular learning generally doesn't scale well, in our code we first compressed the state space into a cardinality of 672 with a sparse table (most states in the matrix were never visited), representing the current age, number of villagers / 10 rounded, whether we have enough resources to afford researching the next age, how much time has elapsed, and whether we have any villagers who are idle right now.

For online tree-search planners from the MCTS family (including Double-Progressive Widening and POMCP), these were flexible enough to resolve hurdles such as passing 9 out of 10 water maps that require a three-step migration plan, though training improvement was limited due to our maximum search depth of 3 levels. Moreover, due to our large action space and weak priors, MCTS struggled as most action-space pairs were not visited enough times to take advantage of UCB1's exploration vs. exploitation heuristic. With most actions being only occasionally useful, the cost required by tree search to explore a reasonable fraction of actions becomes larger with a greater number of actions.

The online planning algorithms were more adaptable across some maps such as Fortified Clearing and Scandinavia relative to offline policy search, being able to flexibly override trained policies that were only appropriate on previous training runs on other maps.

<p align="center"><a id="figure-8"></a><img src="docs/figures/figure-08.png" width="100%" alt="Bar chart of median Wonder completion time by map, from Michi (fastest) to Water Nomad (slowest)"></p>

**Figure 8:** Difficulty of maps (initial state) by median Wonder Race completion times

By and far, the most difficult map overall was Water Nomad, as it combines both the Nomad condition where a player's villagers are scattered across the map on fragmented islands with no starting Town Center (a key economic building that trains villagers, our economic production unit) and difficult-to-access scarce resources, which requires complex multi-step planning with tricky trade-offs under extremely limited observable information initially, and no fast-moving scout unit with extended line-of-sight to navigate the fog-of-war.

Between civilizations, based on the small samples in this tournament, the Khmer were the easiest and most consistent to play because they did not require buildings to age up (while other civilizations need to choose whether to build a Blacksmith or Market in Feudal Age before they can research Castle Age, so they reach Castle Age more often than other civilizations), while also dropping off food immediately into the stockpile (therefore, maximum farm distance from Mills and Town Centers become largely irrelevant), thus reducing the breadth of available policy actions in our search space. Next were the Huns who do not need to build houses to support their population space, also cutting down a free parameter.

Other civilizations such as the Aztecs (+3 villager carrying capacity for resources and +50 starting gold) and the Franks (faster gathering from berry bushes) bolster the economy but do not completely eliminate progress bottlenecks, which shifts mean completion time but less so the variance.

#### 5.4.2 Second single-player tournament (increased time limit of 2 hours in training)

<p align="center"><a id="figure-9"></a><img src="docs/figures/figure-09.png" width="100%" alt="Dot plot of median Wonder completion time and 2-hour finish rate for 32 algorithms, grouped by type"></p>

**Figure 9:** From our second run of the solo tournament with a two-hour time limit per training match and per evaluation match, we group the algorithms evaluated by their type, finding that policy search through CMA-ES and CEM outperformed all others in this iteration

<p align="center"><a id="figure-10"></a><img src="docs/figures/10-opt_progression_policy_space_paths.png" width="100%" alt="Eight panels showing the optimization paths of the Cross-Entropy Method and CMA-ES at generations 1, 3, 5 and 8"></p>

**Figure 10:** Optimization paths of the top two algorithms evaluated through the first two principal components

<p align="center"><a id="figure-11"></a><img src="docs/figures/11-opt_progression_distribution_geometry.png" width="75%" alt="Line chart of sample spread for the Cross-Entropy Method and CMA-ES, with the CMA-ES elongation ratio"></p>

**Figure 11:** CMA-ES incorporated isotropic scale as well as anisotropic stretch along the ellipsoid axes through its estimated covariance matrix

#### 5.4.3 Decisions made

<p align="center"><a id="figure-12"></a><img src="docs/figures/figure-12.png" width="100%" alt="Bar charts of policy sensitivity, mutation frequency and parameter changes for the top 20 parameters"></p>

**Figure 12:** Which policy parameters were the most influential and how selected policy search algorithms changed their values

<p align="center"><a id="figure-13"></a><img src="docs/figures/figure-13a.png" width="100%" alt="Bar chart of how often reinforcement learning policies chose each action"></p>

**Figure 13:** Frequency of actions taken by reinforcement learning algorithms to override the baseline build order (prior policy)

<p align="center"><a id="figure-14"></a><img src="docs/figures/figure-13b.png" width="100%" alt="Bar chart of actions by Spearman correlation with faster Wonder completion"></p>

**Figure 14:** Effect sizes and direction of influence from actions selected by the chosen reinforcement algorithms on Wonder completion time

#### 5.4.4 Optimization insights

<p align="center"><a id="figure-15"></a><img src="docs/figures/figure-14a-pooled.png" width="100%" alt="Chart of mean Wonder completion time across hyperparameter settings for 22 algorithms"></p>

**Figure 15:** LSPI and SPSA were both highly sensitive to choice of hyperparameters — note that by controlling the amount of time allocated to each algorithm for sake of fairness in efficiency comparison, some algorithms did not get more than a single set of hyperparameters in training trials (a limitation of our study due to time constraints, which deserves scrutiny and replication in follow-up work)

<p align="center"><a id="figure-16"></a><img src="docs/figures/figure-16a.png" width="75%" alt="Bar chart of classification ROC AUC and regression error for three pairs of models"></p>

**Figure 16:** Fitted models for predicting whether the completion of a Wonder construction will finish by the 2-hour mark, and how much time it will take — note that Area Under the Curve of the Receiver Operating Characteristic is shown on the left (in blue), while regression errors are shown on the right (in tan orange)

<p align="center"><a id="figure-17"></a><img src="docs/figures/figure-16b.png" width="80%" alt="Bar chart of permutation feature importance, with highly collinear predictors in red"></p>

**Figure 17:** Pooled analysis of feature importance based on permutation; predictors highlighted in red showed high multi-collinearity with other variables (a disadvantage of additive models, i.e. Logistic Regression for classification and Ridge Regression for regression)

The best model we found for predicting whether a wonder will eventually be built before the end of a 2-hour limit is a trained random forest model. Based on the logistic regression model's coefficients, average walking distance per villager and villager idle time were the most likely indicators of failing to complete the wonder on time. On the other hand, number of villagers trained, amount of food gathered and amount of wood gathered were the most positive predictors of wonder completion rate.

<p align="center"><a id="figure-18"></a><img src="docs/figures/figure-15.png" width="100%" alt="Bar charts of random forest feature importance and correlation with Wonder speed"></p>

**Figure 18:** From feature importance scores on our Random Forest models, we identify the most important state features and how they are directionally related to the final objective of Wonder completion

#### 5.4.5 ANOVA

<p align="center"><a id="figure-19"></a><img src="docs/figures/16-suite1_factorial_32algos_28clean_a_variance.png" width="100%" alt="Bar chart of the share of variance explained by map, algorithm, civilization and their interactions"></p>

**Figure 19:** Choice of algorithm and map explained the most variance in wonder completion

<p align="center"><a id="figure-20"></a><img src="docs/figures/17-suite1_factorial_32algos_28clean_b_civilizations.png" width="80%" alt="Bar chart of median Wonder completion time for 10 civilizations"></p>

**Figure 20:** Civilization pick had only a negligible effect on the outcome, with a high coefficient of variance in each of the 10 civilizations tested

#### 5.4.6 Transfer of learning: 1-player mode vs. 2-player (1v1 competition)

<p align="center"><a id="figure-21"></a><img src="docs/figures/scatter_solo_time_vs_1v1_elo_matched.png" width="100%" alt="Scatter plot of solo Wonder completion time against 1v1 Elo rating"></p>

**Figure 21:** Clear correlation between Elo rating from two-player matches vs. median wonder completion time in single-player mode (lower Wonder time in solo matches predicts competitive win rate in 1v1 matches)

#### 5.4.7 Transfer of learning: 1-player vs. 8-player (free-for-all competition)

<p align="center"><a id="figure-22"></a><img src="docs/figures/scatter_solo_time_vs_ffa8_glicko_360.png" width="100%" alt="Scatter plot of solo Wonder completion time against 8-player Glicko rating"></p>

**Figure 22:** Correlation between single-player Wonder completion time and eight-player Glicko (handles rating uncertainty from win spikes better than Elo) is even stronger

<p align="center"><a id="figure-23"></a><img src="docs/figures/ffa8_final_360_glicko_standings_a4.png" width="100%" alt="Bar chart of 8-player free-for-all Glicko ratings for 32 algorithms"></p>

**Figure 23:** The ranking by Glicko rating from 8-player competitive games is almost equivalent to the ranking by solo wonder completion time

<p align="center"><a id="figure-24"></a><img src="docs/figures/21-ffa8_final_336_market_inflation.png" width="100%" alt="Box plots of final market prices for food, wood and stone in 8-player games"></p>

**Figure 24:** Statistically significant deviation of resource market prices in both food and stone due to competitive economics pressure between the AI players, dis-incentivizing over-use of the market by adaptive strategies due to commodity trading fees.
