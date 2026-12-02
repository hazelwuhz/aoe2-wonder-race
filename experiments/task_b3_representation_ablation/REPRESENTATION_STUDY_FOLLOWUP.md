# Should CEM tune a build order or learn when to override it?

This solo experiment compares two uses of the cross-entropy method (CEM). One tunes 119 settings of the economic script. The other tunes a controller that reads 27 inputs and chooses among 59 economic orders, with a preference for the script's recommendation. Each received 72 training matches per training seed. This experiment is separate from the solo-to-1v1 transfer tournament.

## Published starting policies

Both policies played the same 18 Scenario Editor map and civilization combinations with a two-game-hour deadline.

| Before training | Wonders finished | Average among finishers | Median among finishers | Average with unfinished matches counted at 120 min |
|---|---:|---:|---:|---:|
| Economic script with 119 settings | 13/18 | 63.77 min | 60.19 min | 79.39 min |
| Controller always following its default order | 11/18 | 60.99 min | 54.50 min | 83.94 min |

Both missed both Meadow starts (Dark Age, nine villagers), both CTR Monsoon starts (Feudal Age), and Mangrove Jungle seed 1 (Castle Age). The controller also missed Mangrove Jungle seed 2 (Feudal Age) and Enclosed seed 1 (Imperial Age). Every miss recorded zero Wonder progress. The end states localize the stalls. The archived records lack the action histories needed to identify their causes. The successful matches differ between groups.

After training, CEM finished 40/54 and 33/54 respectively. Across three runs the first arm gained one completion over repeating its own baseline. The second arm issued zero overrides during evaluation. The two default policies already differed before tuning. [Match records](b3_eval_games.jsonl) and [review](https://github.com/hazelwuhz/aoe2-wonder-race/issues/135#issuecomment-7337953307).

## Proposed rerun and compute estimate

1. Use the same economic script under both controllers. Verify that disabling overrides reproduces its actions, age times and finish on development maps.
2. Train the two CEM representations on the same training maps with equal budgets and three paired random seeds. Freeze each trained policy before evaluation.
3. Evaluate both on the same held-out editor scenarios and civilizations. Report completion rate, time among finishers, time capped at two hours across all matches, overrides, and paired differences. Account for map family and training seed when reporting uncertainty.

For a single comparison of frozen policies, assuming independent scenarios and different binary completion outcomes on 20% of pairs, an exact two-sided paired test at 5% significance and 80% power needs roughly 170 cases for a 10-point difference and 660 for five points. These are planning assumptions. Reusing the same maps across training seeds requires accounting for that dependence.

On a local Linux C++ build the two 18-match batches took 70.74 and 89.09 wall seconds respectively. For both arms with three training seeds, 170 evaluation cases per seed and the original 72 training matches per seed, proportional scaling gives about 75 minutes evaluating and 32 minutes training. The local build finished 14/18 and 11/18, compared with 13/18 and 11/18 in the published Windows runs. Treat the local timings as a throughput estimate and resolve the mismatch before the performance comparison.

## Separate risk-objective experiment

Mean-loss and tail-weighted CEM used the same loss per match. Tail weighting averaged the ordinary mean with the mean loss of the worst two of six training maps. Squared loss was a proposed alternative. The following calculations pair the published evaluation records by training seed, editor map and civilization. [Risk-study review](https://github.com/hazelwuhz/aoe2-wonder-race/issues/125#issuecomment-7337965498).

| Outcome across 72 paired cases | Tail-weighted compared with mean-loss CEM |
|---|---|
| Finished by two hours | 54 vs 53. Two gained finishes, one lost finish |
| Time with unfinished matches counted at 120 minutes | Faster in 7, tied in 53, slower in 12. Average 0.53 minutes saved |
| Time on the 52 pairs where both finished | Average 0.55 minutes slower. Median paired difference zero |

All observed differences in these completion and time comparisons came from training seed 202. The saved evaluation matches do not record candidate rankings at each training iteration.

## Earlier wall-clock limits

The transfer runner set an eight-minute wall limit per duel. The eight-player runner set ten minutes for up to two game hours. The curve shows the fraction of all 24 scheduled eight-player matches that returned a result by each elapsed time. The 12 stopped at ten minutes have unknown finish times. Seven matches had zero or one online planner and all returned a result. Of the 17 with two or three online planners, 12 timed out. These are eight-player pilot timings on simulator-generated maps. [Pilot report](https://github.com/hazelwuhz/aoe2-wonder-race/issues/136#issuecomment-7335018374).

![Observed completion by elapsed computer time](figures/eight_player_runtime.png)
