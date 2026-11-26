#pragma once
#include <string>
namespace aoe {
// Chapter 9 of Algorithms for Decision Making. method is one of:
// receding_horizon, rollout_lookahead, forward_search, branch_and_bound,
// sparse_sampling, prior_first_scan, labeled_heuristic, prior_rollout_2.
// Older names for the two prior-based heuristics are accepted as aliases.
void run_online_method(const std::string& method, int seed, double seconds, double tick, bool legacy,
                       const std::string& map, int n_players);
}
