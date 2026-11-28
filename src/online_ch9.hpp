#pragma once
#include <string>
#include <vector>
namespace aoe {
// Chapter 9 of Algorithms for Decision Making. method is one of:
// receding_horizon, rollout_lookahead, forward_search, branch_and_bound,
// sparse_sampling, prior_first_scan, labeled_heuristic, prior_rollout_2, open_loop.
// Older names for the two prior-based heuristics are accepted as aliases.
void run_online_method(const std::string& method, int seed, double seconds, double tick, bool legacy,
                       const std::string& map, int n_players);

// Score every fixed sequence from `actions`, repeated `depth` times. The action
// list is the one captured at the decision. Rollouts may end early, but a
// simulated state never supplies a new action list. Ties keep the earliest
// sequence. Returns that sequence's first action, or -1 when `actions` is empty.
template <class State, class Step, class Done, class Score>
int best_open_loop_first(const std::vector<int>& actions, int depth, const State& root, Step step, Done done,
                         Score score) {
    if (actions.empty() || depth <= 0) return -1;
    if (done(root)) return actions.front();
    int best_first = actions.front();
    double best_score = -1.0e300;
    auto search = [&](auto& search, const State& state, int depth_left, int first) -> void {
        if (depth_left == 0 || done(state)) {
            double value = score(state);
            if (first >= 0 && value > best_score) {
                best_score = value;
                best_first = first;
            }
            return;
        }
        for (int action : actions) {
            State next = step(state, action);
            search(search, next, depth_left - 1, first < 0 ? action : first);
        }
    };
    search(search, root, depth, -1);
    return best_first;
}
}
