#pragma once
#include <algorithm>
#include <string>
#include <vector>
namespace aoe {
struct MacroEnv;
// Chapter 9 of Algorithms for Decision Making. method is one of:
// receding_horizon, rollout_lookahead, forward_search, branch_and_bound,
// sparse_sampling, prior_first_scan, labeled_heuristic, prior_rollout_2.
// Older names for the two prior-based heuristics are accepted as aliases.
void run_online_method(const std::string& method, int seed, double seconds, double tick, bool legacy,
                       const std::string& map, int n_players);

// Absolute score used by the chapter 9 planners, and an admissible ceiling on
// that score after one more macro step from `env`.
double macro_score_state(const MacroEnv& env);
double macro_score_ceiling(const MacroEnv& env);
int plan_online_action(const std::string& method, MacroEnv& env);

// Depth-2 branch and bound. `ceiling(child)` must be >= every score one more
// step can reach from that child. A ceiling of +infinity evaluates every action.
// Ties keep the earliest action. Empty `actions` returns -1.
template <class State, class Legal, class Step, class Done, class Score, class Ceiling>
int best_branch_and_bound(const std::vector<int>& actions, const State& root, Legal legal, Step step, Done done,
                          Score score, Ceiling ceiling) {
    if (actions.empty()) return -1;
    int best_a = actions.front();
    double best_s = -1.0e300;
    for (int action : actions) {
        State child = step(root, action);
        // 1e-8 absorbs a double rounding error in an otherwise admissible ceiling.
        if (ceiling(child) + 1e-8 < best_s) continue;
        double value;
        if (done(child)) {
            value = score(child);
        } else {
            std::vector<int> next = legal(child);
            if (next.empty()) {
                value = score(child);
            } else {
                value = -1.0e300;
                for (int second : next) value = std::max(value, score(step(child, second)));
            }
        }
        if (value > best_s) {
            best_s = value;
            best_a = action;
        }
    }
    return best_a;
}
}
