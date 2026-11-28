#pragma once
#include <algorithm>
#include <string>
#include <vector>
namespace aoe {
struct MacroEnv;
// Chapter 9 of Algorithms for Decision Making. method is one of:
// receding_horizon, rollout_lookahead, forward_search, branch_and_bound,
// sparse_sampling, prior_first_scan, labeled_heuristic, prior_rollout_2, open_loop.
// Older names for the two prior-based heuristics are accepted as aliases.
void run_online_method(const std::string& method, int seed, double seconds, double tick, bool legacy,
                       const std::string& map, int n_players);

// Absolute score used by the chapter 9 planners, and an admissible ceiling on
// that score after one more macro step from `env`.
double macro_score_state(const MacroEnv& env);
double macro_score_ceiling(const MacroEnv& env);
int plan_online_action(const std::string& method, MacroEnv& env);

// Chosen macro action and the hand-written score of that choice. `value` stays
// -1e300 when no candidate was scored. Ties keep the earliest action.
struct ActionScore {
    int action = -1;
    double value = -1.0e300;
};

// `depth` prior steps after the candidate, then macro_score_state.
// plan_online_action("rollout_lookahead") uses depth 3. Depth 1 is one
// continuation step: one-order rollout under the current prior.
ActionScore scored_rollout_lookahead(MacroEnv& env, int depth);

// Candidate, then the best legal next action, then macro_score_state.
// Same action as plan_online_action("forward_search").
ActionScore scored_forward_search(MacroEnv& env);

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
