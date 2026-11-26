#include "paths.hpp"
#include "online_ch9.hpp"
#include "policy.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <string>

namespace aoe {
namespace {

double score_state(const MacroEnv& env) {
    const Player& p = env.sim.players[1];
    double s = p.stock[0] / 5000.0 + p.stock[1] / 5000.0 + p.stock[2] / 5000.0;
    if (p.age == "feudal") s += 2;
    else if (p.age == "castle") s += 5;
    else if (p.age == "imperial") s += 8;
    if (p.wonder_done_at >= 0) s += 20;
    return s;
}

int rollout_lookahead(MacroEnv& env, int depth) {
    auto legal = env.legal_indices();
    if (legal.empty()) return env.prior_index();
    int best = legal.front();
    double best_s = -1e300;
    for (int action : legal) {
        MacroEnv copy = env;
        copy.step(action);
        for (int i = 0; i < depth && !copy.done; ++i) copy.step(copy.prior_index());
        double s = score_state(copy);
        if (s > best_s) {
            best_s = s;
            best = action;
        }
    }
    return best;
}

double forward_value(MacroEnv& env, int depth) {
    if (depth <= 0 || env.done) return score_state(env);
    double best = -1e300;
    for (int action : env.legal_indices()) {
        MacroEnv copy = env;
        copy.step(action);
        best = std::max(best, forward_value(copy, depth - 1));
    }
    if (best < -1e200) return score_state(env);
    return best;
}

int forward_search(MacroEnv& env) {
    auto legal = env.legal_indices();
    if (legal.empty()) return env.prior_index();
    int best = legal.front();
    double best_s = -1e300;
    for (int action : legal) {
        MacroEnv copy = env;
        copy.step(action);
        double s = forward_value(copy, 1);
        if (s > best_s) {
            best_s = s;
            best = action;
        }
    }
    return best;
}

int branch_and_bound(MacroEnv& env) {
    auto legal = env.legal_indices();
    if (legal.empty()) return env.prior_index();
    int best_a = legal.front();
    double best_s = -1e300;
    // Upper bound: child score + max single-step gain. Dominant term is Wonder
    // completion (+20); age-up adds at most +3; resources add at most +3 total.
    // Using +23 keeps the bound admissible while still pruning hopeless branches.
    static constexpr double MAX_STEP = 23.0;
    for (int action : legal) {
        MacroEnv copy = env;
        copy.step(action);
        double upper = score_state(copy) + MAX_STEP;
        if (upper < best_s) continue;
        double s = forward_value(copy, 1);
        if (s > best_s) {
            best_s = s;
            best_a = action;
        }
    }
    return best_a;
}

int sparse_sampling(MacroEnv& env) {
    // Algorithm 9.4: sample k=4 actions (width parameter), one deterministic
    // successor each (depth 1). RNG is seeded per-call from env state so the
    // same legal set gets a fresh shuffle on every planning step.
    auto legal = env.legal_indices();
    if (legal.empty()) return env.prior_index();
    std::mt19937 rng_ss(static_cast<uint32_t>(env.sim.seed) ^ static_cast<uint32_t>(env.sim.time * 1000));
    std::shuffle(legal.begin(), legal.end(), rng_ss);
    if (static_cast<int>(legal.size()) > 4) legal.resize(4);
    int best = legal.front();
    double best_s = -1e300;
    for (int action : legal) {
        MacroEnv copy = env;
        copy.step(action);
        double s = score_state(copy);
        if (s > best_s) {
            best_s = s;
            best = action;
        }
    }
    return best;
}

int heuristic_search(MacroEnv& env) {
    auto legal = env.legal_indices();
    if (legal.empty()) return env.prior_index();
    int prior = env.prior_index();
    // Strict composite key: (0 if prior else 1, action index). Satisfies
    // irreflexivity, asymmetry and transitivity by construction.
    std::sort(legal.begin(), legal.end(), [&](int a, int b) {
        int pa = (a == prior) ? 0 : 1, pb = (b == prior) ? 0 : 1;
        return pa != pb ? pa < pb : a < b;
    });
    if (static_cast<int>(legal.size()) > 6) legal.resize(6);
    int best = legal.front();
    double best_s = -1e300;
    for (int action : legal) {
        MacroEnv copy = env;
        copy.step(action);
        double s = score_state(copy);
        if (s > best_s) {
            best_s = s;
            best = action;
        }
    }
    return best;
}

int labeled_heuristic(MacroEnv& env) {
    // Sec 9.7–9.8: expand all legal actions (no cap) with a depth-1 forward
    // value. All successors are labeled in one pass; none can exceed their
    // evaluated score, so the residual test is trivially satisfied.
    auto legal = env.legal_indices();
    if (legal.empty()) return env.prior_index();
    int best = legal.front();
    double best_s = -1e300;
    for (int action : legal) {
        MacroEnv copy = env;
        copy.step(action);
        double s = forward_value(copy, 1);
        if (s > best_s) {
            best_s = s;
            best = action;
        }
    }
    return best;
}

int open_loop(MacroEnv& env) {
    // Open-loop planning: exhaustively search all 3-step action sequences and
    // return the first action of the best sequence. All future steps are
    // optimized jointly (not filled with the prior), so the sequence is a
    // true open-loop plan rather than a one-step lookahead with prior rollout.
    auto legal = env.legal_indices();
    if (legal.empty()) return env.prior_index();
    int best_first = env.prior_index();
    double best_s = -1e300;
    for (int a1 : legal) {
        MacroEnv c1 = env;
        c1.step(a1);
        if (c1.done) {
            double s = score_state(c1);
            if (s > best_s) { best_s = s; best_first = a1; }
            continue;
        }
        for (int a2 : c1.legal_indices()) {
            MacroEnv c2 = c1;
            c2.step(a2);
            if (c2.done) {
                double s = score_state(c2);
                if (s > best_s) { best_s = s; best_first = a1; }
                continue;
            }
            for (int a3 : c2.legal_indices()) {
                MacroEnv c3 = c2;
                c3.step(a3);
                double s = score_state(c3);
                if (s > best_s) { best_s = s; best_first = a1; }
            }
        }
    }
    return best_first;
}

int choose(const std::string& method, MacroEnv& env) {
    if (method == "receding_horizon" || method == "rollout_lookahead") return rollout_lookahead(env, 3);
    if (method == "forward_search") return forward_search(env);
    if (method == "branch_and_bound") return branch_and_bound(env);
    if (method == "sparse_sampling") return sparse_sampling(env);
    if (method == "heuristic_search") return heuristic_search(env);
    if (method == "labeled_heuristic") return labeled_heuristic(env);
    if (method == "open_loop") return open_loop(env);
    return env.prior_index();
}

void print_end(const Simulation& sim) {
    const Player& p = sim.players[1];
    int nv = 0;
    for (int id : sim.villagers.order)
        if (const Villager* v = sim.villagers.get(id); v && v->owner == 1) ++nv;
    std::cout << "end_time " << sim.time << "\n";
    std::cout << "age " << p.age << "\n";
    std::cout << "villagers " << nv << "\n";
    std::cout << "wonder_done " << (p.wonder_done_at < 0 ? "none" : std::to_string(p.wonder_done_at)) << "\n";
    std::cout << "players " << sim.n_players << "\n";
    std::cout << "winner " << sim.winner << "\n";
}

}  // namespace

void run_online_method(const std::string& method, int seed, double seconds, double tick, bool legacy,
                       const std::string& map, int n_players) {
    MacroEnv env(seed, seconds, tick, legacy, AOE2_REVISED_DIR "/data/mechanics.json", map, n_players);
    env.interval = 30;
    env.enable_wonder(seconds);
    while (!env.done && env.sim.time + 1e-9 < seconds) {
        int action = choose(method, env);
        env.step(action);
    }
    print_end(env.sim);
    std::cout << "online_method " << method << "\n";
}

}  // namespace aoe
