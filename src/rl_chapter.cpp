#include "rl_chapter.hpp"
#include "policy.hpp"
#include "snapshot.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace aoe {
namespace {

// Chapters 16 and 17 assume a small fully observed discrete MDP. This game's
// macro controller is a long-horizon economy with about 60 actions. The discrete
// state below is a binning of the macro observation the controller already sees
// (stocks, age, building flags, time). Fog stays the simulator's fog: features
// and gather targets only use explored resources. The Dirichlet belief in the
// Bayesian methods is a belief over transition parameters of that discrete
// observation, which is the model belief in section 16.4, not a belief over a
// hidden map.
//
// Discount is 0.99 so value iteration on the learned model contracts. The book
// leaves gamma as a property of the MDP. epsilon-greedy uses 0.1, the value in
// the chapter's simulation examples. Ties break toward the macro prior.
//
// Reward shaping uses the potential F = gamma * beta(s') - beta(s) from section
// 17.5, with beta = age index plus one if the Wonder is finished.
// Gradient Q-learning scales the step the way scale_gradient(..., 1) does:
// the update vector is capped at L2 norm 1, then multiplied by the learning rate.
// Experience replay follows algorithm 17.6: a fixed buffer, and a gradient step
// from a uniform minibatch once the buffer is full.
// Bayes-adaptive planning cannot run value iteration on the continuous belief.
// The action is a depth-2 backup of the belief Bellman equation, using the
// Dirichlet mean as P(s'|s,b,a). Posterior sampling draws one categorical
// transition model from that Dirichlet and runs value iteration on the sample.
// R is not known up front, so the sampled model uses the observed mean reward.

constexpr double kGamma = 0.99;
constexpr double kEps = 0.1;
constexpr double kAlpha = 0.2;
constexpr double kRmax = 1.0;
constexpr int kRmaxVisits = 3;
constexpr int kRandSweeps = 8;
constexpr int kPrioSweeps = 8;
constexpr double kLambda = 0.8;
constexpr double kGradAlpha = 0.05;
constexpr int kReplayCap = 32;
constexpr int kReplayBatch = 8;
constexpr int kReplayDrop = 4;

struct SA {
    uint64_t s = 0;
    int a = 0;
    bool operator==(const SA& o) const { return s == o.s && a == o.a; }
};
struct SAHash {
    size_t operator()(const SA& x) const {
        return std::hash<uint64_t>{}(x.s) ^ (static_cast<size_t>(x.a) * 0x9e3779b97f4a7c15ULL);
    }
};

int bin_of(double x, double step, int cap) {
    if (x < 0) x = 0;
    int b = static_cast<int>(x / step);
    if (b < 0) b = 0;
    if (b > cap) b = cap;
    return b;
}

uint64_t observe(const MacroEnv& env) {
    const Simulation& sim = env.sim;
    const Player& p = sim.players[1];
    int age = p.age == "feudal" ? 1 : p.age == "castle" ? 2 : p.age == "imperial" ? 3 : 0;
    int nv = 0;
    for (int id : sim.villagers.order)
        if (const Villager* v = sim.villagers.get(id); v && v->owner == 1) ++nv;
    auto has = [&](const char* kind) {
        for (int id : sim.world.buildings.order) {
            const Building* b = sim.world.buildings.get(id);
            if (b && b->owner == 1 && b->complete() && b->kind == kind) return 1;
        }
        return 0;
    };
    uint64_t key = 0;
    int shift = 0;
    auto put = [&](int v, int bits) {
        key |= (static_cast<uint64_t>(v) & ((1ULL << bits) - 1)) << shift;
        shift += bits;
    };
    put(age, 2);
    put(bin_of(nv, 5, 15), 4);
    put(bin_of(p.stock[0], 200, 15), 4);
    put(bin_of(p.stock[1], 200, 15), 4);
    put(bin_of(p.stock[2], 200, 15), 4);
    put(bin_of(p.stock[3], 200, 15), 4);
    put(has("town_center"), 1);
    put(has("lumber_camp"), 1);
    put(has("mill"), 1);
    put(has("barracks"), 1);
    put(has("blacksmith"), 1);
    put(has("market"), 1);
    put(has("dock"), 1);
    put(has("university") || has("monastery"), 1);
    put(p.wonder_done_at >= 0 ? 1 : 0, 1);
    put(bin_of(sim.time, 600, 7), 3);
    return key;
}

double beta_of(const Simulation& sim) {
    const Player& p = sim.players[1];
    double b = p.age == "feudal" ? 1 : p.age == "castle" ? 2 : p.age == "imperial" ? 3 : 0;
    if (p.wonder_done_at >= 0) b += 1;
    return b;
}

struct Model {
    int A = 0;
    std::unordered_map<SA, std::unordered_map<uint64_t, int>, SAHash> N;
    std::unordered_map<SA, double, SAHash> rho;
    std::unordered_map<SA, int, SAHash> visits;
    std::unordered_map<uint64_t, double> U;
    std::unordered_map<SA, double, SAHash> Q;
    std::unordered_map<SA, double, SAHash> trace;
    std::vector<uint64_t> states;
    std::unordered_map<uint64_t, int> state_pos;
    // prioritized sweeping queue: state -> priority
    std::unordered_map<uint64_t, double> pq;
    std::vector<double> theta;
    int F = 0;
    struct Exp {
        std::vector<double> phi, phi2;
        int a = 0;
        double r = 0;
        std::vector<int> next_legal;
        bool terminal = false;
    };
    std::vector<Exp> replay;
    int replay_updates = 0;
    struct DynaTransition { double reward; uint64_t next; std::vector<int> legal; bool terminal; };
    std::unordered_map<SA, DynaTransition, SAHash> dyna_model;
    std::vector<SA> dyna_keys;
    int dyna_updates = 0;
    int steps = 0;
    double last_grad = 0;
};

void remember(Model& m, uint64_t s) {
    if (m.state_pos.count(s)) return;
    m.state_pos[s] = static_cast<int>(m.states.size());
    m.states.push_back(s);
}

int count_sa(const Model& m, uint64_t s, int a) {
    auto it = m.visits.find(SA{s, a});
    return it == m.visits.end() ? 0 : it->second;
}

void add_transition(Model& m, uint64_t s, int a, double r, uint64_t s2) {
    remember(m, s);
    remember(m, s2);
    SA key{s, a};
    m.N[key][s2] += 1;
    m.rho[key] += r;
    m.visits[key] += 1;
}

double lookahead_ml(const Model& m, uint64_t s, int a, bool rmax) {
    int n = count_sa(m, s, a);
    if (rmax && n < kRmaxVisits) return kRmax / (1.0 - kGamma);
    if (n <= 0) return 0;
    SA key{s, a};
    double q = m.rho.at(key) / n;
    auto it = m.N.find(key);
    if (it == m.N.end()) return q;
    for (auto& suc : it->second) {
        double u = 0;
        auto ut = m.U.find(suc.first);
        if (ut != m.U.end()) u = ut->second;
        q += kGamma * (static_cast<double>(suc.second) / n) * u;
    }
    return q;
}

double lookahead_dirichlet(const Model& m, uint64_t s, int a) {
    int n = count_sa(m, s, a);
    if (n <= 0) return 0;
    SA key{s, a};
    auto it = m.N.find(key);
    if (it == m.N.end() || it->second.empty()) return m.rho.at(key) / n;
    double mass = 0;
    for (auto& suc : it->second) mass += suc.second + 1.0;
    double q = m.rho.at(key) / n;
    for (auto& suc : it->second) {
        double u = 0;
        auto ut = m.U.find(suc.first);
        if (ut != m.U.end()) u = ut->second;
        q += kGamma * ((suc.second + 1.0) / mass) * u;
    }
    return q;
}

void backup_state(Model& m, uint64_t s, bool rmax, bool dirichlet) {
    double best = 0;
    bool any = false;
    for (int a = 0; a < m.A; ++a) {
        double q = dirichlet ? lookahead_dirichlet(m, s, a) : lookahead_ml(m, s, a, rmax);
        if (!rmax && !dirichlet && count_sa(m, s, a) <= 0) continue;
        if (!any || q > best) {
            best = q;
            any = true;
        }
    }
    if (any) m.U[s] = best;
}

void value_iteration(Model& m, bool rmax, bool dirichlet, int sweeps) {
    for (int k = 0; k < sweeps; ++k)
        for (uint64_t s : m.states) backup_state(m, s, rmax, dirichlet);
}

void randomized_update(Model& m, uint64_t s, PyRandom& rng) {
    backup_state(m, s, false, false);
    if (m.states.empty()) return;
    for (int i = 0; i < kRandSweeps; ++i) {
        int j = static_cast<int>(rng.randint(0, static_cast<int>(m.states.size()) - 1));
        backup_state(m, m.states[j], false, false);
    }
}

void prioritized_update(Model& m, uint64_t s) {
    double before = 0;
    auto it = m.U.find(s);
    if (it != m.U.end()) before = it->second;
    backup_state(m, s, false, false);
    double after = m.U.count(s) ? m.U[s] : 0;
    double delta = std::fabs(after - before);
    for (uint64_t pred : m.states) {
        for (int a = 0; a < m.A; ++a) {
            auto nit = m.N.find(SA{pred, a});
            if (nit == m.N.end()) continue;
            auto sit = nit->second.find(s);
            if (sit == nit->second.end()) continue;
            int n = count_sa(m, pred, a);
            if (n <= 0) continue;
            double priority = (static_cast<double>(sit->second) / n) * delta;
            if (priority > 0) m.pq[pred] = std::max(m.pq.count(pred) ? m.pq[pred] : 0, priority);
        }
    }
    m.pq[s] = 1e300;
    for (int i = 0; i < kPrioSweeps; ++i) {
        if (m.pq.empty()) break;
        uint64_t pick = m.pq.begin()->first;
        double best = -1;
        for (auto& kv : m.pq)
            if (kv.second > best) {
                best = kv.second;
                pick = kv.first;
            }
        m.pq.erase(pick);
        double u0 = m.U.count(pick) ? m.U[pick] : 0;
        backup_state(m, pick, false, false);
        double u1 = m.U.count(pick) ? m.U[pick] : 0;
        double d = std::fabs(u1 - u0);
        if (d <= 0) continue;
        for (uint64_t pred : m.states) {
            for (int a = 0; a < m.A; ++a) {
                auto nit = m.N.find(SA{pred, a});
                if (nit == m.N.end()) continue;
                auto sit = nit->second.find(pick);
                if (sit == nit->second.end()) continue;
                int n = count_sa(m, pred, a);
                if (n <= 0) continue;
                double priority = (static_cast<double>(sit->second) / n) * d;
                if (priority > 0) m.pq[pred] = std::max(m.pq.count(pred) ? m.pq[pred] : 0, priority);
            }
        }
    }
}

double gamma_int(int shape, PyRandom& rng) {
    double sum = 0;
    for (int i = 0; i < std::max(shape, 1); ++i) {
        double u = std::max(rng.random(), 1e-12);
        sum += -std::log(u);
    }
    return sum;
}

double lookahead_sample(const Model& m, const std::unordered_map<SA, std::unordered_map<uint64_t, double>, SAHash>& T,
                        uint64_t s, int a) {
    int n = count_sa(m, s, a);
    if (n <= 0) return 0;
    double q = m.rho.at(SA{s, a}) / n;
    auto it = T.find(SA{s, a});
    if (it == T.end()) return q;
    for (auto& suc : it->second) {
        double u = m.U.count(suc.first) ? m.U.at(suc.first) : 0;
        q += kGamma * suc.second * u;
    }
    return q;
}

void posterior_solve(Model& m, PyRandom& rng) {
    std::unordered_map<SA, std::unordered_map<uint64_t, double>, SAHash> T;
    for (auto& kv : m.N) {
        double mass = 0;
        std::vector<std::pair<uint64_t, double>> draws;
        for (auto& suc : kv.second) {
            double g = gamma_int(suc.second + 1, rng);
            draws.push_back({suc.first, g});
            mass += g;
        }
        if (mass <= 0) continue;
        for (auto& d : draws) T[kv.first][d.first] = d.second / mass;
    }
    for (int sweep = 0; sweep < 15; ++sweep) {
        for (uint64_t s : m.states) {
            double best = 0;
            bool any = false;
            for (int a = 0; a < m.A; ++a) {
                if (count_sa(m, s, a) <= 0) continue;
                double q = lookahead_sample(m, T, s, a);
                if (!any || q > best) {
                    best = q;
                    any = true;
                }
            }
            if (any) m.U[s] = best;
        }
    }
}

double q_get(const Model& m, uint64_t s, int a) {
    auto it = m.Q.find(SA{s, a});
    return it == m.Q.end() ? 0 : it->second;
}

double max_q(const Model& m, uint64_t s, const std::vector<int>& legal) {
    double best = 0;
    bool any = false;
    for (int a : legal) {
        double q = q_get(m, s, a);
        if (!any || q > best) {
            best = q;
            any = true;
        }
    }
    return any ? best : 0;
}

int eps_greedy_q(const Model& m, uint64_t s, const std::vector<int>& legal, int prior, PyRandom& rng) {
    if (legal.empty()) return 0;
    if (rng.random() < kEps) return legal[static_cast<int>(rng.randint(0, static_cast<int>(legal.size()) - 1))];
    double best = q_get(m, s, legal.front());
    int act = legal.front();
    for (int a : legal) {
        double q = q_get(m, s, a);
        if (q > best + 1e-12 || (std::fabs(q - best) <= 1e-12 && a == prior)) {
            best = q;
            act = a;
        }
    }
    return act;
}

int greedy_model(const Model& m, uint64_t s, const std::vector<int>& legal, int prior, bool rmax, bool dirichlet,
                 PyRandom& rng, bool explore) {
    if (legal.empty()) return 0;
    if (explore && rng.random() < kEps)
        return legal[static_cast<int>(rng.randint(0, static_cast<int>(legal.size()) - 1))];
    double best = 0;
    int act = legal.front();
    bool any = false;
    for (int a : legal) {
        double q = dirichlet ? lookahead_dirichlet(m, s, a) : lookahead_ml(m, s, a, rmax);
        if (!any || q > best + 1e-12 || (std::fabs(q - best) <= 1e-12 && a == prior)) {
            best = q;
            act = a;
            any = true;
        }
    }
    return act;
}

double depth2_bayes(const Model& m, uint64_t s, int a) {
    // One-step mean lookahead, then a greedy backup at each observed successor.
    int n = count_sa(m, s, a);
    if (n <= 0) return 0;
    SA key{s, a};
    auto it = m.N.find(key);
    if (it == m.N.end()) return m.rho.at(key) / n;
    double mass = 0;
    for (auto& suc : it->second) mass += suc.second + 1.0;
    double q = m.rho.at(key) / n;
    for (auto& suc : it->second) {
        double cont = 0;
        bool any = false;
        for (int ap = 0; ap < m.A; ++ap) {
            double q2 = lookahead_dirichlet(m, suc.first, ap);
            if (!any || q2 > cont) {
                cont = q2;
                any = true;
            }
        }
        q += kGamma * ((suc.second + 1.0) / mass) * (any ? cont : 0);
    }
    return q;
}

int linear_act(const Model& m, const std::vector<double>& phi, const std::vector<int>& legal, int prior, PyRandom& rng) {
    if (legal.empty()) return 0;
    if (rng.random() < kEps) return legal[static_cast<int>(rng.randint(0, static_cast<int>(legal.size()) - 1))];
    auto q_of = [&](int a) {
        double z = 0;
        for (int f = 0; f < m.F; ++f) z += m.theta[a * m.F + f] * phi[f];
        return z;
    };
    int act = legal.front();
    double best = q_of(act);
    for (int a : legal) {
        double q = q_of(a);
        if (q > best + 1e-12 || (std::fabs(q - best) <= 1e-12 && a == prior)) {
            best = q;
            act = a;
        }
    }
    return act;
}

void linear_update(Model& m, const std::vector<double>& phi, int a, double target) {
    double q = 0;
    for (int f = 0; f < m.F; ++f) q += m.theta[a * m.F + f] * phi[f];
    double td = target - q;
    std::vector<double> step(m.F);
    double n2 = 0;
    for (int f = 0; f < m.F; ++f) {
        step[f] = td * phi[f];
        n2 += step[f] * step[f];
    }
    double nrm = std::sqrt(n2);
    m.last_grad = nrm;
    if (nrm > 1) {
        for (double& x : step) x /= nrm;
    }
    for (int f = 0; f < m.F; ++f) m.theta[a * m.F + f] += kGradAlpha * step[f];
}

const char* kMethods[] = {"ml_full",           "ml_randomized", "prioritized_sweeping", "rmax",
                          "bayesian_mdp",      "bayes_adaptive", "posterior_sampling",   "q_learning",
                          "sarsa",             "sarsa_lambda",   "reward_shaping",       "gradient_q",
                          "replay_q", "prioritized_replay_q", "dyna_q"};

bool known_method(const std::string& method) {
    for (const char* name : kMethods)
        if (method == name) return true;
    return false;
}

}  // namespace

void run_chapter_method(const std::string& method, int seed, double seconds, double tick, bool legacy,
                        const std::string& map, const std::string& mechanics_path, int n_players) {
    if (!known_method(method)) throw std::runtime_error("unknown chapter method " + method);
    MacroEnv env(seed, seconds, tick, legacy, mechanics_path, map, n_players);
    env.interval = 30;
    env.enable_wonder(seconds);
    Model model;
    model.A = static_cast<int>(macro_action_names().size());
    auto phi0 = macro_features(env);
    model.F = static_cast<int>(phi0.size());
    model.theta.assign(model.A * model.F, 0);
    PyRandom rng(static_cast<long long>(seed) + 17);
    bool rmax = method == "rmax";
    bool dirichlet = method == "bayesian_mdp" || method == "bayes_adaptive";
    bool shaped = method == "reward_shaping";
    bool linear = method == "gradient_q" || method == "replay_q" || method == "prioritized_replay_q";
    uint64_t s = observe(env);
    remember(model, s);
    std::vector<int> legal = env.legal_indices();
    int prior = env.prior_index();
    int a = 0;
    if (method == "q_learning" || method == "dyna_q" || method == "sarsa" || method == "sarsa_lambda" || shaped)
        a = eps_greedy_q(model, s, legal, prior, rng);
    else if (linear)
        a = linear_act(model, phi0, legal, prior, rng);
    else if (method == "bayes_adaptive") {
        double best = 0;
        a = legal.empty() ? 0 : legal.front();
        bool any = false;
        for (int cand : legal) {
            double q = depth2_bayes(model, s, cand);
            if (!any || q > best) {
                best = q;
                a = cand;
                any = true;
            }
        }
    } else
        a = greedy_model(model, s, legal, prior, rmax, dirichlet, rng, method != "rmax" && method != "posterior_sampling");

    SA last{s, a};
    double last_r = 0;
    bool have_last = false;
    std::vector<double> last_phi = phi0;
    while (!env.done && env.sim.time + 1e-9 < seconds) {
        double b0 = beta_of(env.sim);
        double r = env.step(a);
        double b1 = beta_of(env.sim);
        if (shaped) r += kGamma * b1 - b0;
        uint64_t s2 = observe(env);
        legal = env.legal_indices();
        prior = env.prior_index();
        auto phi = macro_features(env);
        add_transition(model, s, a, r, s2);
        ++model.steps;
        int a2 = a;
        if (method == "ml_full") {
            value_iteration(model, false, false, 15);
            a2 = greedy_model(model, s2, legal, prior, false, false, rng, true);
        } else if (method == "ml_randomized") {
            randomized_update(model, s, rng);
            a2 = greedy_model(model, s2, legal, prior, false, false, rng, true);
        } else if (method == "prioritized_sweeping") {
            prioritized_update(model, s);
            a2 = greedy_model(model, s2, legal, prior, false, false, rng, true);
        } else if (method == "rmax") {
            value_iteration(model, true, false, 10);
            a2 = greedy_model(model, s2, legal, prior, true, false, rng, false);
        } else if (method == "bayesian_mdp") {
            value_iteration(model, false, true, 10);
            a2 = greedy_model(model, s2, legal, prior, false, true, rng, false);
        } else if (method == "posterior_sampling") {
            posterior_solve(model, rng);
            a2 = greedy_model(model, s2, legal, prior, false, false, rng, false);
        } else if (method == "bayes_adaptive") {
            double best = 0;
            a2 = legal.empty() ? 0 : legal.front();
            bool any = false;
            for (int cand : legal) {
                double q = depth2_bayes(model, s2, cand);
                if (!any || q > best) {
                    best = q;
                    a2 = cand;
                    any = true;
                }
            }
        } else if (method == "dyna_q") {
            SA current{s, a};
            double target = r + (env.done ? 0.0 : kGamma * max_q(model, s2, legal));
            model.Q[current] += kAlpha * (target - q_get(model, s, a));
            if (!model.dyna_model.count(current)) model.dyna_keys.push_back(current);
            model.dyna_model[current] = {r, s2, legal, env.done};
            for (int update = 0; update < 5; ++update) {
                const SA sampled = model.dyna_keys[static_cast<size_t>(
                    rng.randint(0, static_cast<int>(model.dyna_keys.size()) - 1))];
                const auto& transition = model.dyna_model.at(sampled);
                double simulated = transition.reward +
                    (transition.terminal ? 0.0 : kGamma * max_q(model, transition.next, transition.legal));
                model.Q[sampled] += kAlpha * (simulated - q_get(model, sampled.s, sampled.a));
                ++model.dyna_updates;
            }
            a2 = eps_greedy_q(model, s2, legal, prior, rng);
        } else if (method == "q_learning" || shaped) {
            double target = r + kGamma * max_q(model, s2, legal);
            SA key{s, a};
            model.Q[key] += kAlpha * (target - q_get(model, s, a));
            a2 = eps_greedy_q(model, s2, legal, prior, rng);
        } else if (method == "sarsa" || method == "sarsa_lambda") {
            a2 = eps_greedy_q(model, s2, legal, prior, rng);
            double td = r + kGamma * q_get(model, s2, a2) - q_get(model, s, a);
            if (method == "sarsa") {
                SA key{s, a};
                model.Q[key] += kAlpha * td;
            } else {
                SA key{s, a};
                model.trace[key] += 1;
                std::vector<SA> drop;
                for (auto& kv : model.trace) {
                    model.Q[kv.first] += kAlpha * td * kv.second;
                    kv.second *= kGamma * kLambda;
                    if (kv.second < 1e-4) drop.push_back(kv.first);
                }
                for (auto& k : drop) model.trace.erase(k);
            }
            have_last = false;
        } else if (method == "gradient_q") {
            double target = r;
            double mx = 0;
            bool any = false;
            for (int cand : legal) {
                double z = 0;
                for (int f = 0; f < model.F; ++f) z += model.theta[cand * model.F + f] * phi[f];
                if (!any || z > mx) {
                    mx = z;
                    any = true;
                }
            }
            if (any) target += kGamma * mx;
            linear_update(model, last_phi, a, target);
            a2 = linear_act(model, phi, legal, prior, rng);
            last_phi = phi;
        } else if (method == "prioritized_replay_q") {
            Model::Exp exp;
            exp.phi = last_phi;
            exp.phi2 = phi;
            exp.a = a;
            exp.r = r;
            exp.next_legal = legal;
            exp.terminal = env.done;
            model.replay.push_back(std::move(exp));
            if (static_cast<int>(model.replay.size()) >= kReplayCap) {
                constexpr double priority_alpha = 0.6;
                constexpr double importance_beta = 0.4;
                constexpr double priority_epsilon = 1e-6;
                for (int g = 0; g < kReplayBatch; ++g) {
                    std::vector<double> deltas, weights;
                    double total = 0;
                    for (const auto& sample : model.replay) {
                        double current = 0;
                        for (int f = 0; f < model.F; ++f)
                            current += model.theta[sample.a * model.F + f] * sample.phi[f];
                        double next = 0;
                        bool have_next = false;
                        if (!sample.terminal) for (int candidate : sample.next_legal) {
                            double value = 0;
                            for (int f = 0; f < model.F; ++f)
                                value += model.theta[candidate * model.F + f] * sample.phi2[f];
                            if (!have_next || value > next) { next = value; have_next = true; }
                        }
                        double delta = sample.r + kGamma * next - current;
                        deltas.push_back(delta);
                        weights.push_back(std::pow(std::fabs(delta) + priority_epsilon, priority_alpha));
                        total += weights.back();
                    }
                    double draw = rng.uniform(0, total);
                    size_t selected = 0;
                    while (selected + 1 < weights.size() && draw >= weights[selected]) {
                        draw -= weights[selected++];
                    }
                    const double min_weight = *std::min_element(weights.begin(), weights.end());
                    const double correction = std::pow(min_weight / weights[selected], importance_beta);
                    const auto& sample = model.replay[selected];
                    double current = 0;
                    for (int f = 0; f < model.F; ++f)
                        current += model.theta[sample.a * model.F + f] * sample.phi[f];
                    linear_update(model, sample.phi, sample.a, current + correction * deltas[selected]);
                    ++model.replay_updates;
                }
                int drop = std::min(kReplayDrop, static_cast<int>(model.replay.size()));
                model.replay.erase(model.replay.begin(), model.replay.begin() + drop);
            }
            a2 = linear_act(model, phi, legal, prior, rng);
            last_phi = phi;
        } else if (method == "replay_q") {
            Model::Exp exp;
            exp.phi = last_phi;
            exp.phi2 = phi;
            exp.a = a;
            exp.r = r;
            model.replay.push_back(std::move(exp));
            if (static_cast<int>(model.replay.size()) >= kReplayCap) {
                for (int g = 0; g < kReplayBatch; ++g) {
                    int j = static_cast<int>(rng.randint(0, static_cast<int>(model.replay.size()) - 1));
                    const Model::Exp& e = model.replay[j];
                    double mx = 0;
                    bool any = false;
                    for (int cand = 0; cand < model.A; ++cand) {
                        double z = 0;
                        for (int f = 0; f < model.F; ++f) z += model.theta[cand * model.F + f] * e.phi2[f];
                        if (!any || z > mx) {
                            mx = z;
                            any = true;
                        }
                    }
                    linear_update(model, e.phi, e.a, e.r + kGamma * (any ? mx : 0));
                }
                int drop = std::min(kReplayDrop, static_cast<int>(model.replay.size()));
                model.replay.erase(model.replay.begin(), model.replay.begin() + drop);
            }
            a2 = linear_act(model, phi, legal, prior, rng);
            last_phi = phi;
        }
        s = s2;
        a = a2;
        if (env.sim.players[1].wonder_done_at >= 0) break;
    }
    if ((method == "sarsa" || method == "sarsa_lambda") && have_last) {
        double td = last_r - q_get(model, last.s, last.a);
        if (method == "sarsa") model.Q[last] += kAlpha * td;
        else {
            model.trace[last] += 1;
            for (auto& kv : model.trace) model.Q[kv.first] += kAlpha * td * kv.second;
        }
    }
    const Player& pl = env.sim.players[1];
    int nv = 0;
    for (int id : env.sim.villagers.order)
        if (const Villager* v = env.sim.villagers.get(id); v && v->owner == 1) ++nv;
    int tc = 0;
    for (int id : env.sim.world.buildings.order) {
        const Building* b = env.sim.world.buildings.get(id);
        if (b && b->owner == 1 && b->kind == "town_center" && b->complete()) ++tc;
    }
    std::cout << "method " << method << "\n";
    std::cout << "age " << pl.age << "\n";
    std::cout << "villagers " << nv << "\n";
    std::cout << "population " << env.sim.population(1) << "\n";
    std::cout << "pop_cap " << env.sim.pop_cap(1) << "\n";
    std::cout << "town_center " << tc << "\n";
    std::cout << "wonder_done ";
    if (pl.wonder_done_at < 0) std::cout << "none\n";
    else std::cout << pl.wonder_done_at << "\n";
    std::cout << "steps " << model.steps << "\n";
    std::cout << "states " << model.states.size() << "\n";
    std::cout << "update " << method << "\n";
    if (linear) std::cout << "grad_norm " << model.last_grad << "\n";
    if (method == "prioritized_replay_q")
        std::cout << "replay_alpha 0.6\nreplay_beta 0.4\nreplay_epsilon 1e-6\nreplay_updates "
                  << model.replay_updates << "\n";
    if (method == "dyna_q")
        std::cout << "dyna_simulated_updates " << model.dyna_updates << "\ndyna_model_pairs "
                  << model.dyna_keys.size() << "\n";
    write_end_snapshot_if_set(env.sim);
}

}  // namespace aoe
