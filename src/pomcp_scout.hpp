#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <random>
#include <utility>
#include <vector>

namespace aoe {

// Two-route Wonder Race scouting fixture used by the root-sampled POMCP.
// One hidden bit is the route that can finish the Wonder. West and east commit
// immediately. Wait reveals nothing. Scout pays for a noisy hint about which
// region holds the route. Costs and the hint model match the scouting oracle.
enum class ScoutAction : int { West = 0, East = 1, Wait = 2, Scout = 3 };
enum class ScoutObs : int { None = 0, HintWest = 1, HintEast = 2 };

constexpr int kScoutActionCount = 4;
constexpr int kScoutObsCount = 3;

struct ScoutModel {
    double west_probability = 0.5;
    double scout_accuracy = 0.9;
    bool both_routes_work = false;
    double wait_cost = 0.01;
    double scout_cost = 0.05;
};

struct ScoutParticle {
    bool west = false;
};

struct ScoutPlan {
    ScoutAction action = ScoutAction::West;
    bool expanded = false;
    std::array<int, kScoutActionCount> visits{};
    std::array<double, kScoutActionCount> total{};
};

inline const char* scout_action_name(ScoutAction action) {
    switch (action) {
    case ScoutAction::West: return "west";
    case ScoutAction::East: return "east";
    case ScoutAction::Wait: return "wait";
    case ScoutAction::Scout: return "scout";
    }
    return "unknown";
}

inline std::vector<ScoutAction> legal_scout_actions(int horizon) {
    if (horizon <= 0) return {};
    if (horizon == 1) return {ScoutAction::West, ScoutAction::East};
    return {ScoutAction::West, ScoutAction::East, ScoutAction::Wait, ScoutAction::Scout};
}

struct ScoutStep {
    double reward = 0;
    ScoutObs observation = ScoutObs::None;
    bool terminal = false;
};

// Reward uses the sampled route. The prior probability is not consulted here.
inline ScoutStep step_scout(const ScoutModel& model, ScoutParticle state, ScoutAction action, std::mt19937_64& rng) {
    if (action == ScoutAction::West || action == ScoutAction::East) {
        bool success = model.both_routes_work || ((action == ScoutAction::West) == state.west);
        return ScoutStep{success ? 1.0 : 0.0, ScoutObs::None, true};
    }
    if (action == ScoutAction::Wait) return ScoutStep{-model.wait_cost, ScoutObs::None, false};
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    bool hint_west = state.west;
    if (!(unit(rng) < model.scout_accuracy)) hint_west = !state.west;
    return ScoutStep{-model.scout_cost, hint_west ? ScoutObs::HintWest : ScoutObs::HintEast, false};
}

inline double scout_likelihood(const ScoutModel& model, ScoutParticle state, ScoutAction action, ScoutObs observation) {
    if (action == ScoutAction::Scout) {
        if (observation != ScoutObs::HintWest && observation != ScoutObs::HintEast) return 0;
        bool hint_west = observation == ScoutObs::HintWest;
        bool match = hint_west == state.west;
        return match ? model.scout_accuracy : 1.0 - model.scout_accuracy;
    }
    return observation == ScoutObs::None ? 1.0 : 0.0;
}

// Root-sampled POMCP (Silver and Veness). Each simulation draws one particle
// from the current belief and branches on the action and the discrete hint.
// The fixed rollout commits west and does not read the hint. After a real
// observation the matching subtree becomes the root. Particles that cannot
// explain the observation are replaced by draws from the map prior.
class ScoutPomcp {
public:
    explicit ScoutPomcp(ScoutModel model) : model_(model), root_(std::make_unique<Node>()) {}

    void set_particles(std::vector<ScoutParticle> particles) { particles_ = std::move(particles); }
    const std::vector<ScoutParticle>& particles() const { return particles_; }

    void sample_prior(int count, std::mt19937_64& rng);
    void search(int horizon, int simulations, std::mt19937_64& rng);
    void observe(ScoutAction action, ScoutObs observation, int particle_count, std::mt19937_64& rng);

    ScoutPlan plan() const { return root_ ? plan_of(*root_) : ScoutPlan{}; }
    ScoutPlan child_plan(ScoutAction action, ScoutObs observation) const;

private:
    struct Node {
        bool expanded = false;
        int n_actions = 0;
        std::array<ScoutAction, kScoutActionCount> actions{};
        std::array<int, kScoutActionCount> visits{};
        std::array<double, kScoutActionCount> total{};
        std::array<std::array<std::unique_ptr<Node>, kScoutObsCount>, kScoutActionCount> child{};
    };

    ScoutModel model_;
    std::vector<ScoutParticle> particles_;
    std::unique_ptr<Node> root_;
    double exploration_ = 0.7;

    static ScoutPlan plan_of(const Node& node);
    static ScoutAction best_action(const Node& node);
    int select_action(const Node& node) const;
    double rollout(ScoutParticle state, int horizon, std::mt19937_64& rng) const;
    double simulate(Node& node, ScoutParticle state, int horizon, std::mt19937_64& rng) const;
    std::vector<ScoutParticle> update_particles(ScoutAction action, ScoutObs observation, int target,
                                                std::mt19937_64& rng) const;
};

inline void ScoutPomcp::sample_prior(int count, std::mt19937_64& rng) {
    particles_.clear();
    if (count <= 0) return;
    particles_.reserve(static_cast<size_t>(count));
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    for (int i = 0; i < count; ++i) {
        ScoutParticle particle;
        particle.west = unit(rng) < model_.west_probability;
        particles_.push_back(particle);
    }
}

inline void ScoutPomcp::search(int horizon, int simulations, std::mt19937_64& rng) {
    if (!root_) root_ = std::make_unique<Node>();
    if (particles_.empty() || horizon <= 0 || simulations <= 0) return;
    std::uniform_int_distribution<size_t> pick(0, particles_.size() - 1);
    for (int i = 0; i < simulations; ++i) simulate(*root_, particles_[pick(rng)], horizon, rng);
}

inline void ScoutPomcp::observe(ScoutAction action, ScoutObs observation, int particle_count, std::mt19937_64& rng) {
    int target = particle_count > 0 ? particle_count : static_cast<int>(particles_.size());
    particles_ = update_particles(action, observation, target, rng);
    std::unique_ptr<Node> next;
    if (root_) {
        int slot = static_cast<int>(action);
        int seen = static_cast<int>(observation);
        next = std::move(root_->child[slot][seen]);
    }
    root_ = next ? std::move(next) : std::make_unique<Node>();
}

inline ScoutPlan ScoutPomcp::child_plan(ScoutAction action, ScoutObs observation) const {
    if (!root_) return {};
    const auto& node = root_->child[static_cast<int>(action)][static_cast<int>(observation)];
    return node ? plan_of(*node) : ScoutPlan{};
}

inline ScoutPlan ScoutPomcp::plan_of(const Node& node) {
    ScoutPlan out;
    out.expanded = node.expanded;
    for (int i = 0; i < node.n_actions; ++i) {
        int slot = static_cast<int>(node.actions[i]);
        out.visits[slot] = node.visits[i];
        out.total[slot] = node.total[i];
    }
    out.action = best_action(node);
    return out;
}

inline ScoutAction ScoutPomcp::best_action(const Node& node) {
    if (!node.expanded || node.n_actions <= 0) return ScoutAction::West;
    int best = 0;
    bool seen = false;
    double best_mean = 0;
    for (int i = 0; i < node.n_actions; ++i) {
        if (node.visits[i] <= 0) continue;
        double mean = node.total[i] / static_cast<double>(node.visits[i]);
        if (!seen || mean > best_mean) {
            seen = true;
            best_mean = mean;
            best = i;
        }
    }
    return node.actions[seen ? best : 0];
}

inline int ScoutPomcp::select_action(const Node& node) const {
    int total = 0;
    for (int i = 0; i < node.n_actions; ++i) {
        if (node.visits[i] == 0) return i;
        total += node.visits[i];
    }
    const double log_visits = std::log(static_cast<double>(total));
    int best = 0;
    double best_score = -1.0e300;
    for (int i = 0; i < node.n_actions; ++i) {
        double mean = node.total[i] / static_cast<double>(node.visits[i]);
        double score = mean + exploration_ * std::sqrt(log_visits / static_cast<double>(node.visits[i]));
        if (score > best_score) {
            best_score = score;
            best = i;
        }
    }
    return best;
}

inline double ScoutPomcp::rollout(ScoutParticle state, int horizon, std::mt19937_64& rng) const {
    double total = 0;
    for (int left = horizon; left > 0; --left) {
        const std::vector<ScoutAction> legal = legal_scout_actions(left);
        if (legal.empty()) break;
        ScoutAction action = legal.front();
        for (ScoutAction candidate : legal) {
            if (candidate == ScoutAction::West) {
                action = candidate;
                break;
            }
        }
        ScoutStep outcome = step_scout(model_, state, action, rng);
        total += outcome.reward;
        if (outcome.terminal) break;
    }
    return total;
}

inline double ScoutPomcp::simulate(Node& node, ScoutParticle state, int horizon, std::mt19937_64& rng) const {
    if (horizon <= 0) return 0;
    if (!node.expanded) {
        node.expanded = true;
        const std::vector<ScoutAction> legal = legal_scout_actions(horizon);
        node.n_actions = static_cast<int>(legal.size());
        for (int i = 0; i < node.n_actions; ++i) node.actions[i] = legal[i];
        return rollout(state, horizon, rng);
    }
    if (node.n_actions <= 0) return 0;
    const int index = select_action(node);
    const ScoutAction action = node.actions[index];
    const ScoutStep outcome = step_scout(model_, state, action, rng);
    double future = 0;
    if (!outcome.terminal && horizon > 1) {
        auto& next = node.child[static_cast<int>(action)][static_cast<int>(outcome.observation)];
        if (!next) next = std::make_unique<Node>();
        future = simulate(*next, state, horizon - 1, rng);
    }
    const double reward = outcome.reward + future;
    node.visits[index] += 1;
    node.total[index] += reward;
    return reward;
}

inline std::vector<ScoutParticle> ScoutPomcp::update_particles(ScoutAction action, ScoutObs observation, int target,
                                                              std::mt19937_64& rng) const {
    if (target <= 0) return {};
    std::vector<double> weights(particles_.size(), 0.0);
    double sum = 0;
    double lowest = 0;
    double highest = 0;
    bool weighted = false;
    for (size_t i = 0; i < particles_.size(); ++i) {
        double weight = scout_likelihood(model_, particles_[i], action, observation);
        weights[i] = weight;
        sum += weight;
        if (!(weight > 0)) continue;
        if (!weighted || weight < lowest) lowest = weight;
        if (!weighted || weight > highest) highest = weight;
        weighted = true;
    }
    // A wait, or a hint no more accurate than a coin flip, has the same
    // likelihood for every surviving route. Keep the list so the belief does
    // not move when the observation carries no information.
    if (sum > 0 && weighted && highest - lowest <= 1e-12 && static_cast<int>(particles_.size()) == target)
        return particles_;
    if (sum > 0) {
        std::discrete_distribution<size_t> draw(weights.begin(), weights.end());
        std::vector<ScoutParticle> next;
        next.reserve(static_cast<size_t>(target));
        for (int i = 0; i < target; ++i) next.push_back(particles_[draw(rng)]);
        return next;
    }

    // Nothing left is consistent with the observation. Draw from the map prior
    // and keep routes that can still produce it.
    std::vector<ScoutParticle> next;
    next.reserve(static_cast<size_t>(target));
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    double max_likelihood = 1;
    if (action == ScoutAction::Scout)
        max_likelihood = std::max(model_.scout_accuracy, 1.0 - model_.scout_accuracy);
    if (!(max_likelihood > 0)) return next;
    const int limit = target * 10000;
    int attempts = 0;
    while (static_cast<int>(next.size()) < target && attempts < limit) {
        ++attempts;
        ScoutParticle particle;
        particle.west = unit(rng) < model_.west_probability;
        double weight = scout_likelihood(model_, particle, action, observation);
        if (weight > 0 && unit(rng) < weight / max_likelihood) next.push_back(particle);
    }
    return next;
}

}  // namespace aoe
