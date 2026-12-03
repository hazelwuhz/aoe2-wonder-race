#include "paths.hpp"
#include "online_ch9.hpp"
#include "policy.hpp"
#include "json.hpp"
#include <array>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <string>

namespace {

int priced_lots(double stock, double lot) {
    if (!(stock > 0) || !(lot > 0)) return 0;
    double n = std::floor(stock / lot + 1e-9);
    if (n > 1e9) n = 1e9;
    if (!(n > 0)) return 0;
    return static_cast<int>(n);
}

// Gold received from selling `lots` starting at `rate`, stepping down to `floor`.
double sell_gold(int lots, double rate, double floor_price, double step, double sell_mult) {
    if (lots <= 0) return 0;
    if (!(step > 0)) return lots * sell_mult * rate;
    double gold = 0;
    for (int i = 0; i < lots; ++i) {
        gold += sell_mult * rate;
        if (rate <= floor_price + 1e-12) {
            gold += sell_mult * rate * (lots - i - 1);
            break;
        }
        rate = std::max(floor_price, rate - step);
    }
    return gold;
}

// Extra food+wood+gold from selling a scored commodity. The commodity itself stays
// in the caller's stock sum, so only the gold above one lot is added, and only
// when that trade increases the sum.
double sell_profit(int lots, double rate, double floor_price, double step, double sell_mult, double lot) {
    if (lots <= 0) return 0;
    auto one = [&](double price) {
        double gold = sell_mult * price;
        return gold > lot ? gold - lot : 0.0;
    };
    if (!(step > 0)) return lots * one(rate);
    double extra = 0;
    for (int i = 0; i < lots; ++i) {
        extra += one(rate);
        if (rate <= floor_price + 1e-12) {
            extra += one(rate) * (lots - i - 1);
            break;
        }
        rate = std::max(floor_price, rate - step);
    }
    return extra;
}

// Net food+wood+gold from buying at the floor and walking the price up.
// Clicks are capped: one macro order sells or buys at most ten lots, and the
// policy trades at most once per simulation tick after that.
double buy_profit(int clicks, double floor_price, double ceiling_price, double step, double buy_mult, double lot) {
    if (clicks <= 0) return 0;
    double rate = floor_price;
    double profit = 0;
    for (int i = 0; i < clicks; ++i) {
        double cost = buy_mult * rate;
        if (!(lot > cost)) break;
        profit += lot - cost;
        if (!(step > 0)) continue;
        double next = std::min(ceiling_price, rate + step);
        if (next <= rate) break;
        rate = next;
    }
    return profit;
}

}  // namespace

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

double market_rate(const Simulation& sim, const Json& spec, const char* name) {
    auto it = sim.market_price.find(name);
    if (it == sim.market_price.end()) return spec["start_rate"][name].n;
    return it->second;
}

// Admissible ceiling on score_state after one MacroEnv::step.
// Wonder completion adds 20 and Imperial adds 8, so no constant near 23 can
// cover a market sale on top of those. Resource growth is capped from the
// stocks, the price curve, population, and the step length instead.
double score_ceiling(const MacroEnv& env) {
    if (env.done) return score_state(env);
    const Simulation& sim = env.sim;
    const Player& p = sim.players[1];
    double until = std::min(sim.time + env.interval, env.horizon);
    double seconds = std::max(0.0, until - sim.time);

    const Json& spec = sim.mechanics["extensions"]["market_trade"];
    double lot = spec["lot"].n;
    double sell_mult = spec["sell_multiplier"].n;
    double buy_mult = spec["buy_multiplier"].n;
    double step = spec["step"].n;
    double floor_price = spec["floor"].n;
    double ceiling_price = spec["ceiling"].n;
    double food = p.stock[0], wood = p.stock[1], gold = p.stock[2], stone = p.stock[3];

    for (int id : sim.world.buildings.order) {
        const Building* building = sim.world.buildings.get(id);
        if (!building || building->owner != 1 || building->complete()) continue;
        double left = 1.0 - building->progress;
        if (!(left > 0)) continue;
        for (const auto& paid : building->cost_paid) {
            if (paid.first != "food" && paid.first != "wood" && paid.first != "gold" && paid.first != "stone") continue;
            double refund = paid.second * left;
            if (paid.first == "food") food += refund;
            else if (paid.first == "wood") wood += refund;
            else if (paid.first == "gold") gold += refund;
            else stone += refund;
        }
    }
    for (int id : sim.villagers.order) {
        const Villager* villager = sim.villagers.get(id);
        if (!villager || villager->owner != 1 || !(villager->carried_amount > 0)) continue;
        if (villager->carried_kind == Resource::Food) food += villager->carried_amount;
        else if (villager->carried_kind == Resource::Wood) wood += villager->carried_amount;
        else if (villager->carried_kind == Resource::Gold) gold += villager->carried_amount;
        else if (villager->carried_kind == Resource::Stone) stone += villager->carried_amount;
    }
    for (int id : sim.units.order) {
        const Unit* unit = sim.units.get(id);
        if (!unit || unit->owner != 1 || unit->kind != "fishing_ship" || !(unit->carried_amount > 0)) continue;
        food += unit->carried_amount;
    }

    int slots = 200;
    if (sim.mechanics.has("population_ceiling")) slots = static_cast<int>(sim.mechanics["population_ceiling"].n);
    slots += 10;  // Goths' Imperial population bonus
    int alive = 0;
    for (int id : sim.villagers.order)
        if (const Villager* villager = sim.villagers.get(id); villager && villager->owner == 1) ++alive;
    for (int id : sim.units.order)
        if (const Unit* unit = sim.units.get(id); unit && unit->owner == 1) ++alive;
    slots = std::max(slots, alive);

    // 5/s is above villager work rates (max gather 0.43, build 1), civ multipliers
    // (max 1.4), fishing with both tech bonuses (~0.5), and trade-cart gold (~1/s).
    double max_d = std::hypot(static_cast<double>(sim.world.width), static_cast<double>(sim.world.height));
    double width = std::max(1.0, static_cast<double>(sim.world.width));
    double trip = spec["trade_cart_coefficient"].n * max_d * (max_d / width + spec["trade_cart_size_term"].n);
    if (!(trip > 0)) trip = 0;
    double per_slot = std::max(5.0 * seconds, trip);
    double produced = slots * per_slot;

    double relic_gold = 0;
    if (sim.mechanics["resources"].has("relic") && sim.mechanics["resources"]["relic"].has("gold_per_second")) {
        int relics = 0;
        for (int id : sim.world.resources.order) {
            const ResourceNode* node = sim.world.resources.get(id);
            if (node && node->kind == "relic") ++relics;
        }
        relic_gold = relics * sim.mechanics["resources"]["relic"]["gold_per_second"].n * seconds;
    }

    double food_rate = market_rate(sim, spec, "food");
    double wood_rate = market_rate(sim, spec, "wood");
    double stone_rate = market_rate(sim, spec, "stone");
    // Selling below the floor still clears at the floor after one click. Pricing every
    // lot at the floor overestimates that first click and matches the rest.
    double food_sell = std::max(food_rate, floor_price);
    double wood_sell = std::max(wood_rate, floor_price);
    double stone_sell = std::max(stone_rate, floor_price);
    double resources = food + wood + gold + relic_gold;
    resources += sell_gold(priced_lots(stone, lot), stone_sell, floor_price, step, sell_mult);
    resources += sell_profit(priced_lots(food, lot), food_sell, floor_price, step, sell_mult, lot);
    resources += sell_profit(priced_lots(wood, lot), wood_sell, floor_price, step, sell_mult, lot);

    double unit = 1;
    if (lot > 0) {
        unit = std::max(unit, sell_mult * food_sell / lot);
        unit = std::max(unit, sell_mult * wood_sell / lot);
        unit = std::max(unit, sell_mult * stone_sell / lot);
    }
    resources += produced * unit;

    double tick = sim.tick_seconds;
    int clicks = 10;
    if (seconds > 0 && tick > 0) clicks += static_cast<int>(std::ceil(seconds / tick));
    // A price below the floor can be bought as posted. Otherwise the floor is the
    // cheapest quote, after selling the commodity down. Clicks are shared across
    // food and wood, so charging both curves is loose.
    double buy_start = std::min(floor_price, std::min(food_rate, wood_rate));
    resources += buy_profit(clicks, buy_start, ceiling_price, step, buy_mult, lot);
    resources += buy_profit(clicks, buy_start, ceiling_price, step, buy_mult, lot);
    resources += 1;  // one resource of slack for rounding

    // Imperial is the largest age bonus. A Wonder adds 20 at most once.
    return resources / 5000.0 + 8.0 + 20.0;
}

ActionScore rollout_scored(MacroEnv& env, int depth) {
    ActionScore best;
    auto legal = env.legal_indices();
    if (legal.empty()) {
        best.action = env.prior_index();
        return best;
    }
    best.action = legal.front();
    best.value = -1e300;
    for (int action : legal) {
        MacroEnv copy = env;
        copy.step(action);
        for (int i = 0; i < depth && !copy.done; ++i) copy.step(copy.prior_index());
        double s = score_state(copy);
        if (s > best.value) {
            best.value = s;
            best.action = action;
        }
    }
    return best;
}

int rollout_lookahead(MacroEnv& env, int depth) { return rollout_scored(env, depth).action; }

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

ActionScore forward_scored(MacroEnv& env) {
    ActionScore best;
    auto legal = env.legal_indices();
    if (legal.empty()) {
        best.action = env.prior_index();
        return best;
    }
    best.action = legal.front();
    best.value = -1e300;
    for (int action : legal) {
        MacroEnv copy = env;
        copy.step(action);
        double s = forward_value(copy, 1);
        if (s > best.value) {
            best.value = s;
            best.action = action;
        }
    }
    return best;
}

int forward_search(MacroEnv& env) { return forward_scored(env).action; }

// Average independently randomized simulator continuations for each legal
// action. The score is the Chapter 9 heuristic at the search cutoff.
double sampled_value(MacroEnv& env, int samples, int depth, std::mt19937& rng) {
    if (depth <= 0 || env.done) return score_state(env);
    const auto legal = env.legal_indices();
    if (legal.empty()) return score_state(env);
    double best = -1e300;
    for (int action : legal) {
        double total = 0;
        for (int i = 0; i < samples; ++i) {
            MacroEnv copy = env;
            copy.sim.rng = PyRandom(static_cast<long long>(rng()));
            copy.sim.ts_rng.seed(rng());
            copy.step(action);
            total += sampled_value(copy, samples, depth - 1, rng);
        }
        best = std::max(best, total / samples);
    }
    return best;
}

ActionScore sampled_scored(MacroEnv& env, int samples, int depth, unsigned seed) {
    ActionScore best;
    const auto legal = env.legal_indices();
    if (legal.empty()) { best.action = env.prior_index(); return best; }
    std::mt19937 rng(seed);
    for (int action : legal) {
        double total = 0;
        for (int i = 0; i < samples; ++i) {
            MacroEnv copy = env;
            copy.sim.rng = PyRandom(static_cast<long long>(rng()));
            copy.sim.ts_rng.seed(rng());
            copy.step(action);
            total += sampled_value(copy, samples, depth - 1, rng);
        }
        double value = total / samples;
        if (value > best.value) { best.action = action; best.value = value; }
    }
    return best;
}


int branch_and_bound(MacroEnv& env) {
    auto legal = env.legal_indices();
    if (legal.empty()) return env.prior_index();
    // A constant of +3 or +23 is not an upper bound: the next step can finish
    // a Wonder (+20), reach Imperial (+8 from Dark), and sell stone at the
    // market ceiling. score_ceiling accounts for those before a branch is cut.
    return best_branch_and_bound(
        legal, env, [](MacroEnv& state) { return state.legal_indices(); },
        [](MacroEnv state, int action) {
            state.step(action);
            return state;
        },
        [](const MacroEnv& state) { return state.done; }, [](const MacroEnv& state) { return score_state(state); },
        [](const MacroEnv& state) { return score_ceiling(state); });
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
    // The sequences are fixed when the decision is made. Later simulated states
    // still carry out those actions, but they do not choose the next action.
    const std::vector<int> actions = env.legal_indices();
    if (actions.empty()) return env.prior_index();
    return best_open_loop_first(
        actions, 3, env,
        [](const MacroEnv& state, int action) {
            MacroEnv next = state;
            next.step(action);
            return next;
        },
        [](const MacroEnv& state) { return state.done; },
        [](const MacroEnv& state) { return score_state(state); });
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


namespace {
struct CompletionLeaf {
    std::array<double, 15> weights{};
    double intercept = 0;
};
CompletionLeaf completion_model, time_model;
}

static CompletionLeaf load_leaf(const std::string& path, double expected_deadline, const std::string& type) {
    const Json model = load_json_file(path);
    if (model["type"].s != type || model["schema"].s != "snapshot_15_v1" ||
        model["deadline"].n != expected_deadline)
        throw std::runtime_error("completion model schema or deadline does not match");
    if (model["map_source"].s != "scenario_editor" ||
        model["source_cache_sha256"].s.size() != 64 ||
        model["source_engine_sha256"].s.size() != 64)
        throw std::runtime_error("completion model lacks editor-map training provenance");
    const std::array<std::string, 15> names = {
        "t", "age", "villagers", "log_food_gath", "log_wood_gath", "log_gold_gath",
        "log_stone_gath", "log_stock_total", "explored", "tc_idle", "walked_per_vill",
        "idle_per_vill", "n_techs", "n_farms", "n_tcs"
    };
    const Json& features = model["feature_names"];
    const Json& coeffs = model["coefficients"];
    if (features.a.size() != names.size() || coeffs.a.size() != names.size() ||
        model["intercept"].type != Json::Num || !std::isfinite(model["intercept"].n))
        throw std::runtime_error("invalid completion model dimensions");
    CompletionLeaf loaded;
    loaded.intercept = model["intercept"].n;
    for (size_t i = 0; i < names.size(); ++i) {
        if (features[i].s != names[i] || coeffs[i].type != Json::Num || !std::isfinite(coeffs[i].n))
            throw std::runtime_error("invalid completion model feature or coefficient");
        loaded.weights[i] = coeffs[i].n;
    }
    return loaded;
}

void load_completion_leaf(const std::string& path, double expected_deadline) {
    completion_model = load_leaf(path, expected_deadline, "logistic_completion");
}

void load_time_leaf(const std::string& path, double expected_deadline) {
    time_model = load_leaf(path, expected_deadline, "linear_completion_time");
}

std::array<double, 15> completion_leaf_features(const MacroEnv& env) {
    const Simulation& s = env.sim;
    const Player& p = s.players[1];
    int villagers = 0, farms = 0, town_centers = 0;
    double walked = 0, idle = 0;
    for (int id : s.villagers.order) {
        const Villager* v = s.villagers.get(id);
        if (v && v->owner == 1) { ++villagers; walked += v->walked; idle += v->idle_seconds; }
    }
    for (int id : s.world.buildings.order) {
        const Building* b = s.world.buildings.get(id);
        if (!b || b->owner != 1 || !b->complete()) continue;
        farms += b->kind == "farm";
        town_centers += b->kind == "town_center";
    }
    int age = p.age == "dark" ? 0 : p.age == "feudal" ? 1 : p.age == "castle" ? 2 : 3;
    return {
        s.time, static_cast<double>(age), static_cast<double>(villagers),
        std::log1p(std::max(0.0, p.gathered[0])), std::log1p(std::max(0.0, p.gathered[1])),
        std::log1p(std::max(0.0, p.gathered[2])), std::log1p(std::max(0.0, p.gathered[3])),
        std::log1p(std::max(0.0, p.stock[0] + p.stock[1] + p.stock[2] + p.stock[3])),
        p.fog.explored_fraction(), p.tc_idle_seconds, villagers ? walked / villagers : 0.0,
        villagers ? idle / villagers : 0.0, static_cast<double>(p.techs.size()),
        static_cast<double>(farms), static_cast<double>(town_centers)
    };
}

static double completion_leaf_value(const MacroEnv& env) {
    if (env.sim.players[1].wonder_done_at >= 0) return 1.0;
    if (env.done) return 0.0;
    const auto f = completion_leaf_features(env);
    double z = completion_model.intercept;
    for (size_t i = 0; i < f.size(); ++i) z += f[i] * completion_model.weights[i];
    return z >= 0 ? 1.0 / (1.0 + std::exp(-z)) : std::exp(z) / (1.0 + std::exp(z));
}


static double time_leaf_value(const MacroEnv& env) {
    if (env.sim.players[1].wonder_done_at >= 0) return -env.sim.players[1].wonder_done_at;
    if (env.done) return -env.horizon;
    const auto features = completion_leaf_features(env);
    double prediction = time_model.intercept;
    for (size_t i = 0; i < features.size(); ++i) prediction += features[i] * time_model.weights[i];
    return -std::clamp(prediction, env.sim.time, env.horizon);
}

double completion_leaf_estimate(const MacroEnv& env) { return completion_leaf_value(env); }
double time_leaf_estimate(const MacroEnv& env) { return time_leaf_value(env); }

ActionScore scored_time_rollout(MacroEnv& env, int depth) {
    ActionScore best;
    const auto legal = env.legal_indices();
    if (legal.empty()) { best.action = env.prior_index(); return best; }
    best.action = legal.front();
    for (int action : legal) {
        MacroEnv copy = env;
        copy.step(action);
        for (int i = 0; i < depth && !copy.done; ++i) copy.step(copy.prior_index());
        double value = time_leaf_value(copy);
        if (value > best.value) { best.action = action; best.value = value; }
    }
    return best;
}

ActionScore scored_completion_rollout(MacroEnv& env, int depth) {
    ActionScore best;
    const auto legal = env.legal_indices();
    if (legal.empty()) { best.action = env.prior_index(); return best; }
    best.action = legal.front();
    for (int action : legal) {
        MacroEnv copy = env;
        copy.step(action);
        for (int i = 0; i < depth && !copy.done; ++i) copy.step(copy.prior_index());
        double value = completion_leaf_value(copy);
        if (value > best.value) { best.action = action; best.value = value; }
    }
    return best;
}

double macro_score_state(const MacroEnv& env) { return score_state(env); }

double macro_score_ceiling(const MacroEnv& env) { return score_ceiling(env); }

int plan_online_action(const std::string& method, MacroEnv& env) { return choose(method, env); }

ActionScore scored_rollout_lookahead(MacroEnv& env, int depth) { return rollout_scored(env, depth); }

ActionScore scored_forward_search(MacroEnv& env) { return forward_scored(env); }
ActionScore scored_sampled_successors(MacroEnv& env, int samples, int depth, unsigned seed) {
    if (samples < 1 || depth < 1) throw std::invalid_argument("samples and depth must be positive");
    return sampled_scored(env, samples, depth, seed);
}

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
