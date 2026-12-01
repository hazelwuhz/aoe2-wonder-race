#include "online_ch9.hpp"
#include "paths.hpp"
#include "policy.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace aoe;

struct Choice {
    int action;
    double probability, predicted_time, heuristic;
};

int main(int argc, char** argv) {
    if (argc != 6 && !(argc == 7 && std::string(argv[6]) == "--scores-only") &&
        !(argc == 8 && std::string(argv[6]) == "--action")) {
        std::cerr << "usage: leaf_action_probe EDITOR_MAP CLASSIFIER TIME_MODEL DECISION_SECONDS HORIZON_SECONDS [--scores-only | --action ID]\n";
        return 2;
    }
    try {
        const bool scores_only = argc == 7, forced = argc == 8;
        int forced_action = -1;
        if (forced) {
            std::size_t consumed = 0;
            const std::string value(argv[7]);
            forced_action = std::stoi(value, &consumed);
            if (consumed != value.size() || forced_action < 0)
                throw std::invalid_argument("action ID must be a nonnegative integer");
        }
        const std::string map = argv[1];
        const double decision_time = std::stod(argv[4]), horizon = std::stod(argv[5]);
        if (map.find('#') == std::string::npos || !named_map_key(map) ||
            !std::isfinite(decision_time) || !std::isfinite(horizon) ||
            decision_time < 0 || horizon <= decision_time + 40)
            throw std::invalid_argument("use an editor map and a decision time before the horizon");
        load_completion_leaf(argv[2], horizon);
        load_time_leaf(argv[3], horizon);
        default_civ() = "aztecs";
        MacroEnv::gen_map_size = 120;
        std::cerr << "loading editor map " << map << '\n' << std::flush;
        MacroEnv root(7000, horizon, 0.5, false, AOE2_REVISED_DIR "/data/mechanics.json", map, 1);
        root.enable_wonder(horizon);
        root.sim.measure_gathering = true;
        std::cerr << "advancing to " << decision_time << " game seconds\n" << std::flush;
        root.run_prior(decision_time);
        if (root.done) throw std::runtime_error("match ended before the requested decision");
        const int prior = root.prior_index();
        const auto legal = root.legal_indices();
        if (legal.empty()) throw std::runtime_error("no legal actions at the decision");
        std::cerr << "scoring " << legal.size() << " legal actions\n" << std::flush;
        const auto score_start = std::chrono::steady_clock::now();
        std::vector<Choice> choices;
        for (int action : legal) {
            MacroEnv copy = root;
            copy.step(action);
            if (!copy.done) copy.step(copy.prior_index());
            const double probability = completion_leaf_estimate(copy);
            const double predicted_time = -time_leaf_estimate(copy);
            const double heuristic = macro_score_state(copy);
            if (!std::isfinite(probability) || probability < 0 || probability > 1 ||
                !std::isfinite(predicted_time) || !std::isfinite(heuristic))
                throw std::runtime_error("invalid leaf score");
            choices.push_back({action, probability, predicted_time, heuristic});
        }
        const double score_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - score_start).count();
        const auto best_prob = std::max_element(choices.begin(), choices.end(),
            [](const Choice& a, const Choice& b) { return a.probability < b.probability; });
        const auto best_time = std::min_element(choices.begin(), choices.end(),
            [](const Choice& a, const Choice& b) { return a.predicted_time < b.predicted_time; });
        const auto best_heuristic = std::max_element(choices.begin(), choices.end(),
            [](const Choice& a, const Choice& b) { return a.heuristic < b.heuristic; });
        std::cerr << "checking planner choices\n" << std::flush;
        const auto check_probability = scored_completion_rollout(root, 1);
        const auto check_time = scored_time_rollout(root, 1);
        const auto check_heuristic = scored_rollout_lookahead(root, 1);
        auto equal = [](double a, double b) {
            return std::abs(a - b) <= 1e-10 * std::max({1.0, std::abs(a), std::abs(b)});
        };
        if (check_probability.action != best_prob->action || !equal(check_probability.value, best_prob->probability) ||
            check_time.action != best_time->action || !equal(check_time.value, -best_time->predicted_time) ||
            check_heuristic.action != best_heuristic->action || !equal(check_heuristic.value, best_heuristic->heuristic))
            throw std::runtime_error("probe and rollout planners disagree");
        std::vector<int> selected;
        auto add = [&](int action) {
            if (std::find(legal.begin(), legal.end(), action) == legal.end())
                throw std::runtime_error("selected action is not legal");
            if (std::find(selected.begin(), selected.end(), action) == selected.end()) selected.push_back(action);
        };
        if (forced) add(forced_action);
        else {
            add(prior);
            add(best_prob->action);
            add(best_time->action);
            add(best_heuristic->action);
        }
        // Include the next-highest probability action if every method agrees.
        if (!forced && selected.size() == 1 && choices.size() > 1) {
            const Choice* runner_up = nullptr;
            for (const Choice& c : choices)
                if (c.action != best_prob->action && (!runner_up || c.probability > runner_up->probability))
                    runner_up = &c;
            add(runner_up->action);
        }
        auto sum_taken = [](const std::unordered_map<int, double>& amounts) {
            double total = 0;
            for (const auto& entry : amounts) total += entry.second;
            return total;
        };
        auto food_sources = [&](const Simulation::GatheringStats& stats) {
            return std::array<double, 7>{sum_taken(stats.sheep_taken), sum_taken(stats.boar_taken),
                sum_taken(stats.deer_taken), stats.berry_food_taken, stats.farm_food_taken,
                stats.villager_shore_fish_food_taken, stats.fishing_ship_food_taken};
        };
        const auto before_food = food_sources(root.sim.gathering_stats[1]);
        int known_fish = 0;
        for (int id : root.sim.players[1].known.order) {
            const KnownNode* node = root.sim.players[1].known.get(id);
            if (node && node->kind == "fish" && node->alive && node->amount > 0) ++known_fish;
        }
        struct Outcome { int action; double end, wonder, wall; std::string age, status; int villagers;
                         double resources[4], milestones[3]; std::array<double, 7> food; };
        std::vector<Outcome> outcomes;
        for (int action : scores_only ? std::vector<int>{} : selected) {
            std::cerr << "continuing action " << action << " (" << macro_action_names().at(action) << ")\n" << std::flush;
            const auto start = std::chrono::steady_clock::now();
            MacroEnv copy = root;
            copy.step(action);
            if (!copy.done) copy.step(copy.prior_index());
            copy.run_prior(horizon);
            const Player& player = copy.sim.players[1];
            const double wonder = player.wonder_done_at;
            const std::string status = wonder >= 0 ? "completed" :
                copy.sim.time + 1e-6 >= horizon ? "deadline" : "ended_early";
            int villagers = 0;
            for (int id : copy.sim.villagers.order) {
                const Villager* v = copy.sim.villagers.get(id);
                if (v && v->owner == 1) ++villagers;
            }
            Outcome out{action, copy.sim.time, wonder,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                        player.age, status, villagers, {}, {}, {}};
            for (int i = 0; i < 4; ++i) out.resources[i] = player.gathered[i];
            for (int i = 0; i < 3; ++i) out.milestones[i] = player.age_completed_at[i];
            const auto after_food = food_sources(copy.sim.gathering_stats[1]);
            for (std::size_t i = 0; i < out.food.size(); ++i) out.food[i] = after_food[i] - before_food[i];
            outcomes.push_back(out);
            std::cerr << "finished action " << action << ": " << status << " at " << copy.sim.time
                      << " game seconds\n" << std::flush;
        }
        const auto& names = macro_action_names();
        std::cout << std::setprecision(10) << "{\"map\":" << std::quoted(map)
                  << ",\"civilization\":\"aztecs\",\"simulator_seed\":7000,\"deadline\":" << horizon
                  << ",\"decision_time\":" << root.sim.time << ",\"continuation\":\"scripted prior\""
                  << ",\"information\":\"full copied simulator world\",\"planner_agreement_checked\":true"
                  << ",\"scores_only\":" << (scores_only ? "true" : "false")
                  << ",\"forced_action\":";
        if (forced) std::cout << forced_action; else std::cout << "null";
        std::cout
                  << ",\"scoring_wall_seconds\":" << score_wall
                  << ",\"decision_age\":" << std::quoted(root.sim.players[1].age) << ",\"decision_stock\":[";
        for (int i = 0; i < 4; ++i) std::cout << (i ? "," : "") << root.sim.players[1].stock[i];
        std::cout << ']' << ",\"known_fish_nodes_at_decision\":" << known_fish
                  << ",\"prior_action\":" << prior << ",\"probability_action\":" << best_prob->action
                  << ",\"time_action\":" << best_time->action << ",\"heuristic_action\":" << best_heuristic->action
                  << ",\"scores\":[";
        for (std::size_t i = 0; i < choices.size(); ++i) {
            const auto& c = choices[i];
            std::cout << (i ? "," : "") << "{\"action\":" << c.action << ",\"name\":"
                      << std::quoted(names.at(c.action)) << ",\"completion_probability\":" << c.probability
                      << ",\"predicted_completion_seconds\":" << c.predicted_time << ",\"heuristic\":" << c.heuristic << '}';
        }
        std::cout << "],\"continuations\":[";
        for (std::size_t i = 0; i < outcomes.size(); ++i) {
            const auto& o = outcomes[i];
            std::cout << (i ? "," : "") << "{\"action\":" << o.action << ",\"status\":" << std::quoted(o.status)
                      << ",\"end_time\":" << o.end << ",\"wonder_time\":";
            if (o.wonder >= 0) std::cout << o.wonder; else std::cout << "null";
            std::cout << ",\"wall_seconds\":" << o.wall << ",\"age\":" << std::quoted(o.age)
                      << ",\"villagers\":" << o.villagers << ",\"gathered\":[";
            for (int j = 0; j < 4; ++j) std::cout << (j ? "," : "") << o.resources[j];
            std::cout << "],\"age_completion_seconds\":[";
            for (int j = 0; j < 3; ++j) {
                if (j) std::cout << ',';
                if (o.milestones[j] >= 0) std::cout << o.milestones[j]; else std::cout << "null";
            }
            std::cout << "],\"food_after_decision\":{";
            const char* food_names[] = {"sheep", "boar", "deer", "berries", "farms", "villager_shore_fish", "fishing_ships"};
            for (std::size_t j = 0; j < o.food.size(); ++j)
                std::cout << (j ? "," : "") << std::quoted(food_names[j]) << ':' << o.food[j];
            std::cout << "}}";
        }
        std::cout << "]}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "leaf action probe failed: " << error.what() << '\n';
        return 1;
    }
}
