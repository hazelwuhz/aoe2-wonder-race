#include "paths.hpp"
#include "search_space.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>

int main(int argc, char** argv) {
    std::string editor_map;
    const bool round_robin = argc >= 2 && std::string(argv[1]) == "--round-robin";
    if (round_robin) {
        --argc;
        ++argv;
    }
    const bool use_editor_map = argc >= 3 && std::string(argv[1]) == "--editor-map";
    if (use_editor_map) {
        editor_map = argv[2];
        argc -= 2;
        argv += 2;
    }
    if ((round_robin && (!use_editor_map || argc < 5)) ||
        (!round_robin && argc != 4 && argc != 5)) {
        std::cerr << "usage: policy_match [--editor-map 'MAP#SAMPLE'] SEED SECONDS PLAYER1_VECTOR [PLAYER2_VECTOR]\n";
        std::cerr << "       policy_match --round-robin --editor-map 'MAP#SAMPLE' SEED SECONDS VECTOR VECTOR [VECTOR ...]\n";
        return 2;
    }
    try {
        if (use_editor_map) {
            const auto separator = editor_map.find('#');
            if (separator == std::string::npos || separator == 0 ||
                separator + 1 == editor_map.size() ||
                editor_map.find_first_not_of("0123456789", separator + 1) != std::string::npos ||
                editor_map.substr(0, separator).find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789") != std::string::npos)
                throw std::runtime_error("expected a saved editor map key such as arabia#0");
        }
        std::size_t seed_end = 0, horizon_end = 0;
        const int seed = std::stoi(argv[1], &seed_end);
        const double horizon = std::stod(argv[2], &horizon_end);
        if (argv[1][seed_end] || argv[2][horizon_end] || !std::isfinite(horizon) || horizon <= 0)
            throw std::runtime_error("expected an integer seed and a finite positive horizon");

        std::vector<std::array<double, aoe::NCOORD>> vectors(argc - 3);
        std::unordered_set<std::string> paths;
        for (std::size_t i = 0; i < vectors.size(); ++i) {
            const std::string path = argv[i + 3];
            if (round_robin && (path.find_first_of(",\"\r\n") != std::string::npos || !paths.insert(path).second))
                throw std::runtime_error("round-robin vector paths must be unique and contain no CSV delimiters");
            if (!aoe::read_vector_file(path, vectors[i].data()))
                throw std::runtime_error("cannot read policy vector " + path);
        }

        std::cout << "seed,players,winner,player1_wonder,player2_wonder";
        if (!editor_map.empty()) std::cout << ",editor_map,deadline";
        if (round_robin) {
            std::cout << ",player1_vector,player2_vector,outcome";
            for (int player : {1, 2}) {
                const std::string prefix = ",p" + std::to_string(player);
                std::cout << prefix << "_deer_harvested" << prefix << "_deer_food_taken"
                          << prefix << "_boar_harvested" << prefix << "_boar_food_taken"
                          << prefix << "_sheep_harvested" << prefix << "_sheep_food_taken"
                          << prefix << "_villager_shore_fish_food_taken"
                          << prefix << "_fishing_ship_food_taken" << prefix << "_berry_food_taken"
                          << prefix << "_farm_food_taken"
                          << prefix << "_food_return_tiles" << prefix << "_wood_return_tiles"
                          << prefix << "_gold_return_tiles" << prefix << "_stone_return_tiles"
                          << prefix << "_food_deposits" << prefix << "_wood_deposits"
                          << prefix << "_gold_deposits" << prefix << "_stone_deposits"
                          << prefix << "_food_mean_tiles_per_deposit" << prefix << "_wood_mean_tiles_per_deposit"
                          << prefix << "_gold_mean_tiles_per_deposit" << prefix << "_stone_mean_tiles_per_deposit";
            }
        }
        std::cout << '\n';
        auto play = [&](int first, int second) {
            const int players = second < 0 ? 1 : 2;
            std::array<aoe::Policy, 2> policies;
            const std::array<int, 2> indices{first, second};
            for (int seat = 0; seat < players; ++seat) {
                policies[seat] = aoe::Policy::boom_rule();
                policies[seat].player = seat + 1;
                aoe::apply_search_vector(policies[seat], vectors[indices[seat]].data());
            }
            aoe::Simulation sim(seed, 0.5, 96, players, "none", -1, true, false,
                                AOE2_REVISED_DIR "/data/mechanics.json", editor_map);
            sim.victory_mode = "wonder_race";
            sim.measure_gathering = round_robin;
            sim.run_until(horizon, [&](aoe::Simulation& state) {
                for (int seat = 0; seat < players; ++seat) policies[seat].update(state);
            }, true);
            std::cout << seed << ',' << players << ',' << sim.winner << ','
                      << sim.players[1].wonder_done_at << ','
                      << (players == 2 ? sim.players[2].wonder_done_at : -1);
            if (!editor_map.empty()) std::cout << ',' << editor_map << ',' << horizon;
            if (round_robin) {
                const char* outcome = sim.winner < 0 ? "timeout" : sim.winner == 0 ? "draw" :
                                      sim.winner == 1 ? "player1_win" : "player2_win";
                std::cout << ',' << argv[first + 3] << ',' << (second < 0 ? "" : argv[second + 3])
                          << ',' << outcome;
                for (int player : {1, 2}) {
                    if (player > players) {
                        for (int column = 0; column < 22; ++column) std::cout << ',';
                        continue;
                    }
                    const auto& stats = sim.gathering_stats[player];
                    for (const auto* animals : {&stats.deer_taken, &stats.boar_taken, &stats.sheep_taken}) {
                        double food = 0;
                        for (const auto& entry : *animals) food += entry.second;
                        std::cout << ',' << animals->size() << ',' << food;
                    }
                    std::cout << ',' << stats.villager_shore_fish_food_taken
                              << ',' << stats.fishing_ship_food_taken << ',' << stats.berry_food_taken
                              << ',' << stats.farm_food_taken;
                    for (double tiles : stats.return_tiles) std::cout << ',' << tiles;
                    for (int deposits : stats.deposits) std::cout << ',' << deposits;
                    for (int resource = 0; resource < 4; ++resource) {
                        std::cout << ',';
                        if (stats.deposits[resource] > 0)
                            std::cout << stats.delivered_return_tiles[resource] / stats.deposits[resource];
                    }
                }
            }
            std::cout << '\n';
        };

        if (round_robin) {
            const int count = static_cast<int>(vectors.size());
            for (int first = 0; first < count; ++first) {
                play(first, -1);
                for (int second = first + 1; second < count; ++second) {
                    play(first, second);
                    play(second, first);
                }
            }
        } else {
            play(0, vectors.size() == 2 ? 1 : -1);
        }
        std::cout.flush();
        if (!std::cout) throw std::runtime_error("cannot write match results");
    } catch (const std::exception& e) {
        std::cerr << "policy_match: " << e.what() << '\n';
        return 1;
    }
}
