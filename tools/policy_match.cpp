#include "paths.hpp"
#include "search_space.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::cerr << "usage: policy_match SEED SECONDS PLAYER1_VECTOR [PLAYER2_VECTOR]\n";
        return 2;
    }
    try {
        std::size_t seed_end = 0, horizon_end = 0;
        const int seed = std::stoi(argv[1], &seed_end);
        const double horizon = std::stod(argv[2], &horizon_end);
        if (argv[1][seed_end] || argv[2][horizon_end] || !std::isfinite(horizon) || horizon <= 0)
            throw std::runtime_error("expected an integer seed and a finite positive horizon");

        const int players = argc - 3;
        std::array<aoe::Policy, 2> policies;
        for (int seat = 0; seat < players; ++seat) {
            std::array<double, aoe::NCOORD> vector;
            if (!aoe::read_vector_file(argv[seat + 3], vector.data()))
                throw std::runtime_error(std::string("cannot read policy vector ") + argv[seat + 3]);
            policies[seat] = aoe::Policy::boom_rule();
            policies[seat].player = seat + 1;
            aoe::apply_search_vector(policies[seat], vector.data());
        }

        aoe::Simulation sim(seed, 0.5, 96, players, "none", -1, true, false,
                            AOE2_REVISED_DIR "/data/mechanics.json");
        sim.victory_mode = "wonder_race";
        sim.run_until(horizon, [&](aoe::Simulation& state) {
            for (int seat = 0; seat < players; ++seat) policies[seat].update(state);
        }, true);

        std::cout << "seed,players,winner,player1_wonder,player2_wonder\n"
                  << seed << ',' << players << ',' << sim.winner << ','
                  << sim.players[1].wonder_done_at << ','
                  << (players == 2 ? sim.players[2].wonder_done_at : -1) << '\n';
    } catch (const std::exception& e) {
        std::cerr << "policy_match: " << e.what() << '\n';
        return 1;
    }
}
