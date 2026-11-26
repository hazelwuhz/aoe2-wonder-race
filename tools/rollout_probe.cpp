#include "paths.hpp"
#include "search_space.hpp"

#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>

namespace {
constexpr double DEADLINE = 4800;
constexpr double LOOKAHEAD[] = {0, 60, 180, 300, DEADLINE};

double score(const aoe::Simulation& sim) {
    const auto& player = sim.players[1];
    if (player.wonder_done_at >= 0)
        return 2 + (DEADLINE - player.wonder_done_at) / DEADLINE;
    double progress = 0;
    for (const auto& entry : sim.world.buildings.data) {
        const auto& building = entry.second;
        if (building.kind == "wonder" && building.owner == 1)
            progress = std::max(progress, building.progress);
    }
    const auto& cost = sim.mechanics["buildings"]["wonder"]["cost"];
    const double funded = std::min({1.0, player.stock[1] / cost["wood"].n,
                                    player.stock[2] / cost["gold"].n, player.stock[3] / cost["stone"].n});
    return progress > 0 ? 1 + progress : funded;
}

void probe(int seed, const std::array<double, aoe::NCOORD>& vector) {
    aoe::Simulation state(seed, 0.5, 96, 1, "none", -1, true, false,
                          AOE2_REVISED_DIR "/data/mechanics.json");
    state.victory_mode = "wonder_race";
    aoe::Policy prior = aoe::Policy::boom_rule();
    aoe::apply_search_vector(prior, vector.data());
    while (state.time < DEADLINE && state.players[1].age != "imperial") {
        prior.update(state);
        state.step();
    }
    if (state.time >= DEADLINE) {
        std::cerr << "seed " << seed << " did not reach Imperial before the deadline\n";
        return;
    }

    // Each continuation changes only the Wonder crew limit.
    // Put the default crew first so an uninformative score keeps the baseline.
    for (int builders : {25, 10, 40, 60}) {
        for (double horizon : LOOKAHEAD) {
            const auto start = std::chrono::steady_clock::now();
            auto clone = state;
            auto policy = prior;
            policy.wonder_builders = builders;
            clone.run_until(std::min(DEADLINE, state.time + horizon),
                            [&](aoe::Simulation& current) { policy.update(current); }, true);
            const double value = score(clone);
            const double us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start).count();
            std::cout << seed << ',' << state.time << ',' << builders << ',' << horizon << ','
                      << value << ',' << clone.players[1].wonder_done_at << ',' << us << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: rollout_probe VECTOR SEED [SEED ...]\n";
        return 2;
    }
    try {
        std::array<double, aoe::NCOORD> vector;
        if (!aoe::read_vector_file(argv[1], vector.data()))
            throw std::runtime_error("cannot read policy vector");
        std::cout << std::setprecision(10)
                  << "seed,decision_time,builders,lookahead,score,wonder_time,wall_us\n";
        for (int i = 2; i < argc; ++i) probe(std::stoi(argv[i]), vector);
    } catch (const std::exception& e) {
        std::cerr << "rollout_probe: " << e.what() << '\n';
        return 1;
    }
}
