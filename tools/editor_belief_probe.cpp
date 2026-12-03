#include "editor_belief.hpp"
#include "paths.hpp"
#include "policy.hpp"

#include <iostream>
#include <string>
#include <vector>

using namespace aoe;

int main() {
    try {
        const Json mechanics = load_json_file(AOE2_REVISED_DIR "/data/mechanics.json");
        std::cout << "family,observed_editor_seed,candidate_editor_seeds,game_seconds,explored_tiles,"
                     "known_static_resources,compatible_candidates\n";
        for (const char* name : {"arabia", "acclivity", "graupel", "migration"}) {
            const std::string family(name);
            std::vector<std::string> keys;
            for (int seed = 3; seed <= 9; ++seed) keys.push_back(family + "#" + std::to_string(seed));
            EditorScenarioPrior prior(keys, 1, mechanics);
            default_civ() = "aztecs";
            MacroEnv::gen_map_size = 120;
            MacroEnv env(7000, 7200, 0.5, false, AOE2_REVISED_DIR "/data/mechanics.json", family + "#0", 1);
            env.enable_wonder(7200);
            for (int step = 0; step <= 10; ++step) {
                if (step == 1 || step == 3 || step == 10) {
                    const Player& player = env.sim.players[1];
                    const MapSight sight = map_sight_from(env.sim.world, player.fog, player.known);
                    int explored = 0, static_resources = 0;
                    for (auto tile : sight.terrain) explored += tile >= 0;
                    for (const auto& cluster : sight.clusters) static_resources += map_static_kind(cluster.kind);
                    const auto belief = prior.condition(sight);
                    std::cout << family << ",0,3-9," << env.sim.time << ',' << explored << ','
                              << static_resources << ',' << belief.size() << '\n' << std::flush;
                }
                if (step < 10 && !env.done) env.step(env.prior_index());
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "editor belief probe failed: " << error.what() << '\n';
        return 1;
    }
}
