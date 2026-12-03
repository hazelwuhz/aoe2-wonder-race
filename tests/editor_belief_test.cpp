#include "editor_belief.hpp"
#include "paths.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace aoe;

static bool empty_static_tile(const WorldMap& map, int x, int y) {
    for (const char* kind : {"wood", "berries", "gold", "stone"})
        if (map_static_at(map, x, y, kind)) return false;
    return true;
}

int main() {
    try {
        const Json mechanics = load_json_file(AOE2_REVISED_DIR "/data/mechanics.json");
        EditorScenarioPrior prior({"arabia#0", "mediterranean#0"}, 1, mechanics);
        const WorldMap& a = prior.scenarios()[0].layout;
        const WorldMap& b = prior.scenarios()[1].layout;
        if (a.width != b.width || a.height != b.height) throw std::runtime_error("test map sizes differ");
        FogMap fog(a.width, a.height);
        OMap<KnownNode> known;
        const MapSight no_sight = map_sight_from(a, fog, known);
        const auto initial = prior.condition(no_sight);
        if (initial.size() != 2 || std::abs(initial[0].weight - 0.5) > 1e-12 ||
            std::abs(initial[1].weight - 0.5) > 1e-12)
            throw std::runtime_error("initial editor prior is not uniform");

        int different = -1, same = -1;
        for (int y = 0; y < a.height && (different < 0 || same < 0); ++y) {
            for (int x = 0; x < a.width && (different < 0 || same < 0); ++x) {
                const bool wa = map_tile_water(a, x, y), wb = map_tile_water(b, x, y);
                if ((wa != wb && different < 0) || (wa == wb && same < 0)) {
                    if (!empty_static_tile(a, x, y) || !empty_static_tile(b, x, y)) continue;
                    (wa != wb ? different : same) = y * a.width + x;
                }
            }
        }
        if (different < 0 || same < 0) throw std::runtime_error("maps lack suitable test tiles");
        fog.explored[static_cast<std::size_t>(different)] = 1;
        const MapSight visible = map_sight_from(a, fog, known);
        const auto posterior = prior.condition(visible);
        if (posterior.size() != 1 || posterior[0].scenario_index != 0 || posterior[0].weight != 1.0)
            throw std::runtime_error("revealed terrain did not filter the candidate maps");

        bool tested_resource = false;
        for (int id : a.resources.order) {
            const ResourceNode* node = a.resources.get(id);
            if (!node || !map_static_kind(node->kind)) continue;
            const int x = tile_coord(node->position.x), y = tile_coord(node->position.y);
            if (x < 0 || y < 0 || x >= a.width || y >= a.height || map_static_at(b, x, y, node->kind)) continue;
            MapSight resource_sight = no_sight;
            resource_sight.terrain[static_cast<std::size_t>(y * a.width + x)] = map_tile_water(a, x, y) ? 1 : 0;
            resource_sight.clusters.push_back({map_canonical_kind(node->kind), x, y, false, true});
            const auto result = prior.condition(resource_sight);
            if (result.size() != 1 || result[0].scenario_index != 0)
                throw std::runtime_error("revealed resource did not filter the candidate maps");
            tested_resource = true;
            break;
        }
        if (!tested_resource) throw std::runtime_error("maps lack a suitable static resource");

        WorldMap altered = a;
        const std::size_t hidden = static_cast<std::size_t>(same);
        if (altered.water.empty()) altered.water.resize(static_cast<std::size_t>(a.width * a.height), 0);
        altered.water[hidden] = !altered.water[hidden];
        bool altered_resource = false;
        for (int id : altered.resources.order) {
            ResourceNode* node = altered.resources.get(id);
            if (node && !fog.is_explored(node->position)) {
                node->kind = "stone";
                node->amount += 100;
                altered_resource = true;
                break;
            }
        }
        if (!altered_resource) throw std::runtime_error("no hidden resource available for the invariance test");
        const MapSight unchanged = map_sight_from(altered, fog, known);
        const auto second = prior.condition(unchanged);
        if (!(visible == unchanged) || second.size() != posterior.size() ||
            second[0].scenario_index != posterior[0].scenario_index || second[0].weight != posterior[0].weight)
            throw std::runtime_error("hidden terrain or resource changed the belief");

        MapSight unsupported = visible;
        const int sx = same % a.width, sy = same / a.width;
        unsupported.terrain[hidden] = map_tile_water(a, sx, sy) ? 0 : 1;
        if (!prior.condition(unsupported).empty())
            throw std::runtime_error("unsupported observation should return no candidates");
        try {
            EditorScenarioPrior invalid({"arabia"}, 1, mechanics);
            throw std::runtime_error("non-editor map was accepted");
        } catch (const std::invalid_argument&) {}
        try {
            EditorScenarioPrior duplicate({"arabia#0", "arabia#0"}, 1, mechanics);
            throw std::runtime_error("duplicate map was accepted");
        } catch (const std::invalid_argument&) {}
        std::cout << "Two saved editor scenarios: prior, observation filtering, hidden-map invariance, "
                     "empty support and non-editor rejection passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "editor belief test failed: " << error.what() << '\n';
        return 1;
    }
}
