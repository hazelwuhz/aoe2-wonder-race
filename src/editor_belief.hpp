#pragma once

// An explicit finite prior over saved Scenario Editor maps. This component
// operates only on a player-facing MapSight and never receives the real world.
#include "map_particles.hpp"

#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace aoe {

struct EditorScenario {
    std::string key;
    WorldMap layout;
};

struct EditorBeliefEntry {
    std::size_t scenario_index = 0;
    double weight = 0;
};

class EditorScenarioPrior {
public:
    // Each supplied editor scenario has equal prior weight. The caller must
    // choose the candidate list without consulting the hidden scenario seed.
    EditorScenarioPrior(const std::vector<std::string>& keys, int players, const Json& mechanics) {
        if (keys.empty()) throw std::invalid_argument("editor-scenario prior is empty");
        std::unordered_set<std::string> seen;
        scenarios_.reserve(keys.size());
        for (const std::string& key : keys) {
            if (key.find('#') == std::string::npos || !named_map_key(key))
                throw std::invalid_argument("prior requires explicit editor-scenario keys");
            if (!seen.insert(key).second)
                throw std::invalid_argument("duplicate editor scenario in prior");
            scenarios_.push_back({key, generate_named(key, players, mechanics)});
        }
    }

    const std::vector<EditorScenario>& scenarios() const { return scenarios_; }

    // Exact filtering preserves all visible evidence modeled by map_consistent.
    // An empty result means no support, not permission to inspect the real map.
    std::vector<EditorBeliefEntry> condition(const MapSight& sight) const {
        std::vector<EditorBeliefEntry> result;
        for (std::size_t i = 0; i < scenarios_.size(); ++i)
            if (map_consistent(scenarios_[i].layout, sight)) result.push_back({i, 0});
        if (!result.empty()) {
            const double weight = 1.0 / static_cast<double>(result.size());
            for (auto& item : result) item.weight = weight;
        }
        return result;
    }

private:
    std::vector<EditorScenario> scenarios_;
};

}  // namespace aoe
