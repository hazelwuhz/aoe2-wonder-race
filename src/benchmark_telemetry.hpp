#pragma once

#include "sim.hpp"

#include <map>
#include <optional>

namespace aoe {

inline std::map<std::string, std::optional<double>> evaluation_telemetry(const Simulation& sim, double horizon) {
    const auto& player = sim.players[1];
    const auto& stats = sim.gathering_stats[1];
    std::map<std::string, std::optional<double>> out;
    out["game_seconds"] = sim.time;
    out["timeout"] = player.wonder_done_at < 0 && sim.time + 1e-9 >= horizon;
    static constexpr const char* ages[] = {"feudal_seconds", "castle_seconds", "imperial_seconds"};
    for (int i = 0; i < 3; ++i) {
        const double time = player.age_completed_at[i];
        out[ages[i]] = time >= 0 ? std::optional<double>(time) : std::nullopt;
    }
    out["villagers_trained"] = stats.villagers_trained;
    out["water_scout_targets"] = stats.water_scout_targets;
    out["water_scout_routes"] = stats.water_scout_routes;
    out["scout_waypoints_checked"] = stats.scout_waypoints_checked;
    out["scout_waypoints_with_path"] = stats.scout_waypoints_with_path;
    out["transport_landings"] = stats.transport_landings;
    out["passengers_unloaded"] = stats.passengers_unloaded;
    const auto unload_orders = sim.commands.find("transport:unload");
    out["unload_orders"] = unload_orders == sim.commands.end() ? 0.0 : double(unload_orders->second[0]);
    out["unload_orders_accepted"] = unload_orders == sim.commands.end() ? 0.0 : double(unload_orders->second[1]);

    const auto count_food = [&out](const std::string& kind, const auto& amounts) {
        double total = 0;
        for (const auto& item : amounts) total += item.second;
        out[kind + "_harvested"] = static_cast<int>(amounts.size());
        out[kind + "_food_taken"] = total;
    };
    count_food("deer", stats.deer_taken);
    count_food("boar", stats.boar_taken);
    count_food("sheep", stats.sheep_taken);
    out["berry_food_taken"] = stats.berry_food_taken;
    out["farm_food_taken"] = stats.farm_food_taken;
    out["villager_shore_fish_food_taken"] = stats.villager_shore_fish_food_taken;
    out["fishing_ship_food_taken"] = stats.fishing_ship_food_taken;
    static constexpr const char* resources[] = {"food", "wood", "gold", "stone"};
    for (int i = 0; i < 4; ++i) {
        const std::string name = resources[i];
        out[name + "_villager_deposits"] = stats.deposits[i];
        out[name + "_loaded_return_tiles"] = stats.return_tiles[i];
        out[name + "_mean_tiles_per_deposit"] = stats.deposits[i] > 0
            ? std::optional<double>(stats.delivered_return_tiles[i] / stats.deposits[i]) : std::nullopt;
    }
    return out;
}


}  // namespace aoe
