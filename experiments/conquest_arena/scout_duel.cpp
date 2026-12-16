// Replay the scout island in the C++ simulator. The imported DE order is
// an attack-move toward the only opponent. This fixture assigns that opponent
// as a target once, then leaves movement, hits, damage and death to the engine.
#include "sim.hpp"

#include <algorithm>
#include <array>
#include <exception>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: scout_duel MECHANICS_JSON ORDER_TIME\n";
        return 2;
    }
    try {
        const double order_time = std::stod(argv[2]);
        aoe::default_civ() = "britons";
        aoe::Simulation sim(0, 0.25, 48, 2, "none", 0, false, false, argv[1], "scout_island#0");
        if (sim.units.data.size() != 2 || !sim.villagers.data.empty() ||
            !sim.world.buildings.data.empty() || !sim.world.resources.data.empty()) {
            throw std::runtime_error("expected exactly two scouts and an empty arena");
        }
        std::array<int, 3> scouts = {-1, -1, -1};
        for (int id : sim.units.order) {
            aoe::Unit& unit = sim.units.data.at(id);
            if (unit.kind != "scout" || (unit.owner != 1 && unit.owner != 2) ||
                scouts[unit.owner] != -1) {
                throw std::runtime_error("expected one scout per player");
            }
            scouts[unit.owner] = id;
            // The normal economy start offsets the scout from the player origin.
            // Here the recorded scenario start is the actual scout position.
            unit.position = unit.owner == 1 ? sim.world.start1 : sim.world.start2;
            auto& player = sim.players[unit.owner];
            player.age = "feudal";
            std::fill(std::begin(player.stock), std::end(player.stock), 0.0);
        }
        std::cout << "seconds,player,x,y,hp\n";
        bool ordered = false;
        while (sim.time <= 120) {
            bool lost_unit = false;
            for (int player : {1, 2}) {
                const aoe::Unit* unit = sim.units.get(scouts[player]);
                std::cout << sim.time << ',' << player << ',';
                if (unit) std::cout << unit->position.x << ',' << unit->position.y << ',' << unit->hp;
                else {
                    std::cout << ",,0";
                    lost_unit = true;
                }
                std::cout << '\n';
            }
            if (lost_unit) return 0;
            if (!ordered && sim.time >= order_time) {
                for (int player : {1, 2}) {
                    auto& scout = sim.units.data.at(scouts[player]);
                    scout.mode = "attack";
                    scout.target = scouts[3 - player];
                }
                ordered = true;
            }
            sim.step();
        }
        throw std::runtime_error("both scouts survived 120 seconds");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
