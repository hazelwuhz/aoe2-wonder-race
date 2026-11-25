#include "snapshot.hpp"
#include "sim.hpp"

#include <fstream>
#include <string>

namespace aoe {
namespace {
std::string g_snapshot_path;

void json_escape(std::ostream& out, const std::string& s) {
    for (char c : s) {
        if (c == '"' || c == '\\') out << '\\';
        out << c;
    }
}
}  // namespace

void set_snapshot_path(const std::string& path) { g_snapshot_path = path; }

void write_end_snapshot_if_set(const Simulation& sim) {
    if (g_snapshot_path.empty()) return;
    std::ofstream out(g_snapshot_path);
    if (!out) return;
    const WorldMap& w = sim.world;
    const Player& p = sim.players[1];
    out << "{\"width\":" << w.width << ",\"height\":" << w.height << ",\"time\":" << sim.time;
    out << ",\"age\":\"";
    json_escape(out, p.age);
    out << "\",\"wonder_time\":";
    if (p.wonder_done_at < 0) out << "null";
    else out << p.wonder_done_at;
    out << ",\"food\":" << p.stock[0] << ",\"wood\":" << p.stock[1] << ",\"gold\":" << p.stock[2]
        << ",\"stone\":" << p.stock[3];
    out << ",\"water\":\"";
    for (uint8_t cell : w.water) out << (cell ? '1' : '0');
    out << "\",\"resources\":[";
    bool first = true;
    for (int id : w.resources.order) {
        const ResourceNode* n = w.resources.get(id);
        if (!n) continue;
        if (!first) out << ',';
        first = false;
        out << "{\"k\":\"";
        json_escape(out, n->kind);
        out << "\",\"x\":" << n->position.x << ",\"y\":" << n->position.y << ",\"a\":" << n->amount << "}";
    }
    out << "],\"buildings\":[";
    first = true;
    for (int id : w.buildings.order) {
        const Building* b = w.buildings.get(id);
        if (!b) continue;
        if (!first) out << ',';
        first = false;
        out << "{\"k\":\"";
        json_escape(out, b->kind);
        out << "\",\"x\":" << b->position.x << ",\"y\":" << b->position.y << ",\"w\":" << b->width << ",\"h\":" << b->height
            << ",\"owner\":" << b->owner << ",\"p\":" << b->progress << "}";
    }
    out << "],\"villagers\":[";
    first = true;
    for (int id : sim.villagers.order) {
        const Villager* v = sim.villagers.get(id);
        if (!v) continue;
        if (!first) out << ',';
        first = false;
        out << "{\"x\":" << v->position.x << ",\"y\":" << v->position.y << ",\"owner\":" << v->owner << "}";
    }
    out << "],\"units\":[";
    first = true;
    for (int id : sim.units.order) {
        const Unit* u = sim.units.get(id);
        if (!u) continue;
        if (!first) out << ',';
        first = false;
        out << "{\"k\":\"";
        json_escape(out, u->kind);
        out << "\",\"x\":" << u->position.x << ",\"y\":" << u->position.y << ",\"owner\":" << u->owner << "}";
    }
    out << "]}\n";
}

}  // namespace aoe
