#include "commands.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

#include "sha256.hpp"
#include "sim.hpp"

namespace aoe {

namespace {

const char* kTypeNames[] = {"move", "stop", "gather", "build", "train", "research", "attack", "resign"};

std::string num(double v) {
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

std::string quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", c);
            out += buf;
        } else {
            out += c;
        }
    }
    return out + "\"";
}

bool needs_units(CommandType t) {
    return t == CommandType::Move || t == CommandType::Stop || t == CommandType::Gather || t == CommandType::Build ||
           t == CommandType::Attack;
}

Point entity_point(Simulation& sim, int id, bool& found) {
    found = true;
    if (const Villager* v = sim.villagers.get(id)) return v->position;
    if (const Unit* u = sim.units.get(id)) return u->position;
    if (const Building* b = sim.world.buildings.get(id)) return b->center();
    if (const ResourceNode* n = sim.world.resources.get(id)) return n->position;
    found = false;
    return {};
}

int entity_owner(Simulation& sim, int id) {
    if (const Villager* v = sim.villagers.get(id)) return v->owner;
    if (const Unit* u = sim.units.get(id)) return u->owner;
    if (const Building* b = sim.world.buildings.get(id)) return b->owner;
    if (const ResourceNode* n = sim.world.resources.get(id)) return n->owner;
    return -1;
}

// What the slot can see now (visible) or has seen (explored). Without fog everything is visible.
bool slot_sees(Simulation& sim, int slot, Point p, bool need_visible) {
    if (!sim.fog_enabled) return true;
    const FogMap& fog = sim.players[slot].fog;
    if (fog.width == 0) return true;
    return need_visible ? fog.is_visible(p) : fog.is_explored(p);
}

}  // namespace

const char* command_type_name(CommandType type) { return kTypeNames[static_cast<int>(type)]; }

bool parse_command_type(const std::string& name, CommandType& out) {
    for (int i = 0; i < 8; ++i) {
        if (name == kTypeNames[i]) {
            out = static_cast<CommandType>(i);
            return true;
        }
    }
    return false;
}

std::string command_to_json(const Command& c) {
    std::ostringstream s;
    s << "{\"slot\":" << c.slot << ",\"tick\":" << c.tick << ",\"seq\":" << c.seq << ",\"type\":\""
      << command_type_name(c.type) << "\"";
    if (!c.units.empty()) {
        s << ",\"units\":[";
        for (size_t i = 0; i < c.units.size(); ++i) s << (i ? "," : "") << c.units[i];
        s << "]";
    }
    if (c.target >= 0) s << ",\"target\":" << c.target;
    if (c.has_tile) s << ",\"x\":" << num(c.x) << ",\"y\":" << num(c.y);
    if (!c.arg.empty()) s << ",\"arg\":" << quote(c.arg);
    s << "}";
    return s.str();
}

bool command_from_json(const Json& j, Command& out, std::string& error) {
    out = Command{};
    if (j.type != Json::Obj) {
        error = "command is not an object";
        return false;
    }
    if (!j.has("slot") || !j.has("tick") || !j.has("seq") || !j.has("type")) {
        error = "command needs slot, tick, seq and type";
        return false;
    }
    out.slot = j.inum("slot");
    out.tick = j.inum("tick");
    if (j["seq"].n < 0) {
        error = "negative seq";
        return false;
    }
    out.seq = static_cast<uint64_t>(j["seq"].n);
    if (!parse_command_type(j.str("type"), out.type)) {
        error = "unknown command type " + j.str("type");
        return false;
    }
    if (const Json* units = j.find("units"))
        for (const Json& u : units->a) out.units.push_back(static_cast<int>(u.n));
    out.target = j.inum("target", -1);
    if (j.has("x") || j.has("y")) {
        if (!j.has("x") || !j.has("y")) {
            error = "a tile needs both x and y";
            return false;
        }
        out.has_tile = true;
        out.x = j["x"].n;
        out.y = j["y"].n;
    }
    out.arg = j.str("arg");
    return true;
}

std::string result_to_json(const CommandResult& r) {
    std::ostringstream s;
    s << "{\"command\":" << command_to_json(r.command) << ",\"accepted\":" << (r.accepted ? "true" : "false")
      << ",\"applied_tick\":" << r.applied_tick;
    if (!r.reason.empty()) s << ",\"reason\":" << quote(r.reason);
    if (r.created_id >= 0) s << ",\"created_id\":" << r.created_id;
    s << "}";
    return s.str();
}

std::string state_text(const Simulation& sim) {
    std::ostringstream s;
    s.precision(17);
    s << "t " << sim.tick << ' ' << sim.time << ' ' << sim.winner << ' ' << sim.events.size() << '\n';
    for (int pid = 1; pid <= sim.n_players; ++pid) {
        const Player& p = sim.players[pid];
        s << "p " << pid << ' ' << p.age;
        for (int r = 0; r < 4; ++r) s << ' ' << p.stock[r] << ' ' << p.gathered[r];
        s << ' ' << p.queue.size() << ' ' << p.side_queue.size() << ' ' << p.dock_queue.size() << ' '
          << p.town_queues.size() << ' ' << p.techs.size() << '\n';
    }
    for (int id : sim.villagers.order) {
        const Villager* v = sim.villagers.get(id);
        if (v)
            s << "v " << id << ' ' << v->owner << ' ' << v->position.x << ' ' << v->position.y << ' '
              << static_cast<int>(v->mode) << ' ' << v->target_id << ' ' << v->hp << ' ' << v->carried_amount << '\n';
    }
    for (int id : sim.units.order) {
        const Unit* u = sim.units.get(id);
        if (u)
            s << "u " << id << ' ' << u->kind << ' ' << u->owner << ' ' << u->position.x << ' ' << u->position.y << ' '
              << u->hp << ' ' << u->mode << ' ' << u->target << '\n';
    }
    for (int id : sim.world.buildings.order) {
        const Building* b = sim.world.buildings.get(id);
        if (b) s << "b " << id << ' ' << b->kind << ' ' << b->owner << ' ' << b->progress << ' ' << b->hp << '\n';
    }
    for (int id : sim.world.resources.order) {
        const ResourceNode* n = sim.world.resources.get(id);
        if (n) s << "r " << id << ' ' << n->amount << ' ' << n->position.x << ' ' << n->position.y << ' ' << n->alive << '\n';
    }
    if (!sim.events.empty()) {
        const Event& e = sim.events.back();
        s << "e " << e.time << ' ' << e.kind << ' ' << e.actor << '\n';
    }
    return s.str();
}

std::string state_checksum(const Simulation& sim) { return sha256(state_text(sim)); }

std::vector<int> slot_order(int tick, int n_players) {
    std::vector<int> order;
    if (n_players <= 0) return order;
    int first = ((tick % n_players) + n_players) % n_players;
    for (int k = 0; k < n_players; ++k) order.push_back(1 + (first + k) % n_players);
    return order;
}

bool CommandStream::submit(const Command& c, int current_tick, std::string* reason) {
    auto refuse = [&](const char* why) {
        CommandResult r;
        r.command = c;
        r.reason = why;
        r.applied_tick = current_tick;
        results_.push_back(r);
        if (reason) *reason = why;
        return false;
    };
    if (c.tick < current_tick) return refuse("late");
    if (!seen_.insert({c.slot, c.seq}).second) return refuse("duplicate");
    pending_[c.tick].push_back(c);
    return true;
}

std::vector<CommandResult> CommandStream::apply_due(Simulation& sim) {
    std::vector<CommandResult> out;
    // Anything older than the current tick was never applied: the host skipped apply_due. Reject it.
    while (!pending_.empty() && pending_.begin()->first < sim.tick) {
        for (const Command& c : pending_.begin()->second) {
            CommandResult r;
            r.command = c;
            r.reason = "late";
            r.applied_tick = sim.tick;
            out.push_back(r);
        }
        pending_.erase(pending_.begin());
    }
    auto it = pending_.find(sim.tick);
    if (it != pending_.end()) {
        std::vector<Command> due = std::move(it->second);
        pending_.erase(it);
        std::vector<int> order = slot_order(sim.tick, n_players_);
        auto rank = [&](int slot) {
            auto pos = std::find(order.begin(), order.end(), slot);
            return pos == order.end() ? static_cast<int>(order.size()) + slot : static_cast<int>(pos - order.begin());
        };
        std::stable_sort(due.begin(), due.end(), [&](const Command& a, const Command& b) {
            int ra = rank(a.slot), rb = rank(b.slot);
            if (ra != rb) return ra < rb;
            return a.seq < b.seq;
        });
        for (const Command& c : due) out.push_back(apply_one(sim, c));
    }
    results_.insert(results_.end(), out.begin(), out.end());
    return out;
}

CommandResult CommandStream::apply_one(Simulation& sim, const Command& c) {
    CommandResult r;
    r.command = c;
    r.applied_tick = sim.tick;
    auto refuse = [&](const std::string& why) {
        r.accepted = false;
        r.reason = why;
        return r;
    };
    auto engine_refused = [&](const char* fallback) {
        return refuse(sim.reject_why.empty() ? std::string(fallback) : sim.reject_why);
    };
    // Multi-unit orders: each selected unit gets the order on its own. The command counts as
    // accepted when at least one unit took it; the reason then lists the units that refused.
    std::vector<std::string> unit_refusals;
    int unit_successes = 0;
    auto per_unit = [&](int id, bool ok, const char* fallback) {
        if (ok) {
            ++unit_successes;
            return;
        }
        unit_refusals.push_back(std::to_string(id) + ":" + (sim.reject_why.empty() ? std::string(fallback) : sim.reject_why));
    };
    if (c.slot < 1 || c.slot > sim.n_players || c.slot > n_players_) return refuse("bad_slot");
    if (sim.winner >= 0) return refuse("game_over");
    if (needs_units(c.type) && c.units.empty()) return refuse("no_units");
    for (size_t i = 0; i < c.units.size(); ++i) {
        int id = c.units[i];
        if (std::count(c.units.begin(), c.units.end(), id) > 1) return refuse("repeated_unit");
        const Villager* v = sim.villagers.get(id);
        const Unit* u = v ? nullptr : sim.units.get(id);
        if (!v && !u) return refuse("unknown_unit");
        if ((v ? v->owner : u->owner) != c.slot) return refuse("not_owner");
    }
    if (c.has_tile) {
        if (!std::isfinite(c.x) || !std::isfinite(c.y)) return refuse("out_of_bounds");
        int tx = static_cast<int>(std::floor(c.x + 0.5)), ty = static_cast<int>(std::floor(c.y + 0.5));
        if (!sim.world.in_bounds_xy(tx, ty)) return refuse("out_of_bounds");
    }

    switch (c.type) {
        case CommandType::Move: {
            if (!c.has_tile) return refuse("no_tile");
            Point goal{c.x, c.y};
            for (int id : c.units)
                per_unit(id, sim.villagers.get(id) ? sim.villager_explore(id, goal) : sim.unit_goto(id, goal, "idle"),
                         "no_path");
            break;
        }
        case CommandType::Stop: {
            for (int id : c.units) {
                if (Villager* v = sim.villagers.get(id)) {
                    if (v->mode == VMode::Garrison) continue;  // a garrisoned villager is already stopped
                    v->mode = VMode::Idle;
                    v->path.clear();
                    v->target_id = -1;
                    v->resume_resource_id = -1;
                    v->has_retreat = false;
                } else if (Unit* u = sim.units.get(id)) {
                    if (u->mode == "aboard" || u->mode == "boarding") return refuse("embarked");
                    u->mode = "idle";
                    u->path.clear();
                    u->waypoints.clear();
                    u->target = -1;
                }
            }
            break;
        }
        case CommandType::Gather: {
            const ResourceNode* node = sim.world.resources.get(c.target);
            if (!node) return refuse("unknown_target");
            if (!slot_sees(sim, c.slot, node->position, false)) return refuse("not_visible");
            for (int id : c.units)
                if (!sim.villagers.get(id)) return refuse("not_a_villager");
            for (int id : c.units) per_unit(id, sim.assign_gather(id, c.target), "gather_refused");
            break;
        }
        case CommandType::Build: {
            for (int id : c.units)
                if (!sim.villagers.get(id)) return refuse("not_a_villager");
            if (c.target >= 0) {  // help build an existing foundation
                const Building* b = sim.world.buildings.get(c.target);
                if (!b) return refuse("unknown_target");
                if (b->owner != c.slot) return refuse("not_owner");
                for (int id : c.units) per_unit(id, sim.assign_build(id, c.target), "build_refused");
                break;
            }
            if (!c.has_tile) return refuse("no_tile");
            if (c.arg.empty() || !sim.mechanics["buildings"].has(c.arg)) return refuse("unknown_building");
            Point origin{std::floor(c.x + 0.5), std::floor(c.y + 0.5)};
            if (!slot_sees(sim, c.slot, origin, false)) return refuse("not_visible");
            int id = sim.construct(c.arg, origin, c.units, c.slot);
            if (id <= 0) return engine_refused("build_refused");
            r.created_id = id;
            break;
        }
        case CommandType::Train: {
            bool ok = false;
            if (c.arg == "villager") {
                ok = c.target >= 0 ? sim.queue_villager_at(c.slot, c.target) : sim.queue_villager(c.slot);
            } else if (c.arg == "monk") {
                ok = sim.queue_monk(c.slot);
            } else if (c.arg == "fishing_ship" || c.arg == "transport_ship" || c.arg == "trade_cart") {
                ok = sim.queue_dock_unit(c.arg, c.slot);
            } else {
                return refuse("unknown_unit_kind");
            }
            if (!ok) return engine_refused("train_refused");
            break;
        }
        case CommandType::Research: {
            if (c.arg.empty() || !sim.mechanics["research"].has(c.arg)) return refuse("unknown_technology");
            bool ok = c.target >= 0 ? sim.queue_research_at(c.arg, c.slot, c.target) : sim.queue_research(c.arg, c.slot);
            if (!ok) return engine_refused("research_refused");
            break;
        }
        case CommandType::Attack: {
            if (c.target < 0) return refuse("unknown_target");
            bool found = false;
            Point where = entity_point(sim, c.target, found);
            if (!found) return refuse("unknown_target");
            if (std::count(c.units.begin(), c.units.end(), c.target)) return refuse("own_target");
            int owner = entity_owner(sim, c.target);
            if (owner == c.slot) return refuse("own_target");
            if (!slot_sees(sim, c.slot, where, true)) return refuse("not_visible");
            if (sim.world.buildings.get(c.target)) return refuse("buildings_cannot_be_attacked_yet");
            if (sim.race_protects_target(c.slot, c.target)) return refuse("protected");
            for (int id : c.units) {
                if (sim.villagers.get(id)) {
                    per_unit(id, sim.attack(id, c.target), "attack_refused");
                } else if (Unit* u = sim.units.get(id)) {
                    if (u->kind != "scout") {
                        unit_refusals.push_back(std::to_string(id) + ":cannot_attack");
                        continue;
                    }
                    u->mode = "attack";
                    u->target = c.target;
                    u->path.clear();
                    u->waypoints.clear();
                    ++unit_successes;
                }
            }
            break;
        }
        case CommandType::Resign:
            // Elimination and resignation belong to the victory rules (#185). Until they land, a
            // resignation is logged and refused rather than half-applied.
            return refuse("resign_not_supported_yet");
    }
    if (!unit_refusals.empty()) {
        std::string why;
        for (size_t i = 0; i < unit_refusals.size(); ++i) why += (i ? "," : "") + unit_refusals[i];
        if (unit_successes == 0) return refuse(unit_refusals.size() == 1 ? unit_refusals[0].substr(unit_refusals[0].find(':') + 1) : why);
        r.reason = "partial:" + why;
    }
    r.accepted = true;
    return r;
}

}  // namespace aoe
