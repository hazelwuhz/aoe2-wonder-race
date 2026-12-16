#include "command_log.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

#include "sha256.hpp"

namespace aoe::cmdlog {

std::string file_sha256(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "missing";
    std::ostringstream s;
    s << f.rdbuf();
    return sha256(s.str());
}

std::string quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + "\"";
}

std::unique_ptr<Simulation> make_sim(const Settings& st) {
    return std::make_unique<Simulation>(st.seed, st.tick, 120, st.players, "none", -1, st.fog, false, st.mechanics, st.map);
}

std::string header_json(const Settings& st, const Simulation& sim, const std::string& engine_version,
                        const std::vector<std::string>& controllers) {
    std::ostringstream s;
    s << "{\"kind\":\"header\",\"format\":\"aoe2cmd_v1\",\"engine\":" << quote(engine_version)
      << ",\"map\":" << quote(st.map) << ",\"map_fingerprint\":" << quote(named_map_fingerprint(sim.world))
      << ",\"mechanics_sha256\":" << quote(file_sha256(st.mechanics)) << ",\"seed\":" << st.seed
      << ",\"tick_seconds\":" << st.tick << ",\"seconds\":" << st.seconds << ",\"players\":" << st.players
      << ",\"fog\":" << (st.fog ? "true" : "false") << ",\"controllers\":[";
    for (int pid = 1; pid <= st.players; ++pid) {
        const std::string& c = pid <= static_cast<int>(controllers.size()) ? controllers[pid - 1] : st.controller;
        s << (pid > 1 ? "," : "") << quote(c);
    }
    s << "],\"checksum_every\":" << st.checksum_every << ",\"start_sha256\":" << quote(state_checksum(sim)) << "}";
    return s.str();
}

void DemoController::act(Simulation& sim, CommandStream& stream) {
    if (sim.tick % 10 != 0) return;  // every 5 game seconds at the default tick
    Player& me = sim.players[slot_];
    auto send = [&](Command c) {
        c.slot = slot_;
        c.tick = sim.tick;
        c.seq = next_seq_++;
        stream.submit(c, sim.tick);
    };
    // Keep the Town Center busy.
    if (me.queue.empty() && me.stock[static_cast<int>(Resource::Food)] >= 50) {
        Command c;
        c.type = CommandType::Train;
        c.arg = "villager";
        send(c);
    }
    // Idle villagers: build a house when housed out, otherwise gather the nearest known food or wood.
    int pop = sim.population(slot_), cap = sim.pop_cap(slot_);
    bool house_sent = false;
    for (int id : sim.villagers.order) {
        Villager* v = sim.villagers.get(id);
        if (!v || v->owner != slot_ || v->mode != VMode::Idle) continue;
        if (!house_sent && cap - pop <= 2 && me.stock[static_cast<int>(Resource::Wood)] >= 30) {
            Point site;
            if (sim.find_build_site(v->position, "house", 10, slot_, 1, site, &v->position)) {
                Command c;
                c.type = CommandType::Build;
                c.units = {id};
                c.arg = "house";
                c.has_tile = true;
                c.x = site.x;
                c.y = site.y;
                send(c);
                house_sent = true;
                continue;
            }
        }
        const char* want = (id + sim.tick / 10) % 2 ? "wood" : "berries";
        int best = -1;
        double best_d = 1e18;
        for (int nid : me.known.order) {
            const KnownNode* k = me.known.get(nid);
            if (!k || k->kind != want || k->amount <= 0) continue;
            double d = std::hypot(k->x - v->position.x, k->y - v->position.y);
            if (d < best_d) {
                best_d = d;
                best = nid;
            }
        }
        if (best >= 0) {
            Command c;
            c.type = CommandType::Gather;
            c.units = {id};
            c.target = best;
            send(c);
        }
    }
    // Scouts walk a fixed ring around the Town Center.
    for (int id : sim.units.order) {
        Unit* u = sim.units.get(id);
        if (!u || u->owner != slot_ || u->kind != "scout" || !u->path.empty()) continue;
        Point home = sim.tc_center(slot_);
        double angle = 0.7 * static_cast<double>(++scout_leg_);
        Command c;
        c.type = CommandType::Move;
        c.units = {id};
        c.has_tile = true;
        c.x = std::clamp(home.x + 18 * std::cos(angle), 0.0, sim.world.width - 1.0);
        c.y = std::clamp(home.y + 18 * std::sin(angle), 0.0, sim.world.height - 1.0);
        send(c);
    }
}

}  // namespace aoe::cmdlog
