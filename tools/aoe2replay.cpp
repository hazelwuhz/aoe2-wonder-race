// Headless record and replay through the per-player command stream (issue #183).
//
//   aoe2replay record --out LOG [--map KEY] [--players N] [--seconds S] [--tick T] [--seed N]
//                     [--controller demo|none] [--commands FILE] [--checksum-every TICKS] [--no-fog]
//   aoe2replay replay LOG [--seconds S]
//
// record plays a match in which every seat is driven only by commands: a small scripted command
// AI ("demo", one per seat) and/or commands read from FILE (JSON lines, one command each, as
// written by command_to_json). It writes LOG as JSON lines: a header with the starting settings,
// every command result (accepted and rejected, with reasons), periodic state checksums and the end.
//
// replay rebuilds the match from the header, resubmits the recorded commands at their ticks, and
// compares every result and checksum. It prints "replay ok" or the first divergent tick.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "commands.hpp"
#include "paths.hpp"
#include "sha256.hpp"
#include "sim.hpp"

#ifndef AOE2_ENGINE_VERSION
#define AOE2_ENGINE_VERSION "unknown"
#endif

using namespace aoe;

namespace {

struct Settings {
    std::string map;  // empty: random map generator
    int players = 2;
    double seconds = 600;
    double tick = 0.5;
    int seed = 1;
    bool fog = true;
    std::string controller = "demo";
    int checksum_every = 20;  // ticks
    std::string mechanics = AOE2_REVISED_DIR "/data/mechanics.json";
};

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

// A deliberately small command AI: it sees only what Simulation exposes to its own seat (known
// resource nodes, its own units) and acts only by submitting commands. It is a test driver for
// the command path, not a strong player.
class DemoController {
public:
    explicit DemoController(int slot) : slot_(slot) {}

    void act(Simulation& sim, CommandStream& stream) {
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

private:
    int slot_;
    uint64_t next_seq_ = 1;
    int scout_leg_ = 0;
};

[[noreturn]] void usage() {
    std::fprintf(stderr,
                 "aoe2replay record --out LOG [--map KEY] [--players N] [--seconds S] [--tick T] [--seed N]\n"
                 "                  [--controller demo|none] [--commands FILE] [--checksum-every TICKS] [--no-fog]\n"
                 "aoe2replay replay LOG [--seconds S]\n");
    std::exit(2);
}

std::string header_json(const Settings& st, const Simulation& sim) {
    std::ostringstream s;
    s << "{\"kind\":\"header\",\"format\":\"aoe2cmd_v1\",\"engine\":" << quote(AOE2_ENGINE_VERSION)
      << ",\"map\":" << quote(st.map) << ",\"map_fingerprint\":" << quote(named_map_fingerprint(sim.world))
      << ",\"mechanics_sha256\":" << quote(file_sha256(st.mechanics)) << ",\"seed\":" << st.seed
      << ",\"tick_seconds\":" << st.tick << ",\"seconds\":" << st.seconds << ",\"players\":" << st.players
      << ",\"fog\":" << (st.fog ? "true" : "false") << ",\"controllers\":[";
    for (int pid = 1; pid <= st.players; ++pid) s << (pid > 1 ? "," : "") << quote(st.controller);
    s << "],\"checksum_every\":" << st.checksum_every << ",\"start_sha256\":" << quote(state_checksum(sim)) << "}";
    return s.str();
}

int record(int argc, char** argv) {
    Settings st;
    std::string out_path, commands_path;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) usage();
            return argv[++i];
        };
        if (a == "--out") out_path = next();
        else if (a == "--map") st.map = next();
        else if (a == "--players") st.players = std::stoi(next());
        else if (a == "--seconds") st.seconds = std::stod(next());
        else if (a == "--tick") st.tick = std::stod(next());
        else if (a == "--seed") st.seed = std::stoi(next());
        else if (a == "--controller") st.controller = next();
        else if (a == "--commands") commands_path = next();
        else if (a == "--checksum-every") st.checksum_every = std::max(1, std::stoi(next()));
        else if (a == "--mechanics") st.mechanics = next();
        else if (a == "--no-fog") st.fog = false;
        else usage();
    }
    if (out_path.empty() || (st.controller != "demo" && st.controller != "none")) usage();
    if (st.map == "generator") st.map.clear();
    auto sim = make_sim(st);
    CommandStream stream(st.players);
    std::multimap<int, Command> scripted;
    if (!commands_path.empty()) {
        std::ifstream in(commands_path);
        if (!in) throw std::runtime_error("cannot read " + commands_path);
        std::string line;
        int n = 0;
        while (std::getline(in, line)) {
            ++n;
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            Command c;
            std::string err;
            if (!command_from_json(parse_json(line), c, err))
                throw std::runtime_error(commands_path + ":" + std::to_string(n) + ": " + err);
            scripted.insert({c.tick, c});
        }
    }
    std::vector<DemoController> demo;
    if (st.controller == "demo")
        for (int pid = 1; pid <= st.players; ++pid) demo.emplace_back(pid);

    std::ofstream out(out_path);
    if (!out) throw std::runtime_error("cannot write " + out_path);
    out << header_json(st, *sim) << "\n";
    size_t written = 0;
    auto flush_results = [&]() {
        const auto& all = stream.results();
        for (; written < all.size(); ++written) out << "{\"kind\":\"result\",\"result\":" << result_to_json(all[written]) << "}\n";
    };
    while (sim->time + 1e-9 < st.seconds && sim->winner < 0) {
        // Scripted commands are submitted when their tick comes (a human client sends them then).
        auto range = scripted.equal_range(sim->tick);
        for (auto it = range.first; it != range.second; ++it) stream.submit(it->second, sim->tick);
        while (!scripted.empty() && scripted.begin()->first < sim->tick) {  // late lines in FILE
            stream.submit(scripted.begin()->second, sim->tick);
            scripted.erase(scripted.begin());
        }
        scripted.erase(range.first, range.second);
        for (DemoController& d : demo) d.act(*sim, stream);
        stream.apply_due(*sim);
        flush_results();
        sim->step();
        if (sim->tick % st.checksum_every == 0)
            out << "{\"kind\":\"checksum\",\"tick\":" << sim->tick << ",\"sha256\":" << quote(state_checksum(*sim)) << "}\n";
    }
    flush_results();
    out << "{\"kind\":\"end\",\"tick\":" << sim->tick << ",\"winner\":" << sim->winner
        << ",\"sha256\":" << quote(state_checksum(*sim)) << "}\n";
    size_t accepted = 0;
    for (const auto& r : stream.results()) accepted += r.accepted ? 1 : 0;
    std::cout << "recorded " << out_path << " ticks " << sim->tick << " commands " << stream.results().size()
              << " accepted " << accepted << " end " << state_checksum(*sim) << "\n";
    return 0;
}

int replay(int argc, char** argv) {
    if (argc < 3) usage();
    std::string path = argv[2];
    double max_seconds = -1;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seconds" && i + 1 < argc) max_seconds = std::stod(argv[++i]);
        else usage();
    }
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("empty log");
    Json header = parse_json(line);
    if (header.str("kind") != "header" || header.str("format") != "aoe2cmd_v1")
        throw std::runtime_error("not an aoe2cmd_v1 log");
    Settings st;
    st.map = header.str("map");
    st.players = header.inum("players");
    st.seconds = header.num("seconds");
    st.tick = header.num("tick_seconds");
    st.seed = header.inum("seed");
    st.fog = header.flag("fog", true);
    st.checksum_every = header.inum("checksum_every", 20);
    if (max_seconds > 0) st.seconds = std::min(st.seconds, max_seconds);

    std::vector<CommandResult> expected;
    std::map<int, std::string> checksums;
    std::string end_sha;
    int end_tick = -1;
    int n = 1;
    while (std::getline(in, line)) {
        ++n;
        if (line.empty()) continue;
        Json j = parse_json(line);
        const std::string kind = j.str("kind");
        if (kind == "result") {
            const Json& r = j["result"];
            CommandResult cr;
            std::string err;
            if (!command_from_json(r["command"], cr.command, err))
                throw std::runtime_error(path + ":" + std::to_string(n) + ": " + err);
            cr.accepted = r.flag("accepted");
            cr.reason = r.str("reason");
            cr.applied_tick = r.inum("applied_tick", -1);
            cr.created_id = r.inum("created_id", -1);
            expected.push_back(cr);
        } else if (kind == "checksum") {
            checksums[j.inum("tick")] = j.str("sha256");
        } else if (kind == "end") {
            end_tick = j.inum("tick");
            end_sha = j.str("sha256");
        }
    }

    auto sim = make_sim(st);
    std::cout << "engine " << AOE2_ENGINE_VERSION << " (log: " << header.str("engine") << ")\n";
    if (named_map_fingerprint(sim->world) != header.str("map_fingerprint"))
        std::cout << "warning: map fingerprint differs from the log\n";
    if (file_sha256(st.mechanics) != header.str("mechanics_sha256"))
        std::cout << "warning: mechanics.json differs from the log\n";
    if (state_checksum(*sim) != header.str("start_sha256")) {
        std::cout << "first divergence: tick 0 (starting state)\n";
        return 1;
    }
    CommandStream stream(st.players);
    // Resubmit what the recording host submitted; late and duplicate inputs never ran, skip them.
    std::multimap<int, Command> to_submit;
    for (const auto& r : expected)
        if (r.reason != "late" && r.reason != "duplicate") to_submit.insert({r.command.tick, r.command});
    std::vector<CommandResult> got_all;
    size_t compared = 0;
    auto expected_applied = std::vector<CommandResult>();
    for (const auto& r : expected)
        if (r.reason != "late" && r.reason != "duplicate") expected_applied.push_back(r);
    while (sim->time + 1e-9 < st.seconds && sim->winner < 0) {
        auto range = to_submit.equal_range(sim->tick);
        for (auto it = range.first; it != range.second; ++it) stream.submit(it->second, sim->tick);
        to_submit.erase(range.first, range.second);
        for (const CommandResult& got : stream.apply_due(*sim)) {
            if (compared >= expected_applied.size()) {
                std::cout << "first divergence: tick " << sim->tick << " (extra command result)\n";
                return 1;
            }
            const CommandResult& want = expected_applied[compared++];
            if (command_to_json(got.command) != command_to_json(want.command) || got.accepted != want.accepted ||
                got.reason != want.reason || got.created_id != want.created_id) {
                std::cout << "first divergence: tick " << sim->tick << " (command " << command_to_json(want.command)
                          << " was " << (want.accepted ? "accepted" : "rejected: " + want.reason) << ", now "
                          << (got.accepted ? "accepted" : "rejected: " + got.reason) << ")\n";
                return 1;
            }
        }
        sim->step();
        auto it = checksums.find(sim->tick);
        if (it != checksums.end() && it->second != state_checksum(*sim)) {
            std::cout << "first divergence: tick " << sim->tick << " (state checksum)\n";
            return 1;
        }
    }
    if (max_seconds < 0 && end_tick >= 0 && (sim->tick != end_tick || state_checksum(*sim) != end_sha)) {
        std::cout << "first divergence: tick " << sim->tick << " (end state)\n";
        return 1;
    }
    std::cout << "replay ok: " << sim->tick << " ticks, " << compared << " commands, " << checksums.size()
              << " checksums\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) usage();
    try {
        std::string cmd = argv[1];
        if (cmd == "record") return record(argc, argv);
        if (cmd == "replay") return replay(argc, argv);
        usage();
    } catch (const std::exception& ex) {
        std::cerr << "aoe2replay: " << ex.what() << "\n";
        return 1;
    }
}
