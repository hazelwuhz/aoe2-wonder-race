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

#include "command_log.hpp"
#include "commands.hpp"
#include "paths.hpp"
#include "sha256.hpp"
#include "sim.hpp"

#ifndef AOE2_ENGINE_VERSION
#define AOE2_ENGINE_VERSION "unknown"
#endif

using namespace aoe;
using aoe::cmdlog::DemoController;
using aoe::cmdlog::Settings;
using aoe::cmdlog::file_sha256;
using aoe::cmdlog::header_json;
using aoe::cmdlog::make_sim;

namespace {

[[noreturn]] void usage() {
    std::fprintf(stderr,
                 "aoe2replay record --out LOG [--map KEY] [--players N] [--seconds S] [--tick T] [--seed N]\n"
                 "                  [--controller demo|none] [--commands FILE] [--checksum-every TICKS] [--no-fog]\n"
                 "aoe2replay replay LOG [--seconds S]\n");
    std::exit(2);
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
    out << header_json(st, *sim, AOE2_ENGINE_VERSION) << "\n";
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
            out << "{\"kind\":\"checksum\",\"tick\":" << sim->tick << ",\"sha256\":" << aoe::cmdlog::quote(state_checksum(*sim)) << "}\n";
    }
    flush_results();
    out << "{\"kind\":\"end\",\"tick\":" << sim->tick << ",\"winner\":" << sim->winner
        << ",\"sha256\":" << aoe::cmdlog::quote(state_checksum(*sim)) << "}\n";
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
