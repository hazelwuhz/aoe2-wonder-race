// Engine cost benchmark for issue #189: measure before optimizing.
//
// One run plays one game with fixed seed, map, seat count and controllers, and prints a JSON
// record. AI decision time (Policy::update for every seat) and engine step time
// (Simulation::step) are timed separately, tick by tick. The engine's own counters
// (engine_profile.hpp) are split the same way, so path requests made by the controllers are not
// charged to the engine.
//
// Modes:
//   headless  Simulation + Policy, no frames (default).
//   live      The C ABI the viewers use (aoe_live_step + aoe_live_copy_frame). Adds the cost of
//             building and copying each frame, frame bytes, and the zlib size of the whole stream.
//
// --check plays the same game twice, with phase timers on and off, and fails unless the state
// digests match. Timing must never change the game.
//
// Usage:
//   engine_bench --map KEY --players N [--seconds 1200] [--tick 0.5] [--seed 1]
//                [--policy boom|prior|none] [--mode headless|live] [--sample 30]
//                [--wall-limit SECONDS] [--mechanics PATH] [--label TEXT] [--check]
//   KEY "generator" (or empty) uses the random map generator, otherwise an editor or named map key
//   read from AOE_REAL_MAP_CACHE / AOE_NAMED_MAP_CACHE as usual.
#include <sys/resource.h>
#include <zlib.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "engine_profile.hpp"
#include "live_api.h"
#include "paths.hpp"
#include "policy.hpp"
#include "sha256.hpp"
#include "sim.hpp"

using namespace aoe;
using Clock = std::chrono::steady_clock;

namespace {

struct Options {
    std::string map = "generator";
    int players = 2;
    double seconds = 1200;
    double tick = 0.5;
    int seed = 1;
    std::string policy = "boom";
    std::string mode = "headless";
    double sample = 30;
    double wall_limit = 0;  // 0: none
    std::string mechanics = AOE2_REVISED_DIR "/data/mechanics.json";
    std::string label;
    bool check = false;
    bool profile = true;
};

[[noreturn]] void usage() {
    std::fprintf(stderr,
                 "engine_bench --map KEY --players N [--seconds S] [--tick T] [--seed N] [--policy boom|prior|none]\n"
                 "             [--mode headless|live] [--sample S] [--wall-limit S] [--mechanics PATH] [--label TEXT]\n"
                 "             [--no-profile] [--check]\n");
    std::exit(2);
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) usage();
            return argv[++i];
        };
        if (a == "--map") o.map = next();
        else if (a == "--players") o.players = std::stoi(next());
        else if (a == "--seconds") o.seconds = std::stod(next());
        else if (a == "--tick") o.tick = std::stod(next());
        else if (a == "--seed") o.seed = std::stoi(next());
        else if (a == "--policy") o.policy = next();
        else if (a == "--mode") o.mode = next();
        else if (a == "--sample") o.sample = std::stod(next());
        else if (a == "--wall-limit") o.wall_limit = std::stod(next());
        else if (a == "--mechanics") o.mechanics = next();
        else if (a == "--label") o.label = next();
        else if (a == "--no-profile") o.profile = false;
        else if (a == "--check") o.check = true;
        else usage();
    }
    if (o.policy != "boom" && o.policy != "prior" && o.policy != "none") usage();
    if (o.mode != "headless" && o.mode != "live") usage();
    if (o.tick <= 0 || o.seconds <= 0 || o.sample <= 0) usage();
    return o;
}

double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

// Resident and peak resident memory of this process in KiB, from /proc (Linux). -1 elsewhere.
void memory_kib(long& rss, long& peak) {
    rss = peak = -1;
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) rss = std::atol(line.c_str() + 6);
        else if (line.rfind("VmHWM:", 0) == 0) peak = std::atol(line.c_str() + 6);
    }
    if (peak < 0) {
        rusage usage_now{};
        if (getrusage(RUSAGE_SELF, &usage_now) == 0) peak = usage_now.ru_maxrss;
    }
}

std::string cpu_model() {
    std::ifstream info("/proc/cpuinfo");
    std::string line;
    while (std::getline(info, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto colon = line.find(':');
            if (colon != std::string::npos) return line.substr(colon + 2);
        }
    }
    return "unknown";
}

std::string json_escape(const std::string& s) {
    std::string out;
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
    return out;
}

std::string num(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.9g", v);
    return buf;
}

// A text image of the gameplay state, hashed. Two runs with the same commands must agree.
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
        if (v) s << "v " << id << ' ' << v->owner << ' ' << v->position.x << ' ' << v->position.y << ' '
                 << static_cast<int>(v->mode) << ' ' << v->hp << ' ' << v->carried_amount << '\n';
    }
    for (int id : sim.units.order) {
        const Unit* u = sim.units.get(id);
        if (u) s << "u " << id << ' ' << u->kind << ' ' << u->owner << ' ' << u->position.x << ' ' << u->position.y
                 << ' ' << u->hp << ' ' << u->mode << '\n';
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

struct Totals {
    int population = 0, villagers = 0, units = 0, buildings = 0;
};

Totals totals(const Simulation& sim) {
    Totals t;
    for (int pid = 1; pid <= sim.n_players; ++pid) t.population += sim.population(pid);
    t.villagers = static_cast<int>(sim.villagers.order.size());
    t.units = static_cast<int>(sim.units.order.size());
    t.buildings = static_cast<int>(sim.world.buildings.order.size());
    return t;
}

void add_counters(EngineCounters& into, const EngineCounters& after, const EngineCounters& before) {
#define AOE_ADD(f) into.f += after.f - before.f
    AOE_ADD(path_requests);
    AOE_ADD(path_region_rejects);
    AOE_ADD(path_searches);
    AOE_ADD(path_expansions);
    AOE_ADD(path_cap_hits);
    AOE_ADD(path_found);
    AOE_ADD(grid_builds);
    AOE_ADD(grid_entities);
    AOE_ADD(nearby_queries);
    AOE_ADD(nearby_checks);
    AOE_ADD(separation_entities);
    AOE_ADD(separation_pairs);
    AOE_ADD(separation_pushes);
    AOE_ADD(fog_updates);
    AOE_ADD(fog_sources);
#undef AOE_ADD
}

std::string counters_json(const EngineCounters& c) {
    std::ostringstream s;
    s << "{\"path_requests\":" << c.path_requests << ",\"path_region_rejects\":" << c.path_region_rejects
      << ",\"path_searches\":" << c.path_searches << ",\"path_expansions\":" << c.path_expansions
      << ",\"path_cap_hits\":" << c.path_cap_hits << ",\"path_found\":" << c.path_found
      << ",\"grid_builds\":" << c.grid_builds << ",\"grid_entities\":" << c.grid_entities
      << ",\"nearby_queries\":" << c.nearby_queries << ",\"nearby_checks\":" << c.nearby_checks
      << ",\"separation_entities\":" << c.separation_entities << ",\"separation_pairs\":" << c.separation_pairs
      << ",\"separation_pushes\":" << c.separation_pushes << ",\"fog_updates\":" << c.fog_updates
      << ",\"fog_sources\":" << c.fog_sources << "}";
    return s.str();
}

double quantile(std::vector<double> v, double q) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    double pos = q * (v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - lo);
}

double sum(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return s;
}

std::string latency_json(const std::vector<double>& seconds) {
    std::ostringstream s;
    s << "{\"count\":" << seconds.size() << ",\"total_s\":" << num(sum(seconds))
      << ",\"median_ms\":" << num(quantile(seconds, 0.5) * 1e3) << ",\"p95_ms\":" << num(quantile(seconds, 0.95) * 1e3)
      << ",\"max_ms\":" << num(seconds.empty() ? NAN : *std::max_element(seconds.begin(), seconds.end()) * 1e3) << "}";
    return s.str();
}

struct Sample {
    double game_time = 0;
    Totals totals;
    int ticks = 0;
    double step_s = 0, decision_s = 0, frame_s = 0;
    uint64_t path_requests = 0, path_expansions = 0;
};

struct RunResult {
    std::string end_reason;
    double load_s = 0, game_s = 0, wall_s = 0;
    std::vector<double> step_s, decision_s, frame_s;
    EngineCounters step_counters, decision_counters;
    StepProfile profile;
    std::vector<Sample> samples;
    std::string digest, timeline_digest;
    long rss_after_load = -1, rss_end = -1, rss_peak = -1;
    uint64_t frame_bytes = 0, frame_count = 0, frame_max = 0, replay_zlib = 0;
    int winner = -1;
    std::string timeout_state;  // JSON object, only when the wall limit stopped the game
    Totals final_totals;
};

std::vector<Policy> make_policies(const Options& o, int n) {
    std::vector<Policy> out;
    if (o.policy == "none") return out;
    for (int pid = 1; pid <= n; ++pid) {
        Policy p = o.policy == "prior" ? Policy::prior_rule() : Policy::boom_rule();
        if (o.policy == "prior") p.auto_macro = true;
        p.player = pid;
        out.push_back(p);
    }
    return out;
}

std::string timeout_json(const Simulation& sim) {
    std::ostringstream s;
    s << "{\"tick\":" << sim.tick << ",\"game_time\":" << num(sim.time) << ",\"players\":[";
    for (int pid = 1; pid <= sim.n_players; ++pid) {
        const Player& p = sim.players[pid];
        if (pid > 1) s << ',';
        s << "{\"player\":" << pid << ",\"age\":\"" << json_escape(p.age) << "\",\"stock\":[" << num(p.stock[0]) << ','
          << num(p.stock[1]) << ',' << num(p.stock[2]) << ',' << num(p.stock[3]) << "],\"population\":"
          << sim.population(pid) << ",\"queue\":" << p.queue.size() << ",\"side_queue\":" << p.side_queue.size()
          << ",\"dock_queue\":" << p.dock_queue.size() << ",\"town_queues\":" << p.town_queues.size() << '}';
    }
    s << "]}";
    return s.str();
}

// Folds the current state into a chained digest once per sample period.
struct Digests {
    std::string chain;
    void fold(const Simulation& sim) { chain = sha256(chain + sha256(state_text(sim))); }
};

RunResult run_headless(const Options& o, bool profile_on) {
    RunResult r;
    auto t_load = Clock::now();
    Simulation sim(o.seed, o.tick, 120, o.players, "none", -1, true, false, o.mechanics,
                   o.map == "generator" ? "" : o.map);
    r.load_s = secs(t_load, Clock::now());
    memory_kib(r.rss_after_load, r.rss_peak);
    if (profile_on) sim.profile = &r.profile;
    std::vector<Policy> policies = make_policies(o, o.players);
    Digests digests;
    Sample bucket;
    double next_sample = o.sample;
    auto t_start = Clock::now();
    r.end_reason = "horizon";
    while (sim.time + 1e-9 < o.seconds) {
        EngineCounters c0 = engine_counters();
        auto a = Clock::now();
        for (Policy& p : policies) p.update(sim);
        auto b = Clock::now();
        EngineCounters c1 = engine_counters();
        sim.step();
        auto c = Clock::now();
        EngineCounters c2 = engine_counters();
        add_counters(r.decision_counters, c1, c0);
        add_counters(r.step_counters, c2, c1);
        r.decision_s.push_back(secs(a, b));
        r.step_s.push_back(secs(b, c));
        bucket.ticks += 1;
        bucket.decision_s += secs(a, b);
        bucket.step_s += secs(b, c);
        bucket.path_requests += c2.path_requests - c0.path_requests;
        bucket.path_expansions += c2.path_expansions - c0.path_expansions;
        if (sim.time + 1e-9 >= next_sample) {
            bucket.game_time = sim.time;
            bucket.totals = totals(sim);
            r.samples.push_back(bucket);
            bucket = Sample{};
            next_sample += o.sample;
            digests.fold(sim);
        }
        if (sim.winner >= 0) {
            r.end_reason = "victory";
            break;
        }
        if (o.wall_limit > 0 && secs(t_start, Clock::now()) > o.wall_limit) {
            r.end_reason = "wall_limit";
            r.timeout_state = timeout_json(sim);
            break;
        }
    }
    r.wall_s = secs(t_start, Clock::now());
    r.game_s = sim.time;
    r.winner = sim.winner;
    r.final_totals = totals(sim);
    r.digest = sha256(state_text(sim));
    r.timeline_digest = digests.chain;
    memory_kib(r.rss_end, r.rss_peak);
    return r;
}

RunResult run_live(const Options& o) {
    RunResult r;
    auto t_load = Clock::now();
    const char* policy = o.policy == "none" ? "none" : o.policy.c_str();
    void* match = aoe_live_create(o.seed, o.tick, o.players, 120, o.map.c_str(), 1, 0, policy, o.mechanics.c_str());
    if (!match) throw std::runtime_error(std::string("aoe_live_create: ") + aoe_live_last_error());
    r.load_s = secs(t_load, Clock::now());
    memory_kib(r.rss_after_load, r.rss_peak);
    std::vector<uint8_t> frame;
    z_stream zs{};
    if (deflateInit(&zs, Z_DEFAULT_COMPRESSION) != Z_OK) throw std::runtime_error("deflateInit");
    std::vector<uint8_t> zbuf(1 << 16);
    auto feed = [&](const uint8_t* data, size_t n, int flush) {
        zs.next_in = const_cast<uint8_t*>(data);
        zs.avail_in = static_cast<uInt>(n);
        do {
            zs.next_out = zbuf.data();
            zs.avail_out = static_cast<uInt>(zbuf.size());
            deflate(&zs, flush);
            r.replay_zlib += zbuf.size() - zs.avail_out;
        } while (zs.avail_out == 0);
    };
    Sample bucket;
    double game_time = 0, next_sample = o.sample;
    auto t_start = Clock::now();
    r.end_reason = "horizon";
    while (game_time + 1e-9 < o.seconds) {
        EngineCounters c0 = engine_counters();
        auto a = Clock::now();
        int alive = aoe_live_step(match);
        auto b = Clock::now();
        int size = aoe_live_frame_size(match);
        if (size > 0) {
            frame.resize(static_cast<size_t>(size));
            aoe_live_copy_frame(match, frame.data(), size);
        }
        auto c = Clock::now();
        EngineCounters c1 = engine_counters();
        add_counters(r.step_counters, c1, c0);
        game_time += o.tick;
        r.step_s.push_back(secs(a, b));  // includes the controllers inside the live match
        r.frame_s.push_back(secs(b, c));
        if (size > 0) {
            r.frame_bytes += static_cast<uint64_t>(size);
            r.frame_max = std::max<uint64_t>(r.frame_max, static_cast<uint64_t>(size));
            ++r.frame_count;
            feed(frame.data(), frame.size(), Z_NO_FLUSH);
        }
        bucket.ticks += 1;
        bucket.step_s += secs(a, b);
        bucket.frame_s += secs(b, c);
        bucket.path_requests += c1.path_requests - c0.path_requests;
        bucket.path_expansions += c1.path_expansions - c0.path_expansions;
        if (game_time + 1e-9 >= next_sample) {
            bucket.game_time = game_time;
            r.samples.push_back(bucket);
            bucket = Sample{};
            next_sample += o.sample;
        }
        if (alive < 0) {  // aoe_live_step returns 0 while the match runs
            r.end_reason = std::string("error: ") + aoe_live_last_error();
            break;
        }
        if (o.wall_limit > 0 && secs(t_start, Clock::now()) > o.wall_limit) {
            r.end_reason = "wall_limit";
            break;
        }
    }
    feed(nullptr, 0, Z_FINISH);
    deflateEnd(&zs);
    r.wall_s = secs(t_start, Clock::now());
    r.game_s = game_time;
    memory_kib(r.rss_end, r.rss_peak);
    aoe_live_destroy(match);
    return r;
}

std::string build_flags() {
    std::string s;
#ifdef __OPTIMIZE__
    s += "optimized";
#else
    s += "unoptimized";
#endif
#ifdef NDEBUG
    s += ",NDEBUG";
#endif
    return s;
}

void print_json(const Options& o, const RunResult& r) {
    std::ostringstream s;
    s << "{\"schema\":\"engine_bench_v1\"";
    s << ",\"label\":\"" << json_escape(o.label) << "\"";
    s << ",\"map\":\"" << json_escape(o.map) << "\",\"players\":" << o.players << ",\"seed\":" << o.seed
      << ",\"tick\":" << num(o.tick) << ",\"seconds\":" << num(o.seconds) << ",\"policy\":\"" << o.policy
      << "\",\"mode\":\"" << o.mode << "\",\"profile\":" << (o.profile ? "true" : "false");
    s << ",\"host\":{\"cpu\":\"" << json_escape(cpu_model()) << "\",\"compiler\":\"" << json_escape(__VERSION__)
      << "\",\"build\":\"" << build_flags() << "\"}";
    s << ",\"end_reason\":\"" << r.end_reason << "\",\"winner\":" << r.winner;
    s << ",\"load_s\":" << num(r.load_s) << ",\"game_s\":" << num(r.game_s) << ",\"wall_s\":" << num(r.wall_s)
      << ",\"game_seconds_per_wall_second\":" << num(r.wall_s > 0 ? r.game_s / r.wall_s : NAN);
    s << ",\"step\":" << latency_json(r.step_s);
    if (o.mode == "headless") s << ",\"decision\":" << latency_json(r.decision_s);
    if (o.mode == "live") {
        s << ",\"frame\":" << latency_json(r.frame_s) << ",\"frames\":" << r.frame_count
          << ",\"frame_bytes_mean\":" << num(r.frame_count ? double(r.frame_bytes) / r.frame_count : NAN)
          << ",\"frame_bytes_max\":" << r.frame_max << ",\"replay_bytes\":" << r.frame_bytes
          << ",\"replay_zlib_bytes\":" << r.replay_zlib;
    }
    s << ",\"step_counters\":" << counters_json(r.step_counters);
    if (o.mode == "headless") s << ",\"decision_counters\":" << counters_json(r.decision_counters);
    if (o.mode == "headless" && o.profile) {
        s << ",\"phases_s\":{";
        for (int ph = 0; ph < kPhaseCount; ++ph) {
            if (ph) s << ',';
            s << '"' << step_phase_name(ph) << "\":" << num(r.profile.seconds[ph]);
        }
        s << "}";
    }
    s << ",\"memory_kib\":{\"rss_after_load\":" << r.rss_after_load << ",\"rss_end\":" << r.rss_end
      << ",\"peak\":" << r.rss_peak << "}";
    if (o.mode == "headless") {
        s << ",\"final\":{\"population\":" << r.final_totals.population << ",\"villagers\":" << r.final_totals.villagers
          << ",\"units\":" << r.final_totals.units << ",\"buildings\":" << r.final_totals.buildings << "}";
        s << ",\"state_sha256\":\"" << r.digest << "\",\"timeline_sha256\":\"" << r.timeline_digest << "\"";
    }
    if (!r.timeout_state.empty()) s << ",\"timeout_state\":" << r.timeout_state;
    s << ",\"samples\":[";
    for (size_t i = 0; i < r.samples.size(); ++i) {
        const Sample& b = r.samples[i];
        if (i) s << ',';
        s << "{\"t\":" << num(b.game_time) << ",\"ticks\":" << b.ticks << ",\"step_s\":" << num(b.step_s);
        if (o.mode == "headless")
            s << ",\"decision_s\":" << num(b.decision_s) << ",\"population\":" << b.totals.population
              << ",\"villagers\":" << b.totals.villagers << ",\"units\":" << b.totals.units
              << ",\"buildings\":" << b.totals.buildings;
        else s << ",\"frame_s\":" << num(b.frame_s);
        s << ",\"path_requests\":" << b.path_requests << ",\"path_expansions\":" << b.path_expansions << "}";
    }
    s << "]}";
    std::cout << s.str() << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    Options o = parse(argc, argv);
    try {
        if (o.check) {
            if (o.mode != "headless") throw std::runtime_error("--check needs --mode headless");
            RunResult with = run_headless(o, true);
            RunResult without = run_headless(o, false);
            bool same = with.digest == without.digest && with.timeline_digest == without.timeline_digest &&
                        with.end_reason == without.end_reason;
            bool counted = with.step_counters.grid_builds > 0 && with.profile.steps > 0;
            std::cout << "{\"check\":\"" << (same && counted ? "ok" : "FAILED") << "\",\"state_sha256\":[\""
                      << with.digest << "\",\"" << without.digest << "\"],\"timeline_sha256\":[\"" << with.timeline_digest
                      << "\",\"" << without.timeline_digest << "\"],\"profiled_steps\":" << with.profile.steps
                      << ",\"grid_builds\":" << with.step_counters.grid_builds << "}\n";
            return same && counted ? 0 : 1;
        }
        RunResult r = o.mode == "live" ? run_live(o) : run_headless(o, o.profile);
        print_json(o, r);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "engine_bench: " << ex.what() << "\n";
        std::cout << "{\"schema\":\"engine_bench_v1\",\"label\":\"" << json_escape(o.label) << "\",\"map\":\""
                  << json_escape(o.map) << "\",\"players\":" << o.players << ",\"end_reason\":\"error\",\"error\":\""
                  << json_escape(ex.what()) << "\"}\n";
        return 1;
    }
}
