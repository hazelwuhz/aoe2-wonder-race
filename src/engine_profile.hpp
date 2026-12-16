// Engine cost counters and optional per-phase step timers (issue #189).
//
// The counters are plain thread-local integers that the engine always bumps. They never feed
// back into gameplay, so a game with or without a reader produces the same state and events.
// The phase timers run only when Simulation::profile points at a StepProfile; with the default
// nullptr, step() reads no clock.
#pragma once
#include <chrono>
#include <cstdint>

namespace aoe {

struct EngineCounters {
    uint64_t path_requests = 0;      // find_path calls
    uint64_t path_region_rejects = 0;  // calls answered "unreachable" by the region check, before A*
    uint64_t path_searches = 0;      // calls that ran A*
    uint64_t path_expansions = 0;    // A* nodes expanded
    uint64_t path_cap_hits = 0;      // searches stopped by the 20,000-expansion cap (returned no path)
    uint64_t path_found = 0;         // searches that returned a path
    uint64_t grid_builds = 0;        // build_grid calls
    uint64_t grid_entities = 0;      // entities placed by build_grid
    uint64_t nearby_queries = 0;     // nearby() calls (target acquisition, aggro, Town Center arrows)
    uint64_t nearby_checks = 0;      // entity distance checks inside nearby()
    uint64_t separation_entities = 0;  // entities considered by separate_units
    uint64_t separation_pairs = 0;   // pair distance checks in separate_units
    uint64_t separation_pushes = 0;  // pairs closer than the separation distance
    uint64_t fog_updates = 0;        // per-player fog refreshes
    uint64_t fog_sources = 0;        // line-of-sight sources stamped into fog grids
};

inline EngineCounters& engine_counters() {
    thread_local EngineCounters counters;
    return counters;
}

inline void reset_engine_counters() { engine_counters() = EngineCounters{}; }

// Phases of Simulation::step, in execution order.
enum StepPhase : int {
    kPhaseQueues = 0,      // production and dock queues
    kPhaseGrid,            // spatial hash rebuild
    kPhaseAnimals,         // deer, boar, sheep, wolves
    kPhaseVillagers,       // villager orders, paths, gathering, building
    kPhaseUnits,           // scouts, ships, monks, trade carts
    kPhaseTcArrows,        // Town Center arrow targeting
    kPhaseSeparation,      // unit-unit separation
    kPhaseConstruction,    // foundations and completed buildings
    kPhaseResources,       // rot and relic gold
    kPhaseFog,             // sheep conversion and fog of war (every fourth tick)
    kPhaseVictory,         // victory checks
    kPhaseCount
};

inline const char* step_phase_name(int phase) {
    static const char* names[kPhaseCount] = {"queues",       "grid",      "animals",   "villagers",
                                             "units",        "tc_arrows", "separation", "construction",
                                             "resources",    "fog",       "victory"};
    return phase >= 0 && phase < kPhaseCount ? names[phase] : "?";
}

struct StepProfile {
    double seconds[kPhaseCount] = {};
    uint64_t steps = 0;
};

// Adds the time since the previous mark to one phase. Does nothing without a profile.
class PhaseClock {
public:
    explicit PhaseClock(StepProfile* profile) : profile_(profile) {
        if (profile_) last_ = std::chrono::steady_clock::now();
    }
    void mark(StepPhase phase) {
        if (!profile_) return;
        auto now = std::chrono::steady_clock::now();
        profile_->seconds[phase] += std::chrono::duration<double>(now - last_).count();
        last_ = now;
    }

private:
    StepProfile* profile_;
    std::chrono::steady_clock::time_point last_;
};

}  // namespace aoe
