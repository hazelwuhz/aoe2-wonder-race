// Process-wide count of full games, by phase, for equal-game-budget experiments.
//
// Every place that starts a whole game (a vector game in play_task, a macro game in
// play_macro_task, an actor-critic training episode in train_ac_more, and an episode
// in rl_train's run_episode) calls ledger::start_game with the phase it belongs to.
// The ledger counts the game and keeps the shortest and longest configured horizon in
// each phase, so a harness can check that no game was shortened.
//
// Phases:
//   train   a game on a training map that the algorithm learns or tunes from
//   select  a game on a training map that scores the final policy of one
//           hyperparameter trial (used to choose between trials)
//   eval    a game on an evaluation map
//   replay  a deterministic re-run of a game already counted in train, kept only for
//           reporting (transfer replays the start and best vectors on the train tasks)
//   other   anything else (the default for commands that set no phase)
//
// Budget: --ledger-train-cap N refuses the (N+1)-th game counted in train + select.
// A refused game is not played; it is reported in "refused" and the command's own
// failure handling sees a failed game. The harness treats any refusal as an error.
#pragma once

#include <atomic>
#include <cstdio>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/resource.h>

namespace aoe {
namespace ledger {

enum Phase { Train = 0, Select = 1, Eval = 2, Replay = 3, Other = 4, NPhases = 5 };

inline const char* phase_name(int p) {
    static const char* names[NPhases] = {"train", "select", "eval", "replay", "other"};
    return (p >= 0 && p < NPhases) ? names[p] : "other";
}

inline bool parse_phase(const std::string& s, Phase& out) {
    for (int p = 0; p < NPhases; ++p)
        if (s == phase_name(p)) {
            out = static_cast<Phase>(p);
            return true;
        }
    return false;
}

struct State {
    std::mutex mu;
    long games[NPhases] = {0, 0, 0, 0, 0};
    double min_horizon[NPhases];
    double max_horizon[NPhases];
    long refused = 0;
    long train_cap = 0;  // 0 = no cap
    std::atomic<int> current{Other};
    State() {
        for (int p = 0; p < NPhases; ++p) {
            min_horizon[p] = std::numeric_limits<double>::infinity();
            max_horizon[p] = 0;
        }
    }
};

inline State& state() {
    static State s;
    return s;
}

inline void set_train_cap(long cap) { state().train_cap = cap; }
inline Phase current_phase() { return static_cast<Phase>(state().current.load()); }
inline void set_phase(Phase p) { state().current.store(p); }

// Sets the phase for the games started while it is alive (games are started from
// worker threads, but phases change only between batches on the calling thread).
struct PhaseScope {
    int saved;
    explicit PhaseScope(Phase p) : saved(state().current.exchange(p)) {}
    ~PhaseScope() { state().current.store(saved); }
    PhaseScope(const PhaseScope&) = delete;
    PhaseScope& operator=(const PhaseScope&) = delete;
};

// Counts one game in phase p with the given configured horizon (game seconds).
// Returns false, and counts a refusal, when the game would exceed the train cap.
inline bool start_game(Phase p, double horizon) {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.train_cap > 0 && (p == Train || p == Select) && s.games[Train] + s.games[Select] >= s.train_cap) {
        ++s.refused;
        return false;
    }
    ++s.games[p];
    if (horizon < s.min_horizon[p]) s.min_horizon[p] = horizon;
    if (horizon > s.max_horizon[p]) s.max_horizon[p] = horizon;
    return true;
}

inline bool start_game(double horizon) { return start_game(current_phase(), horizon); }

inline double process_cpu_seconds() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return u.ru_utime.tv_sec + u.ru_utime.tv_usec / 1e6 + u.ru_stime.tv_sec + u.ru_stime.tv_usec / 1e6;
}

inline std::string to_json() {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    std::ostringstream o;
    o.precision(10);
    o << "{\"version\":\"game-ledger-1\",\"games\":{";
    for (int p = 0; p < NPhases; ++p) o << (p ? "," : "") << "\"" << phase_name(p) << "\":" << s.games[p];
    o << "},\"horizon_s\":{";
    for (int p = 0; p < NPhases; ++p) {
        o << (p ? "," : "") << "\"" << phase_name(p) << "\":";
        if (s.games[p] == 0) o << "null";
        else o << "{\"min\":" << s.min_horizon[p] << ",\"max\":" << s.max_horizon[p] << "}";
    }
    o << "},\"train_cap\":" << s.train_cap << ",\"refused\":" << s.refused
      << ",\"process_cpu_s\":" << process_cpu_seconds() << "}";
    return o.str();
}

inline bool write_json(const std::string& path) {
    std::ofstream f(path);
    f << to_json() << "\n";
    f.close();
    return static_cast<bool>(f);
}

}  // namespace ledger
}  // namespace aoe
