#pragma once
/* Internal match object for the live library. Not part of the C API.
   The selftest hooks include this header. The shared library does not export them. */
#include "macro_algos.hpp"
#include "policy.hpp"

#include <memory>
#include <string>
#include <vector>

struct Live {
    std::unique_ptr<aoe::Simulation> sim;
    std::unique_ptr<aoe::MacroEnv> env;
    std::unique_ptr<aoe::Mcts> mcts;
    aoe::AcModel ac;
    std::string macro_algo;
    double next_decision = 0;
    aoe::Simulation* S() { return env ? &env->sim : sim.get(); }
    std::vector<aoe::Policy> policies;
    int view_player = 0;
    std::string mapblob;
    std::string frame;
    size_t event_at = 0;
    size_t event_built_from = 0;
    bool frame_ready = false;
    bool frame_copied = true;

    void discard_frame() {
        if (frame_ready && !frame_copied) event_at = event_built_from;
        frame_ready = false;
    }
};

inline Live* as_live(void* match) { return static_cast<Live*>(match); }
