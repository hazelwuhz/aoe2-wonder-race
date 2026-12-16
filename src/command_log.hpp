// Shared pieces of the aoe2cmd_v1 command log (issue #183): match settings, the log header,
// and a small command-only AI used by aoe2replay and aoe2host.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "commands.hpp"
#include "paths.hpp"
#include "sim.hpp"

namespace aoe::cmdlog {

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

std::string file_sha256(const std::string& path);
std::string quote(const std::string& s);
std::unique_ptr<Simulation> make_sim(const Settings& st);

// controllers: one label per seat. Empty means st.controller for every seat.
std::string header_json(const Settings& st, const Simulation& sim, const std::string& engine_version,
                        const std::vector<std::string>& controllers = {});

// A deliberately small command AI: it sees only what Simulation exposes to its own seat (known
// resource nodes, its own units) and acts only by submitting commands. It is a test driver for
// the command path, not a strong player.
class DemoController {
public:
    explicit DemoController(int slot) : slot_(slot) {}
    void act(Simulation& sim, CommandStream& stream);

private:
    int slot_;
    uint64_t next_seq_ = 1;
    int scout_leg_ = 0;
};

}  // namespace aoe::cmdlog
