// One per-player command stream for headless matches, human play and replay (issue #183).
//
// Every controller, human or AI, submits Command records labelled with a player slot and the
// simulation tick they are meant for. The engine validates each command when it is applied and
// returns a reason for every rejection. A CommandLog records the starting settings, every
// accepted and rejected command, and periodic state checksums, so the same commands replayed on
// the same build give the same game, and a different build reports the first tick that differs.
//
// Timing. A command labelled tick T runs at the start of the step that advances the simulation
// from tick T to T+1, before that step's controllers and movement. Submitting a command for a tick
// that has already been stepped is a late input: it is rejected ("late"), never shifted.
//
// Ordering. Within one tick, slots take turns in a rotating order so no seat always acts first:
// on tick T the first slot is 1 + (T mod n_players), then the following slots in increasing order,
// wrapping round. Within a slot, commands run in increasing sequence number. A slot may use a
// sequence number once; a repeat is rejected ("duplicate") and never runs twice.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "json.hpp"

namespace aoe {

class Simulation;

enum class CommandType { Move, Stop, Gather, Build, Train, Research, Attack, Resign };

const char* command_type_name(CommandType type);
bool parse_command_type(const std::string& name, CommandType& out);

struct Command {
    int slot = 0;           // player id, 1..n_players
    int tick = 0;           // simulation tick the command is meant for
    uint64_t seq = 0;       // per-slot sequence number, unique within the slot
    CommandType type = CommandType::Stop;
    std::vector<int> units;  // selected villagers or units (move, stop, gather, build, attack)
    int target = -1;        // resource node (gather), building (train, research, build), unit (attack)
    bool has_tile = false;  // move destination or building origin
    double x = 0, y = 0;
    std::string arg;        // building kind (build), unit kind (train), technology (research)
};

struct CommandResult {
    Command command;
    bool accepted = false;
    std::string reason;   // empty when accepted
    int applied_tick = -1;  // tick at which the engine applied or rejected it
    int created_id = -1;  // a foundation placed by a build command
};

// One-line JSON text. command_from_json reads what command_to_json writes.
std::string command_to_json(const Command& c);
bool command_from_json(const Json& j, Command& out, std::string& error);
std::string result_to_json(const CommandResult& r);

// A text image of the gameplay state and its SHA-256. Replays compare these.
std::string state_text(const Simulation& sim);
std::string state_checksum(const Simulation& sim);

class CommandStream {
public:
    explicit CommandStream(int n_players) : n_players_(n_players) {}

    // Queues a command. Rejects it at once (and records the rejection) when it is late or a
    // duplicate; everything else is checked by the engine when its tick comes.
    bool submit(const Command& c, int current_tick, std::string* reason = nullptr);

    // Applies every queued command labelled with the simulation's current tick, in the documented
    // order. Call it right before Simulation::step. Returns this tick's results.
    std::vector<CommandResult> apply_due(Simulation& sim);

    // Every result so far, in the order the engine decided them.
    const std::vector<CommandResult>& results() const { return results_; }
    size_t pending() const { return pending_.size(); }

private:
    CommandResult apply_one(Simulation& sim, const Command& c);

    int n_players_;
    std::map<int, std::vector<Command>> pending_;  // by tick
    std::set<std::pair<int, uint64_t>> seen_;      // (slot, seq)
    std::vector<CommandResult> results_;
};

// Order in which slots act on a tick (see the header comment).
std::vector<int> slot_order(int tick, int n_players);

}  // namespace aoe
