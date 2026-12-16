// A headless match host for mixed human and AI seats (issue #188, first slice).
//
// The engine is the authority. Clients connect over TCP, take a seat, and send tick-labelled
// commands in the aoe2cmd_v1 command format (see commands.hpp). The host applies them through one
// CommandStream, steps the simulation, and sends each seat its own observation under that seat's
// fog. Spectators get the full observer view and cannot send commands.
//
// Protocol "aoe2host_v1": one JSON object per line, UTF-8, '\n' terminated.
//
// Client to host
//   {"type":"hello","protocol":"aoe2host_v1","name":"...","role":"player"|"spectator",
//    "kind":"human"|"bot","seat":N,"token":"..."}       seat and token only to rejoin
//   {"type":"ready"}                                       lobby only
//   {"type":"command","command":{...}}                     slot is optional and must be the seat
//   {"type":"done","tick":T}                               barrier mode: finished with tick T
//   {"type":"pause"} / {"type":"resume"}                   only when the host allows pausing
//   {"type":"bye"}
//
// Host to client
//   {"type":"welcome","protocol":...,"seat":N,"token":"...","players":n,"tick":T,"settings":{...}}
//   {"type":"lobby","seats":[{"seat":1,"assign":"client"|"ai","name":...,"kind":...,
//                             "connected":b,"ready":b}, ...]}
//   {"type":"obs","tick":T,...}                            every obs_every ticks and on (re)join
//   {"type":"start","tick":0}                              after the first observation
//   {"type":"tick","tick":T}                               every tick, players only, after any obs
//   {"type":"result","result":{...}}                       each of the seat's own commands
//   {"type":"paused","by":N} / {"type":"resumed","by":N}
//   {"type":"end","tick":T,"winner":W,"reason":"..."}
//   {"type":"error","reason":"..."}                        the connection is closed after it
//
// A command for a tick that has already been stepped is rejected as "late" and a repeated
// (seat, seq) as "duplicate", so a late or duplicated input runs at most once. A command whose
// slot is not the sender's seat is rejected as "not_your_seat" and never reaches the engine.
//
// Disconnects. The seat stays assigned and idle; the game goes on. The client rejoins with its
// seat and the token from its welcome and gets the current tick and its observation at once.
// Host loss ends the game for everyone; the log written so far is kept.
#pragma once
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "command_log.hpp"
#include "commands.hpp"

namespace aoe {

constexpr const char* kHostProtocol = "aoe2host_v1";

struct HostConfig {
    cmdlog::Settings match;
    // One entry per seat: "client" waits for a protocol client, "ai" runs the built-in demo
    // controller through the same command stream.
    std::vector<std::string> seats;
    std::string bind = "127.0.0.1";
    int port = 0;  // 0 picks a free port
    // Game seconds per wall second. 0 is barrier mode: each tick waits until every connected
    // player has sent "done" for it, or until barrier_timeout wall seconds pass.
    double rate = 1.0;
    double barrier_timeout = 5.0;
    int obs_every = 4;  // ticks between observations
    bool allow_pause = false;
    std::string log_path;  // aoe2cmd_v1 log with extra "net" lines; empty for none
    std::string engine_version = "unknown";
};

// Observation for one seat (0 is the observer: everything, no fog).
std::string observation_json(const Simulation& sim, int seat);

class MatchHost {
public:
    explicit MatchHost(HostConfig config);
    ~MatchHost();

    // Binds and listens. Returns the port, or -1 with error() set.
    int listen();
    // Runs the lobby and the match until the game ends or stop() is called. Returns 0 on a
    // finished game.
    int run();
    void stop() { stop_ = true; }
    const std::string& error() const { return error_; }
    const Simulation* sim() const { return sim_.get(); }
    const std::vector<CommandResult>& results() const { return stream_->results(); }

private:
    struct Client;
    void accept_clients();
    void read_client(Client& c);
    void handle(Client& c, const std::string& line);
    void handle_hello(Client& c, const Json& j);
    void handle_command(Client& c, const Json& j);
    void send(Client& c, const std::string& line);
    void broadcast(const std::string& line, bool players, bool spectators);
    void send_lobby();
    void drop(Client& c, const std::string& why);
    bool lobby_ready() const;
    void start_match();
    void step_once();
    bool barrier_met() const;
    void log_line(const std::string& line);
    void net_event(const std::string& event, int seat, const std::string& detail);
    std::string welcome_json(const Client& c) const;

    HostConfig config_;
    std::unique_ptr<Simulation> sim_;
    std::unique_ptr<CommandStream> stream_;
    std::vector<cmdlog::DemoController> ai_;
    std::map<int, cmdlog::DemoController*> ai_by_seat_;
    std::vector<std::unique_ptr<Client>> clients_;
    struct Seat {
        std::string assign;  // client | ai
        std::string name, kind, token;
        bool taken = false, ready = false;
        Client* client = nullptr;
        int done_tick = -1;
    };
    std::vector<Seat> seats_;  // index 1..n
    int listen_fd_ = -1;
    bool started_ = false, ended_ = false, paused_ = false;
    volatile bool stop_ = false;
    std::string error_;
    std::FILE* log_ = nullptr;
    std::vector<std::string> lobby_log_;
    double barrier_since_ = 0;
};

}  // namespace aoe
