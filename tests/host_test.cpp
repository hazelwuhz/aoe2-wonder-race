// Integration test for the match host (issue #188). Every client here is a protocol client on a
// real TCP socket; the host runs in barrier mode so the test does not depend on timing.
//
// AOE_HOST_TEST_PLAYERS (default 2) and AOE_HOST_TEST_MAP choose the seats and map. Eight seats
// need an eight-seat map, for example AOE_HOST_TEST_PLAYERS=8 AOE_HOST_TEST_MAP=acclivity#1 with
// AOE_REAL_MAP_CACHE pointing at an 8-seat cache.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "host.hpp"
#include "sim.hpp"

using namespace aoe;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

class Conn {
public:
    explicit Conn(int port) {
        fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(static_cast<uint16_t>(port));
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        timeval tv{20, 0};
        setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        if (::connect(fd_, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) fd_ = -1;
    }
    ~Conn() { close(); }
    void close() {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }
    bool ok() const { return fd_ >= 0; }
    void send(const std::string& line) {
        std::string out = line + "\n";
        if (fd_ >= 0) ::send(fd_, out.data(), out.size(), MSG_NOSIGNAL);
    }
    // Next message, or a Null Json when the connection closed or timed out.
    Json next() {
        for (;;) {
            size_t pos = buf_.find('\n');
            if (pos != std::string::npos) {
                std::string line = buf_.substr(0, pos);
                buf_.erase(0, pos + 1);
                return parse_json(line);
            }
            char tmp[8192];
            ssize_t n = fd_ >= 0 ? ::recv(fd_, tmp, sizeof(tmp), 0) : -1;
            if (n <= 0) return Json{};
            buf_.append(tmp, static_cast<size_t>(n));
        }
    }

private:
    int fd_ = -1;
    std::string buf_;
};

std::string hello(const std::string& name, const std::string& role, int seat = 0, const std::string& token = "") {
    std::string s = "{\"type\":\"hello\",\"protocol\":\"aoe2host_v1\",\"name\":\"" + name + "\",\"role\":\"" + role +
                    "\",\"kind\":\"bot\"";
    if (seat > 0) s += ",\"seat\":" + std::to_string(seat) + ",\"token\":\"" + token + "\"";
    return s + "}";
}

struct BotReport {
    int seat = 0;
    bool ended = false;
    int obs = 0;
    std::set<std::string> reasons;  // rejection reasons this bot saw
    int rejoin_tick = -1;
    bool obs_after_rejoin = false;
};

void run_bot(int port, int index, int n_players, BotReport& rep) {
    auto conn = std::make_unique<Conn>(port);
    conn->send(hello("bot" + std::to_string(index), "player"));
    Json w = conn->next();
    if (w.str("type") != "welcome") return;
    rep.seat = w.inum("seat");
    std::string token = w.str("token");
    conn->send("{\"type\":\"ready\"}");
    uint64_t seq = 1;
    auto command = [&](const std::string& body) { conn->send("{\"type\":\"command\",\"command\":" + body + "}"); };
    bool rejoined = false;
    for (;;) {
        Json m = conn->next();
        const std::string type = m.str("type");
        if (type.empty() || type == "end") {
            rep.ended = type == "end";
            return;
        }
        int tick = -1;
        if (type == "start") tick = m.inum("tick");
        if (type == "tick") tick = m.inum("tick");
        if (type == "result") {
            const Json& r = m["result"];
            if (!r.flag("accepted")) rep.reasons.insert(r.str("reason"));
            continue;
        }
        if (type == "obs") {
            ++rep.obs;
            if (rejoined) rep.obs_after_rejoin = m.inum("seat") == rep.seat;
            continue;
        }
        if (tick < 0) continue;
        if (tick % 8 == 0) command("{\"seq\":" + std::to_string(seq++) + ",\"type\":\"train\",\"arg\":\"villager\"}");
        if (rep.seat == 1 && tick == 0) {
            int other = n_players >= 2 ? 2 : 1;
            if (other != 1)
                command("{\"slot\":" + std::to_string(other) + ",\"seq\":900,\"type\":\"train\",\"arg\":\"villager\"}");
            command("{\"seq\":1000,\"type\":\"stop\",\"units\":[]}");
            command("{\"seq\":1000,\"type\":\"stop\",\"units\":[]}");
        }
        if (rep.seat == 1 && tick == 4) command("{\"seq\":1001,\"tick\":1,\"type\":\"train\",\"arg\":\"villager\"}");
        if (rep.seat == 2 && tick == 20 && !rejoined) {
            // Drop the connection, then come back with the seat's token.
            conn->close();
            conn = std::make_unique<Conn>(port);
            conn->send(hello("bot" + std::to_string(index), "player", rep.seat, token));
            Json again = conn->next();
            if (again.str("type") != "welcome" || again.inum("seat") != rep.seat) return;
            rep.rejoin_tick = again.inum("tick");
            rejoined = true;
            conn->send("{\"type\":\"done\",\"tick\":" + std::to_string(rep.rejoin_tick) + "}");
            continue;
        }
        conn->send("{\"type\":\"done\",\"tick\":" + std::to_string(tick) + "}");
    }
}

struct SpectatorReport {
    bool ended = false;
    int obs = 0;
    int seats_in_obs = 0;
    bool command_refused = false;
};

void run_spectator(int port, SpectatorReport& rep) {
    Conn conn(port);
    conn.send(hello("watcher", "spectator"));
    bool sent = false;
    for (;;) {
        Json m = conn.next();
        const std::string type = m.str("type");
        if (type.empty() || type == "end") {
            rep.ended = type == "end";
            return;
        }
        if (type == "obs") {
            ++rep.obs;
            rep.seats_in_obs = static_cast<int>(m["players"].a.size());
            if (!sent) {
                conn.send("{\"type\":\"command\",\"command\":{\"seq\":1,\"type\":\"stop\",\"units\":[]}}");
                sent = true;
            }
        }
        if (type == "result" && m["result"].str("reason") == "spectator") rep.command_refused = true;
    }
}

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

// Rebuilds the match and replays the commands the host applied; the end state must match.
void check_replay(const HostConfig& cfg, const MatchHost& host) {
    auto sim = cmdlog::make_sim(cfg.match);
    CommandStream stream(cfg.match.players);
    std::multimap<int, Command> todo;
    for (const CommandResult& r : host.results())
        if (r.reason != "late" && r.reason != "duplicate") todo.insert({r.command.tick, r.command});
    while (sim->tick < host.sim()->tick) {
        auto range = todo.equal_range(sim->tick);
        for (auto it = range.first; it != range.second; ++it) stream.submit(it->second, sim->tick);
        stream.apply_due(*sim);
        sim->step();
    }
    expect(state_checksum(*sim) == state_checksum(*host.sim()), "replaying the host's commands gives the same end state");
}

void full_match(int n_players, const std::string& map) {
    HostConfig cfg;
    cfg.match.players = n_players;
    cfg.match.map = map;
    cfg.match.seconds = 30;
    cfg.match.seed = 3;
    cfg.rate = 0;  // barrier mode
    cfg.barrier_timeout = 10;
    cfg.log_path = "host_test.log";
    cfg.seats.assign(n_players, "client");
    MatchHost host(cfg);
    int port = host.listen();
    expect(port > 0, "host listens");
    if (port <= 0) return;
    int code = -1;
    std::thread server([&] { code = host.run(); });
    std::vector<BotReport> bots(n_players);
    std::vector<std::thread> threads;
    SpectatorReport spec;
    std::thread watcher([&] { run_spectator(port, spec); });
    for (int i = 0; i < n_players; ++i) threads.emplace_back([&, i] { run_bot(port, i, n_players, bots[i]); });
    for (auto& t : threads) t.join();
    watcher.join();
    server.join();
    expect(code == 0, "host finished the game");
    std::set<int> seats;
    for (const BotReport& b : bots) {
        seats.insert(b.seat);
        expect(b.ended, "bot on seat " + std::to_string(b.seat) + " saw the end");
        expect(b.obs > 0, "bot got observations");
    }
    expect(static_cast<int>(seats.size()) == n_players, "every client got its own seat");
    for (const BotReport& b : bots) {
        if (b.seat == 1) {
            if (n_players >= 2) expect(b.reasons.count("not_your_seat"), "a command for another seat is refused");
            expect(b.reasons.count("duplicate"), "a repeated seq is refused");
            expect(b.reasons.count("late"), "a command for a past tick is refused");
        }
        if (b.seat == 2) {
            expect(b.rejoin_tick >= 20, "a rejoining client gets the current tick");
            expect(b.obs_after_rejoin, "a rejoining client gets its observation");
        }
    }
    int seq1000 = 0, foreign = 0;
    for (const CommandResult& r : host.results()) {
        if (r.command.slot == 1 && r.command.seq == 1000 && r.reason != "duplicate") ++seq1000;
        if (r.command.seq == 900) ++foreign;
    }
    expect(seq1000 == 1, "a duplicated input runs once");
    expect(foreign == 0, "a refused foreign command never reaches the engine");
    expect(spec.ended && spec.obs > 0, "the spectator watched to the end");
    expect(spec.seats_in_obs == n_players, "the spectator sees every seat");
    expect(spec.command_refused, "a spectator cannot command");
    std::string log = read_file("host_test.log");
    expect(log.rfind("{\"kind\":\"header\",\"format\":\"aoe2cmd_v1\"", 0) == 0, "the log starts with its header");
    expect(log.find("client:bot:bot0") != std::string::npos, "log marks bot clients");
    expect(log.find("\"event\":\"rejoin\"") != std::string::npos, "log records the rejoin");
    expect(log.find("\"kind\":\"end\"") != std::string::npos, "log records the end");
    check_replay(cfg, host);
}

void ai_seat_match() {
    HostConfig cfg;
    cfg.match.players = 2;
    cfg.match.seconds = 20;
    cfg.rate = 0;
    cfg.seats = {"client", "ai"};
    cfg.log_path = "host_test_ai.log";
    MatchHost host(cfg);
    int port = host.listen();
    int code = -1;
    std::thread server([&] { code = host.run(); });
    BotReport bot;
    run_bot(port, 0, 2, bot);
    server.join();
    expect(code == 0 && bot.ended && bot.seat == 1, "a client plays against a built-in AI seat");
    int ai_accepted = 0;
    for (const CommandResult& r : host.results())
        if (r.command.slot == 2 && r.accepted) ++ai_accepted;
    expect(ai_accepted > 0, "the built-in AI acts through the command stream");
    std::string log = read_file("host_test_ai.log");
    expect(log.find("\"controllers\":[\"client:bot:bot0\",\"demo\"]") != std::string::npos, "log names both controllers");
}

void lobby_checks() {
    HostConfig cfg;
    cfg.match.players = 2;
    cfg.seats = {"client", "ai"};
    MatchHost host(cfg);
    int port = host.listen();
    std::thread server([&] { host.run(); });
    Conn first(port);
    first.send(hello("first", "player"));
    Json w = first.next();
    expect(w.str("type") == "welcome" && w.inum("seat") == 1 && !w.str("token").empty(), "first client gets seat 1");
    Conn extra(port);
    extra.send(hello("extra", "player"));
    Json m = extra.next();
    while (m.str("type") == "lobby") m = extra.next();
    expect(m.str("type") == "error" && m.str("reason") == "no_open_seat", "a player with no open seat is refused");
    Conn wrong(port);
    wrong.send("{\"type\":\"hello\",\"protocol\":\"aoe2host_v0\"}");
    m = wrong.next();
    expect(m.str("type") == "error" && m.str("reason") == "protocol", "a different protocol version is refused");
    Conn thief(port);
    thief.send(hello("thief", "player", 1, "not-the-token"));
    m = thief.next();
    while (m.str("type") == "lobby") m = thief.next();
    expect(m.str("type") == "error", "a seat cannot be taken without its token");
    host.stop();
    server.join();
    expect(!host.sim() || host.sim()->tick == 0, "nothing ran before everyone was ready");
}

}  // namespace

int main() {
    int n = 2;
    std::string map;
    if (const char* e = std::getenv("AOE_HOST_TEST_PLAYERS")) n = std::atoi(e);
    if (const char* e = std::getenv("AOE_HOST_TEST_MAP")) map = e;
    lobby_checks();
    full_match(n, map);
    ai_seat_match();
    if (failures) {
        std::cerr << "host_test FAILED (" << failures << ")\n";
        return 1;
    }
    std::cout << "host_test ok (" << n << " seats)\n";
    return 0;
}
