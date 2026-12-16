#include "host.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <sstream>
#include <thread>

#include "sim.hpp"

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0  // macOS: SO_NOSIGPIPE is set on each socket instead
#endif

namespace aoe {

namespace {

using cmdlog::quote;

double wall_now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

const char* vmode_text(VMode mode) {
    switch (mode) {
        case VMode::WalkResource: return "walk_to_resource";
        case VMode::Gather: return "gather";
        case VMode::Return: return "return";
        case VMode::WalkBuild: return "walk_to_build";
        case VMode::Build: return "build";
        case VMode::Garrison: return "garrison";
        case VMode::Attack: return "attack";
        case VMode::Flee: return "flee";
        case VMode::Boarding: return "boarding";
        case VMode::Aboard: return "aboard";
        default: return "idle";
    }
}

std::string num(double v) {
    char b[32];
    std::snprintf(b, sizeof(b), "%.2f", v);
    return b;
}

Json jnum(double v) {
    Json j;
    j.type = Json::Num;
    j.n = v;
    return j;
}

std::string random_token() {
    std::random_device rd;
    static const char* hex = "0123456789abcdef";
    std::string t;
    for (int i = 0; i < 24; ++i) t += hex[rd() & 15];
    return t;
}

}  // namespace

std::string observation_json(const Simulation& sim, int seat) {
    const bool observer = seat <= 0;
    auto sees = [&](Point p) {
        if (observer || !sim.fog_enabled) return true;
        return sim.players[seat].fog.is_visible(p);
    };
    std::ostringstream s;
    s << "{\"type\":\"obs\",\"tick\":" << sim.tick << ",\"time\":" << num(sim.time) << ",\"seat\":" << seat
      << ",\"winner\":" << sim.winner << ",\"players\":[";
    bool first = true;
    for (int pid = 1; pid <= sim.n_players; ++pid) {
        if (!observer && pid != seat) continue;
        const Player& p = sim.players[pid];
        s << (first ? "" : ",") << "{\"seat\":" << pid << ",\"stock\":[" << num(p.stock[0]) << "," << num(p.stock[1])
          << "," << num(p.stock[2]) << "," << num(p.stock[3]) << "],\"age\":" << quote(p.age)
          << ",\"pop\":" << sim.population(pid) << ",\"cap\":" << sim.pop_cap(pid) << ",\"queue\":[";
        for (size_t i = 0; i < p.queue.size(); ++i) s << (i ? "," : "") << quote(p.queue[i].kind);
        s << "]}";
        first = false;
    }
    s << "],\"villagers\":[";
    first = true;
    for (int id : sim.villagers.order) {
        const Villager* v = sim.villagers.get(id);
        if (!v || (v->owner != seat && !sees(v->position))) continue;
        s << (first ? "" : ",") << "[" << v->id << "," << v->owner << "," << num(v->position.x) << ","
          << num(v->position.y) << "," << num(v->hp) << "," << quote(vmode_text(v->mode)) << "]";
        first = false;
    }
    s << "],\"units\":[";
    first = true;
    for (int id : sim.units.order) {
        const Unit* u = sim.units.get(id);
        if (!u || (u->owner != seat && !sees(u->position))) continue;
        s << (first ? "" : ",") << "[" << u->id << "," << u->owner << "," << quote(u->kind) << ","
          << num(u->position.x) << "," << num(u->position.y) << "," << num(u->hp) << "," << quote(u->mode) << "]";
        first = false;
    }
    s << "],\"buildings\":[";
    first = true;
    for (int id : sim.world.buildings.order) {
        const Building* b = sim.world.buildings.get(id);
        if (!b) continue;
        Point centre{b->position.x + (b->width - 1) / 2.0, b->position.y + (b->height - 1) / 2.0};
        if (b->owner != seat && !sees(b->position) && !sees(centre)) continue;
        s << (first ? "" : ",") << "[" << b->id << "," << b->owner << "," << quote(b->kind) << ","
          << static_cast<int>(b->position.x) << "," << static_cast<int>(b->position.y) << "," << b->width << ","
          << b->height << "," << num(b->progress) << "]";
        first = false;
    }
    s << "],\"resources\":[";
    first = true;
    if (observer) {
        for (int id : sim.world.resources.order) {
            const ResourceNode* n = sim.world.resources.get(id);
            if (!n || !n->alive) continue;
            s << (first ? "" : ",") << "[" << n->id << "," << quote(n->kind) << "," << num(n->position.x) << ","
              << num(n->position.y) << "," << num(n->amount) << "]";
            first = false;
        }
    } else {
        // What this seat knows: the nodes it has seen, with the amount it last saw.
        const Player& p = sim.players[seat];
        for (int id : p.known.order) {
            const KnownNode* k = p.known.get(id);
            if (!k || !k->alive || k->amount <= 0) continue;
            s << (first ? "" : ",") << "[" << k->id << "," << quote(k->kind) << "," << num(k->x) << "," << num(k->y)
              << "," << num(k->amount) << "]";
            first = false;
        }
    }
    s << "]}";
    return s.str();
}

struct MatchHost::Client {
    int fd = -1;
    std::string inbuf;
    bool hello = false, spectator = false, closed = false;
    int seat = 0;
    std::string name, kind;
};

MatchHost::MatchHost(HostConfig config) : config_(std::move(config)) {
    int n = config_.match.players;
    if (static_cast<int>(config_.seats.size()) < n) config_.seats.resize(n, "client");
    seats_.resize(n + 1);
    for (int pid = 1; pid <= n; ++pid) {
        seats_[pid].assign = config_.seats[pid - 1] == "ai" ? "ai" : "client";
        if (seats_[pid].assign == "ai") {
            seats_[pid].taken = seats_[pid].ready = true;
            seats_[pid].name = "demo";
            seats_[pid].kind = "builtin";
        }
    }
    ai_.reserve(n);
    for (int pid = 1; pid <= n; ++pid)
        if (seats_[pid].assign == "ai") {
            ai_.emplace_back(pid);
            ai_by_seat_[pid] = &ai_.back();
        }
}

MatchHost::~MatchHost() {
    for (auto& c : clients_)
        if (c->fd >= 0) ::close(c->fd);
    if (listen_fd_ >= 0) ::close(listen_fd_);
    if (log_) std::fclose(log_);
}

int MatchHost::listen() {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        error_ = "socket failed";
        return -1;
    }
    int one = 1;
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(config_.port));
    if (inet_pton(AF_INET, config_.bind.c_str(), &addr.sin_addr) != 1) {
        error_ = "bad bind address " + config_.bind;
        return -1;
    }
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(listen_fd_, 16) != 0) {
        error_ = "cannot listen on " + config_.bind + ":" + std::to_string(config_.port);
        return -1;
    }
    fcntl(listen_fd_, F_SETFL, fcntl(listen_fd_, F_GETFL) | O_NONBLOCK);
    socklen_t len = sizeof(addr);
    getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len);
    return ntohs(addr.sin_port);
}

void MatchHost::log_line(const std::string& line) {
    if (!log_) return;
    // The header comes first, so lobby events wait until the match starts.
    if (!started_) {
        lobby_log_.push_back(line);
        return;
    }
    std::fputs(line.c_str(), log_);
    std::fputc('\n', log_);
    std::fflush(log_);  // a host crash keeps everything up to the last tick
}

void MatchHost::net_event(const std::string& event, int seat, const std::string& detail) {
    std::ostringstream s;
    s << "{\"kind\":\"net\",\"event\":" << quote(event) << ",\"tick\":" << (sim_ ? sim_->tick : -1)
      << ",\"seat\":" << seat << ",\"wall\":" << num(wall_now());
    if (!detail.empty()) s << ",\"detail\":" << quote(detail);
    s << "}";
    log_line(s.str());
}

void MatchHost::send(Client& c, const std::string& line) {
    if (c.closed) return;
    std::string out = line + "\n";
    size_t off = 0;
    while (off < out.size()) {
        ssize_t n = ::send(c.fd, out.data() + off, out.size() - off, MSG_NOSIGNAL);
        if (n <= 0) {
            drop(c, "send failed");
            return;
        }
        off += static_cast<size_t>(n);
    }
}

void MatchHost::broadcast(const std::string& line, bool players, bool spectators) {
    for (auto& c : clients_) {
        if (c->closed || !c->hello) continue;
        if ((c->spectator && spectators) || (!c->spectator && players)) send(*c, line);
    }
}

void MatchHost::send_lobby() {
    std::ostringstream s;
    s << "{\"type\":\"lobby\",\"seats\":[";
    for (int pid = 1; pid < static_cast<int>(seats_.size()); ++pid) {
        const Seat& st = seats_[pid];
        s << (pid > 1 ? "," : "") << "{\"seat\":" << pid << ",\"assign\":" << quote(st.assign)
          << ",\"name\":" << quote(st.name) << ",\"kind\":" << quote(st.kind)
          << ",\"connected\":" << ((st.assign == "ai" || st.client) ? "true" : "false")
          << ",\"ready\":" << (st.ready ? "true" : "false") << "}";
    }
    s << "]}";
    broadcast(s.str(), true, true);
}

void MatchHost::drop(Client& c, const std::string& why) {
    if (c.closed) return;
    c.closed = true;
    ::close(c.fd);
    c.fd = -1;
    if (c.seat > 0 && seats_[c.seat].client == &c) {
        seats_[c.seat].client = nullptr;
        if (!started_) {
            // Before the start a seat that leaves is free again.
            seats_[c.seat].taken = seats_[c.seat].ready = false;
            seats_[c.seat].name.clear();
        }
        net_event("disconnect", c.seat, why);
        if (!started_) send_lobby();
    } else if (c.spectator) {
        net_event("spectator_left", 0, why);
    }
}

std::string MatchHost::welcome_json(const Client& c) const {
    const cmdlog::Settings& m = config_.match;
    std::ostringstream s;
    s << "{\"type\":\"welcome\",\"protocol\":" << quote(kHostProtocol) << ",\"seat\":" << c.seat
      << ",\"role\":" << quote(c.spectator ? "spectator" : "player") << ",\"token\":"
      << quote(c.seat > 0 ? seats_[c.seat].token : "") << ",\"players\":" << m.players
      << ",\"tick\":" << (sim_ ? sim_->tick : 0) << ",\"started\":" << (started_ ? "true" : "false")
      << ",\"settings\":{\"map\":" << quote(m.map) << ",\"seed\":" << m.seed << ",\"tick_seconds\":" << m.tick
      << ",\"seconds\":" << m.seconds << ",\"fog\":" << (m.fog ? "true" : "false")
      << ",\"obs_every\":" << config_.obs_every << ",\"rate\":" << config_.rate
      << ",\"map_fingerprint\":" << quote(sim_ ? named_map_fingerprint(sim_->world) : "")
      << ",\"mechanics_sha256\":" << quote(cmdlog::file_sha256(m.mechanics)) << ",\"engine\":"
      << quote(config_.engine_version) << "}}";
    return s.str();
}

void MatchHost::handle_hello(Client& c, const Json& j) {
    if (j.str("protocol") != kHostProtocol) {
        send(c, "{\"type\":\"error\",\"reason\":\"protocol\",\"expected\":" + quote(kHostProtocol) + "}");
        drop(c, "protocol mismatch");
        return;
    }
    c.name = j.str("name");
    c.kind = j.str("kind") == "human" ? "human" : "bot";
    if (j.str("role") == "spectator") {
        c.spectator = true;
        c.hello = true;
        net_event("spectator_join", 0, c.kind + ":" + c.name);
        send(c, welcome_json(c));
        if (!started_) send_lobby();
        else send(c, observation_json(*sim_, 0));
        return;
    }
    int want = j.inum("seat", 0);
    int n = config_.match.players;
    // Rejoin: the seat's token proves it is the same client.
    if (want >= 1 && want <= n && seats_[want].taken && !seats_[want].client && !seats_[want].token.empty() &&
        j.str("token") == seats_[want].token) {
        c.seat = want;
        c.hello = true;
        seats_[want].client = &c;
        net_event("rejoin", want, c.kind + ":" + c.name);
        send(c, welcome_json(c));
        if (started_) send(c, observation_json(*sim_, want));
        else send_lobby();
        return;
    }
    if (started_) {
        send(c, "{\"type\":\"error\",\"reason\":\"started\"}");
        drop(c, "join after start");
        return;
    }
    int seat = 0;
    if (want >= 1 && want <= n && seats_[want].assign == "client" && !seats_[want].taken) seat = want;
    for (int pid = 1; pid <= n && !seat && want == 0; ++pid)
        if (seats_[pid].assign == "client" && !seats_[pid].taken) seat = pid;
    if (!seat) {
        send(c, "{\"type\":\"error\",\"reason\":\"no_open_seat\"}");
        drop(c, "no open seat");
        return;
    }
    c.seat = seat;
    c.hello = true;
    Seat& st = seats_[seat];
    st.taken = true;
    st.ready = false;
    st.client = &c;
    st.name = c.name;
    st.kind = c.kind;
    st.token = random_token();
    net_event("join", seat, c.kind + ":" + c.name);
    send(c, welcome_json(c));
    send_lobby();
}

void MatchHost::handle_command(Client& c, const Json& j) {
    auto reject = [&](const std::string& why, const std::string& raw) {
        send(c, "{\"type\":\"result\",\"result\":{\"command\":" + raw + ",\"accepted\":false,\"reason\":" + quote(why) +
                    ",\"applied_tick\":" + std::to_string(sim_ ? sim_->tick : -1) + "}}");
        net_event("rejected", c.seat, why);
    };
    const Json* cj = j.find("command");
    // Echo enough of a refused command for the client to match it to what it sent.
    std::string raw = "null";
    if (cj && cj->type == Json::Obj) {
        raw = "{\"seq\":" + std::to_string(static_cast<long long>(cj->num("seq", -1))) + ",\"type\":" + quote(cj->str("type")) + "}";
    }
    if (c.spectator) return reject("spectator", raw);
    if (!started_ || ended_) return reject("not_running", raw);
    if (!cj) return reject("bad_command", raw);
    if (cj->has("slot") && cj->inum("slot") != c.seat) return reject("not_your_seat", raw);
    Json copy = *cj;
    // The seat comes from the connection, never from the message.
    bool has_slot = false;
    for (auto& kv : copy.o)
        if (kv.first == "slot") {
            kv.second = jnum(c.seat);
            has_slot = true;
        }
    if (!has_slot) copy.o.push_back({"slot", jnum(c.seat)});
    if (!copy.has("tick")) copy.o.push_back({"tick", jnum(sim_->tick)});
    Command cmd;
    std::string err;
    if (!command_from_json(copy, cmd, err)) return reject("bad_command:" + err, raw);
    std::string why;
    if (!stream_->submit(cmd, sim_->tick, &why)) {
        CommandResult r;
        r.command = cmd;
        r.reason = why;
        r.applied_tick = sim_->tick;
        std::string line = result_to_json(r);
        log_line("{\"kind\":\"result\",\"result\":" + line + "}");
        send(c, "{\"type\":\"result\",\"result\":" + line + "}");
    }
}

void MatchHost::handle(Client& c, const std::string& line) {
    Json j;
    try {
        j = parse_json(line);
    } catch (const std::exception&) {
        send(c, "{\"type\":\"error\",\"reason\":\"bad_json\"}");
        drop(c, "bad json");
        return;
    }
    const std::string type = j.str("type");
    if (!c.hello && type != "hello") {
        send(c, "{\"type\":\"error\",\"reason\":\"hello_first\"}");
        drop(c, "no hello");
        return;
    }
    if (type == "hello") {
        if (c.hello) return;
        handle_hello(c, j);
    } else if (type == "ready") {
        if (c.seat > 0 && !started_) {
            seats_[c.seat].ready = true;
            net_event("ready", c.seat, "");
            send_lobby();
        }
    } else if (type == "command") {
        handle_command(c, j);
    } else if (type == "done") {
        if (c.seat > 0) seats_[c.seat].done_tick = std::max(seats_[c.seat].done_tick, j.inum("tick", -1));
    } else if (type == "pause" || type == "resume") {
        if (!config_.allow_pause || c.seat <= 0 || !started_) {
            send(c, "{\"type\":\"error\",\"reason\":\"pause_not_allowed\"}");
            return;
        }
        paused_ = type == "pause";
        net_event(type, c.seat, "");
        broadcast(std::string("{\"type\":\"") + (paused_ ? "paused" : "resumed") + "\",\"by\":" +
                      std::to_string(c.seat) + "}",
                  true, true);
    } else if (type == "bye") {
        drop(c, "bye");
    }
}

void MatchHost::accept_clients() {
    for (;;) {
        int fd = ::accept(listen_fd_, nullptr, nullptr);
        if (fd < 0) return;
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        timeval tv{2, 0};
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        auto c = std::make_unique<Client>();
        c->fd = fd;
        clients_.push_back(std::move(c));
    }
}

void MatchHost::read_client(Client& c) {
    char buf[8192];
    ssize_t n = ::recv(c.fd, buf, sizeof(buf), MSG_DONTWAIT);
    if (n == 0) {
        drop(c, "closed");
        return;
    }
    if (n < 0) return;
    c.inbuf.append(buf, static_cast<size_t>(n));
    if (c.inbuf.size() > (1u << 20)) {
        drop(c, "line too long");
        return;
    }
    size_t pos;
    while (!c.closed && (pos = c.inbuf.find('\n')) != std::string::npos) {
        std::string line = c.inbuf.substr(0, pos);
        c.inbuf.erase(0, pos + 1);
        if (!line.empty()) handle(c, line);
    }
}

bool MatchHost::lobby_ready() const {
    for (int pid = 1; pid < static_cast<int>(seats_.size()); ++pid)
        if (!seats_[pid].taken || !seats_[pid].ready || (seats_[pid].assign == "client" && !seats_[pid].client))
            return false;
    return true;
}

void MatchHost::start_match() {
    started_ = true;
    std::vector<std::string> controllers;
    for (int pid = 1; pid < static_cast<int>(seats_.size()); ++pid) {
        const Seat& st = seats_[pid];
        controllers.push_back(st.assign == "ai" ? "demo" : "client:" + st.kind + ":" + st.name);
    }
    if (log_) {
        std::fputs((cmdlog::header_json(config_.match, *sim_, config_.engine_version, controllers) + "\n").c_str(), log_);
        for (const std::string& line : lobby_log_) log_line(line);
        lobby_log_.clear();
    }
    net_event("start", 0, "");
    // Observation first, then the tick: a client acts on what it sees, then reports "done".
    for (auto& c : clients_)
        if (!c->closed && c->hello) send(*c, observation_json(*sim_, c->spectator ? 0 : c->seat));
    broadcast("{\"type\":\"start\",\"tick\":" + std::to_string(sim_->tick) + "}", true, true);
    barrier_since_ = wall_now();
}

bool MatchHost::barrier_met() const {
    for (int pid = 1; pid < static_cast<int>(seats_.size()); ++pid) {
        const Seat& st = seats_[pid];
        if (st.assign != "client" || !st.client) continue;  // disconnected seats are not waited for
        if (st.done_tick < sim_->tick) return false;
    }
    return true;
}

void MatchHost::step_once() {
    for (auto& kv : ai_by_seat_) kv.second->act(*sim_, *stream_);
    for (const CommandResult& r : stream_->apply_due(*sim_)) {
        std::string line = result_to_json(r);
        log_line("{\"kind\":\"result\",\"result\":" + line + "}");
        Seat& st = seats_[r.command.slot];
        if (st.client) send(*st.client, "{\"type\":\"result\",\"result\":" + line + "}");
    }
    sim_->step();
    const cmdlog::Settings& m = config_.match;
    if (m.checksum_every > 0 && sim_->tick % m.checksum_every == 0)
        log_line("{\"kind\":\"checksum\",\"tick\":" + std::to_string(sim_->tick) + ",\"sha256\":" +
                 quote(state_checksum(*sim_)) + "}");
    std::string tick_msg = "{\"type\":\"tick\",\"tick\":" + std::to_string(sim_->tick) + "}";
    bool obs = config_.obs_every > 0 && sim_->tick % config_.obs_every == 0;
    for (auto& c : clients_) {
        if (c->closed || !c->hello) continue;
        if (obs) send(*c, observation_json(*sim_, c->spectator ? 0 : c->seat));
        if (!c->spectator) send(*c, tick_msg);
    }
    barrier_since_ = wall_now();
}

int MatchHost::run() {
    if (listen_fd_ < 0 && listen() < 0) return 1;
    if (!config_.log_path.empty()) {
        log_ = std::fopen(config_.log_path.c_str(), "w");
        if (!log_) {
            error_ = "cannot write " + config_.log_path;
            return 1;
        }
    }
    try {
        sim_ = cmdlog::make_sim(config_.match);
    } catch (const std::exception& ex) {
        error_ = ex.what();
        return 1;
    }
    stream_ = std::make_unique<CommandStream>(config_.match.players);
    const double tick = config_.match.tick;
    double next_step = 0;
    while (!stop_) {
        std::vector<pollfd> fds;
        fds.push_back({listen_fd_, POLLIN, 0});
        for (auto& c : clients_)
            if (!c->closed) fds.push_back({c->fd, POLLIN, 0});
        int timeout_ms = 50;
        if (started_ && !paused_) {
            if (config_.rate > 0) {
                double wait = next_step - wall_now();
                timeout_ms = std::max(0, std::min(50, static_cast<int>(wait * 1000)));
            } else {
                timeout_ms = barrier_met() ? 0 : 10;
            }
        }
        ::poll(fds.data(), fds.size(), timeout_ms);
        if (fds[0].revents & POLLIN) accept_clients();
        for (size_t i = 1; i < fds.size(); ++i) {
            if (!(fds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            for (auto& c : clients_)
                if (!c->closed && c->fd == fds[i].fd) read_client(*c);
        }
        if (!started_) {
            if (lobby_ready()) {
                start_match();
                next_step = wall_now() + (config_.rate > 0 ? tick / config_.rate : 0);
            }
            continue;
        }
        if (paused_) {
            next_step = wall_now() + (config_.rate > 0 ? tick / config_.rate : 0);
            continue;
        }
        bool go = false;
        if (config_.rate > 0) {
            go = wall_now() >= next_step;
        } else if (barrier_met()) {
            go = true;
        } else if (wall_now() - barrier_since_ > config_.barrier_timeout) {
            net_event("barrier_timeout", 0, "");
            go = true;
        }
        if (go) {
            step_once();
            if (config_.rate > 0) next_step += tick / config_.rate;
        }
        if (sim_->winner >= 0 || sim_->time + 1e-9 >= config_.match.seconds) {
            ended_ = true;
            std::string reason = sim_->winner >= 0 ? "victory" : "time";
            log_line("{\"kind\":\"end\",\"tick\":" + std::to_string(sim_->tick) + ",\"winner\":" +
                     std::to_string(sim_->winner) + ",\"reason\":" + quote(reason) +
                     ",\"sha256\":" + quote(state_checksum(*sim_)) + "}");
            broadcast("{\"type\":\"end\",\"tick\":" + std::to_string(sim_->tick) + ",\"winner\":" +
                          std::to_string(sim_->winner) + ",\"reason\":" + quote(reason) + "}",
                      true, true);
            return 0;
        }
    }
    net_event("host_stopped", 0, "");
    return 2;
}

}  // namespace aoe
