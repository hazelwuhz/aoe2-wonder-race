// Headless match host (issue #188). See src/host.hpp for the protocol.
//
//   aoe2host [--players N] [--seats client,ai,...] [--map KEY] [--seed N] [--seconds S] [--tick T]
//            [--rate R] [--barrier-timeout S] [--obs-every TICKS] [--allow-pause] [--no-fog]
//            [--bind ADDR] [--port P] [--log FILE]
//
// --seats gives each seat in order: "client" waits for a protocol client (human or bot), "ai"
// runs the built-in command AI. --rate is game seconds per wall second (1 is real time); 0 waits
// for every connected player to finish each tick. The host listens on 127.0.0.1 unless --bind
// names another address, for example the machine's LAN address.
#include <csignal>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>

#include "host.hpp"

#ifndef AOE2_ENGINE_VERSION
#define AOE2_ENGINE_VERSION "unknown"
#endif

namespace {

aoe::MatchHost* g_host = nullptr;

void on_signal(int) {
    if (g_host) g_host->stop();
}

[[noreturn]] void usage() {
    std::fprintf(stderr,
                 "aoe2host [--players N] [--seats client,ai,...] [--map KEY] [--seed N] [--seconds S] [--tick T]\n"
                 "         [--rate R] [--barrier-timeout S] [--obs-every TICKS] [--allow-pause] [--no-fog]\n"
                 "         [--bind ADDR] [--port P] [--log FILE]\n");
    std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
    aoe::HostConfig cfg;
    cfg.engine_version = AOE2_ENGINE_VERSION;
    std::string seats;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) usage();
            return argv[++i];
        };
        if (a == "--players") cfg.match.players = std::stoi(next());
        else if (a == "--seats") seats = next();
        else if (a == "--map") cfg.match.map = next();
        else if (a == "--seed") cfg.match.seed = std::stoi(next());
        else if (a == "--seconds") cfg.match.seconds = std::stod(next());
        else if (a == "--tick") cfg.match.tick = std::stod(next());
        else if (a == "--rate") cfg.rate = std::stod(next());
        else if (a == "--barrier-timeout") cfg.barrier_timeout = std::stod(next());
        else if (a == "--obs-every") cfg.obs_every = std::stoi(next());
        else if (a == "--allow-pause") cfg.allow_pause = true;
        else if (a == "--no-fog") cfg.match.fog = false;
        else if (a == "--bind") cfg.bind = next();
        else if (a == "--port") cfg.port = std::stoi(next());
        else if (a == "--log") cfg.log_path = next();
        else usage();
    }
    for (char& c : cfg.match.map)
        if (c == '-') c = '_';
    std::stringstream ss(seats);
    std::string item;
    while (std::getline(ss, item, ','))
        if (!item.empty()) cfg.seats.push_back(item);
    for (const std::string& s : cfg.seats)
        if (s != "client" && s != "ai") usage();
    try {
        aoe::MatchHost host(cfg);
        int port = host.listen();
        if (port < 0) {
            std::cerr << host.error() << "\n";
            return 1;
        }
        std::cout << "aoe2host listening on " << cfg.bind << ":" << port << " protocol " << aoe::kHostProtocol
                  << std::endl;
        g_host = &host;
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        int code = host.run();
        if (code == 1) std::cerr << host.error() << "\n";
        if (host.sim()) std::cout << "ended at tick " << host.sim()->tick << " winner " << host.sim()->winner << "\n";
        return code;
    } catch (const std::exception& ex) {
        std::cerr << "aoe2host: " << ex.what() << "\n";
        return 1;
    }
}
