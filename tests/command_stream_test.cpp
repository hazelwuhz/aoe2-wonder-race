// Command stream checks for issue #183: validation reasons, ordering, late and duplicate inputs,
// and that the same commands give the same game.
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "commands.hpp"
#include "paths.hpp"
#include "sim.hpp"

using namespace aoe;

namespace {

std::string g_mech = AOE2_REVISED_DIR "/data/mechanics.json";

std::unique_ptr<Simulation> new_sim(int players = 2) {
    return std::make_unique<Simulation>(7000, 0.5, 120, players, "none", -1, true, false, g_mech);
}

int first_villager(Simulation& sim, int owner) {
    for (int id : sim.villagers.order)
        if (const Villager* v = sim.villagers.get(id); v && v->owner == owner) return id;
    throw std::runtime_error("no villager for player " + std::to_string(owner));
}

int first_unit(Simulation& sim, int owner, const std::string& kind) {
    for (int id : sim.units.order)
        if (const Unit* u = sim.units.get(id); u && u->owner == owner && u->kind == kind) return id;
    return -1;
}

void expect(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

CommandResult apply(Simulation& sim, CommandStream& stream, Command c) {
    c.tick = sim.tick;
    std::string why;
    if (!stream.submit(c, sim.tick, &why)) {
        CommandResult r;
        r.command = c;
        r.reason = why;
        return r;
    }
    auto results = stream.apply_due(sim);
    expect(results.size() == 1, "expected one result");
    return results[0];
}

Command cmd(int slot, uint64_t seq, CommandType type) {
    Command c;
    c.slot = slot;
    c.seq = seq;
    c.type = type;
    return c;
}

void test_validation() {
    auto sim = new_sim();
    CommandStream stream(2);
    int mine = first_villager(*sim, 1);
    int theirs = first_villager(*sim, 2);

    Command c = cmd(3, 1, CommandType::Stop);
    c.units = {mine};
    expect(apply(*sim, stream, c).reason == "bad_slot", "slot 3 in a 2-player game");

    c = cmd(1, 2, CommandType::Stop);
    c.units = {theirs};
    expect(apply(*sim, stream, c).reason == "not_owner", "stopping another player's villager");

    c = cmd(1, 3, CommandType::Stop);
    c.units = {999999};
    expect(apply(*sim, stream, c).reason == "unknown_unit", "unknown unit id");

    c = cmd(1, 4, CommandType::Move);
    c.units = {mine};
    c.has_tile = true;
    c.x = -5;
    c.y = 10;
    expect(apply(*sim, stream, c).reason == "out_of_bounds", "move off the map");

    c = cmd(1, 5, CommandType::Move);
    c.units = {mine};
    expect(apply(*sim, stream, c).reason == "no_tile", "move without a destination");

    c = cmd(1, 6, CommandType::Attack);
    c.units = {mine};
    c.target = mine;
    expect(apply(*sim, stream, c).reason == "own_target", "attacking itself");

    c = cmd(1, 7, CommandType::Build);
    c.units = {mine};
    c.arg = "space_elevator";
    c.has_tile = true;
    c.x = 10;
    c.y = 10;
    expect(apply(*sim, stream, c).reason == "unknown_building", "unknown building kind");

    c = cmd(1, 8, CommandType::Research);
    c.arg = "warp_drive";
    expect(apply(*sim, stream, c).reason == "unknown_technology", "unknown technology");

    c = cmd(1, 9, CommandType::Train);
    c.arg = "paladin";
    expect(apply(*sim, stream, c).reason == "unknown_unit_kind", "unit kind the engine cannot train");

    c = cmd(1, 10, CommandType::Resign);
    expect(apply(*sim, stream, c).reason == "resign_not_supported_yet", "resignation waits for #185");

    // Player 2's Town Center is out of player 1's sight at the start.
    int far_node = -1;
    Point tc2 = sim->tc_center(2);
    for (int id : sim->world.resources.order) {
        const ResourceNode* n = sim->world.resources.get(id);
        if (n && n->kind == "wood" && std::hypot(n->position.x - tc2.x, n->position.y - tc2.y) < 8 &&
            !sim->players[1].fog.is_explored(n->position)) {
            far_node = id;
            break;
        }
    }
    if (far_node >= 0) {
        c = cmd(1, 11, CommandType::Gather);
        c.units = {mine};
        c.target = far_node;
        expect(apply(*sim, stream, c).reason == "not_visible", "gathering a tree it has never seen");
    }

    c = cmd(1, 12, CommandType::Train);
    c.arg = "villager";
    CommandResult r = apply(*sim, stream, c);
    expect(r.accepted, "training a villager: " + r.reason);
    expect(!sim->players[1].queue.empty(), "the Town Center queue has the villager");
}

void test_late_duplicate_and_order() {
    auto sim = new_sim();
    CommandStream stream(2);
    sim->step();
    sim->step();
    sim->step();  // tick 3
    Command c = cmd(1, 1, CommandType::Train);
    c.arg = "villager";
    c.tick = 2;
    std::string why;
    expect(!stream.submit(c, sim->tick, &why) && why == "late", "a command for a past tick is late");
    c.tick = 3;
    c.seq = 2;
    expect(stream.submit(c, sim->tick, &why), "on time");
    expect(!stream.submit(c, sim->tick, &why) && why == "duplicate", "the same seq twice is a duplicate");

    // Both slots due on tick 3: slot 2 acts first (first slot = 1 + tick mod 2).
    for (int slot : {1, 2}) {
        Command s = cmd(slot, slot == 1 ? 101 : 100, CommandType::Train);
        s.arg = "villager";
        s.tick = 3;
        expect(stream.submit(s, sim->tick, &why), "submit slot " + std::to_string(slot));
    }
    auto results = stream.apply_due(*sim);
    expect(results.size() == 3, "three commands due");
    expect(results[0].command.slot == 2 && results[1].command.slot == 1 && results[2].command.slot == 1,
           "rotating slot order");
    expect(results[1].command.seq == 2 && results[2].command.seq == 101, "seq order within a slot");
    expect(results[0].accepted && results[1].accepted, "first villager orders accepted");
    expect(slot_order(0, 8).front() == 1 && slot_order(7, 8).front() == 8 && slot_order(8, 8).front() == 1 &&
               slot_order(3, 8) == std::vector<int>({4, 5, 6, 7, 8, 1, 2, 3}),
           "slot rotation wraps");
    // A command still pending when its tick has passed (the host skipped a tick) is rejected as late.
    Command skipped = cmd(2, 300, CommandType::Stop);
    skipped.units = {first_villager(*sim, 2)};
    skipped.tick = sim->tick + 1;
    expect(stream.submit(skipped, sim->tick, &why), "future command");
    sim->step();
    sim->step();
    results = stream.apply_due(*sim);
    expect(results.size() == 1 && results[0].reason == "late", "a skipped tick's command is late, never run");
}

void test_gather_and_move_change_the_game() {
    auto sim = new_sim();
    CommandStream stream(2);
    int v = first_villager(*sim, 1);
    int node = -1;
    double best = 1e18;
    const Player& me = sim->players[1];
    for (int id : me.known.order) {
        const KnownNode* k = me.known.get(id);
        if (!k || k->kind != "wood") continue;
        double d = std::hypot(k->x - sim->villagers.get(v)->position.x, k->y - sim->villagers.get(v)->position.y);
        if (d < best) {
            best = d;
            node = id;
        }
    }
    expect(node >= 0, "a known tree");
    Command c = cmd(1, 1, CommandType::Gather);
    c.units = {v};
    c.target = node;
    CommandResult r = apply(*sim, stream, c);
    expect(r.accepted, "gather: " + r.reason);
    expect(sim->villagers.get(v)->target_id == node, "villager targets the tree");

    int scout = first_unit(*sim, 1, "scout");
    if (scout >= 0) {
        Point start = sim->units.get(scout)->position;
        Command m = cmd(1, 2, CommandType::Move);
        m.units = {scout};
        m.has_tile = true;
        m.x = std::min(start.x + 10, sim->world.width - 2.0);
        m.y = start.y;
        r = apply(*sim, stream, m);
        expect(r.accepted, "scout move: " + r.reason);
        for (int i = 0; i < 20; ++i) sim->step();
        expect(std::hypot(sim->units.get(scout)->position.x - start.x, sim->units.get(scout)->position.y - start.y) > 2,
               "the scout walked");
        Command s = cmd(1, 3, CommandType::Stop);
        s.units = {scout};
        r = apply(*sim, stream, s);
        expect(r.accepted && sim->units.get(scout)->path.empty(), "stop clears the scout's path");
    }
}

// The same command list on two fresh games gives identical checksums every tick.
void test_same_commands_same_game() {
    std::string sums[2];
    for (int run = 0; run < 2; ++run) {
        auto sim = new_sim();
        CommandStream stream(2);
        std::string chain;
        for (int t = 0; t < 400; ++t) {
            if (t % 25 == 0) {
                for (int slot = 1; slot <= 2; ++slot) {
                    Command c = cmd(slot, static_cast<uint64_t>(t), CommandType::Train);
                    c.arg = "villager";
                    c.tick = sim->tick;
                    stream.submit(c, sim->tick);
                    for (int id : sim->villagers.order) {
                        const Villager* v = sim->villagers.get(id);
                        if (!v || v->owner != slot || v->mode != VMode::Idle) continue;
                        Command m = cmd(slot, 100000 + static_cast<uint64_t>(t) * 100 + id % 100, CommandType::Move);
                        m.units = {id};
                        m.has_tile = true;
                        Point home = sim->tc_center(slot);
                        m.x = home.x + 4;
                        m.y = home.y + 4;
                        m.tick = sim->tick;
                        stream.submit(m, sim->tick);
                        break;
                    }
                }
            }
            stream.apply_due(*sim);
            sim->step();
            chain += state_checksum(*sim);
        }
        sums[run] = chain;
    }
    expect(sums[0] == sums[1], "same commands, different game");
}

void test_json_round_trip() {
    Command c = cmd(4, 77, CommandType::Build);
    c.tick = 123;
    c.units = {5, 6};
    c.target = -1;
    c.has_tile = true;
    c.x = 12.5;
    c.y = 40;
    c.arg = "house";
    Command back;
    std::string err;
    expect(command_from_json(parse_json(command_to_json(c)), back, err), "parse: " + err);
    expect(command_to_json(back) == command_to_json(c), "round trip");
    expect(!command_from_json(parse_json("{\"slot\":1,\"tick\":0,\"seq\":1,\"type\":\"teleport\"}"), back, err),
           "unknown type is refused");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) g_mech = argv[1];
    try {
        test_json_round_trip();
        test_validation();
        test_late_duplicate_and_order();
        test_gather_and_move_change_the_game();
        test_same_commands_same_game();
    } catch (const std::exception& ex) {
        std::cerr << "command_stream_test FAILED: " << ex.what() << "\n";
        return 1;
    }
    std::cout << "command_stream_test ok\n";
    return 0;
}
