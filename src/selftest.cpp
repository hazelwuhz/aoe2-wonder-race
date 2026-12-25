#include "action_trace.hpp"
#include "live_api.h"

int aoe_live_test_move(void* match, int id, double x, double y);
int aoe_live_test_progress(void* match, int id, double progress);
#include "map_particles.hpp"
#include "online_ch9.hpp"
#include "paths.hpp"
#include "policy.hpp"
#include "pomcp_scout.hpp"
#include "rl_train.hpp"
#include "search_space.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace aoe;

namespace aoe {
struct PolicyTestAccess {
    static void ferry(Policy& policy, Simulation& sim) { policy.ferry(sim, 1, 0, false); }
};
}

static std::string hexd(double x) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%a", x);
    return buf;
}

static int test_rng() {
    PyRandom r(7000);
    const char* expect[5] = {"0x1.4a313985b9a3ap-2", "0x1.5bb40849f934p-2", "0x1.ca1b9b69e2f74p-3",
                             "0x1.0e8005f8ea5a2p-1", "0x1.dcb67f3249a90p-5"};
    // The second value's hex from Python was 0x1.5bb40849f9340p-2 (trailing 0).
    const char* py[5] = {"0x1.4a313985b9a3ap-2", "0x1.5bb40849f9340p-2", "0x1.ca1b9b69e2f74p-3",
                         "0x1.0e8005f8ea5a2p-1", "0x1.dcb67f3249a90p-5"};
    int bad = 0;
    for (int i = 0; i < 5; ++i) {
        double v = r.random();
        std::string h = hexd(v);
        // compare numeric bits
        double e = std::strtod(py[i], nullptr);
        if (v != e) {
            std::cerr << "rng mismatch " << i << " got " << h << "\n";
            ++bad;
        } else {
            std::cout << "rng " << i << " " << h << "\n";
        }
    }
    uint64_t bits = r.getrandbits(32);
    if (bits != 2389094363ull) {
        std::cerr << "bits " << bits << "\n";
        ++bad;
    }
    long long rr = r.randrange(0, 10);
    if (rr != 2) {
        std::cerr << "rr " << rr << "\n";
        ++bad;
    }
    PyRandom s(7000);
    std::vector<int> xs(20);
    for (int i = 0; i < 20; ++i) xs[i] = i;
    s.shuffle(xs);
    int want[] = {17, 11, 3, 18, 5, 6, 15, 16, 4, 9, 2, 14, 12, 0, 8, 13, 7, 19, 1, 10};
    for (int i = 0; i < 20; ++i)
        if (xs[i] != want[i]) {
            std::cerr << "shuffle\n";
            ++bad;
            break;
        }
    struct {
        long long seed;
        const char* hex;
        uint32_t bits;
    } more[] = {
        {0, "0x1.b0580f98a7dbep-1", 3255389356u},
        {1, "0x1.132d8f91b7584p-3", 3639700191u},
        {-5, "0x1.3eecf89059360p-1", 3185950873u},
        {7000, "0x1.4a313985b9a3ap-2", 1458373125u},
        {7001, "0x1.e1185d68b7458p-4", 1377361569u},
    };
    for (auto m : more) {
        PyRandom rrnd(m.seed);
        double v = rrnd.random();
        double e = std::strtod(m.hex, nullptr);
        uint32_t b = static_cast<uint32_t>(rrnd.getrandbits(32));
        if (v != e || b != m.bits) {
            std::cerr << "seed " << m.seed << " got " << hexd(v) << " " << b << "\n";
            ++bad;
        }
    }
    PyRandom big(1099511627779ll);
    double bv = big.random();
    // filled after python; checked in caller if file exists
    std::cout << "big " << hexd(bv) << "\n";
    double h = py_hypot(-0x1.fc57859f9ccd0p+2, -0x1.81bbb2f6e832dp+4);
    double he = std::strtod("0x1.96210a7491dd5p+4", nullptr);
    if (h != he) {
        std::cerr << "hypot " << hexd(h) << "\n";
        ++bad;
    } else {
        std::cout << "hypot ok " << hexd(h) << "\n";
    }
    if (std::sqrt(2.0) != std::strtod("0x1.6a09e667f3bcdp+0", nullptr)) {
        std::cerr << "sqrt2\n";
        ++bad;
    }
    PyRandom g(7000);
    const char* ghex[8] = {"-0x1.9a1936a3a5643p-1", "0x1.a2de32253eb34p+0", "0x1.9d3ad06599a86p-2",
                           "0x1.358f0fd634ae2p+1", "0x1.30c4229e1d2f9p+1", "0x1.d2b7bc0c04a38p-1",
                           "0x1.06473c7c9a827p-1", "-0x1.88fc3c99d0ba5p+0"};
    for (int i = 0; i < 8; ++i) {
        double v = g.gauss(0.0, 2.0);
        if (v != std::strtod(ghex[i], nullptr)) {
            std::cerr << "gauss " << i << " " << hexd(v) << "\n";
            ++bad;
        }
    }
    PyRandom sheets(7000);
    int base[4] = {6, 10, 16, 22};
    int want_sheets[8][4] = {{5, 12, 16, 24}, {8, 11, 17, 20}, {7, 10, 15, 23}, {5, 10, 16, 23},
                             {3, 10, 16, 22}, {9, 13, 17, 22}, {6, 9, 14, 23}, {6, 10, 17, 22}};
    for (int i = 0; i < 8; ++i) {
        for (int k = 0; k < 4; ++k) {
            int v = std::max(0, (int)py_round_int(base[k] + sheets.gauss(0.0, 2.0)));
            if (v != want_sheets[i][k]) {
                std::cerr << "sheet " << i << " " << k << " " << v << "\n";
                ++bad;
            }
        }
    }
    PyRandom z(0);
    std::vector<int> xs0(20);
    for (int i = 0; i < 20; ++i) xs0[i] = i;
    z.shuffle(xs0);
    int want0[] = {10, 18, 16, 14, 0, 17, 11, 2, 3, 9, 5, 7, 4, 19, 6, 15, 8, 1, 13, 12};
    for (int i = 0; i < 20; ++i)
        if (xs0[i] != want0[i]) {
            std::cerr << "shuffle0\n";
            ++bad;
            break;
        }
    std::cout << "rng_bad " << bad << "\n";
    return bad;
}

static int test_map(const std::string& mech, int seed, const std::string& ref) {
    Json j = load_json_file(mech);
    WorldMap w = generate_map(seed, 96, 1, "none", 0, j);
    std::ostringstream out;
    out << "size " << w.width << " " << w.height << " next " << w.next_id << "\n";
    for (int id : w.buildings.order) {
        Building* b = w.buildings.get(id);
        out << "building " << b->id << " " << b->kind << " " << hexd(b->position.x) << " " << hexd(b->position.y) << " "
            << b->width << " " << b->height << " " << b->owner << " " << hexd(b->hp) << "\n";
    }
    for (int id : w.resources.order) {
        ResourceNode* n = w.resources.get(id);
        out << "res " << n->id << " " << n->kind << " " << hexd(n->position.x) << " " << hexd(n->position.y) << " "
            << hexd(n->amount) << " " << int(n->passable) << " " << int(n->alive) << " " << n->owner << "\n";
    }
    out << "count " << w.resources.size() << "\n";
    std::ifstream in(ref);
    std::string pline, cline;
    std::istringstream cin(out.str());
    int line_no = 0;
    while (std::getline(in, pline)) {
        if (!std::getline(cin, cline)) {
            std::cerr << "cpp ended early line " << line_no << "\n";
            return 1;
        }
        ++line_no;
        std::istringstream pa(pline), ca(cline);
        std::string pt, ct;
        int tok = 0;
        while (pa >> pt) {
            if (!(ca >> ct)) {
                std::cerr << "tok mismatch line " << line_no << " " << pline << "\n vs " << cline << "\n";
                return 1;
            }
            ++tok;
            if (pt.find('x') != std::string::npos || pt.find('.') != std::string::npos ||
                ct.find('x') != std::string::npos) {
                double pd = std::strtod(pt.c_str(), nullptr);
                double cd = std::strtod(ct.c_str(), nullptr);
                if (pd != cd) {
                    std::cerr << "float line " << line_no << " tok " << tok << " py " << pt << " cpp " << ct << "\n"
                              << pline << "\n"
                              << cline << "\n";
                    return 1;
                }
            } else if (pt != ct) {
                std::cerr << "text line " << line_no << " tok " << tok << " py " << pt << " cpp " << ct << "\n"
                          << pline << "\n"
                          << cline << "\n";
                return 1;
            }
        }
        if (ca >> ct) {
            std::cerr << "cpp extra line " << line_no << "\n";
            return 1;
        }
    }
    if (std::getline(cin, cline)) {
        std::cerr << "cpp extra tail " << cline << "\n";
        return 1;
    }
    std::cout << "map " << seed << " match resources " << w.resources.size() << "\n";
    return 0;
}

static int test_paths(const std::string& file) {
    std::ifstream in(file);
    std::stringstream buf;
    buf << in.rdbuf();
    Json j = parse_json(buf.str());
    int bad = 0, n = 0;
    for (auto& c : j.a) {
        ++n;
        WorldMap w;
        w.width = static_cast<int>(c["w"].n);
        w.height = static_cast<int>(c["h"].n);
        w.water.assign(w.width * w.height, 0);
        for (auto& b : c["blocked"].a) {
            int x = static_cast<int>(b[0].n), y = static_cast<int>(b[1].n);
            if (x >= 0 && y >= 0 && x < w.width && y < w.height) w.water[y * w.width + x] = 1;
        }
        w.invalidate();
        Point start{c["start"][0].n, c["start"][1].n};
        std::vector<Point> goals;
        for (auto& g : c["goals"].a) goals.push_back({g[0].n, g[1].n});
        auto path = find_path(w, start, goals);
        auto& exp = c["path"].a;
        bool ok = path.size() == exp.size();
        for (size_t i = 0; ok && i < path.size(); ++i) {
            if (path[i].x != exp[i][0].n || path[i].y != exp[i][1].n) ok = false;
        }
        if (!ok) {
            std::cerr << "path fail " << c["tag"].s << " got " << path.size() << " exp " << exp.size() << "\n";
            std::cerr << " got";
            for (auto& p : path) std::cerr << " (" << p.x << "," << p.y << ")";
            std::cerr << "\n exp";
            for (auto& p : exp) std::cerr << " (" << p[0].n << "," << p[1].n << ")";
            std::cerr << "\n";
            ++bad;
        } else {
            std::cout << "path ok " << c["tag"].s << " len " << path.size() << "\n";
        }
    }
    std::cout << "paths " << (n - bad) << "/" << n << "\n";
    return bad;
}

static const char* MECH = AOE2_REVISED_DIR "/data/mechanics.json";

static int test_ships() {
    int bad = 0;
    Simulation fish(5, 0.5, 0, 1, "lake", 0, false, true, MECH);
    fish.players[1].stock[(int)Resource::Wood] = 2000;
    Point site;
    if (!fish.find_dock_site(1, site)) {
        std::cerr << "fishing: no dock site\n";
        return 1;
    }
    int vid = fish.villagers.order.empty() ? -1 : fish.villagers.order[0];
    int bid = fish.construct("dock", site, {vid}, 1);
    if (bid < 0) {
        std::cerr << "fishing: dock not placed\n";
        return 1;
    }
    fish.run_until(200, [](Simulation&) {});
    Building* dock = fish.world.buildings.get(bid);
    if (!dock || !dock->complete()) {
        std::cerr << "fishing: dock incomplete\n";
        return 1;
    }
    if (!fish.queue_dock_unit("fishing_ship", 1)) {
        std::cerr << "fishing: queue failed\n";
        return 1;
    }
    fish.run_until(fish.time + 45, [](Simulation&) {});
    Unit* ship = nullptr;
    for (int id : fish.units.order) {
        Unit* u = fish.units.get(id);
        if (u && u->kind == "fishing_ship") ship = u;
    }
    if (!ship || ship->mode != "fish") {
        std::cerr << "fishing: ship not tasked\n";
        return 1;
    }
    Point spawned = ship->position;
    double food0 = fish.players[1].stock[(int)Resource::Food];
    fish.run_until(fish.time + 30, [](Simulation&) {});
    ship = nullptr;
    for (int id : fish.units.order) {
        Unit* u = fish.units.get(id);
        if (u && u->kind == "fishing_ship") ship = u;
    }
    bool left = ship && (dist(ship->position, spawned) > 0.2 || ship->carried_amount > 0);
    if (!left) {
        std::cerr << "fishing: ship did not leave the dock or gather\n";
        ++bad;
    }
    fish.run_until(fish.time + 180, [](Simulation&) {});
    bool deposited = fish.players[1].stock[(int)Resource::Food] > food0 + 0.5;
    for (auto& e : fish.events)
        if (e.kind == "deposit" && e.actor.rfind("unit:", 0) == 0) deposited = true;
    if (!deposited) {
        std::cerr << "fishing: no food deposit\n";
        ++bad;
    } else {
        std::cout << "fishing ship tasked and deposited\n";
    }

    Simulation ferry(1, 0.5, 64, 1, "none", 0, false, true, MECH);
    int w = ferry.world.width, h = ferry.world.height;
    Point tc = ferry.tc_center(1);
    int x0 = tc.x < w / 2.0 ? w / 2 : 4;
    int x1 = tc.x < w / 2.0 ? w - 5 : static_cast<int>(w / 2.0) - 1;
    ferry.world.water.assign(w * h, 0);
    for (int y = 0; y < h; ++y)
        for (int x = x0; x <= x1; ++x) ferry.world.water[y * w + x] = 1;
    ferry.world.invalidate();
    int vy = -1;
    for (int y = 1; y < h - 1 && vy < 0; ++y)
        if (ferry.world.walkable(Point{static_cast<double>(x0 - 1), static_cast<double>(y)})) vy = y;
    if (vy < 0) {
        std::cerr << "ferry: no boarding tile\n";
        return 1;
    }
    double sy = static_cast<double>(vy);
    int sid = ferry.next_entity_id++;
    Unit boat;
    boat.id = sid;
    boat.kind = "transport_ship";
    boat.position = {static_cast<double>(x0), sy};
    boat.hp = boat.max_hp = 70;
    boat.owner = 1;
    boat.mode = "idle";
    ferry.units.set(sid, boat);
    int passenger = ferry.villagers.order.empty() ? -1 : ferry.villagers.order[0];
    if (passenger < 0) {
        std::cerr << "ferry: no villager\n";
        return 1;
    }
    Villager* v = ferry.villagers.get(passenger);
    v->position = {static_cast<double>(x0 - 1), sy};
    v->mode = VMode::Idle;
    v->path.clear();
    if (!ferry.approach_transport(sid, passenger)) {
        std::cerr << "ferry: board failed x0=" << x0 << " x1=" << x1 << " sy=" << sy
                  << " v=" << v->position.x << "," << v->position.y
                  << " owner " << v->owner << " walk " << ferry.world.walkable(v->position) << "\n";
        return 1;
    }
    ferry.run_until(ferry.time + 20, [](Simulation&) {});
    v = ferry.villagers.get(passenger);
    Unit* live = ferry.units.get(sid);
    bool aboard = v && v->mode == VMode::Aboard && live && !live->passengers.empty();
    if (!aboard) {
        std::cerr << "ferry: villager did not board\n";
        ++bad;
    }
    if (!ferry.order_unload(sid)) {
        std::cerr << "ferry: unload order failed\n";
        ++bad;
    } else {
        ferry.run_until(ferry.time + 60, [](Simulation&) {});
        v = ferry.villagers.get(passenger);
        if (!v || v->mode == VMode::Aboard || v->position.x < x1 + 0.5) {
            std::cerr << "ferry: still aboard or not on the far land x=" << (v ? v->position.x : -1) << "\n";
            ++bad;
        } else {
            std::cout << "transport boarded, sailed, and unloaded x=" << v->position.x << "\n";
        }
    }
    Simulation trade(1, 0.5, 96, 2, "none", 0, false, true, MECH);
    auto place_market = [&](int owner, double x, double y) {
        Building b;
        b.id = trade.next_entity_id++;
        b.kind = "market";
        b.position = {x, y};
        b.width = 4;
        b.height = 4;
        b.progress = 1;
        b.owner = owner;
        b.hp = 1800;
        trade.world.buildings.set(b.id, b);
        trade.world.invalidate();
        return b.id;
    };
    int home = place_market(1, 20, 40);
    int other = place_market(2, 70, 40);
    int near = place_market(1, 40, 55);
    (void)near;
    Unit cart;
    cart.id = trade.next_entity_id++;
    cart.kind = "trade_cart";
    cart.position = trade.world.buildings.get(home)->center();
    cart.hp = cart.max_hp = 70;
    cart.owner = 1;
    cart.mode = "idle";
    trade.units.set(cart.id, cart);
    if (!trade.task_trade_cart(cart.id, 2) || trade.units.get(cart.id)->home_id != home) {
        std::cerr << "trade: not tasked onto the farther market\n";
        ++bad;
    } else {
        double gold0 = trade.players[1].stock[(int)Resource::Gold];
        double expect = trade.trade_cart_d(trade.world.buildings.get(home)->center(),
                                            trade.world.buildings.get(other)->center());
        const Json& spec = trade.mechanics["extensions"]["market_trade"];
        expect = spec["trade_cart_coefficient"].n * expect * (expect / trade.world.width + spec["trade_cart_size_term"].n);
        bool trip = false;
        for (int i = 0; i < 800 && !trip; ++i) {
            trade.step();
            for (auto& e : trade.events)
                if (e.kind == "trade_trip") trip = true;
        }
        double got = trade.players[1].stock[(int)Resource::Gold] - gold0;
        if (!trip || std::abs(got - expect) > 1e-6) {
            std::cerr << "trade: trip " << trip << " gold " << got << " expected " << expect << "\n";
            ++bad;
        } else {
            std::cout << "trade cart delivered gold " << got << "\n";
        }
    }
    std::cout << "ships " << (bad ? "fail" : "ok") << "\n";
    return bad;
}

static int test_race_combat(const std::string& mechanics) {
    Simulation sim(7000, 0.5, 96, 2, "none", 0, false, true, mechanics);
    sim.victory_mode = "wonder_race";
    Villager* own = nullptr;
    Villager* other = nullptr;
    for (int id : sim.villagers.order) {
        Villager* v = sim.villagers.get(id);
        if (v->owner == 1) own = v;
        if (v->owner == 2) other = v;
    }
    if (!own || !other || sim.attack(own->id, other->id)) return 1;
    // The TC must skip the visiting villager even at point-blank range.
    other->position = sim.world.buildings.get(sim.players[1].tc_id)->center();
    double hp = other->hp;
    sim.step();
    if (other->hp != hp) return 1;
    Unit wolf;
    wolf.id = sim.next_entity_id++;
    wolf.kind = "wolf";
    wolf.owner = 0;
    wolf.position = own->position;
    sim.units.set(wolf.id, wolf);
    if (!sim.attack(own->id, wolf.id)) return 1;
    for (const char* hunt_kind : {"deer", "boar"}) {
        ResourceNode prey;
        prey.id = sim.next_entity_id++;
        prey.kind = hunt_kind;
        prey.owner = 0;
        prey.alive = true;
        prey.hp = prey.max_hp = 25.0;
        prey.amount = 140.0;
        prey.position = own->position;
        sim.world.resources.set(prey.id, prey);
        if (!sim.attack(own->id, prey.id)) return 1;
    }
    if (sim.attack(own->id, other->id)) return 1;
    sim.victory_mode = "none";
    const double self_hp = own->hp;
    const VMode self_mode = own->mode;
    const double self_cd = own->attack_cd;
    if (sim.attack(own->id, own->id) || own->hp != self_hp || own->mode != self_mode || own->attack_cd != self_cd)
        return 1;
    Unit own_scout;
    own_scout.id = sim.next_entity_id++;
    own_scout.kind = "scout";
    own_scout.owner = 1;
    own_scout.hp = own_scout.max_hp = 45;
    own_scout.position = own->position;
    sim.units.set(own_scout.id, own_scout);
    if (sim.attack(own->id, own_scout.id) || own->hp != self_hp || own->mode != self_mode) return 1;
    Unit hostile;
    hostile.id = sim.next_entity_id++;
    hostile.kind = "scout";
    hostile.owner = 2;
    hostile.hp = hostile.max_hp = 45;
    hostile.position = own->position;
    sim.units.set(hostile.id, hostile);
    if (!sim.attack(own->id, hostile.id)) return 1;
    own->mode = self_mode;
    own->target_id = -1;
    own->attack_cd = self_cd;
    if (!sim.attack(own->id, other->id)) return 1;
    own->mode = VMode::Attack;
    own->target_id = own->id;
    own->attack_cd = 0;
    sim.villager_attack(*own, 0.5);
    if (own->hp != self_hp) return 1;
    return 0;
}

// The reference is score.training_utility(MacroEnv(7000, horizon=20).sim, 20)
// after one prior decision with the Python-compatible walking profile.
static int test_utility(const std::string& mechanics) {
    MacroEnv env(7000, 20, 0.5, true, mechanics);
    env.sim.v14_collide = false;
    env.horizon = 20;
    double reward = env.step(env.prior_index());
    TrainingUtility score = training_utility(env.sim, 20, false);
    auto close = [](double a, double b) { return std::abs(a - b) < 1e-12; };
    if (!env.done || !close(score.economy, 0.25) ||
        !close(score.exploration, 0.027452256944444444) ||
        !close(score.total(), 0.2774522569444444) || !close(reward, score.total()) ||
        env.step(0) != 0) return 1;

    MacroEnv start(7000, 20, 0.5, true, mechanics, "", 2);
    start.enable_wonder(20);
    for (int result : {-1, 0, 1}) {
        MacroEnv race = start;
        race.sim.players[1].age_completed_at[0] = 1;
        if (result >= 0) race.sim.players[1].wonder_done_at = 0;
        if (result <= 0) race.sim.players[2].wonder_done_at = 0;
        if (race.step(0) != result || !race.done || race.ret != result) return 1;
    }
    // The second player's age and technology affect only their utility.
    start.sim.players[2].queue = {{"feudal_age", 0.5}};
    start.sim.step();
    TrainingUtility own = training_utility(start.sim, 20, true, 1);
    TrainingUtility other = training_utility(start.sim, 20, true, 2);
    if (own.age != 0 || own.technology != 0 || !close(other.age, 0.975 / 3) ||
        !close(other.technology, 500.0 / 3000)) return 1;
    // A timed-out race has no winner regardless of age or stockpile.
    start.interval = 20;
    if (start.step(0) != 0 || !start.done) return 1;

    Player& player = env.sim.players[1];
    player.destroyed_enemy_unit_cost = 150;
    player.wonder_done_at = 10;
    Building wonder;
    wonder.id = env.sim.next_entity_id++;
    wonder.kind = "wonder";
    env.sim.world.buildings.set(wonder.id, wonder);
    TrainingUtility late = training_utility(env.sim, 20, true);
    if (!close(late.military, 0.05) || !close(late.age, 0.5 / 3) ||
        !close(late.society, 1) || late.economy != score.economy) return 1;
    std::cout << "utility parity, ownership, race outcomes and terminal rewards ok\n";
    return 0;
}

static int test_wall_contingencies(const std::string& mechanics) {
    Simulation start(7000, 0.5, 96, 2, "none", 0, false, true, mechanics);
    start.victory_mode = "wonder_race";
    start.world.resources = {};
    start.world.buildings = {};
    start.units = {};
    for (int y = 0; y < start.world.height; ++y)
        for (int x = 0; x < start.world.width; ++x)
            start.world.water[y * start.world.width + x] = y < 44 || y > 46;
    start.world.invalidate();

    int builder = -1, visitor = -1;
    for (int id : start.villagers.order) {
        Villager* villager = start.villagers.get(id);
        if (villager->owner == 1) {
            builder = id;
            villager->position = {42, 45};
        } else {
            visitor = id;
            villager->position = {60, 45};
        }
    }
    if (builder < 0 || visitor < 0) return 1;
    auto route_open = [](Simulation& sim) {
        return !find_path(sim.world, {42, 45}, {{60, 45}}).empty();
    };
    auto build_segment = [builder](Simulation& sim, Point tile) {
        const int id = sim.construct("stone_wall", tile, {builder}, 1);
        if (id < 0) return false;
        for (int i = 0; i < 160; ++i) {
            if (sim.world.buildings.get(id)->complete()) return true;
            sim.step();
        }
        return false;
    };

    constexpr int STONE = static_cast<int>(Resource::Stone);
    const double initial_stone = start.players[1].stock[STONE];
    Simulation temporary = start;
    temporary.villagers.get(visitor)->position = {47, 45};
    if (!route_open(temporary) || temporary.construct("stone_wall", {47, 45}, {builder}, 1) >= 0 ||
        temporary.players[1].stock[STONE] != initial_stone ||
        !build_segment(temporary, {47, 44})) {
        std::cerr << "wall: expected a blocked tile and an independent segment\n";
        return 1;
    }
    temporary.villagers.get(visitor)->position = {60, 45};
    if (!build_segment(temporary, {47, 45}) || !build_segment(temporary, {47, 46}) ||
        route_open(temporary) || temporary.villagers.get(builder)->position.x >= 47) {
        std::cerr << "wall: primary line should close after the visitor moves\n";
        return 1;
    }

    Simulation permanent = start;
    permanent.world.water[45 * permanent.world.width + 47] = 1;
    permanent.world.invalidate();
    if (!route_open(permanent) || permanent.construct("stone_wall", {47, 45}, {builder}, 1) >= 0)
        return 1;
    for (double y : {44.0, 45.0, 46.0}) {
        if (!build_segment(permanent, {50, y})) {
            std::cerr << "wall: alternate line segment failed at y=" << y << '\n';
            return 1;
        }
    }
    if (route_open(permanent) || permanent.villagers.get(builder)->position.x >= 50) {
        std::cerr << "wall: alternate line should close with a builder exit\n";
        return 1;
    }
    std::cout << "wall retry and alternate closure ok\n";
    return 0;
}

static int test_transport_start_settlement(const std::string& mechanics) {
    MacroEnv env(7000, 600, 0.5, false, mechanics);
    auto& sim = env.sim;
    auto& player = sim.players[1];
    sim.world.buildings = {};
    sim.world.resources = {};
    std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
    sim.world.start_transports = 1;
    sim.world.invalidate();
    player.queue.clear();
    player.stock[static_cast<int>(Resource::Food)] = 200;
    player.stock[static_cast<int>(Resource::Wood)] = 475;
    player.stock[static_cast<int>(Resource::Stone)] = 300;

    if (sim.queue_villager(1) || !player.queue.empty() ||
        player.stock[static_cast<int>(Resource::Food)] != 200) return 1;
    if (env.legal_indices() != std::vector<int>{0} || env.prior_index() != 0) return 1;
    const auto& names = macro_action_names();
    const auto age_building = std::find(names.begin(), names.end(), "age_building");
    if (age_building == names.end()) return 1;
    env.apply_action(static_cast<int>(age_building - names.begin()));
    if (!sim.world.buildings.order.empty()) return 1;

    const int builder = sim.villagers.order.front();
    const auto site_near = sim.villagers.get(builder)->position;
    Point site;
    if (!sim.find_build_site(site_near, "town_center", 12, 1, 0, site, &site_near)) return 1;
    const int town = sim.construct("town_center", site, {builder}, 1);
    if (town < 0 || sim.queue_villager(1) || env.legal_indices() != std::vector<int>{0}) return 1;
    sim.world.buildings.get(town)->progress = 1;
    if (env.legal_indices().size() <= 1 || !sim.queue_villager(1) || player.queue.size() != 1) return 1;
    std::cout << "transport opening protects first Town Center; villagers require completed Town Center\n";
    return 0;
}

static int test_landing_exploration_window(const std::string& mechanics) {
    Simulation sim(7000, 0.5, 96, 1, "none", 0, false, false, mechanics);
    sim.world.buildings = {};
    sim.world.resources = {};
    sim.units = {};
    for (int y = 0; y < sim.world.height; ++y)
        for (int x = 0; x < sim.world.width; ++x)
            sim.world.water[y * sim.world.width + x] = x >= 64 && x <= 68;
    sim.world.invalidate();
    for (int id : sim.villagers.order) sim.villagers.get(id)->position = {69, 40};

    Unit ship;
    ship.id = sim.next_entity_id++;
    ship.kind = "transport_ship";
    ship.owner = 1;
    ship.position = {68, 40};
    sim.units.set(ship.id, ship);
    auto& player = sim.players[1];
    player.stock[static_cast<int>(Resource::Wood)] = 475;
    player.stock[static_cast<int>(Resource::Stone)] = 300;
    ResourceNode tree;
    tree.id = sim.next_entity_id++;
    tree.kind = "wood";
    tree.position = {74, 46};
    tree.amount = 100;
    sim.world.resources.set(tree.id, tree);
    player.known.set(tree.id, {tree.id, tree.kind, tree.position.x, tree.position.y, tree.amount, true});

    Policy policy = Policy::boom_rule();
    policy.initialized = true;
    policy.first_tc_landings = 1;
    policy.last_landing_vetted = true;
    policy.landing_min_trees = 1;
    policy.landing_explore_s = 8;
    policy.landing_backoff = 1;
    sim.run_until(6, [&](Simulation& state) { policy.update(state); }, true);
    if (sim.commands["transport:board"][0] || sim.commands["build:town_center"][1]) {
        std::cerr << "Opening ferry interrupted the landing exploration window\n";
        return 1;
    }
    sim.run_until(240, [&](Simulation& state) { policy.update(state); }, true);
    if (!sim.completed_kind(1, "town_center")) {
        std::cerr << "Exploration window did not lead to a completed Town Center\n";
        return 1;
    }
    return 0;
}

static int test_abandoned_first_town_center(const std::string& mechanics) {
    Simulation sim(7000, 0.5, 96, 1, "none", 0, false, false, mechanics);
    sim.world.buildings = {};
    sim.world.resources = {};
    sim.units = {};
    for (int y = 0; y < sim.world.height; ++y)
        for (int x = 0; x < sim.world.width; ++x)
            sim.world.water[y * sim.world.width + x] = x >= 44 && x <= 48;
    for (int id : sim.villagers.order) sim.villagers.get(id)->position = {49, 40};
    Building foundation;
    foundation.id = sim.next_entity_id++;
    foundation.kind = "town_center";
    foundation.owner = 1;
    foundation.position = {37, 38};
    foundation.width = foundation.height = 4;
    foundation.progress = 0.01;
    sim.world.buildings.set(foundation.id, foundation);
    sim.world.invalidate();

    Unit ship;
    ship.id = sim.next_entity_id++;
    ship.kind = "transport_ship";
    ship.owner = 1;
    ship.position = {48, 40};
    sim.units.set(ship.id, ship);
    if (sim.can_reach_building({49, 40}, foundation)) return 1;

    Policy policy = Policy::boom_rule();
    policy.initialized = true;
    sim.run_until(240, [&](Simulation& state) { policy.update(state); }, true);
    const auto* recovered = sim.world.buildings.get(foundation.id);
    if (!sim.commands["transport:unload"][1] ||
        !recovered || !recovered->complete()) {
        std::cerr << "Expected the transport to return builders to the original foundation\n";
        return 1;
    }
    return 0;
}

static int test_scout_target_under_fog_legacy(const std::string& mechanics, bool legacy);
static int test_water_scout_under_fog_legacy(const std::string& mechanics, bool legacy);

static int test_scout_target_under_fog(const std::string& mechanics) {
    for (bool legacy : {false, true}) {
        if (test_scout_target_under_fog_legacy(mechanics, legacy)) return 1;
    }
    return 0;
}

static int test_scout_target_under_fog_legacy(const std::string& mechanics, bool legacy) {
    Simulation land(7000, 0.5, 96, 1, "none", 0, true, legacy, mechanics);
    const Point scout_start{48, 48};
    const Point nearest_target{49, 48};
    const Point other_target{51, 48};
    Unit scout;
    scout.id = land.next_entity_id++;
    scout.kind = "scout";
    scout.owner = 1;
    scout.hp = 45;
    scout.position = scout_start;
    land.units = {};
    land.units.set(scout.id, scout);

    FogMap& fog = land.players[1].fog;
    auto index = [&](Point p) { return static_cast<int>(p.y) * fog.width + static_cast<int>(p.x); };
    std::fill(fog.visible.begin(), fog.visible.end(), 0);
    std::fill(fog.explored.begin(), fog.explored.end(), 1);
    fog.explored[index(nearest_target)] = 0;
    fog.explored[index(other_target)] = 0;
    land.players[1].known = {};
    land.world.water[index(nearest_target)] = 0;
    land.world.invalidate();
    Simulation water = land;
    water.world.water[index(nearest_target)] = 1;
    water.world.invalidate();

    for (Simulation* sim : {&land, &water}) {
        Policy policy = Policy::boom_rule();
        if (!policy.execute(*sim, "scout")) return 1;
        const Unit* ordered = sim->units.get(scout.id);
        if (!ordered || !ordered->path.empty() || ordered->waypoints.size() != 1 ||
            ordered->waypoints.front().x != nearest_target.x ||
            ordered->waypoints.front().y != nearest_target.y) {
            std::cerr << "scout chose a destination using unrevealed terrain\n";
            return 1;
        }
    }
    std::cout << "scout destination independent of hidden land or water\n";
    return 0;
}

// Sheep scouting and the no-scout villager walk name the nearest unexplored tile.
// One world has hidden land there and the other hidden water. Both orders must match.
static int test_walk_explore_ignores_hidden_terrain(const std::string& mechanics) {
    const Point origin{48, 48};
    const Point near{49, 48};
    const Point far{51, 48};
    auto index = [](const Simulation& sim, Point p) {
        return static_cast<int>(p.y) * sim.players[1].fog.width + static_cast<int>(p.x);
    };
    auto fail = [](const char* msg) {
        std::cerr << msg << "\n";
        return 1;
    };
    auto prepare = [&](bool hidden_water) {
        Simulation sim(7000, 0.5, 96, 1, "none", 0, true, false, mechanics);
        sim.world.resources = {};
        sim.world.buildings = {};
        sim.units = {};
        sim.world.unbuildable.clear();
        std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
        if (hidden_water)
            sim.world.water[static_cast<int>(near.y) * sim.world.width + static_cast<int>(near.x)] = 1;
        sim.world.invalidate();

        Building town;
        town.id = sim.next_entity_id++;
        town.kind = "town_center";
        town.owner = 1;
        town.position = {8, 8};
        town.width = town.height = 4;
        town.progress = 1;
        sim.world.buildings.set(town.id, town);
        sim.players[1].tc_id = town.id;

        FogMap& fog = sim.players[1].fog;
        std::fill(fog.explored.begin(), fog.explored.end(), 1);
        std::fill(fog.visible.begin(), fog.visible.end(), 0);
        if (!fog.explored.empty()) {
            fog.explored[index(sim, near)] = 0;
            fog.explored[index(sim, far)] = 0;
        }

        if (sim.villagers.order.empty()) {
            Villager worker;
            worker.id = sim.next_entity_id++;
            worker.owner = 1;
            worker.position = origin;
            worker.mode = VMode::Idle;
            sim.villagers.set(worker.id, worker);
        } else {
            bool first = true;
            for (int id : sim.villagers.order) {
                Villager* v = sim.villagers.get(id);
                if (!v) continue;
                v->path.clear();
                if (first) {
                    v->position = origin;
                    v->mode = VMode::Idle;
                    v->owner = 1;
                    first = false;
                } else {
                    v->mode = VMode::Build;
                }
            }
        }

        ResourceNode sheep;
        sheep.id = sim.next_entity_id++;
        sheep.kind = "sheep";
        sheep.owner = 1;
        sheep.alive = true;
        sheep.amount = 100;
        sheep.passable = true;
        sheep.position = origin;
        sim.world.resources.set(sheep.id, sheep);
        return sim;
    };

    for (bool hidden_water : {false, true}) {
        Simulation sim = prepare(hidden_water);
        if (sim.players[1].fog.explored.empty()) return fail("fog missing");
        const int near_i = index(sim, near);
        const int far_i = index(sim, far);
        Policy sheep_pol = Policy::prior_rule();
        if (!sheep_pol.execute(sim, "sheep_scout")) return fail("sheep scout refused");
        if (!sheep_pol.attempted_explore_tiles.count(near_i) || sheep_pol.attempted_explore_tiles.count(far_i))
            return fail("sheep scout used hidden terrain");
        bool goal_ok = false;
        for (int id : sim.owned_sheep(1)) {
            const ResourceNode* node = sim.world.resources.get(id);
            if (node && node->has_goal && node->goal.x == near.x && node->goal.y == near.y) goal_ok = true;
        }
        if (!goal_ok) return fail("sheep goal is not the nearest unexplored tile");

        Simulation walk = prepare(hidden_water);
        Policy walk_pol = Policy::prior_rule();
        walk_pol.initialized = true;
        walk_pol.prospect_rule = 0;
        walk_pol.prospect_needed = 0;
        walk_pol.auto_macro = false;
        walk_pol.update(walk);
        if (!walk_pol.attempted_explore_tiles.count(index(walk, near)) ||
            walk_pol.attempted_explore_tiles.count(index(walk, far)))
            return fail("villager scout used hidden terrain");
    }
    std::cout << "sheep and villager explore targets ignore hidden walkability\n";
    return 0;
}

static int test_water_scout_under_fog(const std::string& mechanics) {
    for (bool legacy : {false, true}) {
        if (test_water_scout_under_fog_legacy(mechanics, legacy)) return 1;
    }
    return 0;
}

static int test_water_scout_under_fog_legacy(const std::string& mechanics, bool legacy) {
    Simulation land(7000, 0.5, 96, 1, "none", 0, true, legacy, mechanics);
    land.units = {};
    const Point start{48, 48};
    const Point target{49, 48};
    auto index = [&](int x, int y) { return y * land.world.width + x; };
    FogMap& fog = land.players[1].fog;
    std::fill(fog.explored.begin(), fog.explored.end(), 1);
    std::fill(fog.visible.begin(), fog.visible.end(), 0);
    fog.explored[index(49, 48)] = fog.explored[index(51, 48)] = 0;
    land.world.water[index(48, 48)] = land.world.water[index(50, 48)] = land.world.water[index(51, 48)] = 1;
    land.world.water[index(49, 48)] = 0;
    land.world.invalidate();
    Simulation water = land;
    water.world.water[index(49, 48)] = 1;
    water.world.invalidate();

    for (const char* kind : {"transport_ship", "fishing_ship"}) {
        for (const Simulation* state : {&land, &water}) {
            Simulation sim = *state;
            Unit ship;
            ship.id = sim.next_entity_id++;
            ship.kind = kind;
            ship.owner = 1;
            ship.hp = 60;
            ship.position = start;
            sim.units.set(ship.id, ship);
            if (!sim.order_water_scout(ship.id)) return 1;
            const auto destination = sim.units.get(ship.id)->sail_to;
            if (destination.x != target.x || destination.y != target.y) return 1;
            sim.step();
            const auto position = sim.units.get(ship.id)->position;
            if ((state == &land && position.x != start.x) ||
                (state == &water && position.x <= start.x)) return 1;
        }
    }

    // Second-order progression beyond ship LOS (los=5) and full-visibility (fog_enabled=false) behavior.
    Simulation frontier_land(7000, 0.5, 96, 1, "none", 0, true, legacy, mechanics);
    frontier_land.units = {};
    frontier_land.villagers = {};
    frontier_land.world.buildings = {};
    std::fill(frontier_land.world.water.begin(), frontier_land.world.water.end(), 0);
    for (int x = 48; x <= 56; ++x) frontier_land.world.water[index(x, 48)] = 1;
    for (int x = 53; x <= 55; ++x) frontier_land.world.water[index(x, 47)] = 1;
    frontier_land.world.water[index(54, 48)] = 0;  // hidden land blocking the nearer unexplored candidate
    frontier_land.world.invalidate();
    FogMap& ffog = frontier_land.players[1].fog;
    std::fill(ffog.explored.begin(), ffog.explored.end(), 1);
    std::fill(ffog.visible.begin(), ffog.visible.end(), 0);
    ffog.explored[index(54, 48)] = ffog.explored[index(56, 48)] = 0;

    Simulation frontier_water = frontier_land;
    frontier_water.world.water[index(54, 48)] = 1;
    frontier_water.world.invalidate();

    for (const char* kind : {"transport_ship", "fishing_ship"}) {
        for (const Simulation* state : {&frontier_land, &frontier_water}) {
            Simulation sim = *state;
            Unit ship;
            ship.id = sim.next_entity_id++;
            ship.kind = kind;
            ship.owner = 1;
            ship.hp = 60;
            ship.position = start;
            sim.units.set(ship.id, ship);
            if (!sim.order_water_scout(ship.id)) return 1;
            const Point first_dest = sim.units.get(ship.id)->sail_to;
            if (first_dest.x != 54 || first_dest.y != 48) return 1;
            sim.step();
            const Unit* after_first = sim.units.get(ship.id);
            if (state == &frontier_land) {
                if (after_first->position.x != start.x || after_first->has_sail || after_first->mode != "idle") return 1;
                if (sim.players[1].fog.explored[index(54, 48)] || sim.players[1].fog.explored[index(56, 48)]) return 1;
                if (!sim.order_water_scout(ship.id)) return 1;
                const Point second_dest = sim.units.get(ship.id)->sail_to;
                if (second_dest.x != 56 || second_dest.y != 48) return 1;
                sim.step();
                if (sim.units.get(ship.id)->position.x <= start.x) return 1;
            } else {
                if (after_first->position.x <= start.x) return 1;
            }
        }

        // Fog-off check: full visibility selects a reachable sailable tile and moves toward it.
        Simulation full_vis = frontier_land;
        full_vis.fog_enabled = false;
        std::fill(full_vis.players[1].fog.explored.begin(), full_vis.players[1].fog.explored.end(), 1);
        Unit ship;
        ship.id = full_vis.next_entity_id++;
        ship.kind = kind;
        ship.owner = 1;
        ship.hp = 60;
        ship.position = start;
        full_vis.units.set(ship.id, ship);
        if (!full_vis.order_water_scout(ship.id)) return 1;
        const Point fv_dest = full_vis.units.get(ship.id)->sail_to;
        if (!full_vis.world.sail_at(tile_coord(fv_dest.x), tile_coord(fv_dest.y))) return 1;
        if (fv_dest.x != 56 || fv_dest.y != 48) return 1;
        full_vis.step();
        if (full_vis.units.get(ship.id)->position.x <= start.x) return 1;
    }

    std::cout << "water scout destination independent of hidden terrain; movement respects terrain\n";
    return 0;
}

static int test_dropoff_walking_distance(const std::string& mechanics) {
    Simulation sim(7000, 0.5, 96, 1, "none", 0, true, false, mechanics);
    sim.world.resources = {};
    sim.world.buildings = {};
    std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
    for (int y = 30; y <= 65; ++y) sim.world.water[y * sim.world.width + 46] = 1;

    Building near;
    near.id = sim.next_entity_id++;
    near.kind = "lumber_camp";
    near.position = {48, 48};
    near.width = near.height = 2;
    sim.world.buildings.set(near.id, near);
    Building far = near;
    far.id = sim.next_entity_id++;
    far.position = {35, 48};
    sim.world.buildings.set(far.id, far);
    sim.world.invalidate();

    Villager worker;
    worker.position = {45, 48};
    sim.send_to_dropoff(worker, "wood");
    if (worker.mode != VMode::Return || worker.target_id != far.id || worker.path.empty()) {
        std::cerr << "drop-off should use shorter walking route around the barrier\n";
        return 1;
    }

    sim.world.water[48 * sim.world.width + 46] = 0;
    sim.world.invalidate();
    sim.send_to_dropoff(worker, "wood");
    if (worker.mode != VMode::Return || worker.target_id != near.id || worker.path.empty()) {
        std::cerr << "drop-off should switch when the shorter route opens\n";
        return 1;
    }
    std::cout << "drop-off selection follows the shorter walking route\n";
    return 0;
}

static int test_keep_dock_builder(const std::string& mechanics) {
    Simulation sim(7000, 0.5, 96, 1, "none", 0, true, false, mechanics);
    sim.world.resources = {};
    auto* town = sim.tc(1);
    if (!town) return 1;
    town->position = {40, 40};
    for (int y = 0; y < sim.world.height; ++y)
        for (int x = 0; x < sim.world.width; ++x)
            sim.world.water[y * sim.world.width + x] = y >= 50;
    sim.world.invalidate();

    const int builder = sim.villagers.order.front();
    sim.villagers.get(builder)->position = {40, 49};
    sim.players[1].stock[static_cast<int>(Resource::Wood)] = sim.building_cost("dock", 1).num("wood");
    const int dock = sim.construct("dock", {40, 50}, {builder}, 1);
    if (dock < 0 || sim.age_requirements_met("feudal_age", 1)) return 1;
    Policy policy = Policy::prior_rule();
    policy.initialized = true;
    policy.update(sim);
    const auto* worker = sim.villagers.get(builder);
    if (worker->target_id != dock || (worker->mode != VMode::WalkBuild && worker->mode != VMode::Build))
        return 1;
    for (int i = 0; i < 300 && !sim.world.buildings.get(dock)->complete(); ++i) {
        sim.step();
        policy.update(sim);
    }
    if (!sim.world.buildings.get(dock)->complete()) return 1;
    std::cout << "dock construction continues during an age-up wood shortage\n";
    return 0;
}

static int test_transport_unload_location(const std::string& mechanics) {
    Simulation sim(7000, 0.5, 96, 1, "none", 0, true, false, mechanics);
    sim.trace_landings = true;
    sim.measure_gathering = true;
    sim.world.resources = {};
    sim.world.buildings = {};
    sim.world.amphibious.clear();
    std::fill(sim.world.water.begin(), sim.world.water.end(), 1);
    // Two trips end at an island with a tree and a lumber camp.
    sim.world.water[40 * sim.world.width + 39] = 0;
    sim.world.water[40 * sim.world.width + 42] = 0;
    for (int y = 40; y <= 43; ++y)
        for (int x = 45; x <= 47; ++x)
            sim.world.water[y * sim.world.width + x] = 0;
    sim.world.invalidate();

    Unit transport;
    transport.id = sim.next_entity_id++;
    transport.kind = "transport_ship";
    transport.owner = 1;
    transport.hp = 60;
    transport.position = {40, 40};
    const int ship = transport.id;
    sim.units.set(ship, std::move(transport));
    const int passenger = sim.villagers.order.front();
    sim.villagers.get(passenger)->position = {39, 40};
    if (!sim.embark(ship, passenger)) return 1;
    const int stale = sim.villagers.order.at(1);
    sim.villagers.get(stale)->position = {23, 23};
    sim.world.water[23 * sim.world.width + 23] = 0;
    sim.world.invalidate();
    sim.units.get(ship)->passengers.push_back(stale);
    if (!sim.order_unload_at(ship, {41, 40})) return 1;
    if (sim.villagers.get(passenger)->mode != VMode::Aboard) return 1;
    for (int i = 0; i < 8 && sim.villagers.get(passenger)->mode == VMode::Aboard; ++i) sim.step();
    const auto& villager = *sim.villagers.get(passenger);
    if (villager.mode == VMode::Aboard || villager.position.x != 42 || villager.position.y != 40) return 1;
    if (sim.units.get(ship)->has_passengers() || sim.units.get(ship)->mode != "idle" ||
        sim.villagers.get(stale)->position.x != 23 || sim.villagers.get(stale)->position.y != 23) {
        std::cerr << "Unloading must clear stale passenger entries without moving villagers ashore\n";
        return 1;
    }
    if (sim.landing_trace.size() != 1) return 1;
    const auto& landing = sim.landing_trace.front();
    if (landing.ship != ship || landing.passenger != passenger ||
        std::string(landing.kind) != "villager" || landing.from.x != 39 || landing.to.x != 42)
        return 1;
    if (!sim.embark(ship, passenger) || !sim.order_unload_at(ship, {44, 40})) return 1;
    for (int i = 0; i < 16 && villager.mode == VMode::Aboard; ++i) sim.step();
    if (villager.mode == VMode::Aboard || villager.position.x != 45 || villager.position.y != 40) {
        std::cerr << "Expected the same ship and passenger to reach a new shore on the second trip\n";
        return 1;
    }

    // The real passenger must be able to deliver wood after landing.
    ResourceNode tree;
    tree.id = sim.next_entity_id++;
    tree.kind = "wood";
    tree.position = {45, 43};
    tree.amount = 100;
    tree.passable = false;
    tree.alive = true;
    const int tree_id = tree.id;
    sim.world.resources.set(tree_id, std::move(tree));
    Building camp;
    camp.id = sim.next_entity_id++;
    camp.kind = "lumber_camp";
    camp.position = {46, 41};
    camp.width = camp.height = 2;
    sim.world.buildings.set(camp.id, camp);
    sim.world.invalidate();
    if (!sim.assign_gather(passenger, tree_id)) return 1;
    // A stale-only unload should free the ship and leave the gathering order alone.
    auto& t = *sim.units.get(ship);
    t.passengers.push_back(passenger);
    t.mode = "sail_unload";
    t.sail_to = t.position;
    t.has_sail = true;
    sim.step();
    if (t.has_passengers() || t.mode != "idle" || t.has_sail ||
        sim.gathering_stats[1].transport_landings != 2) return 1;
    for (int i = 0; i < 240 && sim.landing_trace.back().first_deposit < 0; ++i) sim.step();
    if (sim.landing_trace.size() != 2 || sim.landing_trace.back().first_deposit < 0 ||
        sim.players[1].gathered[static_cast<int>(Resource::Wood)] <= 0) {
        std::cerr << "The passenger should deliver wood after reaching the new island\n";
        return 1;
    }

    // The original island touches the requested water tile only on a diagonal.
    // Unloading must still use the shore beside that tile, not the island the ship left.
    Simulation diagonal(7000, 0.5, 96, 1, "none", 0, true, false, mechanics);
    diagonal.world.resources = {};
    diagonal.world.buildings = {};
    diagonal.world.amphibious.clear();
    std::fill(diagonal.world.water.begin(), diagonal.world.water.end(), 1);
    diagonal.world.water[39 * diagonal.world.width + 40] = 0;
    diagonal.world.water[40 * diagonal.world.width + 42] = 0;
    diagonal.world.invalidate();
    Unit second;
    second.id = diagonal.next_entity_id++;
    second.kind = "transport_ship";
    second.owner = 1;
    second.hp = 60;
    second.position = {40, 40};
    const int ship2 = second.id;
    diagonal.units.set(ship2, std::move(second));
    const int rider = diagonal.villagers.order.front();
    diagonal.villagers.get(rider)->position = {40, 39};
    if (!diagonal.embark(ship2, rider) || !diagonal.order_unload_at(ship2, {41, 40})) return 1;
    if (diagonal.villagers.get(rider)->mode != VMode::Aboard) return 1;
    for (int i = 0; i < 8 && diagonal.villagers.get(rider)->mode == VMode::Aboard; ++i) diagonal.step();
    const auto& landed = *diagonal.villagers.get(rider);
    if (landed.mode == VMode::Aboard || landed.position.x != 42 || landed.position.y != 40) {
        const Unit* at = diagonal.units.get(ship2);
        std::cerr << "diagonal unload left the passenger at (" << landed.position.x << ", " << landed.position.y
                  << ") mode " << static_cast<int>(landed.mode) << " ship ("
                  << (at ? at->position.x : -1) << ", " << (at ? at->position.y : -1) << ")\n";
        return 1;
    }
    std::cout << "transport unloaded at the requested shore\n";
    return 0;
}

static bool embark_on(Simulation& sim, Point ship_at, Point shore, int& ship_id) {
    if (sim.villagers.order.empty()) return false;
    Unit transport;
    transport.id = sim.next_entity_id++;
    transport.kind = "transport_ship";
    transport.owner = 1;
    transport.hp = 60;
    transport.position = ship_at;
    ship_id = transport.id;
    sim.units.set(ship_id, std::move(transport));
    const int passenger = sim.villagers.order.front();
    Villager* villager = sim.villagers.get(passenger);
    villager->position = shore;
    villager->mode = VMode::Idle;
    villager->path.clear();
    villager->target_id = -1;
    return sim.embark(ship_id, passenger);
}

static int test_transport_reachable_unload(const std::string& mechanics) {
    // A land strip splits two seas. The largest island is on the far sea; a smaller island
    // shares the ship's water. Automatic unload must sail to that reachable island.
    Simulation crossing(7000, 0.5, 64, 1, "none", 0, true, false, mechanics);
    crossing.world.resources = {};
    crossing.world.buildings = {};
    crossing.world.amphibious.clear();
    std::fill(crossing.world.water.begin(), crossing.world.water.end(), 1);
    const int width = crossing.world.width;
    for (int y = 0; y < crossing.world.height; ++y) crossing.world.water[y * width + 24] = 0;
    crossing.world.water[24 * width + 5] = 0;
    for (int y = 20; y <= 27; ++y)
        for (int x = 10; x <= 18; ++x) crossing.world.water[y * width + x] = 0;
    for (int y = 2; y <= 61; ++y)
        for (int x = 30; x <= 62; ++x) crossing.world.water[y * width + x] = 0;
    crossing.world.invalidate();

    int ship = -1;
    if (!embark_on(crossing, {6, 24}, {5, 24}, ship)) {
        std::cerr << "reachable unload: embark failed\n";
        return 1;
    }
    const int passenger = crossing.villagers.order.front();
    if (!crossing.order_unload(ship)) {
        std::cerr << "reachable unload: order failed\n";
        return 1;
    }
    const Unit* live = crossing.units.get(ship);
    if (!live || live->mode != "sail_unload" || live->path.empty() || live->sail_to.x != 9 || live->sail_to.y != 24) {
        std::cerr << "reachable unload: expected shore (9, 24), got ("
                  << (live ? live->sail_to.x : -1) << ", " << (live ? live->sail_to.y : -1) << ") path "
                  << (live ? live->path.size() : 0) << "\n";
        return 1;
    }
    for (int i = 0; i < 30 && crossing.villagers.get(passenger)->mode == VMode::Aboard; ++i) crossing.step();
    const Villager& landed = *crossing.villagers.get(passenger);
    Point tile = tile_of(landed.position);
    if (landed.mode == VMode::Aboard || tile.x < 10 || tile.x > 18 || tile.y < 20 || tile.y > 27) {
        std::cerr << "reachable unload: passenger not on the near island (" << tile.x << ", " << tile.y << ")\n";
        return 1;
    }

    // The only other island is across a pond wall. The order must fail instead of sailing nowhere.
    Simulation pond(7000, 0.5, 64, 1, "none", 0, true, false, mechanics);
    pond.world.resources = {};
    pond.world.buildings = {};
    pond.world.amphibious.clear();
    std::fill(pond.world.water.begin(), pond.world.water.end(), 0);
    for (int x = 20; x <= 22; ++x) pond.world.water[20 * width + x] = 1;
    for (int y = 40; y <= 55; ++y)
        for (int x = 40; x <= 55; ++x) pond.world.water[y * width + x] = 1;
    for (int y = 46; y <= 50; ++y)
        for (int x = 46; x <= 50; ++x) pond.world.water[y * width + x] = 0;
    pond.world.invalidate();
    int trapped = -1;
    if (!embark_on(pond, {21, 20}, {21, 19}, trapped)) {
        std::cerr << "disconnected unload: embark failed\n";
        return 1;
    }
    const int held = pond.villagers.order.front();
    if (pond.order_unload(trapped)) {
        std::cerr << "disconnected unload: impossible trip was accepted\n";
        return 1;
    }
    const Unit* stuck = pond.units.get(trapped);
    const Villager* aboard = pond.villagers.get(held);
    if (!stuck || stuck->mode == "sail_unload" || !stuck->path.empty() || !aboard || aboard->mode != VMode::Aboard) {
        std::cerr << "disconnected unload: passengers should stay aboard\n";
        return 1;
    }
    std::cout << "transport unload uses a reachable shore\n";
    return 0;
}

static int test_satellite_dropoffs(const std::string& mechanics, bool saving_for_wonder) {
    auto setup_island = [&](Simulation& sim) -> std::pair<int, int> {
        sim.world.resources = {};
        auto* town = sim.tc(1);
        if (!town || sim.villagers.order.size() < 2) return {-1, -1};
        town->position = {20, 40};
        for (int y = 0; y < sim.world.height; ++y)
            for (int x = 0; x < sim.world.width; ++x)
                sim.world.water[y * sim.world.width + x] = x >= 44 && x <= 47;
        const int first = sim.villagers.order[0];
        const int second = sim.villagers.order[1];
        sim.villagers.get(first)->position = {60, 40};
        sim.villagers.get(second)->position = {61, 40};

        Building mine;
        mine.id = sim.next_entity_id++;
        mine.kind = "mining_camp";
        mine.position = {58, 44};
        mine.width = mine.height = 2;
        sim.world.buildings.set(mine.id, mine);

        ResourceNode tree;
        tree.id = sim.next_entity_id++;
        tree.kind = "wood";
        tree.position = {62, 43};
        tree.amount = 100;
        tree.passable = false;
        sim.world.resources.set(tree.id, tree);
        sim.players[1].known.set(tree.id, {tree.id, tree.kind, tree.position.x, tree.position.y, tree.amount, true});

        ResourceNode berry;
        berry.id = sim.next_entity_id++;
        berry.kind = "berries";
        berry.position = {54, 43};
        berry.amount = 125;
        berry.passable = false;
        sim.world.resources.set(berry.id, berry);
        sim.players[1].known.set(berry.id, {berry.id, berry.kind, berry.position.x, berry.position.y, berry.amount, true});

        sim.players[1].stock[static_cast<int>(Resource::Wood)] = 500;
        if (saving_for_wonder) sim.players[1].age = "imperial";
        sim.world.invalidate();
        return {first, second};
    };

    if (!saving_for_wonder) {
        Simulation off_sim(7000, 0.5, 96, 1, "none", 0, true, false, mechanics);
        off_sim.v16_camps = false;
        if (setup_island(off_sim).first < 0) return 1;
        Policy off_pol = Policy::prior_rule();
        off_pol.initialized = true;
        off_pol.update(off_sim);
        if (off_sim.probes["v16_satellite:lumber_camp"] != 0 || off_sim.probes["v16_satellite:mill"] != 0) {
            std::cerr << "Explicitly disabled v16_camps should not order satellite camps\n";
            return 1;
        }
    }

    Simulation sim(7000, 0.5, 96, 1, "none", 0, true, false, mechanics);
    sim.v16_camps = true;
    auto [first, second] = setup_island(sim);
    if (first < 0) return 1;

    Policy policy = Policy::prior_rule();
    policy.initialized = true;
    if (saving_for_wonder) {
        policy.go_wonder = true;
        policy.wonder_reserve = true;
    }
    policy.update(sim);
    if (sim.probes["v16_satellite:lumber_camp"] != 1 || sim.probes["v16_satellite:mill"] != 0) {
        std::cerr << "Expected exactly one lumber camp first on the island with a mining camp\n";
        return 1;
    }
    auto reset_workers = [&]() {
        for (int id : {first, second}) {
            auto* worker = sim.villagers.get(id);
            worker->mode = VMode::Idle;
            worker->target_id = -1;
            worker->path.clear();
        }
    };
    reset_workers();
    sim.time += 10;
    policy.update(sim);
    if (sim.probes["v16_satellite:lumber_camp"] != 1 || sim.probes["v16_satellite:mill"] != 1) {
        std::cerr << "Expected pending lumber camp to block duplicate lumber camp and next visit to order one mill\n";
        return 1;
    }
    reset_workers();
    sim.time += 10;
    policy.update(sim);
    if (sim.probes["v16_satellite:lumber_camp"] != 1 || sim.probes["v16_satellite:mill"] != 1) {
        std::cerr << "Pending lumber camp and mill foundations should prevent duplicate orders\n";
        return 1;
    }
    int cancelled = -1;
    for (int id : sim.world.buildings.order) {
        const auto* building = sim.world.buildings.get(id);
        if (building && building->owner == 1 && building->kind == "lumber_camp" && !building->complete()) {
            cancelled = id;
            break;
        }
    }
    if (cancelled < 0 || !sim.delete_building(cancelled)) {
        std::cerr << "Expected an incomplete lumber camp that can be cancelled\n";
        return 1;
    }
    reset_workers();
    sim.time += 10;
    policy.update(sim);
    if (sim.probes["v16_satellite:lumber_camp"] != 2 || sim.probes["v16_satellite:mill"] != 1) {
        std::cerr << "Expected the cancelled lumber camp to be replaced without duplicating the mill\n";
        return 1;
    }
    if (saving_for_wonder) std::cout << "satellite camp can help fund an unaffordable Wonder\n";
    else std::cout << "satellite camps cover lumber and mill resource types without duplicates\n";
    return 0;
}

static int test_scout_resumes_for_unseen_stone(const std::string& mechanics) {
    Simulation sim(7000, 0.5, 96, 1, "none", 0, true, true, mechanics);
    sim.world.resources = {};
    sim.world.buildings = {};
    std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
    sim.world.invalidate();
    sim.units = {};
    sim.time = 500;
    Unit scout;
    scout.id = sim.next_entity_id++;
    scout.kind = "scout";
    scout.owner = 1;
    scout.hp = 45;
    scout.position = {20, 20};
    scout.mode = "idle";
    sim.units.set(scout.id, scout);
    FogMap& fog = sim.players[1].fog;
    std::fill(fog.explored.begin(), fog.explored.end(), 1);
    std::fill(fog.visible.begin(), fog.visible.end(), 0);
    fog.explored[20 * fog.width + 21] = 0;
    auto known = [&](int id, const char* kind) {
        KnownNode node;
        node.id = id;
        node.kind = kind;
        node.x = 12;
        node.y = 12;
        node.amount = 100;
        node.alive = true;
        node.owner = 1;
        sim.players[1].known.set(id, node);
    };
    known(1, "berries");
    known(2, "wood");
    known(3, "gold");
    Policy policy = Policy::boom_rule();
    policy.initialized = true;
    policy.scout_phase = "second";
    policy.scout_started = 0;
    policy.update(sim);
    const Unit* ordered = sim.units.get(scout.id);
    if (!ordered || ordered->mode != "explore" || (ordered->path.empty() && ordered->waypoints.empty())) {
        std::cerr << "scout stayed idle while stone was still unseen\n";
        return 1;
    }
    std::cout << "scout resumes before Imperial when stone is unseen\n";
    return 0;
}

static int test_wonder_clearance(const std::string& mechanics) {
    Simulation sim(7000, 0.5, 96, 1, "none", 0, true, false, mechanics);
    sim.v13_wonder_site = true;
    sim.world.resources = {};
    sim.units = {};
    auto* town = sim.tc(1);
    if (!town || sim.villagers.order.empty()) return 1;
    town->position = {20, 40};
    std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
    std::fill(sim.world.amphibious.begin(), sim.world.amphibious.end(), 0);
    sim.world.unbuildable.assign(sim.world.width * sim.world.height, 1);
    const auto tile = [&](int x, int y) { return y * sim.world.width + x; };
    const auto allow_site = [&](Simulation& game, int left, int top) {
        for (int y = top; y < top + 5; ++y)
            for (int x = left; x < left + 5; ++x)
                game.world.unbuildable[tile(x, y)] = 0;
        game.world.invalidate();
    };
    allow_site(sim, 62, 42);

    Building farm;
    farm.id = sim.next_entity_id++;
    farm.kind = "farm";
    farm.position = {63, 43};
    farm.width = farm.height = 3;
    sim.world.buildings.set(farm.id, farm);
    Building house;
    house.id = sim.next_entity_id++;
    house.kind = "house";
    house.position = {35, 42};
    house.width = house.height = 2;
    sim.world.buildings.set(house.id, house);

    for (int id : sim.villagers.order) {
        auto* builder = sim.villagers.get(id);
        builder->position = {25, 42};
        builder->mode = VMode::Idle;
    }
    auto& player = sim.players[1];
    player.age = "imperial";
    for (double& resource : player.stock) resource = 1000;
    std::fill(player.fog.explored.begin(), player.fog.explored.end(), 1);
    sim.world.invalidate();

    Simulation free_alternative = sim;
    allow_site(free_alternative, 62, 51);
    auto free_policy = Policy::prior_rule();
    if (!free_policy.execute(free_alternative, "wonder") || !free_alternative.world.buildings.get(farm.id)) {
        std::cerr << "An available site should be preferred to clearing a farm\n";
        return 1;
    }

    Simulation hidden = sim;
    hidden.players[1].fog.explored[tile(62, 42)] = 0;
    auto hidden_policy = Policy::prior_rule();
    if (hidden_policy.execute(hidden, "wonder") || !hidden.world.buildings.get(farm.id)) {
        std::cerr << "An unexplored footprint should leave the farm intact\n";
        return 1;
    }

    Simulation unreachable = sim;
    for (int y = 0; y < unreachable.world.height; ++y)
        unreachable.world.water[tile(50, y)] = 1;
    unreachable.world.invalidate();
    auto unreachable_policy = Policy::prior_rule();
    if (unreachable_policy.execute(unreachable, "wonder") || !unreachable.world.buildings.get(farm.id)) {
        std::cerr << "An unreachable footprint should leave the farm intact\n";
        return 1;
    }

    Simulation occupied = sim;
    Unit visitor;
    visitor.id = occupied.next_entity_id++;
    visitor.owner = 2;
    visitor.kind = "scout";
    visitor.position = {62, 42};
    occupied.units.set(visitor.id, visitor);
    auto occupied_policy = Policy::prior_rule();
    if (occupied_policy.execute(occupied, "wonder") || !occupied.world.buildings.get(farm.id)) {
        std::cerr << "A failed placement should leave the farm intact\n";
        return 1;
    }

    auto policy = Policy::prior_rule();
    if (!policy.execute(sim, "wonder") || sim.world.buildings.get(farm.id) || !sim.world.buildings.get(house.id)) {
        std::cerr << "Expected a Wonder on the cleared distant site and the unrelated house intact\n";
        return 1;
    }
    const auto* wonder = sim.world.buildings.get(sim.villagers.get(sim.villagers.order.front())->target_id);
    if (!wonder || wonder->kind != "wonder" || wonder->position.x != 62 || wonder->position.y != 42) return 1;
    std::cout << "Wonder clears a reachable explored site and preserves unrelated buildings\n";
    return 0;
}

static int test_relic_monk_housing(const std::string& mechanics) {
    Simulation sim(7000, 0.5, 96, 1, "none", 0, true, false, mechanics);
    sim.world.resources = {};
    sim.units = {};
    std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
    sim.world.unbuildable.clear();
    auto* town = sim.tc(1);
    if (!town) return 1;
    town->position = {32, 32};

    Building monastery;
    monastery.id = sim.next_entity_id++;
    monastery.kind = "monastery";
    monastery.position = {45, 34};
    monastery.width = monastery.height = 3;
    sim.world.buildings.set(monastery.id, monastery);
    for (int i = 0; i < 4; ++i) {
        Building house;
        house.id = sim.next_entity_id++;
        house.kind = "house";
        house.position = {double(32 + 3 * i), 29};
        house.width = house.height = 2;
        sim.world.buildings.set(house.id, house);
    }

    for (int id : sim.villagers.order) sim.villagers.get(id)->position = {38, 35};
    while (sim.population(1) < sim.pop_cap(1)) {
        Villager worker;
        worker.id = sim.next_entity_id++;
        worker.position = {38, 35};
        sim.villagers.set(worker.id, worker);
    }
    ResourceNode relic;
    relic.id = sim.next_entity_id++;
    relic.kind = "relic";
    relic.position = {43, 40};
    relic.amount = 1;
    sim.world.resources.set(relic.id, relic);
    auto& player = sim.players[1];
    player.known.set(relic.id, {relic.id, relic.kind, 43, 40, 1, true});
    player.age = "castle";
    player.techs.insert("loom");
    player.stock[0] = 0;
    player.stock[1] = sim.building_cost("house", 1).num("wood");
    player.stock[2] = sim.mechanics["monk"]["cost"].num("gold");
    player.stock[3] = 0;
    sim.world.invalidate();

    auto policy = Policy::boom_rule();
    policy.initialized = true;
    for (int ticks = 0; ticks < 500; ++ticks) {
        policy.update(sim);
        sim.step();
        const auto* node = sim.world.resources.get(relic.id);
        if (node && node->mode == "garrisoned") {
            std::cout << "Housing frees room for the first monk to collect a relic\n";
            return 0;
        }
    }
    std::cerr << "The completed monastery could not produce a monk at the population cap\n";
    return 1;
}

static int test_sanctity_saves_age_gold(const std::string& mechanics) {
    Simulation probe(1, 0.5, 64, 1, "none", 0, false, false, mechanics);
    const double imperial_gold = probe.research_cost("imperial_age", 1).num("gold");
    const double sanctity_gold = probe.research_cost("sanctity", 1).num("gold");
    const double monk_gold = probe.mechanics["monk"]["cost"].num("gold");
    if (!(imperial_gold > sanctity_gold) || !(sanctity_gold > 0)) return 1;

    auto blank = [&](const std::string& age, double gold) {
        Simulation sim(1, 0.5, 64, 1, "none", 0, false, false, mechanics);
        sim.world.resources = {};
        sim.units = {};
        sim.players[1].known = {};
        sim.players[1].age = age;
        sim.players[1].stock[(int)Resource::Food] = 0;
        sim.players[1].stock[(int)Resource::Wood] = 400;
        sim.players[1].stock[(int)Resource::Gold] = gold;
        sim.players[1].stock[(int)Resource::Stone] = 1000;
        Building monastery;
        monastery.id = sim.next_entity_id++;
        monastery.kind = "monastery";
        monastery.owner = 1;
        monastery.position = {45, 29};
        monastery.width = monastery.height = 3;
        monastery.progress = 1;
        monastery.hp = 2100;
        sim.world.buildings.set(monastery.id, monastery);
        sim.world.invalidate();
        return sim;
    };
    auto add_monk = [](Simulation& sim) {
        Unit monk;
        monk.id = sim.next_entity_id++;
        monk.kind = "monk";
        monk.owner = 1;
        monk.position = {20, 20};
        monk.hp = monk.max_hp = 30;
        monk.mode = "idle";
        sim.units.set(monk.id, monk);
    };
    auto fill_housing = [](Simulation& sim) {
        while (sim.population(1) < sim.pop_cap(1)) {
            Unit scout;
            scout.id = sim.next_entity_id++;
            scout.kind = "scout";
            scout.owner = 1;
            scout.position = {4, 4};
            scout.hp = scout.max_hp = 45;
            scout.mode = "idle";
            sim.units.set(scout.id, scout);
        }
    };
    auto queued = [](const Player& player, const std::string& kind) {
        for (const auto& item : player.side_queue)
            if (item.kind == kind) return true;
        for (const auto& item : player.queue)
            if (item.kind == kind) return true;
        return false;
    };
    auto boom = [](Simulation& sim) {
        auto policy = Policy::boom_rule();
        policy.initialized = true;
        policy.buy_food_below = 0;
        policy.buy_wood_below = 0;
        policy.buy_stone_below = 0;
        policy.go_wonder = false;
        policy.update(sim);
    };

    Simulation idle = blank("castle", 300);
    boom(idle);
    if (idle.players[1].stock[(int)Resource::Gold] != 300 || queued(idle.players[1], "sanctity")) {
        std::cerr << "Sanctity was researched with no monk and no seen relic\n";
        return 1;
    }

    Simulation saving = blank("castle", 300);
    add_monk(saving);
    boom(saving);
    if (saving.players[1].stock[(int)Resource::Gold] != 300 || queued(saving.players[1], "sanctity")) {
        std::cerr << "Sanctity spent gold still needed for Imperial Age\n";
        return 1;
    }

    Simulation ready = blank("castle", imperial_gold + sanctity_gold);
    add_monk(ready);
    boom(ready);
    if (!queued(ready.players[1], "sanctity") ||
        std::abs(ready.players[1].stock[(int)Resource::Gold] - imperial_gold) > 1e-6) {
        std::cerr << "Sanctity was not researched once Imperial Age gold was covered\n";
        return 1;
    }

    Simulation imperial = blank("imperial", sanctity_gold);
    add_monk(imperial);
    boom(imperial);
    if (!queued(imperial.players[1], "sanctity") || imperial.players[1].stock[(int)Resource::Gold] != 0) {
        std::cerr << "Sanctity was not researched for a monk after Imperial Age\n";
        return 1;
    }

    const Json& trade = probe.mechanics["extensions"]["market_trade"];
    const double lot = trade["lot"].n;
    const double wood_need = probe.mechanics["buildings"]["university"]["cost"].num("wood");
    const double wood_rate = trade["start_rate"]["wood"].n;
    const double first_lot = trade["buy_multiplier"].n * wood_rate;
    const int lots = static_cast<int>(std::ceil(wood_need / lot - 1e-9));
    if (lots != 2) return 1;
    Simulation buying = blank("castle", imperial_gold + sanctity_gold + first_lot);
    buying.v16_market = true;
    buying.players[1].stock[(int)Resource::Wood] = 0;
    Building market;
    market.id = buying.next_entity_id++;
    market.kind = "market";
    market.owner = 1;
    market.position = {38, 29};
    const auto& footprint = buying.mechanics["buildings"]["market"]["footprint"];
    market.width = static_cast<int>(footprint[0].n);
    market.height = static_cast<int>(footprint[1].n);
    market.progress = 1;
    market.hp = 2100;
    buying.world.buildings.set(market.id, market);
    buying.world.invalidate();
    add_monk(buying);
    boom(buying);
    const double buying_gold = buying.players[1].stock[(int)Resource::Gold];
    if (queued(buying.players[1], "sanctity") || std::abs(buying_gold - (imperial_gold + sanctity_gold)) > 1e-6) {
        std::cerr << "Sanctity spent gold still needed to buy the university's wood (" << buying_gold
                  << ", queued " << queued(buying.players[1], "sanctity") << ")\n";
        return 1;
    }

    Simulation relic = blank("castle", imperial_gold + sanctity_gold + monk_gold);
    fill_housing(relic);
    ResourceNode node;
    node.id = relic.next_entity_id++;
    node.kind = "relic";
    node.position = {18, 14};
    node.amount = 1;
    node.alive = true;
    node.mode = "idle";
    relic.world.resources.set(node.id, node);
    relic.players[1].known.set(node.id, {node.id, node.kind, 18, 14, 1, true});
    const double before = relic.players[1].stock[(int)Resource::Gold];
    boom(relic);
    if (!queued(relic.players[1], "sanctity") || queued(relic.players[1], "monk") ||
        std::abs(relic.players[1].stock[(int)Resource::Gold] - (before - sanctity_gold)) > 1e-6) {
        std::cerr << "a seen relic did not buy Sanctity without training another monk\n";
        return 1;
    }

    std::cout << "Sanctity waits for a monk or a seen relic and leaves age gold\n";
    return 0;
}

static int test_buy_age_building_wood(const std::string& mechanics) {
    Simulation sim(7000, 0.5, 96, 1, "none", 0, true, false, mechanics);
    sim.v16_market = true;
    sim.world.resources = {};
    sim.units = {};
    std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
    sim.world.unbuildable.clear();
    auto* town = sim.tc(1);
    if (!town || sim.villagers.order.empty()) return 1;
    town->position = {35, 35};
    for (int id : sim.villagers.order) sim.villagers.get(id)->position = {41, 37};
    for (const char* kind : {"market", "monastery"}) {
        Building building;
        building.id = sim.next_entity_id++;
        building.kind = kind;
        building.position = {kind == std::string("market") ? 38.0 : 45.0, 29};
        const auto& footprint = sim.mechanics["buildings"][kind]["footprint"];
        building.width = static_cast<int>(footprint[0].n);
        building.height = static_cast<int>(footprint[1].n);
        sim.world.buildings.set(building.id, building);
    }
    auto& player = sim.players[1];
    player.known = {};
    player.age = "castle";
    player.techs.insert("loom");
    player.stock[0] = 0;
    player.stock[1] = 150;
    player.stock[2] = 300;
    player.stock[3] = 0;
    sim.world.invalidate();

    Simulation with_wood = sim;
    ResourceNode tree;
    tree.id = with_wood.next_entity_id++;
    tree.kind = "wood";
    tree.position = {45, 38};
    tree.amount = 100;
    tree.passable = false;
    with_wood.world.resources.set(tree.id, tree);
    with_wood.players[1].known.set(tree.id, {tree.id, tree.kind, 45, 38, 100, true});
    with_wood.world.invalidate();
    auto gathering = Policy::boom_rule();
    gathering.initialized = true;
    gathering.buy_food_below = 0;
    gathering.update(with_wood);
    if (with_wood.players[1].stock[2] != 300) {
        std::cerr << "The market should preserve gold while known wood can still be gathered\n";
        return 1;
    }

    auto policy = Policy::boom_rule();
    policy.initialized = true;
    policy.buy_food_below = 0;
    for (int tick = 0; tick < 300; ++tick) {
        policy.update(sim);
        sim.step();
        if (sim.completed_kind(1, "university")) {
            std::cout << "The market buys wood for the required university\n";
            return 0;
        }
    }
    std::cerr << "Expected a university after buying the unreachable wood\n";
    return 1;
}

// Ice 35 and Ice (Soft) 127: villagers walk, ships do not, nothing is built.
// Ice, Navigable 26: villagers and ships both cross, and a dock is still refused.
// tools/import_scenarios.py writes these masks. This checks the engine honors them.
static int test_ice_import(const std::string& file) {
    struct Mask {
        uint8_t water, amph, block, nofarm;
        bool sail;
        bool build;
    };
    auto masks = [](const std::string& kind) -> Mask {
        if (kind == "ice" || kind == "ice_soft") return {0, 0, 1, 1, false, false};
        if (kind == "ice_navigable") return {0, 1, 1, 1, true, false};
        return {0, 0, 0, 0, false, true};
    };
    Simulation sim(1, 0.5, 64, 1, "none", 0, false, true, file);
    if (sim.villagers.order.size() < 2) {
        std::cerr << "ice: need two villagers\n";
        return 1;
    }
    const int walker_id = sim.villagers.order[0];
    const int passenger_id = sim.villagers.order[1];
    auto wipe = [](auto& table) {
        std::vector<int> ids = table.order;
        for (int id : ids) table.erase(id);
    };
    wipe(sim.world.buildings);
    wipe(sim.world.resources);
    wipe(sim.units);
    for (int id : sim.villagers.order) {
        Villager* v = sim.villagers.get(id);
        v->mode = VMode::Idle;
        v->path.clear();
        v->position = {2, 2};
    }
    const int n = sim.world.width * sim.world.height;
    auto paint = [&](int x, int y, Mask m) {
        int i = y * sim.world.width + x;
        sim.world.water[i] = m.water;
        sim.world.amphibious[i] = m.amph;
        sim.world.unbuildable[i] = m.block;
        sim.world.nofarm[i] = m.nofarm;
    };
    auto reset_ground = [&]() {
        sim.world.water.assign(n, 0);
        sim.world.amphibious.assign(n, 0);
        sim.world.unbuildable.assign(n, 0);
        sim.world.nofarm.assign(n, 0);
    };
    const Mask water_tile{1, 0, 0, 0, true, false};
    const int barrier = 30;
    const int row = 40;
    const int channel = 50;
    Building mill;
    mill.id = sim.next_entity_id++;
    mill.kind = "mill";
    mill.position = {0, 0};
    mill.width = mill.height = 2;
    mill.progress = 1;
    mill.owner = 1;
    mill.hp = 600;
    sim.world.buildings.set(mill.id, mill);

    auto fail = [](const std::string& kind, const std::string& why) {
        std::cerr << "ice " << kind << ": " << why << "\n";
        return 1;
    };
    for (const char* kind : {"grass", "ice", "ice_soft", "ice_navigable"}) {
        Mask ice = masks(kind);
        reset_ground();
        for (int y = 0; y < sim.world.height; ++y) paint(barrier, y, ice);
        for (int x = 22; x <= 38; ++x) paint(x, channel, water_tile);
        paint(barrier, channel, ice);
        for (int dy = 0; dy < 4; ++dy)
            for (int dx = 0; dx < 4; ++dx) paint(8 + dx, 8 + dy, ice);
        if (std::string(kind) == "grass") {
            for (int dy = 0; dy < 3; ++dy)
                for (int dx = 0; dx < 3; ++dx) paint(50 + dx, 8 + dy, water_tile);
        }
        sim.world.invalidate();
        const bool walked = sim.world.walkable({static_cast<double>(barrier), static_cast<double>(row)});
        const bool sailed = sim.world.sail_at(barrier, channel);
        if (!walked || sailed != ice.sail) {
            return fail(kind, walked ? "ship crossing does not match the ice kind" : "villagers cannot enter the ice");
        }

        Villager* walker = sim.villagers.get(walker_id);
        walker->mode = VMode::Idle;
        walker->path.clear();
        walker->position = {24, static_cast<double>(row)};
        if (!sim.villager_explore(walker_id, {36, static_cast<double>(row)})) return fail(kind, "villager refused to cross");
        sim.run_until(sim.time + 25, [](Simulation&) {});
        walker = sim.villagers.get(walker_id);
        if (!walker || walker->position.x < barrier + 1) return fail(kind, "villager did not cross the ice");

        Villager* passenger = sim.villagers.get(passenger_id);
        passenger->mode = VMode::Aboard;
        passenger->path.clear();
        int sid = sim.next_entity_id++;
        Unit boat;
        boat.id = sid;
        boat.kind = "transport_ship";
        boat.position = {24, static_cast<double>(channel)};
        boat.hp = boat.max_hp = 70;
        boat.owner = 1;
        boat.mode = "idle";
        boat.passengers.push_back(passenger_id);
        passenger->position = boat.position;
        sim.units.set(sid, boat);
        bool ordered = sim.order_unload_at(sid, {36, static_cast<double>(channel)});
        if (ordered != ice.sail) return fail(kind, ordered ? "ship crossed ice that should block it" : "ship could not cross navigable ice");
        if (ordered) {
            double far = 24;
            sim.run_until(sim.time + 20, [&](Simulation& live) {
                if (Unit* ship = live.units.get(sid)) far = std::max(far, ship->position.x);
            });
            if (far < barrier + 1) return fail(kind, "ship did not sail across navigable ice");
        }
        sim.units.erase(sid);
        passenger = sim.villagers.get(passenger_id);
        passenger->mode = VMode::Idle;
        passenger->position = {2, 2};

        walker = sim.villagers.get(walker_id);
        walker->mode = VMode::Idle;
        walker->path.clear();
        walker->position = {7, 9};
        auto stock = [&]() {
            sim.players[1].stock[(int)Resource::Food] = 1000;
            sim.players[1].stock[(int)Resource::Wood] = 1000;
            sim.players[1].stock[(int)Resource::Gold] = 1000;
            sim.players[1].stock[(int)Resource::Stone] = 1000;
        };
        auto placed = [&](const char* building, Point origin) {
            stock();
            std::vector<int> ids = sim.world.buildings.order;
            for (int id : ids)
                if (id != mill.id) sim.world.buildings.erase(id);
            sim.world.invalidate();
            walker = sim.villagers.get(walker_id);
            walker->mode = VMode::Idle;
            walker->path.clear();
            walker->position = {7, 9};
            return sim.construct(building, origin, {walker_id}, 1) >= 0;
        };
        bool house = placed("house", {8, 8});
        bool farm = placed("farm", {8, 8});
        bool town = placed("town_center", {8, 8});
        bool dock = placed("dock", {8, 8});
        if (house != ice.build || farm != ice.build || town != ice.build || dock) {
            std::ostringstream why;
            why << "placement house=" << house << " farm=" << farm << " town_center=" << town << " dock=" << dock;
            return fail(kind, why.str());
        }
        if (std::string(kind) == "grass" && !placed("dock", {50, 8})) return fail(kind, "dock refused ordinary water");
    }
    std::cout << "ice movement and construction follow the editor terrain\n";
    return 0;
}

static int water_tiles(const WorldMap& world) {
    int count = 0;
    for (uint8_t cell : world.water) count += cell ? 1 : 0;
    return count;
}

static int test_editor_map_keys(const std::string& mechanics_path) {
    auto accept = [](const char* key, bool expected) {
        if (named_map_key(key) == expected) return true;
        std::cerr << "named_map_key(" << key << ") expected " << (expected ? "accept" : "reject") << "\n";
        return false;
    };
    if (!accept("arabia#0", true) || !accept("arena#12", true) || !accept("graupel#0", true) ||
        !accept("graupel", true) || !accept("water_nomad", true))
        return 1;
    if (!accept("arabia", false) || !accept("Arabia#0", false) || !accept("arabia#", false) ||
        !accept("arabia#0a", false) || !accept("#0", false) || !accept("graupel#nope", false) ||
        !accept("not_a_map", false))
        return 1;

    const Json mechanics = load_json_file(mechanics_path);
    auto expect_unknown = [&](const std::string& key) {
        try {
            generate_named(key, 1, mechanics, 120);
        } catch (const std::runtime_error& ex) {
            if (std::string(ex.what()) == "unknown named map " + key) return true;
            std::cerr << "unexpected error for " << key << ": " << ex.what() << "\n";
            return false;
        }
        std::cerr << key << " was accepted as a named map\n";
        return false;
    };
    if (!expect_unknown("arabia") || !expect_unknown("Arabia#0") || !expect_unknown("arabia#0a")) return 1;

    const std::string cache_path = "/tmp/aoe2-editor-map-runner.json";
    struct CacheFile {
        std::string path;
        ~CacheFile() {
            if (!path.empty()) std::remove(path.c_str());
        }
    } cache{cache_path};
    {
        std::ofstream out(cache_path);
        out << R"({
  "1": {
    "arabia#0": {"water": "0000", "resources": [], "buildings": [[1000, "town_center", 0, 0, 1, 4, 4]], "starts": [[1, 0, 0]]},
    "arena#3": {"water": "1111", "resources": [[2, "wood", 0, 0]], "buildings": [], "starts": [[1, 1, 0]]},
    "arabia": {"water": "1010", "resources": [], "buildings": [], "starts": [[1, 1, 1]]}
  },
  "2": {
    "arabia#0": {"water": "1100", "resources": [[2, "wood", 0, 0], [3, "gold", 1, 0]],
                 "buildings": [[1000, "town_center", 0, 0, 1, 4, 4], [1001, "town_center", 0, 1, 2, 4, 4]],
                 "starts": [[1, 0, 0], [2, 1, 1]]}
  }
})";
        if (!out) {
            std::cerr << "could not write editor map fixture\n";
            return 1;
        }
    }
    if (setenv("AOE_REAL_MAP_CACHE", cache_path.c_str(), 1) != 0) return 1;

    const WorldMap one = generate_named("arabia#0", 1, mechanics, 120);
    if (one.width != 2 || water_tiles(one) != 0 || one.resources.order.size() != 0 || one.buildings.order.size() != 1 ||
        !one.buildings.get(1000) || one.buildings.get(1000)->kind != "town_center" || one.start1.x != 0 ||
        one.start1.y != 0 || one.has_start2) {
        std::cerr << "player 1 arabia#0 loaded the wrong layout\n";
        return 1;
    }
    const WorldMap two = generate_named("arabia#0", 2, mechanics, 120);
    if (two.width != 2 || water_tiles(two) != 2 || two.resources.order.size() != 2 || two.buildings.order.size() != 2 ||
        !two.has_start2 || two.start2.x != 1 || two.start2.y != 1) {
        std::cerr << "player 2 arabia#0 loaded the wrong layout\n";
        return 1;
    }
    const WorldMap arena = generate_named("arena#3", 1, mechanics, 120);
    if (arena.width != 2 || water_tiles(arena) != 4 || arena.resources.order.size() != 1 ||
        !arena.buildings.order.empty() || arena.start1.x != 1 || arena.start1.y != 0) {
        std::cerr << "arena#3 loaded a different editor sample\n";
        return 1;
    }

    auto expect_missing = [&](const std::string& key, int players) {
        try {
            generate_named(key, players, mechanics, 120);
        } catch (const std::runtime_error& ex) {
            std::string expect = "named map cache missing " + key;
            if (key == "arena#3" && players == 2)
                expect = "arena#3 has starts for player counts 1; requested 2";
            if (std::string(ex.what()) == expect) return true;
            std::cerr << "unexpected error for " << key << " players " << players << ": " << ex.what() << "\n";
            return false;
        }
        std::cerr << key << " players " << players << " substituted another layout\n";
        return false;
    };
    if (!expect_missing("arabia#1", 1) || !expect_missing("arena#3", 2) || !expect_missing("graupel#0", 1)) return 1;
    std::cout << "editor map keys load the exact cached sample in both player modes\n";
    return 0;
}

static int test_imported_town_centers(const std::string& mechanics_path) {
    constexpr int side = 16;
    const std::string land(side * side, '0');
    const std::string cache_path = "/tmp/aoe2-imported-town-centers.json";
    struct CacheFile {
        std::string path;
        bool restore = false;
        bool had = false;
        std::string saved;
        ~CacheFile() {
            if (!path.empty()) std::remove(path.c_str());
            if (!restore) return;
            if (had) setenv("AOE_REAL_MAP_CACHE", saved.c_str(), 1);
            else unsetenv("AOE_REAL_MAP_CACHE");
        }
    } cache;
    cache.path = cache_path;
    if (const char* old = std::getenv("AOE_REAL_MAP_CACHE")) {
        cache.had = true;
        cache.saved = old;
    }
    {
        std::ofstream out(cache_path);
        out << R"({"1":{"arabia#0":{"water":")" << land
            << R"(","resources":[],"buildings":[[1,"house",8,8,1,2,2],[1000,"town_center",2,2,1,4,4]],"starts":[[1,2,2]]}},"2":{"arabia#0":{"water":")"
            << land
            << R"(","resources":[],"buildings":[[1,"house",8,8,1,2,2],[2,"house",8,12,2,2,2],[1000,"town_center",2,2,1,4,4],[1001,"town_center",10,2,2,4,4]],"starts":[[1,2,2],[2,10,2]]},"nomad#0":{"water":")"
            << land
            << R"(","resources":[],"buildings":[],"starts":[[1,4,4],[2,12,4]]}}})";
        if (!out) {
            std::cerr << "could not write imported town center fixture\n";
            return 1;
        }
    }
    if (setenv("AOE_REAL_MAP_CACHE", cache_path.c_str(), 1) != 0) return 1;
    cache.restore = true;

    auto wood = [](const Simulation& sim, int pid) {
        return sim.players[pid].stock[static_cast<int>(Resource::Wood)];
    };
    auto stone = [](const Simulation& sim, int pid) {
        return sim.players[pid].stock[static_cast<int>(Resource::Stone)];
    };

    Simulation generated(7000, 0.5, 96, 2, "none", 0, false, false, mechanics_path);
    if (generated.players[1].tc_id != 1 || generated.players[2].tc_id != 2 || !generated.tc(1) ||
        generated.tc(1)->id != 1 || !generated.tc(2) || generated.tc(2)->id != 2) {
        std::cerr << "generated map should keep Town Center ids 1 and 2\n";
        return 1;
    }
    const double wood_with_tc = wood(generated, 1);
    const double stone_with_tc = stone(generated, 1);
    if (wood(generated, 2) != wood_with_tc || stone(generated, 2) != stone_with_tc) return 1;

    auto expect_tc = [&](Simulation& sim, int pid, int id, const char* label) {
        Building* selected = sim.world.buildings.get(sim.players[pid].tc_id);
        if (!selected || selected->id != id || selected->kind != "town_center" || selected->owner != pid ||
            !sim.tc(pid) || sim.tc(pid)->id != id || sim.time != 0 || !sim.players[pid].queue.empty() ||
            wood(sim, pid) != wood_with_tc || stone(sim, pid) != stone_with_tc) {
            std::cerr << label << " player " << pid << " selected " << sim.players[pid].tc_id << " wood "
                      << wood(sim, pid) << " stone " << stone(sim, pid) << "\n";
            return false;
        }
        return true;
    };

    Simulation two(7000, 0.5, 120, 2, "none", 0, false, false, mechanics_path, "arabia#0");
    const Building* decoy = two.world.buildings.get(1);
    const Building* other = two.world.buildings.get(2);
    if (!decoy || decoy->kind != "house" || !other || other->kind != "house" || !two.world.buildings.get(1000) ||
        !two.world.buildings.get(1001) || two.villagers.order.empty()) {
        std::cerr << "fixture did not load imported Town Centers\n";
        return 1;
    }
    if (!expect_tc(two, 1, 1000, "imported") || !expect_tc(two, 2, 1001, "imported")) return 1;

    Simulation one(7000, 0.5, 120, 1, "none", 0, false, false, mechanics_path, "arabia#0");
    if (!one.world.buildings.get(1) || one.world.buildings.get(1)->kind != "house" ||
        !expect_tc(one, 1, 1000, "one-player imported"))
        return 1;

    Simulation nomad(7000, 0.5, 120, 2, "none", 0, false, false, mechanics_path, "nomad#0");
    for (int pid = 1; pid <= 2; ++pid) {
        Building* selected = nomad.world.buildings.get(nomad.players[pid].tc_id);
        if (nomad.tc(pid) || (selected && selected->kind == "town_center") || nomad.time != 0 ||
            wood(nomad, pid) != wood_with_tc + 275 || stone(nomad, pid) != stone_with_tc + 100) {
            std::cerr << "nomad player " << pid << " wood " << wood(nomad, pid) << " stone " << stone(nomad, pid)
                      << "\n";
            return 1;
        }
    }
    std::cout << "imported Town Centers 1000 and 1001 are selected and skip the no-Town-Center bonus\n";
    return 0;
}

static int test_landing_resource_vector(const std::string& mechanics) {
    Simulation sim(7000, 0.5, 96, 1, "none", 0, true, false, mechanics);
    sim.world.resources = {};
    sim.world.buildings = {};
    std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
    auto add_pile = [&](const std::string& kind, int x, int y) {
        ResourceNode node;
        node.id = sim.next_entity_id++;
        node.kind = kind;
        node.position = {double(x), double(y)};
        node.amount = 100;
        sim.world.resources.set(node.id, node);
    };
    for (int i = 0; i < 5; ++i) add_pile("wood", 30 + i, 30);
    for (int i = 0; i < 3; ++i) add_pile("gold", 30 + i, 35);
    for (int i = 0; i < 2; ++i) add_pile("stone", 30 + i, 40);
    sim.world.invalidate();
    double vector[NCOORD];
    start_vector(vector);
    Policy policy;
    apply_search_vector(policy, vector);
    if (policy.landing_min_gold != 4 || policy.landing_min_stone != 4) return 1;
    vector[116] = 5;
    auto accepts = [&](int gold, int stone) {
        vector[119] = gold;
        vector[120] = stone;
        apply_search_vector(policy, vector);
        Policy copied;
        copy_micro(copied, policy);
        return copied.land_passes(sim, {20, 20});
    };
    if (!accepts(3, 2) || accepts(4, 2) || accepts(3, 3)) {
        std::cerr << "landing should pass only when both pile counts are sufficient\n";
        return 1;
    }
    std::cout << "landing accepted with 3 gold and 2 stone piles; raising either minimum rejects it\n";
    return 0;
}

static Simulation access_map(const std::string& mechanics, bool fog) {
    Simulation sim(1, 0.5, 64, 1, "none", 0, fog, false, mechanics);
    sim.world.resources = {};
    sim.world.buildings = {};
    std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
    sim.world.invalidate();
    for (int id : sim.villagers.order) {
        Villager* villager = sim.villagers.get(id);
        villager->mode = VMode::Idle;
        villager->target_id = -1;
        villager->resume_resource_id = -1;
        villager->path.clear();
        villager->position = {2, 2};
    }
    if (fog) std::fill(sim.players[1].fog.explored.begin(), sim.players[1].fog.explored.end(), 1);
    return sim;
}

static void add_node(Simulation& sim, int id, const char* kind, Point at) {
    ResourceNode node;
    node.id = id;
    node.kind = kind;
    node.position = at;
    node.amount = 100;
    node.passable = true;
    sim.world.resources.set(id, node);
}

static void add_dropoff(Simulation& sim, int id, const char* kind, Point at, int owner, bool complete) {
    Building building;
    building.id = id;
    building.kind = kind;
    building.position = at;
    building.width = building.height = 2;
    building.owner = owner;
    building.progress = complete ? 1 : 0;
    sim.world.buildings.set(id, building);
    sim.world.invalidate();
}

static void assign_wood(Simulation& sim, int villager_id, int node_id, Point at) {
    Villager* villager = sim.villagers.get(villager_id);
    villager->position = at;
    villager->mode = VMode::Gather;
    villager->target_id = node_id;
    villager->resume_resource_id = -1;
}

static int test_dropoff_access(const std::string& mechanics) {
    const auto& names = dropoff_access_feature_names();
    if (names.size() != 20 || std::string(names[5]) != "wood_workers" || std::string(names[9]) != "wood_dropoff_p90")
        return 1;
    constexpr int kWorkers = 5, kUnreachable = 6, kMean = 7, kMedian = 8, kP90 = 9;
    auto wood = [&](Simulation& sim) { return dropoff_access_features(sim, 1); };

    Simulation open = access_map(mechanics, true);
    const int width = open.world.width;
    const int tree = open.next_entity_id++;
    const int camp = open.next_entity_id++;
    const int worker = open.villagers.order.front();
    add_node(open, tree, "wood", {4, 4});
    add_dropoff(open, camp, "lumber_camp", {16, 9}, 1, true);
    assign_wood(open, worker, tree, {8, 10});
    for (int y = 0; y < open.world.height; ++y) open.world.water[y * width + 12] = 1;
    open.world.water[10 * width + 12] = 0;
    open.world.water[40 * width + 12] = 0;
    open.world.invalidate();

    const int shortcut = 10 * width + 12;
    Simulation hidden_land = open;
    hidden_land.players[1].fog.explored[shortcut] = 0;
    Simulation hidden_water = hidden_land;
    hidden_water.world.water[shortcut] = 1;
    hidden_water.world.invalidate();
    Simulation seen_water = open;
    seen_water.world.water[shortcut] = 1;
    seen_water.world.invalidate();
    Simulation full_land = open;
    full_land.fog_enabled = false;
    Simulation full_water = seen_water;
    full_water.fog_enabled = false;

    const auto seen_land = wood(open);
    const auto unseen_land = wood(hidden_land);
    const auto unseen_water = wood(hidden_water);
    const auto blocked = wood(seen_water);
    const auto true_land = wood(full_land);
    const auto true_water = wood(full_water);
    auto close = [](double a, double b) { return std::abs(a - b) < 1e-9; };
    if (seen_land[kWorkers] != 1 || seen_land[kUnreachable] != 0 || !(seen_land[kMean] > 0) ||
        !close(seen_land[kMean], seen_land[kMedian]) || !close(seen_land[kMean], seen_land[kP90])) {
        std::cerr << "drop-off access: explored shortcut should be one finite route\n";
        return 1;
    }
    if (!close(true_land[kMean], seen_land[kMean]) || !(true_land[kMean] < true_water[kMean]) ||
        !close(true_water[kMean], blocked[kMean])) {
        std::cerr << "drop-off access: full vision should use the true shortcut\n";
        return 1;
    }
    if (!close(unseen_land[kMean], unseen_water[kMean]) || !close(unseen_land[kMean], blocked[kMean]) ||
        !(seen_land[kMean] < unseen_land[kMean])) {
        std::cerr << "drop-off access: hidden land and hidden water changed the route\n";
        return 1;
    }

    Simulation sealed = open;
    sealed.world.water[shortcut] = 1;
    sealed.world.water[40 * width + 12] = 1;
    sealed.world.invalidate();
    const auto none = wood(sealed);
    if (none[kWorkers] != 1 || none[kUnreachable] != 1 || none[kMean] != 0 || none[kMedian] != 0 || none[kP90] != 0) {
        std::cerr << "drop-off access: a sealed route should stay out of the distance summaries\n";
        return 1;
    }

    Simulation clear = access_map(mechanics, false);
    const int near_id = clear.villagers.order[0];
    const int far_id = clear.villagers.order[1];
    const int clear_tree = clear.next_entity_id++;
    const int clear_camp = clear.next_entity_id++;
    add_node(clear, clear_tree, "wood", {4, 4});
    add_dropoff(clear, clear_camp, "lumber_camp", {30, 30}, 1, true);
    assign_wood(clear, near_id, clear_tree, {30, 26});
    Simulation near_only = clear;
    const double near = wood(near_only)[kMean];
    assign_wood(clear, near_id, clear_tree, {2, 2});
    clear.villagers.get(near_id)->mode = VMode::Idle;
    clear.villagers.get(near_id)->target_id = -1;
    assign_wood(clear, far_id, clear_tree, {30, 8});
    const double far = wood(clear)[kMean];
    assign_wood(clear, near_id, clear_tree, {30, 26});
    const auto both = wood(clear);
    if (!(near > 0) || !(far > near) || both[kWorkers] != 2 || both[kUnreachable] != 0 ||
        !close(both[kMean], 0.5 * (near + far)) || !close(both[kMedian], 0.5 * (near + far)) ||
        !close(both[kP90], far)) {
        std::cerr << "drop-off access: mean " << both[kMean] << " median " << both[kMedian] << " p90 " << both[kP90]
                  << " from " << near << " and " << far << "\n";
        return 1;
    }

    Simulation idle = clear;
    for (int id : idle.villagers.order) {
        Villager* villager = idle.villagers.get(id);
        villager->mode = VMode::Idle;
        villager->target_id = -1;
    }
    if (wood(idle)[kWorkers] != 0) return 1;

    Simulation mill = access_map(mechanics, false);
    const int mill_tree = mill.next_entity_id++;
    const int mill_id = mill.next_entity_id++;
    add_node(mill, mill_tree, "wood", {4, 4});
    add_dropoff(mill, mill_id, "mill", {16, 9}, 1, false);
    mill.world.buildings.get(mill_id)->progress = 1;
    assign_wood(mill, mill.villagers.order.front(), mill_tree, {8, 10});
    if (wood(mill)[kUnreachable] != 1) {
        std::cerr << "drop-off access: a mill is not a wood drop-off\n";
        return 1;
    }
    Simulation unfinished = mill;
    unfinished.world.buildings.get(mill_id)->kind = "lumber_camp";
    unfinished.world.buildings.get(mill_id)->progress = 0;
    unfinished.world.invalidate();
    if (wood(unfinished)[kUnreachable] != 1) return 1;
    Simulation enemy = unfinished;
    enemy.world.buildings.get(mill_id)->progress = 1;
    enemy.world.buildings.get(mill_id)->owner = 2;
    enemy.world.invalidate();
    if (wood(enemy)[kUnreachable] != 1) return 1;

    Simulation gold = open;
    const int ore = gold.next_entity_id++;
    add_node(gold, ore, "gold", {4, 6});
    Villager* miner = gold.villagers.get(gold.villagers.order[1]);
    miner->position = {8, 14};
    miner->mode = VMode::Gather;
    miner->target_id = ore;
    const auto mixed = wood(gold);
    if (mixed[kWorkers] != 1 || mixed[0] != 0 || mixed[10] != 1 || mixed[11] != 1) {
        std::cerr << "drop-off access: gold assignment leaked into wood\n";
        return 1;
    }
    std::cout << "drop-off access uses explored routes and keeps unreachable workers separate\n";
    return 0;
}

static WorldMap blank_layout(int size) {
    WorldMap layout;
    layout.width = size;
    layout.height = size;
    layout.water.assign(static_cast<size_t>(size * size), 0);
    return layout;
}

static void put_resource(WorldMap& layout, int id, const std::string& kind, int x, int y, double amount) {
    ResourceNode node;
    node.id = id;
    node.kind = kind;
    node.position = {static_cast<double>(x), static_cast<double>(y)};
    node.amount = amount;
    node.alive = amount > 0;
    node.passable = kind != "wood";
    layout.resources.set(id, node);
}

static void remember_resource(OMap<KnownNode>& known, int id, const std::string& kind, int x, int y, double amount,
                              bool visible) {
    KnownNode node;
    node.id = id;
    node.kind = kind;
    node.x = x;
    node.y = y;
    node.amount = amount;
    node.alive = amount > 0;
    node.visible = visible;
    known.set(id, node);
}

static FogMap reveal_tile(int size, int x, int y) {
    FogMap fog(size, size);
    fog.explored[static_cast<size_t>(y * size + x)] = 1;
    return fog;
}

static std::string static_signature(const WorldMap& layout) {
    std::vector<std::string> rows;
    for (int id : layout.resources.order) {
        const ResourceNode* node = layout.resources.get(id);
        if (!node || !map_static_kind(node->kind)) continue;
        rows.push_back(map_canonical_kind(node->kind) + "@" + std::to_string(tile_coord(node->position.x)) + "," +
                       std::to_string(tile_coord(node->position.y)));
    }
    std::sort(rows.begin(), rows.end());
    std::string out;
    for (const std::string& row : rows) out += row + ";";
    return out;
}

static int test_map_particles(const std::string& mechanics_path) {
    auto fail = [](const std::string& message) {
        std::cerr << "map particles: " << message << "\n";
        return 1;
    };
    constexpr int hidden_seed = 424242;
    constexpr int side = 8;

    WorldMap west = blank_layout(side);
    WorldMap east = blank_layout(side);
    put_resource(west, 1, "gold", 1, 1, 800);
    put_resource(east, 1, "gold", 1, 1, 800);
    put_resource(west, 2, "stone", 6, 6, 400);
    put_resource(east, 2, "stone", 6, 7, 400);
    put_resource(west, 3, "gold", 1, 2, 200);
    put_resource(east, 3, "gold", 1, 2, 200);
    WorldMap blocked = east;
    put_resource(blocked, 4, "stone", 2, 2, 350);
    WorldMap wooded = west;
    put_resource(wooded, 5, "wood", 3, 3, 100);
    WorldMap herded = west;
    put_resource(herded, 6, "sheep", 3, 3, 100);
    WorldMap missing = west;
    missing.resources.erase(1);

    FogMap origin = reveal_tile(side, 1, 1);
    origin.explored[static_cast<size_t>(2 * side + 2)] = 1;
    origin.explored[static_cast<size_t>(3 * side + 3)] = 1;
    OMap<KnownNode> known;
    remember_resource(known, 7, "gold", 1, 1, 800, true);
    remember_resource(known, 8, "sheep", 3, 3, 100, true);
    OMap<KnownNode> renamed;
    remember_resource(renamed, hidden_seed, "gold", 1, 1, 800, true);
    remember_resource(renamed, hidden_seed + 1, "sheep", 3, 3, 100, true);
    WorldMap wet_corner = west;
    wet_corner.water[static_cast<size_t>(7 * side + 7)] = 1;
    put_resource(wet_corner, 9, "stone", 7, 6, 100);
    const MapSight sight = map_sight_from(west, origin, known);
    if (!(sight == map_sight_from(wet_corner, origin, renamed)))
        return fail("sight changed with entity ids or unseen terrain");
    if (sight.terrain[static_cast<size_t>(7 * side + 7)] != -1 || sight.terrain[static_cast<size_t>(1 * side + 1)] != 0)
        return fail("unseen and explored terrain were confused");
    bool leaked = false;
    for (const SeenCluster& cluster : sight.clusters)
        if (cluster.x == 6 || cluster.x == 7) leaked = true;
    if (leaked || !map_sight_has(sight, 1, 1, "gold")) return fail("unseen deposit entered the sight");

    OMap<KnownNode> gathered;
    remember_resource(gathered, 11, "gold", 1, 1, 0, false);
    remember_resource(gathered, 12, "sheep", 3, 3, 100, true);
    const MapSight depleted = map_sight_from(west, origin, gathered);
    if (depleted == sight || !depleted.clusters[0].depleted) return fail("depletion was not recorded");

    if (!map_consistent(west, sight) || !map_consistent(east, sight) || !map_consistent(herded, sight))
        return fail("unseen stone or a sheep tile rejected a layout");
    if (map_consistent(blocked, sight) || map_consistent(wooded, sight) || map_consistent(missing, sight))
        return fail("an explored tile accepted the wrong deposit");
    if (!map_consistent(west, depleted) || map_consistent(missing, depleted))
        return fail("a gathered deposit was treated as an empty tile");
    MapSight sea = sight;
    sea.terrain[static_cast<size_t>(1 * side + 1)] = 1;
    if (map_consistent(west, sea)) return fail("explored water accepted land");

    MapParticlePrior bank;
    bank.size = side;
    bank.players = 1;
    bank.script = "none";
    bank.particles.push_back(MapParticle{101, west});
    bank.particles.push_back(MapParticle{202, east});
    bank.particles.push_back(MapParticle{303, blocked});
    if (bank.condition(sight) != 2) return fail("conditioning kept the wrong layouts");
    const std::string kept = static_signature(bank.particles[0].layout);
    if (bank.particles[0].generator_seed != 101 || kept.find("stone@6,6") == std::string::npos ||
        kept.find("gold@1,2") == std::string::npos)
        return fail("a survivor lost an unseen deposit");
    if (bank.particles[1].generator_seed != 202) return fail("survivor order changed");
    const MapBelief qmdp = map_belief(bank, sight);
    const MapBelief pomcp = map_belief(bank, sight);
    if (!(qmdp == pomcp) || qmdp.generator_seeds.size() != 2 || qmdp.generator_seeds[0] == hidden_seed ||
        qmdp.generator_seeds[1] == hidden_seed)
        return fail("solvers did not receive the same belief");
    int gold = 0, empty_stone = 0;
    for (const MapParticle& particle : bank.particles) {
        gold += map_static_at(particle.layout, 1, 1, "gold") != nullptr;
        empty_stone += map_static_at(particle.layout, 2, 2, "stone") != nullptr;
    }
    if (gold != 2 || empty_stone != 0) return fail("posterior on revealed tiles is not 0 or 1");

    const Json mechanics = load_json_file(mechanics_path);
    constexpr int generated = 64;
    WorldMap hidden = generate_map(hidden_seed, generated, 1, "none", 0, mechanics);
    const ResourceNode* revealed = nullptr;
    const ResourceNode* far = nullptr;
    for (int id : hidden.resources.order) {
        const ResourceNode* node = hidden.resources.get(id);
        if (!node || !map_static_kind(node->kind)) continue;
        if (!revealed || node->position.x < revealed->position.x) revealed = node;
        if (!far || node->position.x > far->position.x) far = node;
    }
    if (!revealed || !far || revealed->id == far->id) return fail("generated map had no separated deposits");
    const int revealed_x = tile_coord(revealed->position.x);
    const int revealed_y = tile_coord(revealed->position.y);
    const int far_id = far->id;
    const std::string revealed_kind = revealed->kind;
    FogMap explored = reveal_tile(generated, revealed_x, revealed_y);
    OMap<KnownNode> held_out;
    remember_resource(held_out, hidden_seed, revealed_kind, revealed_x, revealed_y, revealed->amount, true);
    const MapSight held_sight = map_sight_from(hidden, explored, held_out);
    if (!map_consistent(hidden, held_sight)) return fail("true layout disagrees with its own reveal");
    if (map_sight_has(held_sight, tile_coord(far->position.x), tile_coord(far->position.y), far->kind))
        return fail("the held-out sight contains an unseen deposit");
    WorldMap removed = hidden;
    removed.resources.erase(revealed->id);
    if (map_consistent(removed, held_sight)) return fail("dropping a revealed deposit stayed consistent");
    WorldMap shifted = hidden;
    ResourceNode* shifted_far = shifted.resources.get(far_id);
    const int shifted_y = tile_coord(shifted_far->position.y) + 1 < generated ? tile_coord(shifted_far->position.y) + 1
                                                                               : tile_coord(shifted_far->position.y) - 1;
    shifted_far->position.y = shifted_y;
    if (shifted_y == revealed_y && tile_coord(shifted_far->position.x) == revealed_x)
        return fail("the unseen deposit moved onto the revealed tile");
    if (!map_consistent(shifted, held_sight)) return fail("moving an unseen deposit changed consistency");

    MapParticlePrior prior;
    prior.size = generated;
    prior.players = 1;
    prior.script = "none";
    prior.sample(mechanics, 2, 11);
    if (prior.particles.size() != 2 || prior.particles[0].generator_seed != map_particle_seed(11, 0) ||
        prior.particles[1].generator_seed != map_particle_seed(11, 1) ||
        prior.particles[0].generator_seed == prior.particles[1].generator_seed ||
        prior.particles[0].generator_seed == hidden_seed || prior.particles[1].generator_seed == hidden_seed)
        return fail("particle seeds depend on the hidden scenario");
    if (static_signature(prior.particles[0].layout) == static_signature(prior.particles[1].layout))
        return fail("two generator particles were identical");
    for (const MapParticle& particle : prior.particles) {
        if (particle.layout.width != generated || particle.layout.option != "none" || particle.layout.has_start2)
            return fail("generator arguments were not applied");
        const Building* town = nullptr;
        for (int id : particle.layout.buildings.order) {
            const Building* building = particle.layout.buildings.get(id);
            if (building && building->owner == 1 && building->kind == "town_center") town = building;
        }
        if (!town) return fail("generated layout has no Town Center");
        for (int id : particle.layout.resources.order) {
            const ResourceNode* node = particle.layout.resources.get(id);
            if (node && town->covers(tile_coord(node->position.x), tile_coord(node->position.y)))
                return fail("a deposit overlaps the Town Center");
        }
    }
    MapParticlePrior repeat;
    repeat.size = generated;
    repeat.script = "none";
    repeat.sample(mechanics, 2, 11);
    if (static_signature(repeat.particles[0].layout) != static_signature(prior.particles[0].layout) ||
        static_signature(repeat.particles[1].layout) != static_signature(prior.particles[1].layout))
        return fail("the same sample seed redrew the layouts");
    prior.condition(held_sight);
    for (const MapParticle& particle : prior.particles) {
        if (!map_consistent(particle.layout, held_sight) ||
            !map_static_at(particle.layout, revealed_x, revealed_y, revealed_kind) ||
            particle.generator_seed == hidden_seed)
            return fail("a survivor contradicts the held-out reveal");
    }

    MapParticlePrior seats;
    seats.size = generated;
    seats.players = 2;
    seats.script = "none";
    seats.sample(mechanics, 1, 3);
    if (!seats.particles[0].layout.has_start2 || seats.particles[0].generator_seed == hidden_seed)
        return fail("two-player sampling ignored the player setup");
    MapParticlePrior lake;
    lake.size = generated;
    lake.players = 1;
    lake.script = "lake";
    lake.sample(mechanics, 1, 9);
    bool lake_water = false;
    for (std::uint8_t tile : lake.particles[0].layout.water) lake_water = lake_water || tile != 0;
    if (lake.particles[0].layout.option != "lake" || !lake_water || lake.particles[0].generator_seed == hidden_seed)
        return fail("lake sampling ignored the map script");

    MapSight open;
    open.width = generated;
    open.height = generated;
    open.terrain.assign(static_cast<std::size_t>(generated * generated), -1);
    MapParticlePrior open_prior;
    open_prior.size = generated;
    open_prior.script = "none";
    if (open_prior.refill(mechanics, open, 1, 11, 1) != 1 ||
        open_prior.particles[0].generator_seed != map_particle_seed(11, 0))
        return fail("an unseen map rejected a generator layout");
    MapSight water_sight = open;
    water_sight.terrain[0] = 1;
    MapParticlePrior dry;
    dry.size = generated;
    dry.script = "none";
    if (dry.refill(mechanics, water_sight, 1, 11, 1) != 0) return fail("dry generator accepted explored water");

    std::cout << "map particles keep unseen deposits and reject contradicted tiles\n";
    return 0;
}

static int scout_fail(const std::string& message) {
    std::cerr << message << "\n";
    return 1;
}

static std::string dump(const ScoutPlan& plan) {
    std::string out = scout_action_name(plan.action);
    out += plan.expanded ? " expanded" : " fresh";
    for (int i = 0; i < kScoutActionCount; ++i) {
        double mean = plan.visits[i] ? plan.total[i] / plan.visits[i] : 0;
        out += " ";
        out += scout_action_name(static_cast<ScoutAction>(i));
        out += " n=" + std::to_string(plan.visits[i]) + " m=" + std::to_string(mean);
    }
    return out;
}

static bool same_plan(const ScoutPlan& a, const ScoutPlan& b) {
    if (a.action != b.action || a.expanded != b.expanded) return false;
    for (int i = 0; i < kScoutActionCount; ++i)
        if (a.visits[i] != b.visits[i] || a.total[i] != b.total[i]) return false;
    return true;
}

static int visit_sum(const ScoutPlan& plan) {
    int sum = 0;
    for (int visits : plan.visits) sum += visits;
    return sum;
}

static double mean_of(const ScoutPlan& plan, ScoutAction action) {
    int i = static_cast<int>(action);
    if (plan.visits[i] <= 0) return -1.0e300;
    return plan.total[i] / plan.visits[i];
}

static std::vector<ScoutParticle> mixed_particles(int west, int east) {
    std::vector<ScoutParticle> particles;
    particles.reserve(static_cast<size_t>(west + east));
    for (int i = 0; i < west; ++i) particles.push_back(ScoutParticle{true});
    for (int i = 0; i < east; ++i) particles.push_back(ScoutParticle{false});
    return particles;
}

static bool particles_equal(const std::vector<ScoutParticle>& a, const std::vector<ScoutParticle>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].west != b[i].west) return false;
    return true;
}

static ScoutAction exact_action(const ScoutModel& model, int horizon) {
    const double belief = model.west_probability;
    auto value = [&](auto&& self, int intervals, double p) -> double {
        double west = model.both_routes_work ? 1.0 : p;
        double east = model.both_routes_work ? 1.0 : 1.0 - p;
        if (intervals <= 1) return std::max(west, east);
        double best = std::max(west, east);
        best = std::max(best, self(self, intervals - 1, p) - model.wait_cost);
        double scout = -model.scout_cost;
        for (int hint = 0; hint < 2; ++hint) {
            bool hint_west = hint == 0;
            double like_west = hint_west ? model.scout_accuracy : 1.0 - model.scout_accuracy;
            double like_east = hint_west ? 1.0 - model.scout_accuracy : model.scout_accuracy;
            double probability = p * like_west + (1.0 - p) * like_east;
            if (!(probability > 0)) continue;
            scout += probability * self(self, intervals - 1, p * like_west / probability);
        }
        return std::max(best, scout);
    };
    double west = model.both_routes_work ? 1.0 : belief;
    double east = model.both_routes_work ? 1.0 : 1.0 - belief;
    ScoutAction best = ScoutAction::West;
    double best_value = west;
    auto consider = [&](ScoutAction action, double action_value) {
        if (action_value > best_value) {
            best_value = action_value;
            best = action;
        }
    };
    consider(ScoutAction::East, east);
    if (horizon > 1) {
        consider(ScoutAction::Wait, value(value, horizon - 1, belief) - model.wait_cost);
        double scout = -model.scout_cost;
        for (int hint = 0; hint < 2; ++hint) {
            bool hint_west = hint == 0;
            double like_west = hint_west ? model.scout_accuracy : 1.0 - model.scout_accuracy;
            double like_east = hint_west ? 1.0 - model.scout_accuracy : model.scout_accuracy;
            double probability = belief * like_west + (1.0 - belief) * like_east;
            if (!(probability > 0)) continue;
            scout += probability * value(value, horizon - 1, belief * like_west / probability);
        }
        consider(ScoutAction::Scout, scout);
    }
    return best;
}

static int test_pomcp_scout() {
    {
        ScoutModel model;
        model.scout_accuracy = 1;
        ScoutPomcp pomcp(model);
        pomcp.set_particles({ScoutParticle{true}});
        std::mt19937_64 rng(1);
        pomcp.search(2, 1, rng);
        ScoutPlan rollout = pomcp.plan();
        if (!rollout.expanded || visit_sum(rollout) != 0)
            return scout_fail("first simulation should expand and roll out, got " + dump(rollout));
        pomcp.search(2, 4, rng);
        ScoutPlan opened = pomcp.plan();
        if (opened.visits[(int)ScoutAction::West] != 1 || opened.total[(int)ScoutAction::West] != 1.0)
            return scout_fail("west commitment " + dump(opened));
        if (opened.visits[(int)ScoutAction::East] != 1 || opened.total[(int)ScoutAction::East] != 0.0)
            return scout_fail("east commitment " + dump(opened));
        if (opened.visits[(int)ScoutAction::Wait] != 1 ||
            opened.total[(int)ScoutAction::Wait] != 1.0 - model.wait_cost)
            return scout_fail("wait " + dump(opened));
        if (opened.visits[(int)ScoutAction::Scout] != 1 ||
            opened.total[(int)ScoutAction::Scout] != 1.0 - model.scout_cost)
            return scout_fail("scout " + dump(opened));
        ScoutPlan hinted = pomcp.child_plan(ScoutAction::Scout, ScoutObs::HintWest);
        ScoutPlan other = pomcp.child_plan(ScoutAction::Scout, ScoutObs::HintEast);
        if (!hinted.expanded || hinted.visits[(int)ScoutAction::West] != 0 || other.expanded)
            return scout_fail("scout rollout child " + dump(hinted) + " / " + dump(other));
    }

    const int budget = 800;
    ScoutModel uncertain;
    uncertain.west_probability = 0.5;
    uncertain.scout_accuracy = 0.9;
    auto blind = [&](std::uint64_t seed) {
        ScoutPomcp pomcp(uncertain);
        pomcp.set_particles(mixed_particles(100, 100));
        std::mt19937_64 rng(seed);
        pomcp.search(2, budget, rng);
        return pomcp.plan();
    };
    // No hint has arrived, and the search is not given a hidden route.
    ScoutPlan uninformed = blind(7000);
    ScoutPlan uninformed_again = blind(7000);
    if (!same_plan(uninformed, uninformed_again))
        return scout_fail("same history diverged " + dump(uninformed) + " vs " + dump(uninformed_again));
    if (visit_sum(uninformed) != budget - 1)
        return scout_fail("blind budget " + std::to_string(visit_sum(uninformed)));
    if (uninformed.action != ScoutAction::Scout ||
        !(mean_of(uninformed, ScoutAction::Scout) > mean_of(uninformed, ScoutAction::West) + 0.1))
        return scout_fail("uncertain root " + dump(uninformed));

    // Each hidden route can emit the western hint. The planner receives that
    // hint and not the route, so both seeds make the same commitment.
    auto hint_of = [&](bool route, std::uint64_t seed) {
        std::mt19937_64 rng(seed);
        return step_scout(uncertain, ScoutParticle{route}, ScoutAction::Scout, rng).observation;
    };
    std::uint64_t west_seed = 0;
    std::uint64_t east_seed = 0;
    for (std::uint64_t seed = 1; seed < 400; ++seed) {
        if (west_seed == 0 && hint_of(true, seed) == ScoutObs::HintWest) west_seed = seed;
        if (east_seed == 0 && hint_of(false, seed) == ScoutObs::HintWest) east_seed = seed;
    }
    if (west_seed == 0 || east_seed == 0 || west_seed == east_seed)
        return scout_fail("the two routes never produced the same west hint");
    auto from_hint = [&](ScoutObs seen) {
        ScoutPomcp pomcp(uncertain);
        pomcp.set_particles(mixed_particles(100, 100));
        std::mt19937_64 filter(19);
        pomcp.observe(ScoutAction::Scout, seen, 100, filter);
        std::mt19937_64 rng(7000);
        pomcp.search(1, 200, rng);
        return pomcp.plan();
    };
    ScoutObs seen_west = hint_of(true, west_seed);
    ScoutObs seen_east = hint_of(false, east_seed);
    if (seen_west != ScoutObs::HintWest || seen_east != ScoutObs::HintWest)
        return scout_fail("shared hint was not the western region");
    ScoutPlan from_west_route = from_hint(seen_west);
    ScoutPlan from_east_route = from_hint(seen_east);
    if (!same_plan(from_west_route, from_east_route) || from_west_route.action != ScoutAction::West)
        return scout_fail("shared hint " + dump(from_west_route) + " vs " + dump(from_east_route));

    // Same simulation budget, with the true route supplied as the only particle.
    auto privileged = [&](bool route) {
        ScoutPomcp pomcp(uncertain);
        pomcp.set_particles(std::vector<ScoutParticle>(40, ScoutParticle{route}));
        std::mt19937_64 rng(7000);
        pomcp.search(2, budget, rng);
        return pomcp.plan();
    };
    ScoutPlan known_west = privileged(true);
    ScoutPlan known_east = privileged(false);
    if (visit_sum(known_west) != budget - 1 || visit_sum(known_east) != budget - 1)
        return scout_fail("privileged budget " + std::to_string(visit_sum(known_west)) + " " +
                    std::to_string(visit_sum(known_east)));
    if (known_west.action != ScoutAction::West || known_east.action != ScoutAction::East)
        return scout_fail("privileged " + dump(known_west) + " / " + dump(known_east));
    if (!(mean_of(known_west, ScoutAction::West) > mean_of(known_west, ScoutAction::Scout) + 0.02))
        return scout_fail("privileged value " + dump(known_west));

    auto after_hint = [&](ScoutObs hint) {
        ScoutModel perfect = uncertain;
        perfect.scout_accuracy = 1;
        ScoutPomcp pomcp(perfect);
        pomcp.set_particles(mixed_particles(40, 40));
        std::mt19937_64 filter(8);
        pomcp.observe(ScoutAction::Scout, hint, 60, filter);
        std::mt19937_64 rng(9);
        pomcp.search(1, 40, rng);
        return pomcp;
    };
    ScoutPomcp saw_west = after_hint(ScoutObs::HintWest);
    ScoutPomcp saw_east = after_hint(ScoutObs::HintEast);
    if (saw_west.plan().action != ScoutAction::West || saw_east.plan().action != ScoutAction::East)
        return scout_fail("hints " + dump(saw_west.plan()) + " / " + dump(saw_east.plan()));
    for (const auto& particle : saw_west.particles())
        if (!particle.west) return scout_fail("west hint kept an eastern particle");
    for (const auto& particle : saw_east.particles())
        if (particle.west) return scout_fail("east hint kept a western particle");
    ScoutPomcp same_hint_other_label = after_hint(ScoutObs::HintWest);
    if (!same_plan(saw_west.plan(), same_hint_other_label.plan()))
        return scout_fail("identical hint diverged " + dump(saw_west.plan()) + " vs " +
                    dump(same_hint_other_label.plan()));

    {
        ScoutModel model;
        model.scout_accuracy = 1;
        ScoutPomcp pomcp(model);
        pomcp.set_particles(mixed_particles(30, 30));
        std::mt19937_64 rng(12);
        pomcp.search(2, 400, rng);
        ScoutPlan west_branch = pomcp.child_plan(ScoutAction::Scout, ScoutObs::HintWest);
        ScoutPlan east_branch = pomcp.child_plan(ScoutAction::Scout, ScoutObs::HintEast);
        if (west_branch.visits[(int)ScoutAction::West] <= 0 || east_branch.visits[(int)ScoutAction::West] <= 0)
            return scout_fail("hint branches " + dump(west_branch) + " / " + dump(east_branch));
        if (west_branch.total[(int)ScoutAction::West] == east_branch.total[(int)ScoutAction::West] &&
            west_branch.visits[(int)ScoutAction::West] == east_branch.visits[(int)ScoutAction::West])
            return scout_fail("hint branches were not distinct");
        std::mt19937_64 filter(13);
        pomcp.observe(ScoutAction::Scout, ScoutObs::HintWest, 40, filter);
        if (!same_plan(pomcp.plan(), west_branch))
            return scout_fail("reused " + dump(pomcp.plan()) + " wanted " + dump(west_branch));
        for (const auto& particle : pomcp.particles())
            if (!particle.west) return scout_fail("reused west hint kept an eastern particle");
        ScoutPomcp discarded(model);
        discarded.set_particles(mixed_particles(30, 30));
        std::mt19937_64 again(12);
        discarded.search(2, 400, again);
        std::mt19937_64 filter_east(14);
        discarded.observe(ScoutAction::Scout, ScoutObs::HintEast, 40, filter_east);
        if (!same_plan(discarded.plan(), east_branch))
            return scout_fail("other branch " + dump(discarded.plan()) + " wanted " + dump(east_branch));
    }

    {
        ScoutModel model;
        model.west_probability = 0.5;
        model.scout_accuracy = 1;
        ScoutPomcp pomcp(model);
        std::vector<ScoutParticle> stuck(25, ScoutParticle{true});
        pomcp.set_particles(stuck);
        std::mt19937_64 rng(5);
        pomcp.observe(ScoutAction::Scout, ScoutObs::HintEast, 25, rng);
        if (pomcp.particles().size() != 25) return scout_fail("depleted set was not refilled");
        for (const auto& particle : pomcp.particles())
            if (particle.west) return scout_fail("depleted refill kept the impossible route");
        std::mt19937_64 search_rng(6);
        pomcp.search(1, 20, search_rng);
        if (pomcp.plan().action != ScoutAction::East) return scout_fail("depleted plan " + dump(pomcp.plan()));

        ScoutModel impossible;
        impossible.west_probability = 1;
        impossible.scout_accuracy = 1;
        ScoutPomcp empty(impossible);
        empty.set_particles(std::vector<ScoutParticle>(10, ScoutParticle{true}));
        std::mt19937_64 rng_empty(5);
        empty.observe(ScoutAction::Scout, ScoutObs::HintEast, 10, rng_empty);
        if (!empty.particles().empty() || empty.plan().expanded || empty.plan().action != ScoutAction::West)
            return scout_fail("impossible observation " + dump(empty.plan()) + " particles " +
                        std::to_string(empty.particles().size()));
    }

    {
        ScoutModel model;
        ScoutPomcp pomcp(model);
        auto original = mixed_particles(2, 1);
        pomcp.set_particles(original);
        std::mt19937_64 rng(1);
        pomcp.observe(ScoutAction::Wait, ScoutObs::None, static_cast<int>(original.size()), rng);
        if (!particles_equal(pomcp.particles(), original)) return scout_fail("wait changed the belief");
    }

    {
        ScoutModel model;
        model.west_probability = 1;
        ScoutPomcp first(model);
        ScoutPomcp second(model);
        std::mt19937_64 first_rng(3);
        std::mt19937_64 second_rng(3);
        first.sample_prior(16, first_rng);
        second.sample_prior(16, second_rng);
        if (first.particles().size() != 16 || !particles_equal(first.particles(), second.particles()))
            return scout_fail("prior draws diverged");
        for (const auto& particle : first.particles())
            if (!particle.west) return scout_fail("prior ignored a certain western route");
    }

    struct OracleCase {
        const char* name;
        ScoutModel model;
        int west;
        int east;
        int horizon;
    };
    ScoutModel useful;
    useful.west_probability = 0.5;
    useful.scout_accuracy = 0.9;
    ScoutModel both;
    both.both_routes_work = true;
    both.west_probability = 0.5;
    both.scout_accuracy = 0.9;
    ScoutModel immediate;
    immediate.west_probability = 0.8;
    immediate.scout_accuracy = 0.9;
    ScoutModel strong;
    strong.west_probability = 97.0 / 100.0;
    strong.scout_accuracy = 0.9;
    const OracleCase cases[] = {
        {"useful scouting", useful, 100, 100, 2},
        {"both routes", both, 10, 10, 2},
        {"commit now", immediate, 80, 20, 1},
        {"strong prior", strong, 97, 3, 2},
    };
    for (int i = 0; i < 4; ++i) {
        const OracleCase& item = cases[i];
        ScoutAction expected = exact_action(item.model, item.horizon);
        ScoutPomcp pomcp(item.model);
        pomcp.set_particles(mixed_particles(item.west, item.east));
        std::mt19937_64 rng(static_cast<std::uint64_t>(7100 + i));
        const int sims = 4000;
        pomcp.search(item.horizon, sims, rng);
        ScoutPlan plan = pomcp.plan();
        if (plan.action != expected || visit_sum(plan) != sims - 1)
            return scout_fail(std::string(item.name) + " expected " + scout_action_name(expected) + " got " + dump(plan));
        std::cout << item.name << " " << scout_action_name(plan.action) << "\n";
    }

    std::cout << "root-sampled pomcp scouts from the belief and commits after a hint\n";
    return 0;
}

// Near completion: the second macro step finishes a Wonder (+20) and reaches
// Imperial (+8 from Dark in the toy, +3 from Castle in the simulator). A sale
// on the first step is worth another sale on the second. score+23 prunes that
// first sale; an admissible ceiling keeps it, matching exhaustive search.
static int test_branch_bound(const std::string& mechanics) {
    struct Near {
        int t = 0;
        int sales = 0;
    };
    auto score = [](const Near& state) {
        double value = state.sales * 30.0;
        if (state.t >= 2) value += 28;
        return value;
    };
    auto step = [](Near state, int action) {
        state.t += 1;
        if (action == 1 && state.sales < 2) state.sales += 1;
        return state;
    };
    auto legal = [](Near&) { return std::vector<int>{0, 1}; };
    auto done = [](const Near& state) { return state.t >= 2; };
    auto infinite = [](const Near&) { return 1.0e300; };
    auto plus_23 = [&](const Near& state) { return score(state) + 23.0; };
    auto proven = [&](const Near& state) {
        if (state.t >= 2) return score(state);
        double value = (state.sales + (state.sales < 2 ? 1 : 0)) * 30.0;
        if (state.t + 1 >= 2) value += 28;
        return value;
    };
    const std::vector<int> actions{0, 1};
    int exhaustive = best_branch_and_bound(actions, Near{}, legal, step, done, score, infinite);
    int capped = best_branch_and_bound(actions, Near{}, legal, step, done, score, plus_23);
    int kept = best_branch_and_bound(actions, Near{}, legal, step, done, score, proven);
    if (exhaustive != 1 || capped != 0 || kept != 1) {
        std::cerr << "toy search exhaustive " << exhaustive << " +23 " << capped << " ceiling " << kept << "\n";
        return 1;
    }

    MacroEnv sale(1, 60, 1.0, true, mechanics);
    Player& seller = sale.sim.players[1];
    seller.stock[(int)Resource::Stone] = 5000;
    const Json& trade = sale.sim.mechanics["extensions"]["market_trade"];
    sale.sim.market_price["stone"] = trade["ceiling"].n;
    Building market;
    market.id = sale.sim.next_entity_id++;
    market.kind = "market";
    market.owner = 1;
    market.progress = 1;
    market.width = market.height = 4;
    sale.sim.world.buildings.set(market.id, market);
    double before = macro_score_state(sale);
    double ceiling = macro_score_ceiling(sale);
    if (!sale.sim.market_exchange(1, "stone", "sell", 10)) {
        std::cerr << "stone sale was refused\n";
        return 1;
    }
    sale.sim.players[1].wonder_done_at = 0;
    double after = macro_score_state(sale);
    if (!(after > before + 23.0) || ceiling + 1e-6 < after) {
        std::cerr << "wonder sale gain " << (after - before) << " ceiling " << ceiling << " score " << after << "\n";
        return 1;
    }

    MacroEnv env(2, 60, 1.0, true, mechanics);
    env.interval = 4;
    env.sim.fog_enabled = false;
    env.pol.initialized = true;
    env.pol.go_wonder = false;
    env.pol.wonder_started = true;
    // Short wood would pull the builder off the Wonder. Build orders stay illegal
    // because the stock is zero; this only keeps the villager on the foundation.
    env.pol.pull_builders_when_wood_short = 0;
    Player& player = env.sim.players[1];
    player.age = "castle";
    player.stock[(int)Resource::Food] = 0;
    player.stock[(int)Resource::Wood] = 0;
    player.stock[(int)Resource::Gold] = 50000;
    player.stock[(int)Resource::Stone] = 20000;
    player.techs.erase("imperial_age");
    player.queue.clear();
    player.queue.push_back({"imperial_age", 6.0});
    env.sim.market_price["stone"] = trade["ceiling"].n;

    Building yard;
    yard.id = env.sim.next_entity_id++;
    yard.kind = "market";
    yard.owner = 1;
    yard.progress = 1;
    yard.width = yard.height = 4;
    yard.position = {8, 8};
    env.sim.world.buildings.set(yard.id, yard);

    Building monastery;
    monastery.id = env.sim.next_entity_id++;
    monastery.kind = "monastery";
    monastery.owner = 1;
    monastery.progress = 1;
    monastery.width = monastery.height = 3;
    monastery.position = {16, 8};
    env.sim.world.buildings.set(monastery.id, monastery);

    ResourceNode relic;
    relic.id = env.sim.next_entity_id++;
    relic.kind = "relic";
    relic.mode = "garrisoned";
    relic.alive = true;
    relic.amount = 1;
    relic.target_id = monastery.id;
    relic.position = monastery.center();
    env.sim.world.resources.set(relic.id, relic);

    // One builder, four seconds per decision. Remaining build time is six
    // seconds, so the Wonder and Imperial research both finish on step two.
    Building wonder;
    wonder.id = env.sim.next_entity_id++;
    wonder.kind = "wonder";
    wonder.owner = 1;
    wonder.progress = 1.0 - 6.0 / 3500.0;
    wonder.width = wonder.height = 5;
    wonder.position = {24, 24};
    env.sim.world.buildings.set(wonder.id, wonder);
    Villager* builder = nullptr;
    for (int id : env.sim.villagers.order) {
        Villager* villager = env.sim.villagers.get(id);
        if (villager && villager->owner == 1) {
            builder = villager;
            break;
        }
    }
    if (!builder) return 1;
    builder->mode = VMode::Build;
    builder->target_id = wonder.id;
    builder->position = {24, 30};
    // Construction counts villagers recorded on the foundation, not every Build order.
    env.sim.world.buildings.get(wonder.id)->builders.add(builder->id);
    // Construction only counts villagers listed on the building.
    env.sim.world.buildings.get(wonder.id)->builders.add(builder->id);

    int sell = -1;
    const auto& names = macro_action_names();
    for (int i = 0; i < static_cast<int>(names.size()); ++i)
        if (names[i] == "market_sell_stone_1000") sell = i;
    if (sell < 0 || !env.pol.legal(env.sim, "market_sell_stone_1000")) {
        std::cerr << "market_sell_stone_1000 is not legal\n";
        return 1;
    }

    MacroEnv probe = env;
    probe.step(0);
    const Player& mid = probe.sim.players[1];
    if (mid.wonder_done_at >= 0 || mid.age != "castle") {
        std::cerr << "step 1 age " << mid.age << " wonder " << mid.wonder_done_at << "\n";
        return 1;
    }
    MacroEnv finish = probe;
    finish.step(sell);
    const Player& end = finish.sim.players[1];
    double gain = macro_score_state(finish) - macro_score_state(probe);
    if (end.wonder_done_at < 0 || end.age != "imperial" || !(gain > 23.0)) {
        std::cerr << "step 2 age " << end.age << " wonder " << end.wonder_done_at << " gain " << gain << "\n";
        return 1;
    }

    int exact = plan_online_action("forward_search", env);
    int bounded = plan_online_action("branch_and_bound", env);
    if (exact != sell || bounded != exact) {
        std::cerr << "planner exact " << exact << " bounded " << bounded << " sell " << sell << "\n";
        return 1;
    }
    std::cout << "branch-and-bound keeps the wonder sale that +23 would prune\n";
    return 0;
}

// Hand-enumerated depth-two problem. Sequences from the fixed list {0, 1}:
// (0,0)=1, (0,1)=5, (1,0)=4, (1,1)=3. Open-loop therefore starts with 0.
// Continuing every candidate with the prior action 0 prefers (1,0). A search
// that reads the state after action 1 and adds action 2 there scores 100 and
// also starts with 1. Neither of those menus is available to open-loop.
static int test_open_loop_sequences() {
    struct Toy {
        int steps = 0;
        int first = -1;
        int second = -1;
    };
    const std::vector<int> actions{0, 1};
    auto score = [](const Toy& state) {
        if (state.first == 0 && state.second == 0) return 1.0;
        if (state.first == 0 && state.second == 1) return 5.0;
        if (state.first == 1 && state.second == 0) return 4.0;
        if (state.first == 1 && state.second == 1) return 3.0;
        return -1.0;
    };
    int leaves = 0;
    int open = best_open_loop_first(
        actions, 2, Toy{},
        [](const Toy& state, int action) {
            Toy next = state;
            if (next.steps == 0) next.first = action;
            else next.second = action;
            next.steps += 1;
            return next;
        },
        [](const Toy&) { return false; },
        [&](const Toy& state) {
            ++leaves;
            return score(state);
        });
    if (open != 0 || leaves != 4) return 1;

    int prior_first = actions.front();
    double prior_best = -1.0e300;
    for (int action : actions) {
        Toy rolled;
        rolled.first = action;
        rolled.second = 0;
        double value = score(rolled);
        if (value > prior_best) {
            prior_best = value;
            prior_first = action;
        }
    }
    if (prior_first != 1) return 1;

    int closed_first = actions.front();
    double closed_best = -1.0e300;
    for (int first : actions) {
        std::vector<int> future = actions;
        if (first == 1) future.push_back(2);
        for (int second : future) {
            double value = second == 2 ? 100.0 : score(Toy{2, first, second});
            if (value > closed_best) {
                closed_best = value;
                closed_first = first;
            }
        }
    }
    if (closed_first != 1) return 1;

    int continued = 0;
    int stopped = best_open_loop_first(
        actions, 2, Toy{},
        [&](const Toy& state, int action) {
            if (state.first == 0) ++continued;
            Toy next = state;
            if (next.steps == 0) next.first = action;
            else next.second = action;
            next.steps += 1;
            return next;
        },
        [](const Toy& state) { return state.first == 0; },
        [](const Toy& state) { return state.first == 0 ? 7.0 : (state.second == 0 ? 4.0 : 3.0); });
    if (stopped != 0 || continued != 0) return 1;
    std::cout << "open-loop search scores fixed sequences and ignores later action sets\n";
    return 0;
}

static int test_monk_known_relics(const std::string& mechanics) {
    auto prepare = [&](bool fog) {
        Simulation sim(1, 0.5, 64, 1, "none", 0, fog, false, mechanics);
        sim.world.resources = {};
        sim.players[1].known = {};
        sim.units = {};
        std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
        sim.world.unbuildable.clear();
        sim.world.invalidate();
        for (double& stock : sim.players[1].stock) stock = 0;
        sim.players[1].age = "castle";
        if (!sim.players[1].fog.explored.empty()) {
            std::fill(sim.players[1].fog.explored.begin(), sim.players[1].fog.explored.end(), 1);
            std::fill(sim.players[1].fog.visible.begin(), sim.players[1].fog.visible.end(), 0);
        }
        Building monastery;
        monastery.id = sim.next_entity_id++;
        monastery.kind = "monastery";
        monastery.position = {8, 12};
        monastery.width = monastery.height = 3;
        sim.world.buildings.set(monastery.id, monastery);
        return sim;
    };
    auto add_relic = [](Simulation& sim, double x, double y) {
        ResourceNode relic;
        relic.id = sim.next_entity_id++;
        relic.kind = "relic";
        relic.position = {x, y};
        relic.amount = 1;
        relic.alive = true;
        relic.mode = "idle";
        sim.world.resources.set(relic.id, relic);
        return relic;
    };
    auto remember = [](Simulation& sim, const ResourceNode& relic) {
        sim.players[1].known.set(relic.id, {relic.id, relic.kind, relic.position.x, relic.position.y, relic.amount, true});
    };
    auto hide = [](Simulation& sim, const ResourceNode& relic) {
        FogMap& fog = sim.players[1].fog;
        if (fog.explored.empty()) return;
        const int x = static_cast<int>(relic.position.x);
        const int y = static_cast<int>(relic.position.y);
        if (x < 0 || y < 0 || x >= fog.width || y >= fog.height) return;
        fog.explored[static_cast<size_t>(y * fog.width + x)] = 0;
    };
    auto add_monk = [](Simulation& sim) {
        Unit monk;
        monk.id = sim.next_entity_id++;
        monk.kind = "monk";
        monk.owner = 1;
        monk.hp = monk.max_hp = 30;
        monk.position = {14, 14};
        monk.mode = "idle";
        sim.units.set(monk.id, monk);
        return monk.id;
    };
    auto decide = [](Simulation& sim) {
        Policy policy = Policy::boom_rule();
        policy.initialized = true;
        policy.update(sim);
    };

    Simulation base = prepare(true);
    ResourceNode near = add_relic(base, 18, 14);
    ResourceNode far = add_relic(base, 48, 14);
    hide(base, near);
    remember(base, far);
    const int monk_id = add_monk(base);

    Simulation hidden = base;
    decide(hidden);
    const Unit* sent = hidden.units.get(monk_id);
    const ResourceNode* hidden_relic = hidden.world.resources.get(near.id);
    if (!sent || sent->mode != "fetch" || sent->target != far.id || !hidden_relic || hidden_relic->mode != "idle") {
        std::cerr << "monk followed a relic the player has not seen\n";
        return 1;
    }

    Simulation without = base;
    without.world.resources.erase(near.id);
    decide(without);
    const Unit* same = without.units.get(monk_id);
    if (!same || same->mode != "fetch" || same->target != far.id) {
        std::cerr << "removing the hidden relic changed the monk's target\n";
        return 1;
    }

    Simulation chasing = base;
    chasing.world.resources.get(near.id)->mode = "claimed";
    chasing.world.resources.get(near.id)->target_id = monk_id;
    Unit* walker = chasing.units.get(monk_id);
    walker->mode = "fetch";
    walker->target = near.id;
    decide(chasing);
    walker = chasing.units.get(monk_id);
    const ResourceNode* released = chasing.world.resources.get(near.id);
    if (!walker || walker->mode != "fetch" || walker->target != far.id || !released || released->mode != "idle" ||
        released->target_id != -1) {
        std::cerr << "a monk already walking to a hidden relic did not switch to the known one\n";
        return 1;
    }

    Simulation seen = base;
    remember(seen, near);
    FogMap& seen_fog = seen.players[1].fog;
    seen_fog.explored[static_cast<size_t>(14 * seen_fog.width + 18)] = 1;
    decide(seen);
    const Unit* closer = seen.units.get(monk_id);
    if (!closer || closer->mode != "fetch" || closer->target != near.id) {
        std::cerr << "a seen relic should be preferred when it is closer\n";
        return 1;
    }

    Simulation open = prepare(false);
    ResourceNode open_near = add_relic(open, 18, 14);
    add_relic(open, 48, 14);
    const int open_monk = add_monk(open);
    decide(open);
    const Unit* nearest = open.units.get(open_monk);
    if (!nearest || nearest->mode != "fetch" || nearest->target != open_near.id) {
        std::cerr << "full vision should still take the nearest relic\n";
        return 1;
    }

    Simulation unseen = prepare(true);
    ResourceNode only = add_relic(unseen, 18, 14);
    hide(unseen, only);
    unseen.players[1].stock[static_cast<int>(Resource::Gold)] = unseen.mechanics["monk"]["cost"].num("gold");
    const double gold = unseen.players[1].stock[static_cast<int>(Resource::Gold)];
    decide(unseen);
    bool queued_monk = false;
    for (const auto& item : unseen.players[1].side_queue)
        if (item.kind == "monk") queued_monk = true;
    bool monk_unit = false;
    for (int id : unseen.units.order) {
        const Unit* unit = unseen.units.get(id);
        if (unit && unit->kind == "monk") monk_unit = true;
    }
    if (queued_monk || monk_unit || unseen.players[1].stock[static_cast<int>(Resource::Gold)] != gold ||
        unseen.world.resources.get(only.id)->mode != "idle") {
        std::cerr << "an unseen relic caused a monk to be trained or claimed\n";
        return 1;
    }
    std::cout << "monks take known relics and leave hidden ones\n";
    return 0;
}

static int test_monk_rites(const std::string& mechanics) {
    auto make = [&](const std::string& civ) {
        Simulation sim(3, 0.5, 64, 2, "none", 0, false, false, mechanics);
        sim.world.resources = {};
        sim.units = {};
        sim.players[1].age = "castle";
        sim.players[1].civ = civ;
        sim.players[2].age = "castle";
        sim.players[1].stock[2] = 1000;
        Building monastery;
        monastery.id = sim.next_entity_id++;
        monastery.kind = "monastery";
        monastery.owner = 1;
        monastery.position = {8, 8};
        monastery.width = monastery.height = 3;
        monastery.progress = 1;
        monastery.hp = 2100;
        sim.world.buildings.set(monastery.id, monastery);
        sim.world.invalidate();
        return sim;
    };
    auto add_monk = [](Simulation& sim, int owner, Point at) {
        Unit monk;
        monk.id = sim.next_entity_id++;
        monk.kind = "monk";
        monk.owner = owner;
        monk.position = at;
        monk.hp = monk.max_hp = 30;
        monk.mode = "idle";
        monk.faith = 1;
        sim.units.set(monk.id, monk);
        return monk.id;
    };

    Simulation heal = make("generic");
    add_monk(heal, 1, {20, 20});
    Villager* hurt = heal.villagers.get(heal.villagers.order.front());
    if (!hurt) return 1;
    hurt->position = {21, 20};
    hurt->hp = 10;
    hurt->max_hp = 25;
    for (int i = 0; i < 8; ++i) heal.step();
    hurt = heal.villagers.get(hurt->id);
    if (!hurt || hurt->hp < 14.9) {
        std::cerr << "one monk did not heal at 2.5 HP per second\n";
        return 1;
    }

    Simulation convert = make("generic");
    add_monk(convert, 1, {20, 20});
    Unit victim;
    victim.id = convert.next_entity_id++;
    victim.kind = "knight";
    victim.owner = 2;
    victim.position = {24, 20};
    victim.hp = victim.max_hp = 100;
    victim.mode = "idle";
    const int victim_id = victim.id;
    convert.units.set(victim_id, victim);
    for (int i = 0; i < 30; ++i) convert.step();
    const Unit* taken = convert.units.get(victim_id);
    if (!taken || taken->owner != 1) {
        std::cerr << "a monk did not convert a knight within the maximum conversion time\n";
        return 1;
    }

    Simulation clergy = make("generic");
    add_monk(clergy, 1, {20, 20});
    const int enemy_monk = add_monk(clergy, 2, {23, 20});
    for (int i = 0; i < 30; ++i) clergy.step();
    const Unit* still = clergy.units.get(enemy_monk);
    if (!still || still->owner != 2) {
        std::cerr << "a monk converted another monk without Atonement\n";
        return 1;
    }

    Simulation faith = make("generic");
    if (!faith.queue_research("sanctity", 1)) {
        std::cerr << "Sanctity could not be researched at a Castle Age monastery\n";
        return 1;
    }
    const int blessed = add_monk(faith, 1, {20, 20});
    for (int i = 0; i < 130 && faith.players[1].techs.count("sanctity") == 0; ++i) faith.step();
    const Unit* monk = faith.units.get(blessed);
    if (faith.players[1].techs.count("sanctity") == 0 || !monk || monk->max_hp != 45 || monk->hp != 45) {
        std::cerr << "Sanctity did not raise monk hit points from 30 to 45\n";
        return 1;
    }

    Simulation aztec = make("aztecs");
    const int aztec_monk = add_monk(aztec, 1, {20, 20});
    if (!aztec.queue_research("sanctity", 1)) {
        std::cerr << "Aztec Sanctity could not be researched\n";
        return 1;
    }
    for (int i = 0; i < 130 && aztec.players[1].techs.count("sanctity") == 0; ++i) aztec.step();
    const Unit* risen = aztec.units.get(aztec_monk);
    if (!risen || risen->max_hp != 50 || risen->hp != 50) {
        std::cerr << "Aztec Sanctity did not raise monk hit points to 50\n";
        return 1;
    }

    std::cout << "monks convert, heal, and gain Sanctity hit points\n";
    return 0;
}

static int test_fishing_ship_known_fish(const std::string& mechanics) {
    auto blank = [&](bool fog) {
        Simulation sim(1, 0.5, 64, 1, "none", 0, fog, false, mechanics);
        sim.world.resources = {};
        sim.players[1].known = {};
        sim.units = {};
        return sim;
    };
    auto add_fish = [](Simulation& sim, int id, const char* kind, double x, double y) {
        ResourceNode fish;
        fish.id = id;
        fish.kind = kind;
        fish.position = {x, y};
        fish.amount = 200;
        fish.alive = true;
        sim.world.resources.set(id, fish);
        return fish;
    };
    auto remember = [](Simulation& sim, const ResourceNode& fish) {
        sim.players[1].known.set(fish.id, {fish.id, fish.kind, fish.position.x, fish.position.y, fish.amount, true});
    };
    auto add_ship = [](Simulation& sim) {
        Unit ship;
        ship.id = 50;
        ship.kind = "fishing_ship";
        ship.owner = 1;
        ship.hp = 60;
        ship.position = {10, 10};
        ship.mode = "idle";
        sim.units.set(ship.id, ship);
    };
    auto idle_workers = [](Simulation& sim) {
        for (int id : sim.villagers.order) {
            Villager* worker = sim.villagers.get(id);
            if (!worker) continue;
            worker->mode = VMode::Idle;
            worker->target_id = -1;
            worker->resume_resource_id = -1;
            worker->path.clear();
        }
    };

    Simulation hidden = blank(true);
    for (int x = 0; x < hidden.world.width; ++x) hidden.world.water[10 * hidden.world.width + x] = 1;
    hidden.world.invalidate();
    ResourceNode near = add_fish(hidden, 101, "deep_fish", 12, 10);
    ResourceNode far = add_fish(hidden, 202, "fish", 40, 10);
    remember(hidden, far);
    add_ship(hidden);
    if (!hidden.task_fishing_ship(50) || hidden.units.get(50)->target != far.id) {
        std::cerr << "fishing ship followed a hidden shoal\n";
        return 1;
    }

    Simulation without_near = hidden;
    without_near.world.resources.erase(near.id);
    without_near.units.get(50)->target = -1;
    without_near.units.get(50)->mode = "idle";
    if (!without_near.task_fishing_ship(50) || without_near.units.get(50)->target != far.id) {
        std::cerr << "removing the hidden shoal changed the fishing target\n";
        return 1;
    }

    Simulation chasing = hidden;
    idle_workers(chasing);
    chasing.units.get(50)->target = near.id;
    chasing.units.get(50)->mode = "fish";
    Point before = chasing.units.get(50)->position;
    chasing.step();
    Unit* chased = chasing.units.get(50);
    if (!chased || chased->target != far.id || chased->position.x <= before.x) {
        std::cerr << "a ship already aimed at a hidden shoal did not switch to the known one\n";
        return 1;
    }

    remember(hidden, near);
    hidden.units.get(50)->target = -1;
    hidden.units.get(50)->mode = "idle";
    if (!hidden.task_fishing_ship(50) || hidden.units.get(50)->target != near.id) {
        std::cerr << "a seen shoal should be preferred when it is closer\n";
        return 1;
    }

    Simulation open = blank(false);
    add_fish(open, 101, "deep_fish", 12, 10);
    add_fish(open, 202, "fish", 40, 10);
    add_ship(open);
    if (!open.task_fishing_ship(50) || open.units.get(50)->target != 101) {
        std::cerr << "full vision should still take the nearest shoal\n";
        return 1;
    }

    Simulation unseen = blank(true);
    add_fish(unseen, 101, "deep_fish", 12, 10);
    add_ship(unseen);
    if (unseen.task_fishing_ship(50)) {
        std::cerr << "fishing ship accepted a shoal the player has not seen\n";
        return 1;
    }
    Unit* idle = unseen.units.get(50);
    if (!idle || idle->mode != "idle" || idle->target != -1) {
        std::cerr << "no known fish should leave the ship idle\n";
        return 1;
    }
    idle_workers(unseen);
    Point stayed = idle->position;
    unseen.step();
    idle = unseen.units.get(50);
    if (!idle || idle->mode != "idle" || idle->position.x != stayed.x || idle->position.y != stayed.y) {
        std::cerr << "fishing ship moved toward a hidden shoal\n";
        return 1;
    }
    std::cout << "fishing ships take known fish and leave hidden shoals\n";
    return 0;
}

static bool same_points(const std::vector<Point>& a, const std::vector<Point>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].x != b[i].x || a[i].y != b[i].y) return false;
    return true;
}

static Unit* opening_scout(Simulation& sim) {
    for (int id : sim.units.order) {
        Unit* unit = sim.units.get(id);
        if (unit && unit->kind == "scout" && unit->owner == 1) return unit;
    }
    return nullptr;
}

// Flat land, Town Center at (40, 40). The Python sweep's first point is (2, 44).
static Simulation opening_scout_map(const std::string& mechanics, bool hide_first_sweep, bool hidden_water) {
    Simulation sim(7000, 0.5, 96, 1, "none", 0, true, false, mechanics);
    sim.world.resources = {};
    sim.world.buildings = {};
    sim.units = {};
    sim.players[1].known = {};
    std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
    const int sweep_tile = 44 * sim.world.width + 2;
    if (hidden_water) sim.world.water[sweep_tile] = 1;
    sim.world.invalidate();

    Building town;
    town.id = sim.next_entity_id++;
    town.kind = "town_center";
    town.owner = 1;
    town.position = {40, 40};
    town.width = town.height = 4;
    town.progress = 1;
    sim.world.buildings.set(town.id, town);
    sim.players[1].tc_id = town.id;

    FogMap& fog = sim.players[1].fog;
    std::fill(fog.explored.begin(), fog.explored.end(), 1);
    std::fill(fog.visible.begin(), fog.visible.end(), 0);
    if (hide_first_sweep && !fog.explored.empty()) fog.explored[44 * fog.width + 2] = 0;

    for (int id : sim.villagers.order) {
        Villager* villager = sim.villagers.get(id);
        if (!villager) continue;
        villager->position = {90, 90};
        villager->path.clear();
        villager->mode = VMode::Idle;
        villager->target_id = -1;
    }

    Unit scout;
    scout.id = sim.next_entity_id++;
    scout.kind = "scout";
    scout.owner = 1;
    scout.hp = 45;
    scout.position = {20, 41};
    scout.mode = "idle";
    sim.units.set(scout.id, scout);
    return sim;
}

struct ScoutStart {
    std::vector<Point> route;
    Point position{};
    std::string mode;
    std::string phase;
};

static ScoutStart begin_opening(Simulation& sim, const std::string& mode) {
    Policy policy = Policy::prior_rule();
    policy.scout_mode = mode;
    policy.scout_duration = 150;
    policy.update(sim);
    ScoutStart start;
    start.phase = policy.scout_phase;
    if (Unit* scout = opening_scout(sim)) {
        start.route = scout->waypoints;
        start.position = scout->position;
        start.mode = scout->mode;
    }
    return start;
}

static int test_opening_scout_sweep(const std::string& mechanics) {
    auto fail = [](const char* msg) {
        std::cerr << msg << "\n";
        return 1;
    };
    double coded[NCOORD];
    start_vector(coded);
    Policy checkpoint = Policy::prior_rule();
    const char* names[] = {"spiral", "sweep", "stay"};
    for (int code = 0; code < 3; ++code) {
        coded[95] = code;
        apply_search_vector(checkpoint, coded);
        if (checkpoint.scout_mode != names[code]) return fail("scout_mode checkpoint code changed");
    }

    Simulation clear = opening_scout_map(mechanics, false, false);
    if (clear.players[1].fog.explored.empty()) return fail("fog missing");
    Simulation spiral_sim = clear;
    Simulation sweep_sim = clear;
    Simulation stay_sim = clear;
    ScoutStart spiral = begin_opening(spiral_sim, "spiral");
    ScoutStart sweep = begin_opening(sweep_sim, "sweep");
    ScoutStart stay = begin_opening(stay_sim, "stay");
    if (spiral.route.empty() || sweep.route.empty()) return fail("spiral or sweep issued no opening route");
    if (same_points(spiral.route, sweep.route)) return fail("spiral and sweep share a route");
    if (sweep.route.front().x != 2 || sweep.route.front().y != 44) return fail("sweep did not start at (2, 44)");
    if (sweep.mode != "explore" || spiral.mode != "explore") return fail("opening explore was not ordered");
    if (!stay.route.empty() || stay.mode != "idle" || stay.phase != "second")
        return fail("stay should skip the opening route");

    Simulation hidden_land = opening_scout_map(mechanics, true, false);
    Simulation hidden_water = opening_scout_map(mechanics, true, true);
    const int sweep_tile = 44 * hidden_land.world.width + 2;
    if (hidden_land.world.water[sweep_tile] != 0 || hidden_water.world.water[sweep_tile] == 0)
        return fail("hidden terrain fixture was not applied");
    if (hidden_land.players[1].fog.explored != hidden_water.players[1].fog.explored)
        return fail("fog observations differ");
    ScoutStart land_route = begin_opening(hidden_land, "sweep");
    ScoutStart water_route = begin_opening(hidden_water, "sweep");
    if (!same_points(sweep.route, land_route.route) || !same_points(sweep.route, water_route.route))
        return fail("sweep route used hidden terrain");

    auto run = [](Simulation& sim) {
        for (int i = 0; i < 40; ++i) sim.step();
        Unit* scout = opening_scout(sim);
        return scout ? scout->position : Point{-1, -1};
    };
    Point spiral_at = run(spiral_sim);
    Point sweep_at = run(sweep_sim);
    Point stay_at = run(stay_sim);
    auto apart = [](Point a, Point b) {
        double dx = a.x - b.x, dy = a.y - b.y;
        return dx * dx + dy * dy > 0.25;
    };
    if (!apart(spiral_at, spiral.position) || !apart(sweep_at, sweep.position))
        return fail("opening scout did not move");
    if (!apart(spiral_at, sweep_at)) return fail("spiral and sweep moved the same way");
    if (stay_at.x != stay.position.x || stay_at.y != stay.position.y) return fail("stay scout left its start");

    std::cout << "opening sweep first " << sweep.route.front().x << " " << sweep.route.front().y << " from "
              << sweep.position.x << " " << sweep.position.y << " spiral first " << spiral.route.front().x << " "
              << spiral.route.front().y << " stay " << stay.mode << " at " << stay.position.x << " " << stay.position.y
              << " after " << spiral_at.x << " " << spiral_at.y << " and " << sweep_at.x << " " << sweep_at.y << "\n";
    return 0;
}

// Issue #40 on one constructed decision. The hand-written leaf is
// macro_score_state. Checklist continuation is prior_index. Uniform legal
// continuation is the exact mean over the successor's legal actions; the
// engine has no uniform rollout. UCT is the existing Mcts backup, which is
// the MacroEnv return, not the hand-written score. Shallow expectimax, PUCT,
// a frozen actor, a fitted leaf, a learned critic, and editor-map games are
// not run. The 119-coordinate prior is not modified.
static int test_search_value_cells(const std::string& mechanics) {
    MacroEnv env(3, 1800, 1.0, true, mechanics);
    env.interval = 1;
    env.sim.fog_enabled = false;
    env.pol.initialized = true;
    env.pol.go_wonder = false;
    Player& player = env.sim.players[1];
    player.age = "dark";
    player.stock[(int)Resource::Food] = 0;
    player.stock[(int)Resource::Wood] = 0;
    player.stock[(int)Resource::Gold] = 0;
    player.stock[(int)Resource::Stone] = 5000;
    player.queue.clear();
    player.techs.erase("imperial_age");
    const Json& trade = env.sim.mechanics["extensions"]["market_trade"];
    env.sim.market_price["stone"] = trade["ceiling"].n;

    Building market;
    market.id = env.sim.next_entity_id++;
    market.kind = "market";
    market.owner = 1;
    market.progress = 1;
    market.width = market.height = 4;
    market.position = {8, 8};
    env.sim.world.buildings.set(market.id, market);

    const auto& names = macro_action_names();
    auto name_of = [&](int action) -> std::string {
        if (action < 0 || action >= static_cast<int>(names.size())) return "invalid";
        return names[action];
    };
    int sell = -1;
    for (int i = 0; i < static_cast<int>(names.size()); ++i)
        if (names[i] == "market_sell_stone_1000") sell = i;
    const std::vector<int> legal = env.legal_indices();
    auto legal_has = [&](int action) {
        return std::find(legal.begin(), legal.end(), action) != legal.end();
    };
    if (sell < 0 || !legal_has(sell)) {
        std::cerr << "market_sell_stone_1000 is not legal\n";
        return 1;
    }

    const double stone0 = player.stock[(int)Resource::Stone];
    const double time0 = env.sim.time;
    const int checklist = env.prior_index();
    if (!legal_has(checklist) || name_of(checklist).rfind("market_", 0) == 0) {
        std::cerr << "checklist " << name_of(checklist) << " is not a non-market baseline\n";
        return 1;
    }

    MacroEnv checklist_follow = env;
    checklist_follow.step(checklist);
    const double checklist_value = macro_score_state(checklist_follow);

    ActionScore one_order = scored_rollout_lookahead(env, 1);
    ActionScore forward = scored_forward_search(env);
    ActionScore depth3 = scored_rollout_lookahead(env, 3);
    if (forward.action != plan_online_action("forward_search", env) ||
        depth3.action != plan_online_action("rollout_lookahead", env)) {
        std::cerr << "scored planners diverged from plan_online_action\n";
        return 1;
    }

    ActionScore uniform;
    uniform.action = legal.front();
    uniform.value = -1.0e300;
    for (int action : legal) {
        MacroEnv mid = env;
        mid.step(action);
        double value = macro_score_state(mid);
        if (!mid.done) {
            std::vector<int> next = mid.legal_indices();
            if (!next.empty()) {
                double sum = 0;
                for (int second : next) {
                    MacroEnv end = mid;
                    end.step(second);
                    sum += macro_score_state(end);
                }
                value = sum / static_cast<double>(next.size());
            }
        }
        if (value > uniform.value) {
            uniform.value = value;
            uniform.action = action;
        }
    }

    // Engine defaults: 4 simulations, c = 0.3, lookahead 240 s, depth 3.
    // The backup is MacroEnv's training return plus the prior rollout.
    Mcts uct(4, 7000);
    MctsPick uct_pick = uct.choose_pick(env);
    if (!uct_pick.searched || !legal_has(uct_pick.action) || !std::isfinite(uct_pick.mean)) {
        std::cerr << "uct action " << name_of(uct_pick.action) << " searched " << uct_pick.searched << "\n";
        return 1;
    }

    if (env.sim.players[1].stock[(int)Resource::Stone] != stone0 || env.sim.time != time0) {
        std::cerr << "search mutated the decision state\n";
        return 1;
    }
    if (one_order.action != sell || forward.action != sell || uniform.action != sell ||
        uct_pick.action != checklist || !(forward.value > one_order.value + 1e-9) ||
        !(one_order.value > checklist_value + 1e-9) || !std::isfinite(uniform.value) ||
        !std::isfinite(depth3.value)) {
        std::cerr << "cells checklist " << name_of(checklist) << " " << checklist_value << " one_order "
                  << name_of(one_order.action) << " " << one_order.value << " forward " << name_of(forward.action)
                  << " " << forward.value << " uniform " << name_of(uniform.action) << " " << uniform.value
                  << " depth3 " << name_of(depth3.action) << " " << depth3.value << " uct "
                  << name_of(uct_pick.action) << " " << uct_pick.mean << "\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(10);
    std::cout << "decision constructed_stone_market legal " << legal.size() << " checklist " << name_of(checklist)
              << "\n";
    std::cout << "cell no_search checklist hand_score " << name_of(checklist) << " " << checklist_value << "\n";
    std::cout << "cell one_order_rollout checklist hand_score " << name_of(one_order.action) << " " << one_order.value
              << "\n";
    std::cout << "cell two_decision_forward_search exhaustive hand_score " << name_of(forward.action) << " "
              << forward.value << "\n";
    std::cout << "cell one_order_rollout uniform_legal hand_score " << name_of(uniform.action) << " " << uniform.value
              << "\n";
    std::cout << "cell rollout_lookahead_depth3 checklist hand_score " << name_of(depth3.action) << " " << depth3.value
              << "\n";
    std::cout << "cell uct checklist training_return " << name_of(uct_pick.action) << " " << uct_pick.mean
              << " visits " << uct_pick.visits << " sims 4 c 0.3 lookahead 240 max_depth 3 seed 7000\n";
    std::cout << "blocked shallow_expectimax any hand_score not_on_main PR85 issue32\n";
    std::cout << "blocked puct any any no_puct_implementation\n";
    std::cout << "blocked no_search frozen_actor any no_loadable_actor_checkpoint\n";
    std::cout << "blocked one_order_rollout frozen_actor hand_score no_loadable_actor_checkpoint\n";
    std::cout << "blocked uct frozen_actor any no_loadable_actor_checkpoint\n";
    std::cout << "blocked uct uniform_legal any rollout_is_prior_checklist_only\n";
    std::cout << "blocked uct checklist hand_score backup_is_MacroEnv_return\n";
    std::cout << "blocked any any fitted_model no_leaf_artifact\n";
    std::cout << "blocked any any learned_critic no_critic_checkpoint\n";
    std::cout << "blocked editor_map_campaign any any no_aoe2scenario_in_repo\n";
    std::cout << "blocked real_outcome any any not_run\n";
    std::cout << "blocked paired_differences any any not_run\n";
    std::cout << "blocked puct_prior_comparison any any not_run\n";
    std::cout << "note forward_search_second_action_is_exhaustive_not_a_rollout_policy\n";
    std::cout << "note uniform_legal_is_the_exact_mean_on_this_decision\n";
    std::cout << "note shipped_rollout_lookahead_uses_depth_3\n";
    std::cout << "note 119_coordinate_prior_not_modified\n";
    std::cout << "note hand_score_search_selects_market_sell_stone_1000_uct_training_return_selects_noop\n";
    std::cout << "note full_factorial_not_run\n";
    std::cout << std::defaultfloat << std::setprecision(6);
    return 0;
}

// Hand distribution: action 0 pays 10 on branch 0 and 0 on branch 1. Action 1
// is the opposite. Forward search on branch 0 takes 0. Weights 0.25 and 0.75
// take action 1. A single weight of 1 on branch 0 matches forward search.
static int test_expectimax_toy() {
    struct Toy {
        int branch = 0;
        int steps = 0;
        double pot = 0;
    };
    const std::vector<int> actions{0, 1};
    auto step = [](Toy state, int action) {
        if (state.steps == 0)
            state.pot = action == 0 ? (state.branch == 0 ? 10.0 : 0.0) : (state.branch == 0 ? 0.0 : 10.0);
        state.steps += 1;
        return state;
    };
    auto second = [](Toy&) { return 0; };
    auto done = [](const Toy&) { return false; };
    auto leaf = [](const Toy& state) { return state.pot; };
    auto apply = [](const Toy& state, int branch) {
        Toy next = state;
        next.branch = branch;
        return next;
    };
    Toy fixed;
    fixed.branch = 0;
    ActionScore forward = best_two_step(actions, fixed, step, second, done, leaf);
    ActionScore mixture = best_shallow_expectimax(actions, Toy{}, std::vector<double>{0.25, 0.75}, apply, step, second,
                                                  done, leaf);
    ActionScore one = best_shallow_expectimax(actions, Toy{}, std::vector<double>{1}, apply, step, second, done, leaf);
    if (forward.action != 0 || forward.value != 10 || mixture.action != 1 || mixture.value != 7.5 ||
        one.action != forward.action || one.value != forward.value) {
        std::cerr << "expectimax toy forward " << forward.action << " " << forward.value << " mixture "
                  << mixture.action << " " << mixture.value << " one " << one.action << " " << one.value << "\n";
        return 1;
    }
    return 0;
}

// Constructed decision. One villager stands on a pile. The other pile is farther
// than two macro steps of walking. priority_gold and priority_wood are both
// legal. The continuation is the scripted checklist. The leaf is
// macro_score_state, which counts food, wood, and gold. Stone is outside that
// score, and the catalog has no stone-priority order. The mixture weights
// belong to this fixture.
static int test_shallow_expectimax(const std::string& mechanics) {
    if (test_expectimax_toy()) return 1;

    MacroEnv env(7000, 600, 0.5, false, mechanics);
    env.interval = 25;
    env.horizon = 1800;
    env.done = false;
    env.play_to_wonder = false;
    env.sim.fog_enabled = false;
    std::fill(env.sim.world.water.begin(), env.sim.world.water.end(), 0);
    for (int id : env.sim.world.resources.ids()) env.sim.world.resources.erase(id);
    env.sim.players[1].known = {};
    env.sim.players[1].queue.clear();
    env.sim.players[1].side_queue.clear();
    env.pol.age_pending.clear();
    env.pol.initialized = true;

    Building* town = env.sim.tc(1);
    if (!town) {
        std::cerr << "expectimax fixture has no town center\n";
        return 1;
    }
    town->position = {20, 20};
    const Json& town_fp = env.sim.mechanics["buildings"]["town_center"]["footprint"];
    town->width = static_cast<int>(town_fp[0].n);
    town->height = static_cast<int>(town_fp[1].n);
    town->progress = 1;
    const int town_id = town->id;
    std::vector<int> drop_buildings;
    for (int id : env.sim.world.buildings.ids())
        if (id != town_id) drop_buildings.push_back(id);
    for (int id : drop_buildings) env.sim.world.buildings.erase(id);
    auto add_building = [&](const char* kind, Point at) {
        Building building;
        building.id = env.sim.next_entity_id++;
        building.kind = kind;
        building.owner = 1;
        building.position = at;
        building.progress = 1;
        const Json& footprint = env.sim.mechanics["buildings"][kind]["footprint"];
        building.width = static_cast<int>(footprint[0].n);
        building.height = static_cast<int>(footprint[1].n);
        env.sim.world.buildings.set(building.id, building);
    };
    add_building("lumber_camp", {40, 40});
    add_building("barracks", {46, 40});
    env.sim.world.invalidate();

    Point near{-1, -1};
    for (int y = 18; y <= 28 && near.x < 0; ++y) {
        for (int x = 18; x <= 28; ++x) {
            if (town->covers(x, y)) continue;
            Point tile{double(x), double(y)};
            if (!env.sim.world.walkable(tile)) continue;
            near = tile;
            break;
        }
    }
    Point far{-1, -1};
    double far_d = 0;
    for (int y = 0; y < env.sim.world.height; ++y) {
        for (int x = 0; x < env.sim.world.width; ++x) {
            Point tile{double(x), double(y)};
            if (!env.sim.world.walkable(tile)) continue;
            double d = dist(tile, near);
            if (d > far_d) {
                far_d = d;
                far = tile;
            }
        }
    }
    if (near.x < 0 || far_d < 55) {
        std::cerr << "expectimax fixture near " << near.x << "," << near.y << " far " << far_d << "\n";
        return 1;
    }

    int keep = -1;
    std::vector<int> drop_vils;
    for (int id : env.sim.villagers.order) {
        Villager* villager = env.sim.villagers.get(id);
        if (!villager || villager->owner != 1) {
            drop_vils.push_back(id);
            continue;
        }
        if (keep < 0 || id < keep) {
            if (keep >= 0) drop_vils.push_back(keep);
            keep = id;
        } else {
            drop_vils.push_back(id);
        }
    }
    for (int id : drop_vils) env.sim.villagers.erase(id);
    if (keep < 0) {
        std::cerr << "expectimax fixture has no villager\n";
        return 1;
    }
    for (int id : env.sim.units.order) {
        Unit* unit = env.sim.units.get(id);
        if (unit && unit->owner == 1 && unit->kind == "scout") unit->position = {26, 26};
    }

    auto add_pile = [&](const char* kind, Point at) {
        ResourceNode node;
        node.id = env.sim.next_entity_id++;
        node.kind = kind;
        node.position = at;
        node.amount = 10;
        node.passable = true;
        node.alive = false;
        env.sim.world.resources.set(node.id, node);
        env.sim.players[1].known.set(node.id, {node.id, node.kind, at.x, at.y, 10.0, true});
        return node.id;
    };
    const int gold_id = add_pile("gold", near);
    const int wood_id = add_pile("wood", far);
    const int villager_id = keep;

    // Branch 0: the villager is standing on the gold and the wood is far.
    // Branch 1: the piles are swapped. One draw is kept for both macro steps.
    auto prepare = [&](MacroEnv& state, bool gold_open) {
        state.interval = 25;
        state.horizon = 1800;
        state.done = false;
        state.play_to_wonder = false;
        state.ret = 0;
        state.sim.fog_enabled = false;
        state.sim.time = 0;
        state.sim.tick = 0;
        state.pol.priority = "balanced";
        state.pol.age_pending.clear();
        state.pol.requested.clear();
        state.pol.initialized = true;
        state.pol.last_decision_tick = -10;
        Player& player = state.sim.players[1];
        player.age = "dark";
        player.queue.clear();
        player.side_queue.clear();
        player.techs.erase("feudal_age");
        player.stock[(int)Resource::Food] = 5000;
        player.stock[(int)Resource::Wood] = 0;
        player.stock[(int)Resource::Gold] = 0;
        player.stock[(int)Resource::Stone] = 0;
        Villager* villager = state.sim.villagers.get(villager_id);
        villager->position = near;
        villager->mode = VMode::Idle;
        villager->target_id = -1;
        villager->resume_resource_id = -1;
        villager->path.clear();
        villager->carried_amount = 0;
        villager->has_carried = false;
        villager->gather_kind.clear();
        villager->spot_node = -1;
        ResourceNode* gold = state.sim.world.resources.get(gold_id);
        ResourceNode* wood = state.sim.world.resources.get(wood_id);
        gold->position = gold_open ? near : far;
        wood->position = gold_open ? far : near;
        gold->amount = 10;
        wood->amount = 10;
        gold->passable = true;
        wood->passable = true;
        auto sync = [&](ResourceNode* node) {
            player.known.set(node->id, {node->id, node->kind, node->position.x, node->position.y, node->amount, true});
        };
        sync(gold);
        sync(wood);
        state.sim.world.invalidate();
    };

    auto step = [](const MacroEnv& state, int action) {
        MacroEnv next = state;
        next.step(action);
        return next;
    };
    auto second = [](MacroEnv& state) { return state.prior_index(); };
    auto finished = [](const MacroEnv& state) { return state.done; };
    auto leaf = [](const MacroEnv& state) { return macro_score_state(state); };
    auto apply = [&](const MacroEnv& state, int branch) {
        MacroEnv next = state;
        prepare(next, branch == 0);
        return next;
    };

    MacroEnv open = apply(env, 0);
    const auto& names = macro_action_names();
    auto name_of = [&](int action) -> const char* {
        if (action < 0 || action >= static_cast<int>(names.size())) return "?";
        return names[action].c_str();
    };
    int gold_action = -1;
    int wood_action = -1;
    std::vector<int> economic;
    for (int action : open.legal_indices()) {
        if (names[action].rfind("priority_", 0) != 0) continue;
        economic.push_back(action);
        if (names[action] == "priority_gold") gold_action = action;
        if (names[action] == "priority_wood") wood_action = action;
    }
    if (economic.size() < 2 || gold_action < 0 || wood_action < 0) {
        std::cerr << "expected two legal economic orders, gold " << gold_action << " wood " << wood_action << "\n";
        return 1;
    }
    ResourceNode* far_wood = open.sim.world.resources.get(wood_id);
    Villager* worker = open.sim.villagers.get(villager_id);
    if (!worker || !far_wood || !open.sim.node_reachable_from(worker->position, *far_wood)) {
        std::cerr << "far wood is not reachable, so the order would fall back\n";
        return 1;
    }

    auto dump = [&](const char* label, const MacroEnv& state, int action) {
        MacroEnv copy = state;
        copy.step(action);
        Villager* walker = copy.sim.villagers.get(villager_id);
        ResourceNode* pile = copy.sim.world.resources.get(gold_id);
        ResourceNode* trees = copy.sim.world.resources.get(wood_id);
        std::cerr << label << " after " << name_of(action) << " mode " << static_cast<int>(walker->mode) << " carried "
                  << walker->carried_amount << " at " << walker->position.x << "," << walker->position.y << " gold left "
                  << (pile ? pile->amount : -1) << " at " << (pile ? pile->position.x : -1) << ","
                  << (pile ? pile->position.y : -1) << " wood left " << (trees ? trees->amount : -1) << " at "
                  << (trees ? trees->position.x : -1) << "," << (trees ? trees->position.y : -1) << " req "
                  << copy.sim.age_requirements_met("feudal_age", 1) << " age " << copy.sim.players[1].age << "\n";
        int follow = copy.prior_index();
        copy.step(follow);
        const Player& player = copy.sim.players[1];
        std::cerr << label << " " << name_of(action) << " then " << name_of(follow) << " food " << player.stock[0]
                  << " wood " << player.stock[1] << " gold " << player.stock[2] << "\n";
    };

    const std::vector<double> weights{0.25, 0.75};
    MacroEnv checklist_state = open;
    int checklist_action = checklist_state.prior_index();
    double checklist_value = two_step_value(open, checklist_action, step, second, finished, leaf);
    ActionScore forward = best_two_step(economic, open, step, second, finished, leaf);
    ActionScore expectimax =
        best_shallow_expectimax(economic, env, std::vector<double>{1}, apply, step, second, finished, leaf);
    ActionScore mixture = best_shallow_expectimax(economic, env, weights, apply, step, second, finished, leaf);
    double wood_value = two_step_value(open, wood_action, step, second, finished, leaf);
    ActionScore gold_mixture =
        best_shallow_expectimax(std::vector<int>{gold_action}, env, weights, apply, step, second, finished, leaf);

    auto close = [](double a, double b) { return std::abs(a - b) <= 1e-9; };
    if (forward.action != gold_action || !(forward.value > wood_value + 1e-9) || expectimax.action != forward.action ||
        !close(expectimax.value, forward.value)) {
        std::cerr << "fixed transition forward " << name_of(forward.action) << " " << forward.value << " expectimax "
                  << name_of(expectimax.action) << " " << expectimax.value << " wood " << wood_value << "\n";
        dump("gold", open, gold_action);
        dump("wood", open, wood_action);
        return 1;
    }
    if (mixture.action == gold_action || !(mixture.value > gold_mixture.value + 1e-9)) {
        std::cerr << "mixture chose " << name_of(mixture.action) << " " << mixture.value << " gold "
                  << gold_mixture.value << "\n";
        dump("open gold", open, gold_action);
        dump("open wood", open, wood_action);
        MacroEnv taken = apply(env, 1);
        dump("taken gold", taken, gold_action);
        dump("taken wood", taken, wood_action);
        return 1;
    }

    MacroEnv hidden = apply(env, 1);
    hidden.sim.fog_enabled = true;
    hidden.sim.players[1].known.erase(gold_id);
    MacroEnv gone = hidden;
    gone.sim.world.resources.erase(gold_id);
    gone.sim.players[1].known.erase(gold_id);
    hidden.step(wood_action);
    gone.step(wood_action);
    int hidden_next = hidden.prior_index();
    int gone_next = gone.prior_index();
    const Player& hidden_player = hidden.sim.players[1];
    const Player& gone_player = gone.sim.players[1];
    ResourceNode* hidden_gold = hidden.sim.world.resources.get(gold_id);
    if (hidden_next != gone_next || hidden_player.stock[(int)Resource::Gold] != gone_player.stock[(int)Resource::Gold] ||
        hidden_player.stock[(int)Resource::Wood] != gone_player.stock[(int)Resource::Wood] || !hidden_gold ||
        hidden_gold->amount != 10 || hidden.sim.players[1].known.contains(gold_id)) {
        std::cerr << "fog continuation " << name_of(hidden_next) << " vs " << name_of(gone_next) << " gold "
                  << hidden_player.stock[(int)Resource::Gold] << " / " << gone_player.stock[(int)Resource::Gold]
                  << " wood " << hidden_player.stock[(int)Resource::Wood] << " / "
                  << gone_player.stock[(int)Resource::Wood] << " pile " << (hidden_gold ? hidden_gold->amount : -1)
                  << "\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(10);
    std::cout << "checklist " << name_of(checklist_action) << " " << checklist_value << "\n";
    std::cout << "forward_search " << name_of(forward.action) << " " << forward.value << "\n";
    std::cout << "expectimax " << name_of(expectimax.action) << " " << expectimax.value << "\n";
    std::cout << "stochastic_expectimax " << name_of(mixture.action) << " " << mixture.value << "\n";
    std::cout << std::defaultfloat << std::setprecision(6);
    std::cout << "stochastic_weights " << weights[0] << " " << weights[1] << "\n";
    std::cout << "fog_continuation " << name_of(hidden_next) << "\n";
    std::cout << "shallow expectimax matches two-step forward search on a fixed transition\n";
    return 0;
}

static int score_fail(const std::string& message) {
    std::cerr << "action-scores " << message << "\n";
    return 1;
}

static bool near(double got, double want) {
    return std::abs(got - want) <= 1e-12;
}

// Hand-checked Q values, softmax probabilities, and one live decision. The
// recorded scores cover every legal action and skip actions the mask rejects.
static int test_action_scores(const std::string& mechanics) {
    if (std::string(action_score_kind_name(ActionScoreKind::QValue)) != "q")
        return score_fail("q kind name");
    if (std::string(action_score_kind_name(ActionScoreKind::Probability)) != "probability")
        return score_fail("probability kind name");
    if (std::string(action_score_kind_name(ActionScoreKind::Undefined)) != "")
        return score_fail("undefined kind name");

    const int n_actions = 4;
    const int state = 2;
    std::vector<double> table(3 * n_actions, 0.0);
    table[state * n_actions + 0] = 1.5;
    table[state * n_actions + 1] = 9.0;
    table[state * n_actions + 2] = 1.5;
    table[state * n_actions + 3] = -2.0;
    const std::vector<int> legal{0, 2, 3};
    std::vector<double> q_scores;
    tabular_q_values(table.data(), state, n_actions, legal, q_scores);
    if (q_scores.size() != 3 || q_scores[0] != 1.5 || q_scores[1] != 1.5 || q_scores[2] != -2.0)
        return score_fail("tabular scores leaked the illegal action");
    if (choose_scored_action(legal, q_scores, 2, 1e-12) != 2)
        return score_fail("prior did not win the tie");
    if (choose_scored_action(legal, q_scores, 3, 1e-12) != 0)
        return score_fail("weaker prior replaced the best action");
    if (choose_scored_action(legal, q_scores, 1, 1e-12) != 0)
        return score_fail("an illegal prior was selected");
    q_scores[1] = 1.5 + 5e-13;
    if (choose_scored_action(legal, q_scores, 0, 1e-12) != 0)
        return score_fail("prior lost a within-tolerance lead");
    q_scores[1] = 1.5 + 2e-12;
    if (choose_scored_action(legal, q_scores, 0, 1e-12) != 2)
        return score_fail("prior kept a lead outside tolerance");

    const int features = 2;
    std::vector<double> weights(3 * features, 0.0);
    weights[1 * features + 0] = 0.5;
    weights[1 * features + 1] = 4.0;
    weights[2 * features + 0] = 0.0;
    weights[2 * features + 1] = 0.0;
    weights[0 * features + 0] = 100.0;
    const std::vector<double> phi{10.0, -1.0};
    const std::vector<int> linear_legal{1, 2};
    std::vector<double> linear_scores;
    linear_q_values(weights.data(), features, phi.data(), linear_legal, linear_scores);
    if (linear_scores.size() != 2 || !near(linear_scores[0], 1.0) || !near(linear_scores[1], 0.0))
        return score_fail("linear scores");
    if (choose_scored_action(linear_legal, linear_scores, 2, 1e-12) != 1)
        return score_fail("linear choice");

    const double prior_bonus = 0.25;
    std::vector<double> actor_weights(3 * features, 0.0);
    actor_weights[0 * features + 0] = 1.0;
    actor_weights[1 * features + 1] = 1.0;
    actor_weights[2 * features + 0] = 4.0;
    const std::vector<double> actor_phi{2.0, 3.0};
    const std::vector<int> actor_legal{0, 1};
    std::vector<double> probabilities;
    softmax_probabilities(actor_weights.data(), features, actor_phi.data(), actor_legal, 1, prior_bonus,
                          probabilities);
    const double logit0 = 1.0 * 2.0;
    const double logit1 = 1.0 * 3.0 + prior_bonus;
    const double maximum = std::max(logit0, logit1);
    const double sum = std::exp(logit0 - maximum) + std::exp(logit1 - maximum);
    if (probabilities.size() != 2 || !near(probabilities[0], std::exp(logit0 - maximum) / sum) ||
        !near(probabilities[1], std::exp(logit1 - maximum) / sum) ||
        !near(probabilities[0] + probabilities[1], 1.0))
        return score_fail("softmax probabilities");

    auto greedy = make_action_trace("ac@8", 7000, 40, 1, actor_legal, 0, ActionScoreKind::Probability,
                                    &probabilities, 0.0);
    if (greedy.checkpoint != "ac@8" || greedy.map_seed != 7000 || greedy.game_tick != 40 ||
        greedy.player != 1 || greedy.epsilon != 0.0 || greedy.chosen != 0 || greedy.legal.size() != 2)
        return score_fail("greedy trace context");
    for (const auto& item : greedy.legal) {
        if (item.action == 2 || !item.defined) return score_fail("probability trace included an illegal action");
    }

    auto explored = make_action_trace("q_tab@64", 9, 12, 1, legal, 3, ActionScoreKind::QValue, &q_scores, 0.1);
    if (explored.chosen != 3 || explored.epsilon != 0.1 || explored.legal.size() != q_scores.size())
        return score_fail("epsilon choice dropped a legal score");
    if (explored.legal.back().action != 3 || !near(explored.legal.back().value, q_scores.back()))
        return score_fail("epsilon choice rewrote the taken action's score");
    bool saw_illegal = false;
    for (const auto& item : explored.legal)
        if (item.action == 1) saw_illegal = true;
    if (saw_illegal) return score_fail("q trace listed an illegal action");

    std::vector<double> short_scores{1.0};
    auto broken = make_action_trace("q_lin@4", 1, 0, 1, legal, 0, ActionScoreKind::QValue, &short_scores, 0.0);
    if (broken.kind != ActionScoreKind::Undefined || broken.legal[0].defined)
        return score_fail("a short score list was treated as defined");

    const std::vector<int> prior_legal{0, 2};
    auto checklist = make_action_trace("random_legal@0", 3, 0, 1, prior_legal, 2, ActionScoreKind::Undefined,
                                       nullptr, 0.0);
    if (checklist.kind != ActionScoreKind::Undefined || checklist.chosen != 2 || checklist.legal.size() != 2 ||
        checklist.legal[0].defined || checklist.legal[1].defined || checklist.checkpoint != "random_legal@0")
        return score_fail("undefined policy invented scores");

    MacroEnv env(11, 60, 0.5, false, mechanics);
    const int tick = env.sim.tick;
    const int player = env.pol.player;
    const int map_seed = env.sim.seed;
    auto live_legal = env.legal_indices();
    if (live_legal.empty() || map_seed != 11 || player != 1)
        return score_fail("live decision is missing its seed, player, or legal actions");
    std::vector<double> live_scores(live_legal.size());
    for (size_t j = 0; j < live_legal.size(); ++j) live_scores[j] = static_cast<double>(live_legal[j]);
    const int chosen = live_legal.back();
    auto live = make_action_trace("checklist@0", map_seed, tick, player, live_legal, chosen,
                                  ActionScoreKind::QValue, &live_scores, 0.0);
    if (live.map_seed != 11 || live.game_tick != tick || live.player != player || live.chosen != chosen ||
        live.legal.size() != live_legal.size())
        return score_fail("live trace dropped the decision context");
    for (size_t j = 0; j < live_legal.size(); ++j) {
        if (live.legal[j].action != live_legal[j] || !live.legal[j].defined ||
            !near(live.legal[j].value, static_cast<double>(live_legal[j])))
            return score_fail("live scores are not aligned with the legal actions");
    }
    const int width = static_cast<int>(macro_action_names().size());
    for (int action = 0; action < width; ++action) {
        const bool allowed = std::find(live_legal.begin(), live_legal.end(), action) != live_legal.end();
        bool recorded = false;
        for (const auto& item : live.legal)
            if (item.action == action) recorded = true;
        if (allowed != recorded) return score_fail("live legal mask does not match the recorded actions");
    }

    std::cout << "action scores cover " << live_legal.size() << " legal actions at seed " << map_seed
              << " tick " << tick << " player " << player << "\n";
    return 0;
}

// Each completed Town Center owns the production and research queued there.
// An unfinished center, another player's center, and a non-center queue do not count as busy.
// v1 still reports only whether the primary center's queue is nonempty.
static int test_town_center_queues(const std::string& mechanics) {
    Simulation sim(7000, 0.5, 96, 1, "none", 0, false, false, mechanics);
    Player& player = sim.players[1];
    const int primary_id = player.tc_id;
    const Building* primary = sim.world.buildings.get(primary_id);
    if (!primary || !primary->complete() || sim.completed_town_centers(1) != 1 || sim.busy_town_centers(1) != 0 ||
        !player.queue.empty()) {
        std::cerr << "town queues: expected one idle primary Town Center\n";
        return 1;
    }

    auto place = [&](const std::string& kind, int w, int h, int owner, double progress, bool need_spawn) {
        for (int y = 1; y < sim.world.height - h - 1; ++y) {
            for (int x = 1; x < sim.world.width - w - 1; ++x) {
                double dx = x - primary->position.x;
                double dy = y - primary->position.y;
                if (dx * dx + dy * dy < 24.0 * 24.0) continue;
                if (!sim.world.footprint_free({double(x), double(y)}, w, h, false)) continue;
                Building b;
                b.id = sim.next_entity_id++;
                b.kind = kind;
                b.position = {double(x), double(y)};
                b.width = w;
                b.height = h;
                b.owner = owner;
                b.progress = progress;
                b.hp = 1;
                sim.world.buildings.set(b.id, std::move(b));
                sim.world.invalidate();
                if (need_spawn) {
                    const Building* placed = sim.world.buildings.get(sim.next_entity_id - 1);
                    bool open = false;
                    for (Point pt : adjacent_tiles(building_tiles(*placed))) {
                        int tx = static_cast<int>(pt.x), ty = static_cast<int>(pt.y);
                        if (sim.world.in_bounds_xy(tx, ty) && !sim.world.blocked_at(tx, ty)) open = true;
                    }
                    if (!open) {
                        sim.world.buildings.erase(sim.next_entity_id - 1);
                        sim.world.invalidate();
                        continue;
                    }
                }
                return sim.next_entity_id - 1;
            }
        }
        return -1;
    };

    const int extra = place("town_center", 4, 4, 1, 1, true);
    const int foundation = place("town_center", 4, 4, 1, 0, false);
    const int enemy = place("town_center", 4, 4, 2, 1, false);
    const int house = place("house", 2, 2, 1, 1, false);
    if (extra < 0 || foundation < 0 || enemy < 0 || house < 0) {
        std::cerr << "town queues: could not place the fixture buildings\n";
        return 1;
    }
    if (player.tc_id != primary_id || sim.completed_town_centers(1) != 2 || sim.busy_town_centers(1) != 0) {
        std::cerr << "town queues: completed count includes an unfinished or enemy center\n";
        return 1;
    }
    player.town_queues[foundation].push_back(ProdItem{"villager", 10});
    player.side_queue.push_back(ProdItem{"wheelbarrow", 10});
    if (sim.busy_town_centers(1) != 0) {
        std::cerr << "town queues: an unfinished center or a side queue counted as busy\n";
        return 1;
    }
    player.town_queues.erase(foundation);
    player.side_queue.clear();

    player.stock[static_cast<int>(Resource::Food)] = 500;
    player.stock[static_cast<int>(Resource::Gold)] = 200;
    if (sim.queue_villager_at(1, foundation) || sim.queue_villager_at(1, enemy) ||
        player.stock[static_cast<int>(Resource::Food)] != 500) {
        std::cerr << "town queues: refused centers must not take payment\n";
        return 1;
    }

    MacroEnv env(7000, 600, 0.5, false, mechanics);
    auto v1_primary_flag = [&](Simulation& source) {
        env.sim = source;
        std::vector<double> features = macro_features(env);
        if (features.size() != 27) return -1.0;
        return features[23];
    };
    if (v1_primary_flag(sim) != 0) {
        std::cerr << "town queues: v1 primary flag should start clear\n";
        return 1;
    }

    const int pop_before = sim.population(1);
    const int villagers_before = static_cast<int>(sim.villagers.order.size());
    if (!sim.queue_villager(1) || player.queue.size() != 1 || !player.town_queues.empty()) {
        std::cerr << "town queues: the primary order still uses the primary queue\n";
        return 1;
    }
    if (!sim.queue_villager_at(1, extra) || player.town_queues[extra].size() != 1 || player.queue.size() != 1) {
        std::cerr << "town queues: the second center did not keep its own villager\n";
        return 1;
    }
    if (sim.pop_reserved(1) != pop_before + 2 || sim.busy_town_centers(1) != 2 || sim.completed_town_centers(1) != 2 ||
        v1_primary_flag(sim) != 1) {
        std::cerr << "town queues: two busy centers collapsed into the primary flag\n";
        return 1;
    }
    player.queue.front().remaining = 10;
    player.town_queues[extra].front().remaining = 10;
    const double idle_before = player.tc_idle_seconds;
    sim.step();
    if (player.queue.size() != 1 || player.town_queues[extra].size() != 1 ||
        player.queue.front().remaining != 9.5 || player.town_queues[extra].front().remaining != 9.5 ||
        player.tc_idle_seconds != idle_before || static_cast<int>(sim.villagers.order.size()) != villagers_before) {
        std::cerr << "town queues: the two centers did not train in parallel\n";
        return 1;
    }
    if (sim.pop_cap(1) < pop_before + 2) {
        std::cerr << "town queues: housing cannot receive both villagers\n";
        return 1;
    }
    player.queue.front().remaining = 0.2;
    player.town_queues[extra].front().remaining = 0.2;
    std::vector<int> known = sim.villagers.order;
    sim.step();
    if (!player.queue.empty() || player.town_queues.count(extra) || sim.busy_town_centers(1) != 0 ||
        static_cast<int>(sim.villagers.order.size()) != villagers_before + 2) {
        std::cerr << "town queues: both villagers should finish on the same step\n";
        return 1;
    }
    const Building* extra_b = sim.world.buildings.get(extra);
    auto near_center = [](Point p, const Building& b) {
        double dx = p.x - b.center().x;
        double dy = p.y - b.center().y;
        return dx * dx + dy * dy <= 64;
    };
    int near_primary = 0, near_extra = 0;
    for (int id : sim.villagers.order) {
        if (std::find(known.begin(), known.end(), id) != known.end()) continue;
        const Villager* v = sim.villagers.get(id);
        if (!v) return 1;
        if (near_center(v->position, *primary)) ++near_primary;
        if (near_center(v->position, *extra_b)) ++near_extra;
    }
    if (near_primary != 1 || near_extra != 1) {
        std::cerr << "town queues: a villager appeared beside the wrong Town Center\n";
        return 1;
    }

    const double gold_before_loom = player.stock[static_cast<int>(Resource::Gold)];
    if (!sim.queue_research_at("loom", 1, extra) || player.queue.size() != 0 || player.town_queues[extra].size() != 1 ||
        sim.busy_town_centers(1) != 1 || sim.completed_town_centers(1) != 2 || v1_primary_flag(sim) != 0) {
        std::cerr << "town queues: research at the second center should leave the primary idle\n";
        return 1;
    }
    const double idle_at_loom = player.tc_idle_seconds;
    player.town_queues[extra].front().remaining = 10;
    sim.step();
    if (player.town_queues[extra].front().remaining != 9.5 || player.tc_idle_seconds != idle_at_loom + sim.tick_seconds) {
        std::cerr << "town queues: primary idle time should keep moving while only the other center works\n";
        return 1;
    }
    if (sim.queue_research("loom", 1) || player.stock[static_cast<int>(Resource::Gold)] != gold_before_loom - sim.mechanics["research"]["loom"]["cost"]["gold"].n) {
        std::cerr << "town queues: loom was paid twice\n";
        return 1;
    }
    player.town_queues[extra].front().remaining = 0.2;
    sim.step();
    if (player.techs.count("loom") != 1 || player.town_queues.count(extra) || sim.busy_town_centers(1) != 0 ||
        sim.completed_town_centers(1) != 2) {
        std::cerr << "town queues: loom should finish at its own center\n";
        return 1;
    }
    std::cout << "each Town Center trains and researches on its own queue\n";
    return 0;
}

static int test_hunt_known_animals(const std::string& mechanics) {
    auto prepare = [&](bool fog) {
        Simulation sim(1, 0.5, 64, 1, "none", 0, fog, false, mechanics);
        sim.world.resources = {};
        sim.players[1].known = {};
        sim.units = {};
        sim.players[1].queue.clear();
        sim.players[1].side_queue.clear();
        for (double& stock : sim.players[1].stock) stock = 0;
        std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
        sim.world.unbuildable.clear();
        sim.world.invalidate();
        sim.world.region_valid = false;
        if (!sim.players[1].fog.explored.empty()) {
            std::fill(sim.players[1].fog.explored.begin(), sim.players[1].fog.explored.end(), 1);
            std::fill(sim.players[1].fog.visible.begin(), sim.players[1].fog.visible.end(), 0);
        }
        while (sim.villagers.order.size() > 1) sim.villagers.erase(sim.villagers.order.back());
        Villager* worker = sim.villagers.order.empty() ? nullptr : sim.villagers.get(sim.villagers.order.front());
        if (!worker) return sim;
        worker->position = {34, 36};
        worker->mode = VMode::Idle;
        worker->target_id = -1;
        worker->resume_resource_id = -1;
        worker->path.clear();
        worker->carried_amount = 0;
        worker->has_carried = false;
        worker->has_retreat = false;
        auto building = [&](const char* kind, double x, double y) {
            Building built;
            built.id = sim.next_entity_id++;
            built.kind = kind;
            built.position = {x, y};
            built.width = built.height = 2;
            built.owner = 1;
            built.progress = 1;
            sim.world.buildings.set(built.id, built);
        };
        building("lumber_camp", 2, 2);
        building("mill", 6, 2);
        ResourceNode farm;
        farm.id = sim.next_entity_id++;
        farm.kind = "farm";
        farm.owner = 1;
        farm.amount = 0;
        farm.passable = true;
        farm.position = {2, 10};
        sim.world.resources.set(farm.id, farm);
        return sim;
    };
    auto add_animal = [](Simulation& sim, const char* kind, double x, double y) {
        ResourceNode node;
        node.id = sim.next_entity_id++;
        node.kind = kind;
        node.position = {x, y};
        node.amount = 140;
        node.alive = true;
        node.passable = true;
        node.mode = "idle";
        sim.world.resources.set(node.id, node);
        return node;
    };
    auto remember = [](Simulation& sim, const ResourceNode& node) {
        KnownNode known;
        known.id = node.id;
        known.kind = node.kind;
        known.x = node.position.x;
        known.y = node.position.y;
        known.amount = node.amount;
        known.visible = true;
        known.alive = node.alive;
        known.owner = node.owner;
        sim.players[1].known.set(node.id, known);
    };
    auto hide = [](Simulation& sim, const ResourceNode& node) {
        FogMap& fog = sim.players[1].fog;
        if (fog.explored.empty()) return;
        const int x = static_cast<int>(node.position.x);
        const int y = static_cast<int>(node.position.y);
        if (x < 0 || y < 0 || x >= fog.width || y >= fog.height) return;
        fog.explored[static_cast<size_t>(y * fog.width + x)] = 0;
    };
    auto show = [](Simulation& sim, const ResourceNode& node) {
        FogMap& fog = sim.players[1].fog;
        if (fog.explored.empty()) return;
        const int x = static_cast<int>(node.position.x);
        const int y = static_cast<int>(node.position.y);
        if (x < 0 || y < 0 || x >= fog.width || y >= fog.height) return;
        fog.explored[static_cast<size_t>(y * fog.width + x)] = 1;
    };
    auto decide = [](Simulation& sim) {
        Policy policy = Policy::boom_rule();
        policy.initialized = true;
        policy.age_farm_cap = 0;
        Villager* worker = sim.villagers.order.empty() ? nullptr : sim.villagers.get(sim.villagers.order.front());
        if (worker && worker->mode == VMode::Attack && worker->target_id >= 0) {
            policy.lure_on = true;
            policy.lure_boar = worker->target_id;
            policy.lure_lurer = worker->id;
            policy.lure_phase = "shoot";
            policy.lure_tries = 1;
        }
        policy.update(sim);
    };
    auto hunting = [](const Villager* worker, int target) {
        return worker && worker->target_id == target &&
               (worker->mode == VMode::Attack || worker->mode == VMode::WalkResource || worker->mode == VMode::Gather);
    };

    Simulation base = prepare(true);
    if (base.villagers.order.empty() || !base.age_requirements_met("feudal_age", 1)) {
        std::cerr << "hunt fixture is missing a villager or the feudal buildings\n";
        return 1;
    }
    const int worker_id = base.villagers.order.front();
    ResourceNode hidden = add_animal(base, "boar", 40, 32);
    ResourceNode known = add_animal(base, "boar", 58, 32);
    ResourceNode farther = add_animal(base, "boar", 62, 32);
    hide(base, hidden);
    remember(base, known);
    remember(base, farther);
    const Point town = base.tc_center(1);
    const double hidden_d = dist(hidden.position, town);
    const double known_d = dist(known.position, town);
    const double farther_d = dist(farther.position, town);
    if (!(hidden_d < 24 && known_d > 24 && farther_d > known_d)) {
        std::cerr << "hunt fixture distances do not cross the lure radius\n";
        return 1;
    }

    Simulation ordered = base;
    decide(ordered);
    const Villager* sent = ordered.villagers.get(worker_id);
    if (!hunting(sent, known.id)) {
        std::cerr << "hunter followed a boar the player has not seen\n";
        return 1;
    }

    Simulation without = base;
    without.world.resources.erase(hidden.id);
    decide(without);
    const Villager* same = without.villagers.get(worker_id);
    if (!hunting(same, known.id)) {
        std::cerr << "removing the hidden boar changed the hunter's target\n";
        return 1;
    }

    Simulation chasing = base;
    Villager* attacker = chasing.villagers.get(worker_id);
    attacker->mode = VMode::Attack;
    attacker->target_id = hidden.id;
    decide(chasing);
    attacker = chasing.villagers.get(worker_id);
    if (!hunting(attacker, known.id)) {
        std::cerr << "a villager already attacking a hidden boar did not switch to the known one\n";
        return 1;
    }

    Simulation seen = base;
    remember(seen, hidden);
    show(seen, hidden);
    decide(seen);
    const Villager* closer = seen.villagers.get(worker_id);
    if (!hunting(closer, hidden.id)) {
        std::cerr << "a seen boar should be preferred when it is closer\n";
        return 1;
    }

    Simulation open = prepare(false);
    if (open.villagers.order.empty()) return 1;
    const int open_worker = open.villagers.order.front();
    ResourceNode open_near = add_animal(open, "boar", 40, 32);
    add_animal(open, "boar", 58, 32);
    decide(open);
    const Villager* nearest = open.villagers.get(open_worker);
    if (!hunting(nearest, open_near.id)) {
        std::cerr << "full vision should still take the nearest boar\n";
        return 1;
    }

    Simulation unseen = prepare(true);
    if (unseen.villagers.order.empty()) return 1;
    const int idle_id = unseen.villagers.order.front();
    ResourceNode only = add_animal(unseen, "boar", 40, 32);
    hide(unseen, only);
    decide(unseen);
    const Villager* idle = unseen.villagers.get(idle_id);
    if (hunting(idle, only.id)) {
        std::cerr << "hunter took a boar the player has not seen\n";
        return 1;
    }

    Simulation deer_base = prepare(true);
    if (deer_base.villagers.order.empty()) return 1;
    const int deer_worker = deer_base.villagers.order.front();
    ResourceNode hidden_deer = add_animal(deer_base, "deer", 40, 32);
    ResourceNode known_deer = add_animal(deer_base, "deer", 58, 32);
    ResourceNode farther_deer = add_animal(deer_base, "deer", 62, 32);
    hide(deer_base, hidden_deer);
    remember(deer_base, known_deer);
    remember(deer_base, farther_deer);

    Simulation deer_ordered = deer_base;
    decide(deer_ordered);
    const Villager* deer_sent = deer_ordered.villagers.get(deer_worker);
    if (!deer_sent || deer_sent->target_id != known_deer.id ||
        (deer_sent->mode != VMode::WalkResource && deer_sent->mode != VMode::Gather)) {
        std::cerr << "hunter followed a deer the player has not seen\n";
        return 1;
    }

    Simulation deer_without = deer_base;
    deer_without.world.resources.erase(hidden_deer.id);
    decide(deer_without);
    const Villager* deer_same = deer_without.villagers.get(deer_worker);
    if (!deer_same || deer_same->target_id != known_deer.id) {
        std::cerr << "removing the hidden deer changed the hunter's target\n";
        return 1;
    }

    Simulation deer_chasing = deer_base;
    Villager* walker = deer_chasing.villagers.get(deer_worker);
    walker->mode = VMode::WalkResource;
    walker->target_id = hidden_deer.id;
    decide(deer_chasing);
    walker = deer_chasing.villagers.get(deer_worker);
    if (!walker || walker->target_id != known_deer.id ||
        (walker->mode != VMode::WalkResource && walker->mode != VMode::Gather)) {
        std::cerr << "a villager already walking to a hidden deer did not switch to the known one\n";
        return 1;
    }

    Simulation deer_seen = deer_base;
    remember(deer_seen, hidden_deer);
    show(deer_seen, hidden_deer);
    decide(deer_seen);
    const Villager* deer_closer = deer_seen.villagers.get(deer_worker);
    if (!deer_closer || deer_closer->target_id != hidden_deer.id) {
        std::cerr << "a seen deer should be preferred when it is closer\n";
        return 1;
    }

    Simulation deer_unseen = prepare(true);
    if (deer_unseen.villagers.order.empty()) return 1;
    const int deer_idle_id = deer_unseen.villagers.order.front();
    ResourceNode only_deer = add_animal(deer_unseen, "deer", 40, 32);
    hide(deer_unseen, only_deer);
    decide(deer_unseen);
    const Villager* deer_idle = deer_unseen.villagers.get(deer_idle_id);
    if (deer_idle && deer_idle->target_id == only_deer.id &&
        (deer_idle->mode == VMode::WalkResource || deer_idle->mode == VMode::Gather)) {
        std::cerr << "hunter took a deer the player has not seen\n";
        return 1;
    }

    std::cout << "age-food hunts take known boars and deer and leave hidden ones\n";
    return 0;
}

static int test_known_wood(const std::string& mechanics) {
    auto prepare = [&](bool fog, bool islands) {
        Simulation sim(1, 0.5, 64, 1, "none", 0, fog, false, mechanics);
        sim.world.resources = {};
        sim.players[1].known = {};
        sim.units = {};
        sim.players[1].queue.clear();
        sim.players[1].side_queue.clear();
        sim.players[1].dock_queue.clear();
        sim.players[1].town_queues.clear();
        for (double& stock : sim.players[1].stock) stock = 0;
        sim.world.unbuildable.clear();
        while (!sim.world.buildings.order.empty()) sim.world.buildings.erase(sim.world.buildings.order.back());
        if (islands) {
            std::fill(sim.world.water.begin(), sim.world.water.end(), 1);
            auto dry = [&](int x0, int y0, int x1, int y1) {
                for (int y = y0; y < y1; ++y)
                    for (int x = x0; x < x1; ++x) sim.world.water[static_cast<size_t>(y * sim.world.width + x)] = 0;
            };
            dry(10, 10, 22, 22);
            dry(40, 8, 62, 40);
            Building center;
            center.id = sim.next_entity_id++;
            center.kind = "town_center";
            center.position = {10, 10};
            center.width = center.height = 4;
            center.owner = 1;
            center.progress = 1;
            sim.world.buildings.set(center.id, center);
            sim.players[1].tc_id = center.id;
        } else {
            std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
        }
        sim.world.invalidate();
        sim.world.region_valid = false;
        if (!sim.players[1].fog.explored.empty()) {
            std::fill(sim.players[1].fog.explored.begin(), sim.players[1].fog.explored.end(), 1);
            std::fill(sim.players[1].fog.visible.begin(), sim.players[1].fog.visible.end(), 0);
        }
        while (sim.villagers.order.size() > 1) sim.villagers.erase(sim.villagers.order.back());
        Villager* worker = sim.villagers.order.empty() ? nullptr : sim.villagers.get(sim.villagers.order.front());
        if (!worker) return sim;
        worker->position = islands ? Point{15, 16} : Point{34, 36};
        worker->mode = VMode::Idle;
        worker->target_id = -1;
        worker->resume_resource_id = -1;
        worker->path.clear();
        worker->carried_amount = 0;
        worker->has_carried = false;
        worker->has_retreat = false;
        return sim;
    };
    auto add_wood = [](Simulation& sim, double x, double y) {
        ResourceNode node;
        node.id = sim.next_entity_id++;
        node.kind = "wood";
        node.position = {x, y};
        node.amount = 100;
        node.passable = false;
        sim.world.resources.set(node.id, node);
        sim.world.invalidate();
        return node;
    };
    auto remember = [](Simulation& sim, const ResourceNode& node) {
        KnownNode known;
        known.id = node.id;
        known.kind = node.kind;
        known.x = node.position.x;
        known.y = node.position.y;
        known.amount = node.amount;
        known.visible = true;
        sim.players[1].known.set(node.id, known);
    };
    auto hide = [](Simulation& sim, const ResourceNode& node) {
        FogMap& fog = sim.players[1].fog;
        if (fog.explored.empty()) return;
        const int x = static_cast<int>(node.position.x);
        const int y = static_cast<int>(node.position.y);
        if (x < 0 || y < 0 || x >= fog.width || y >= fog.height) return;
        fog.explored[static_cast<size_t>(y * fog.width + x)] = 0;
    };
    auto show = [](Simulation& sim, const ResourceNode& node) {
        FogMap& fog = sim.players[1].fog;
        if (fog.explored.empty()) return;
        const int x = static_cast<int>(node.position.x);
        const int y = static_cast<int>(node.position.y);
        if (x < 0 || y < 0 || x >= fog.width || y >= fog.height) return;
        fog.explored[static_cast<size_t>(y * fog.width + x)] = 1;
    };
    auto decide = [](Simulation& sim) {
        sim.world.invalidate();
        sim.world.region_valid = false;
        Policy policy = Policy::boom_rule();
        policy.initialized = true;
        policy.no_tc_wood_fraction = 1;
        policy.update(sim);
    };
    auto chopping = [](const Villager* worker, int target) {
        return worker && worker->target_id == target &&
               (worker->mode == VMode::WalkResource || worker->mode == VMode::Gather);
    };
    auto run = [&](Simulation sim, int want, const char* what) {
        if (sim.villagers.order.empty()) {
            std::cerr << "wood fixture is missing a villager\n";
            return false;
        }
        const int worker_id = sim.villagers.order.front();
        decide(sim);
        const Villager* worker = sim.villagers.get(worker_id);
        if (want < 0) {
            if (worker && chopping(worker, -want)) {
                std::cerr << what << "\n";
                return false;
            }
            return true;
        }
        if (!chopping(worker, want)) {
            std::cerr << what << "\n";
            return false;
        }
        return true;
    };

    Simulation base = prepare(true, false);
    if (base.villagers.order.empty()) {
        std::cerr << "wood fixture is missing a villager\n";
        return 1;
    }
    ResourceNode known = add_wood(base, 52, 36);
    remember(base, known);
    if (!run(base, known.id, "villager did not chop the known tree before the Town Center")) return 1;

    Simulation unseen = base;
    ResourceNode hidden = add_wood(unseen, 40, 36);
    hide(unseen, hidden);
    if (dist(hidden.position, Point{34, 36}) >= dist(known.position, Point{34, 36})) {
        std::cerr << "wood fixture distances are reversed\n";
        return 1;
    }
    if (!run(unseen, known.id, "villager chopped a tree the player has not seen")) return 1;

    Simulation without = unseen;
    without.world.resources.erase(hidden.id);
    if (!run(without, known.id, "removing the hidden tree changed the chosen tree")) return 1;

    Simulation chasing = unseen;
    Villager* walker = chasing.villagers.get(chasing.villagers.order.front());
    walker->mode = VMode::WalkResource;
    walker->target_id = hidden.id;
    if (!run(chasing, known.id, "a villager already walking to a hidden tree did not switch to the known one")) return 1;

    Simulation seen = unseen;
    remember(seen, hidden);
    show(seen, hidden);
    if (!run(seen, hidden.id, "a seen tree should be preferred when it is closer")) return 1;

    Simulation open = prepare(false, false);
    ResourceNode open_near = add_wood(open, 40, 36);
    add_wood(open, 52, 36);
    if (!run(open, open_near.id, "full vision should still take the nearest tree")) return 1;

    Simulation only = prepare(true, false);
    ResourceNode only_tree = add_wood(only, 40, 36);
    hide(only, only_tree);
    if (!run(only, -only_tree.id, "villager took a tree the player has not seen")) return 1;

    Simulation island = prepare(true, true);
    if (island.villagers.order.empty() || !island.world.buildings.get(island.players[1].tc_id)) {
        std::cerr << "island wood fixture is missing a villager or Town Center\n";
        return 1;
    }
    ResourceNode island_known = add_wood(island, 20, 16);
    remember(island, island_known);
    if (!run(island, island_known.id, "stranded villagers did not chop the known tree")) return 1;

    Simulation island_unseen = island;
    ResourceNode island_hidden = add_wood(island_unseen, 17, 16);
    hide(island_unseen, island_hidden);
    if (dist(island_hidden.position, Point{15, 16}) >= dist(island_known.position, Point{15, 16})) {
        std::cerr << "island wood fixture distances are reversed\n";
        return 1;
    }
    if (!run(island_unseen, island_known.id, "stranded villagers chopped a tree the player has not seen")) return 1;

    Simulation island_seen = island_unseen;
    remember(island_seen, island_hidden);
    show(island_seen, island_hidden);
    if (!run(island_seen, island_hidden.id, "a seen tree should be preferred while saving for a ship")) return 1;

    Simulation island_open = prepare(false, true);
    ResourceNode island_near = add_wood(island_open, 17, 16);
    add_wood(island_open, 20, 16);
    if (!run(island_open, island_near.id, "full vision should still take the nearest tree while saving for a ship")) return 1;

    std::cout << "wood before the Town Center and on a stranded island uses trees the player has seen\n";
    return 0;
}

// Gold and stone cover every legal footprint, so the first lumber camp and Town
// Center are chosen by how many resources the footprint and its stand tile hold.
// An extra node on the nearer stand must not move that choice, or change the
// number of resources scored, unless the player has seen it. Fog off still counts it.
static int test_known_site_resources(const std::string& mechanics) {
    struct Result {
        int x = -1;
        int y = -1;
        long count = -1;
    };
    auto place = [&](bool fog, bool town, bool extra, bool know_extra, const char* what) -> Result {
        Result result;
        Simulation sim(1, 0.5, 64, 1, "none", 0, fog, false, mechanics);
        sim.world.resources = {};
        sim.players[1].known = {};
        sim.units = {};
        sim.players[1].queue.clear();
        sim.players[1].side_queue.clear();
        sim.players[1].dock_queue.clear();
        sim.players[1].town_queues.clear();
        for (double& stock : sim.players[1].stock) stock = 0;
        while (!sim.world.buildings.order.empty()) sim.world.buildings.erase(sim.world.buildings.order.back());
        std::fill(sim.world.water.begin(), sim.world.water.end(), 1);
        sim.world.unbuildable.assign(sim.world.width * sim.world.height, 0);
        if (!sim.players[1].fog.explored.empty()) {
            std::fill(sim.players[1].fog.explored.begin(), sim.players[1].fog.explored.end(), 1);
            std::fill(sim.players[1].fog.visible.begin(), sim.players[1].fog.visible.end(), 0);
        }
        const int span = town ? 4 : 2;
        const int near_x = 20, near_y = 20;
        const int far_x = town ? 28 : 24;
        const int far_y = 20;
        const int right = far_x + span - 1;
        auto index = [&](int x, int y) { return y * sim.world.width + x; };
        auto land = [&](int x, int y) { sim.world.water[index(x, y)] = 0; };
        auto no_build = [&](int x, int y) { sim.world.unbuildable[index(x, y)] = 1; };
        for (int x = 18; x <= right; ++x) {
            land(x, 18);
            no_build(x, 18);
        }
        land(20, 19);
        no_build(20, 19);
        land(far_x, 19);
        no_build(far_x, 19);
        land(19, 19);
        land(far_x - 1, 19);
        land(18, 17);
        for (int dy = 0; dy < span; ++dy)
            for (int dx = 0; dx < span; ++dx) {
                land(near_x + dx, near_y + dy);
                land(far_x + dx, far_y + dy);
            }
        auto add = [&](const char* kind, int x, int y, bool passable, bool remember) {
            ResourceNode node;
            node.id = sim.next_entity_id++;
            node.kind = kind;
            node.position = {double(x), double(y)};
            node.amount = 100;
            node.passable = passable;
            sim.world.resources.set(node.id, node);
            if (remember) {
                sim.players[1].known.set(node.id, {node.id, node.kind, node.position.x, node.position.y, node.amount, true});
            }
            return node.id;
        };
        const char* pile = town ? "stone" : "gold";
        for (int dy = 0; dy < span; ++dy)
            for (int dx = 0; dx < span; ++dx) {
                add(pile, near_x + dx, near_y + dy, false, true);
                add(pile, far_x + dx, far_y + dy, false, true);
            }
        add("wood", 18, 17, false, true);
        if (extra) {
            add(pile, 19, 19, true, know_extra);
            if (fog && !know_extra && !sim.players[1].fog.explored.empty())
                sim.players[1].fog.explored[static_cast<size_t>(index(19, 19))] = 0;
        }
        if (town) {
            Building camp;
            camp.id = sim.next_entity_id++;
            camp.kind = "lumber_camp";
            camp.owner = 1;
            camp.position = {40, 40};
            camp.width = camp.height = 2;
            camp.progress = 1;
            sim.world.buildings.set(camp.id, camp);
            sim.players[1].stock[static_cast<int>(Resource::Wood)] = 275;
            sim.players[1].stock[static_cast<int>(Resource::Stone)] = 100;
        } else {
            sim.players[1].stock[static_cast<int>(Resource::Wood)] = 100;
        }
        while (sim.villagers.order.size() > 1) sim.villagers.erase(sim.villagers.order.back());
        Villager* worker = sim.villagers.order.empty() ? nullptr : sim.villagers.get(sim.villagers.order.front());
        if (!worker) {
            std::cerr << what << ": fixture is missing a villager\n";
            return result;
        }
        worker->position = {18, 18};
        worker->mode = VMode::Idle;
        worker->target_id = -1;
        worker->resume_resource_id = -1;
        worker->path.clear();
        worker->carried_amount = 0;
        worker->has_carried = false;
        worker->has_retreat = false;
        sim.world.invalidate();
        sim.world.region_valid = false;
        Policy policy = Policy::boom_rule();
        policy.initialized = true;
        policy.update(sim);
        const char* want = town ? "town_center" : "lumber_camp";
        const Building* built = nullptr;
        for (int id : sim.world.buildings.order) {
            const Building* building = sim.world.buildings.get(id);
            if (!building || building->owner != 1 || building->kind != want) continue;
            built = building;
            break;
        }
        if (!built) {
            std::cerr << what << ": no " << want << " was placed\n";
            return result;
        }
        result.x = static_cast<int>(built->position.x);
        result.y = static_cast<int>(built->position.y);
        result.count = sim.probes["site_resources_counted"];
        return result;
    };
    auto check = [&](bool town) {
        const char* name = town ? "Town Center" : "lumber camp";
        const int far_x = town ? 28 : 24;
        Result base = place(true, town, false, false, name);
        Result unseen = place(true, town, true, false, name);
        if (base.x < 0 || unseen.x < 0) return 1;
        if (unseen.x != base.x || unseen.y != base.y) {
            std::cerr << "unseen resource changed the " << name << " site from " << base.x << "," << base.y << " to "
                      << unseen.x << "," << unseen.y << "\n";
            return 1;
        }
        if (unseen.count != base.count) {
            std::cerr << "unseen resource changed how many resources were counted for the " << name << " from "
                      << base.count << " to " << unseen.count << "\n";
            return 1;
        }
        if (base.x != 20 || base.y != 20 || base.count <= 0) {
            std::cerr << name << " baseline site " << base.x << "," << base.y << " counted " << base.count << "\n";
            return 1;
        }
        Result known = place(true, town, true, true, name);
        if (known.x < 0) return 1;
        if (known.x != far_x || known.y != 20) {
            std::cerr << "known resource did not change the " << name << " site (" << known.x << "," << known.y
                      << ")\n";
            return 1;
        }
        if (known.count != base.count + 1) {
            std::cerr << "known resource did not change how many resources were counted for the " << name << " ("
                      << known.count << " vs " << base.count << ")\n";
            return 1;
        }
        Result open = place(false, town, true, false, name);
        Result clear = place(false, town, false, false, name);
        if (open.x < 0 || clear.x < 0) return 1;
        if (clear.x != 20 || clear.y != 20 || open.x != far_x || open.y != 20 || open.count != clear.count + 1) {
            std::cerr << "full vision " << name << " clear " << clear.x << "," << clear.y << " counted " << clear.count
                      << " extra " << open.x << "," << open.y << " counted " << open.count << "\n";
            return 1;
        }
        return 0;
    };
    if (check(false) || check(true)) return 1;
    std::cout << "lumber camp and Town Center site scores ignore resources the player has not seen\n";
    return 0;
}

// The landing pass/fail uses the same gold and stone counts as the shore score.
// An unseen pile must not accept a shore that would be refused without it.
static int test_landing_known_resources(const std::string& mechanics) {
    const Point stand{10, 10};
    const int pile_x = 40, pile_y = 40;
    enum class Sight { Absent, Unseen, Known, Explored };
    auto judge = [&](bool fog, const char* kind, Sight sight) -> int {
        Simulation sim(1, 0.5, 64, 1, "none", 0, fog, false, mechanics);
        sim.world.resources = {};
        sim.players[1].known = {};
        std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
        sim.world.unbuildable.clear();
        if (!sim.players[1].fog.explored.empty()) {
            std::fill(sim.players[1].fog.explored.begin(), sim.players[1].fog.explored.end(), 1);
            std::fill(sim.players[1].fog.visible.begin(), sim.players[1].fog.visible.end(), 0);
        }
        if (sight != Sight::Absent) {
            ResourceNode node;
            node.id = sim.next_entity_id++;
            node.kind = kind;
            node.position = {double(pile_x), double(pile_y)};
            node.amount = 800;
            node.passable = true;
            sim.world.resources.set(node.id, node);
            if (sight == Sight::Known) {
                KnownNode known;
                known.id = node.id;
                known.kind = node.kind;
                known.x = node.position.x;
                known.y = node.position.y;
                known.amount = node.amount;
                sim.players[1].known.set(node.id, known);
            }
            if (sight == Sight::Unseen && fog && !sim.players[1].fog.explored.empty())
                sim.players[1].fog.explored[static_cast<size_t>(pile_y * sim.world.width + pile_x)] = 0;
        }
        sim.world.invalidate();
        sim.world.region_valid = false;
        Policy policy;
        policy.landing_min_trees = 0;
        policy.landing_min_gold = std::string(kind) == "gold" ? 1 : 0;
        policy.landing_min_stone = std::string(kind) == "stone" ? 1 : 0;
        return policy.land_passes(sim, stand) ? 1 : 0;
    };
    for (const char* kind : {"gold", "stone"}) {
        const int unseen = judge(true, kind, Sight::Unseen);
        const int absent = judge(true, kind, Sight::Absent);
        if (unseen != absent) {
            std::cerr << "unseen " << kind << " changed the landing decision\n";
            return 1;
        }
        if (unseen != 0) {
            std::cerr << "unseen " << kind << " accepted the landing\n";
            return 1;
        }
        if (judge(true, kind, Sight::Known) != 1) {
            std::cerr << "known " << kind << " did not accept the landing\n";
            return 1;
        }
        if (judge(true, kind, Sight::Explored) != 1) {
            std::cerr << "explored " << kind << " did not accept the landing\n";
            return 1;
        }
        const int open = judge(false, kind, Sight::Unseen);
        const int clear = judge(false, kind, Sight::Absent);
        if (open != 1 || clear != 0) {
            std::cerr << "full vision " << kind << " landing open=" << open << " clear=" << clear << "\n";
            return 1;
        }
    }
    std::cout << "landing scores ignore gold and stone the player has not seen\n";
    return 0;
}

static int test_observation_v2(const std::string& mechanics) {
    auto fail = [](const char* msg) {
        std::cerr << "observation-v2: " << msg << "\n";
        return 1;
    };
    const std::pair<const char*, size_t> expected[] = {
        {"v1", 27}, {"v2", 32}, {"v2_priority", 36}, {"v3", 52}, {"v3_priority", 56}
    };
    MacroEnv env(7000, 600, 0.5, false, mechanics, "", 2);
    for (const auto& [ver, width] : expected) {
        if (!valid_macro_observation_version(ver)) return fail("valid version rejected");
        auto names = macro_observation_names(ver);
        auto scales = macro_observation_scales(ver);
        auto vals = macro_observation(env, ver);
        if (names.size() != width || scales.size() != width || vals.size() != width)
            return fail("schema width mismatch");
    }
    if (valid_macro_observation_version("v0")) return fail("invalid version accepted");

    auto idx_of = [](const std::vector<const char*>& names, const std::string& want) -> int {
        for (size_t i = 0; i < names.size(); ++i)
            if (want == names[i]) return static_cast<int>(i);
        return -1;
    };
    const auto v2_names = macro_observation_names("v2");
    if (idx_of(v2_names, "economy_priority") >= 0) return fail("economy_priority remained in default v2");

    // Populate controlled resources, workers across WalkResource/Gather/Return/resume, fishing ships, and buildings.
    Simulation& sim = env.sim;
    sim.villagers = {};
    sim.units = {};
    auto add_res = [&](const std::string& kind, double x, double y) {
        ResourceNode n;
        n.id = sim.next_entity_id++;
        n.kind = kind;
        n.position = {x, y};
        n.amount = 200;
        n.alive = true;
        sim.world.resources.set(n.id, n);
        return n.id;
    };
    const int sheep_id = add_res("sheep", 10, 10);
    const int boar_id  = add_res("boar", 11, 10);
    const int deer_id  = add_res("deer", 12, 10);
    const int stone_id = add_res("stone", 13, 10);
    const int fish_id  = add_res("fish", 14, 10);

    auto add_vil = [&](int owner, VMode mode, int target_id, int resume_id) {
        Villager v;
        v.id = sim.next_entity_id++;
        v.owner = owner;
        v.position = {10, 10};
        v.mode = mode;
        v.target_id = target_id;
        v.resume_resource_id = resume_id;
        sim.villagers.set(v.id, v);
    };
    add_vil(1, VMode::WalkResource, sheep_id, -1);
    add_vil(1, VMode::Gather, sheep_id, -1);
    add_vil(1, VMode::Return, -1, boar_id);       // returning worker via resume_resource_id
    add_vil(1, VMode::Gather, deer_id, -1);
    add_vil(1, VMode::WalkResource, stone_id, -1);
    add_vil(1, VMode::Return, stone_id, -1);
    add_vil(1, VMode::Gather, fish_id, -1);
    add_vil(1, VMode::Idle, sheep_id, -1);        // idle must not count
    add_vil(2, VMode::Gather, sheep_id, -1);      // opponent must not count for player 1

    auto add_ship = [&](int owner, const std::string& mode, double hp) {
        Unit u;
        u.id = sim.next_entity_id++;
        u.owner = owner;
        u.kind = "fishing_ship";
        u.mode = mode;
        u.hp = hp;
        u.position = {15, 15};
        sim.units.set(u.id, u);
    };
    add_ship(1, "fish", 50);
    add_ship(1, "fish", 50);
    add_ship(1, "explore", 50);
    add_ship(1, "fish", 0);
    add_ship(2, "fish", 50);

    auto add_bld = [&](int owner, const std::string& kind, double progress, double x, double y) {
        Building b;
        b.id = sim.next_entity_id++;
        b.owner = owner;
        b.kind = kind;
        b.position = {x, y};
        b.width = (kind == "town_center") ? 4 : 2;
        b.height = b.width;
        b.progress = progress;
        b.hp = 100;
        sim.world.buildings.set(b.id, b);
        return b.id;
    };
    add_bld(1, "lumber_camp", 1.0, 20, 20);
    add_bld(1, "lumber_camp", 1.0, 23, 20);
    add_bld(1, "lumber_camp", 0.4, 26, 20);  // incomplete
    add_bld(2, "lumber_camp", 1.0, 29, 20);  // enemy
    add_bld(1, "mill", 1.0, 20, 24);
    add_bld(1, "mining_camp", 1.0, 24, 24);
    add_bld(1, "mining_camp", 1.0, 27, 24);
    add_bld(1, "mining_camp", 1.0, 30, 24);
    add_bld(1, "barracks", 1.0, 20, 28);
    const int extra_tc = add_bld(1, "town_center", 1.0, 34, 34);
    add_bld(1, "town_center", 0.2, 40, 34);  // incomplete TC
    sim.players[1].queue.clear();
    sim.players[1].town_queues.clear();
    sim.players[1].town_queues[extra_tc].push_back(ProdItem{"feudal_age", 30});

    env.pol.player = 1;
    env.pol.priority = "wood";
    const auto v1 = macro_observation(env, "v1");
    const auto v2 = macro_observation(env, "v2");
    const auto v2p = macro_observation(env, "v2_priority");
    const auto v2p_names = macro_observation_names("v2_priority");

    if (v1[12] != 4.0 / 10.0) return fail("v1 hunt_workers_over_10 changed");
    if (v2[idx_of(v2_names, "sheep_workers")] != 2.0) return fail("sheep_workers count");
    if (v2[idx_of(v2_names, "boar_workers")] != 1.0) return fail("boar_workers resume count");
    if (v2[idx_of(v2_names, "deer_workers")] != 1.0) return fail("deer_workers count");
    if (v2[idx_of(v2_names, "stone_workers")] != 2.0) return fail("stone_workers walk+return count");
    if (v2[idx_of(v2_names, "shore_fish_workers")] != 1.0) return fail("shore_fish_workers count");
    if (v2[idx_of(v2_names, "active_fishing_ships")] != 2.0) return fail("active_fishing_ships count");
    if (v2[idx_of(v2_names, "completed_lumber_camps")] != 2.0) return fail("completed_lumber_camps count");
    if (v2[idx_of(v2_names, "completed_mills")] != 1.0) return fail("completed_mills count");
    if (v2[idx_of(v2_names, "completed_mining_camps")] != 3.0) return fail("completed_mining_camps count");
    if (v2[idx_of(v2_names, "completed_barracks")] != 1.0) return fail("completed_barracks count");
    if (v2[idx_of(v2_names, "completed_town_centers")] != 2.0) return fail("completed_town_centers count");
    if (v2[idx_of(v2_names, "busy_town_centers")] != 1.0) return fail("busy_town_centers count");
    if (v2[idx_of(v2_names, "tc_queued_age")] != 1.0) return fail("secondary TC age queue flag");

    if (v2p[idx_of(v2p_names, "priority_balanced")] != 0.0 ||
        v2p[idx_of(v2p_names, "priority_food")] != 0.0 ||
        v2p[idx_of(v2p_names, "priority_wood")] != 1.0 ||
        v2p[idx_of(v2p_names, "priority_gold")] != 0.0)
        return fail("categorical priority ablation one-hot");

    // Player-2 seat observation parity
    env.pol.player = 2;
    const auto p2_v2 = macro_observation(env, "v2");
    if (p2_v2[idx_of(v2_names, "sheep_workers")] != 1.0 ||
        p2_v2[idx_of(v2_names, "active_fishing_ships")] != 1.0 ||
        p2_v2[idx_of(v2_names, "completed_lumber_camps")] != 1.0)
        return fail("player-2 observation failed to isolate owner=2");

    // Softmax logits + probabilities trace check
    std::vector<double> w_soft{0.5, -0.25, 1.0, 0.5};
    std::vector<double> phi_soft{1.0, 2.0};
    std::vector<int> leg_soft{0, 1};
    std::vector<double> logits, probs;
    softmax_logits_and_probabilities(w_soft.data(), 2, phi_soft.data(), leg_soft, 0, 2.0, logits, probs);
    auto tr = make_action_trace("ac@4", 7000, 20, 1, leg_soft, 0, ActionScoreKind::Probability, &probs, 0.0, &logits);
    if (!tr.has_logits || tr.logits.size() != 2 || std::abs(tr.logits[0] - 2.0) > 1e-12 ||
        std::abs(tr.logits[1] - 2.0) > 1e-12 || std::abs(tr.legal[0].value - 0.5) > 1e-12)
        return fail("softmax trace logits and probabilities");

    std::cout << "observation schemas v1/v2/v2_priority/v3/v3_priority and trace logits ok\n";
    return 0;
}

static int test_mdp_actions(const std::string& mechanics) {
    static const char* pinned[] = {
        "noop", "lumber_camp", "mill", "mining_camp", "barracks", "farm", "loom", "eco_tech",
        "age_building", "age_up", "priority_food", "priority_wood", "priority_gold", "priority_balanced",
        "priority_hunt", "priority_boar", "priority_berries", "priority_farm", "priority_fish",
        "train_villager", "house", "dock", "scout", "water_scout", "push_deer", "sheep_scout",
        "sheep_to_tc", "sheep_away", "garrison", "ungarrison", "attack_animal", "extra_tc",
        "delete_building", "fishing_ship", "transport_ship", "board_transport", "unload_transport",
        "trade_cart", "market_buy_food", "market_sell_food", "market_buy_wood", "market_sell_wood",
        "market_buy_stone", "market_sell_stone", "market_buy_food_500", "market_sell_food_500",
        "market_buy_wood_500", "market_sell_wood_500", "market_buy_stone_500", "market_sell_stone_500",
        "market_buy_food_1000", "market_sell_food_1000", "market_buy_wood_1000", "market_sell_wood_1000",
        "market_buy_stone_1000", "market_sell_stone_1000", "stone_wall", "closer_dropoff", "wonder",
    };
    const auto& names = macro_action_names();
    if (names.size() != 59) {
        std::cerr << "macro catalog has " << names.size() << " names\n";
        return 1;
    }
    std::string joined;
    for (int i = 0; i < 59; ++i) {
        if (names[i] != pinned[i]) {
            std::cerr << "macro catalog[" << i << "] is " << names[i] << "\n";
            return 1;
        }
        if (i > 0) joined.push_back('\n');
        joined += names[i];
    }
    if (sha256(joined) != "6b4bfcb60eef6f2c0be3028144a815ccfb294fc0a89fdc22b1bfc434e99b115a") {
        std::cerr << "macro catalog sha256 mismatch\n";
        return 1;
    }
    MacroEnv env(7000, 1800, 0.5, true, mechanics);
    const auto features = macro_features(env);
    if (env.interval != 20 || features.size() != 27 || features[0] != 1) return 1;
    const auto legal = env.legal_indices();
    if (legal.empty() || std::find(legal.begin(), legal.end(), 0) == legal.end()) return 1;
    for (int index : legal)
        if (index < 0 || index >= 59) return 1;
    Policy policy = Policy::prior_rule();
    if (policy.legal(env.sim, "not_in_catalog")) return 1;

    MacroEnv start(7000, 20, 0.5, true, mechanics, "", 2);
    start.enable_wonder(20);
    if (start.sim.victory_mode != "wonder_race" || !start.play_to_wonder || start.horizon != 20) return 1;
    for (int result : {-1, 0, 1}) {
        MacroEnv race = start;
        race.sim.players[1].age_completed_at[0] = 1;
        if (result >= 0) race.sim.players[1].wonder_done_at = 0;
        if (result <= 0) race.sim.players[2].wonder_done_at = 0;
        if (race.step(0) != result || !race.done || race.ret != result) return 1;
    }
    std::cout << "wonder race mdp revision pins 59 actions, 27 features, and race returns\n";
    return 0;
}

static int test_transport_crossing_water(const std::string& mechanics = "") {
    WorldMap world;
    world.width = 11;
    world.height = 11;
    const auto index = [&](int x, int y) { return y * world.width + x; };
    world.water.assign(world.width * world.height, 1);
    for (int y = 2; y <= 7; ++y)
        for (int x = 2; x <= 7; ++x) world.water[index(x, y)] = 0;
    // The nearest water tile is a pond on the home island. The sea meets
    // both home and a second island.
    world.water[index(3, 3)] = 1;
    world.water[index(9, 3)] = 0;
    auto eligible = world.transport_crossing_water({4, 4});
    if (eligible[index(3, 3)] || !eligible[index(1, 4)]) return 1;

    world.water[index(9, 3)] = 1;
    world.invalidate();
    eligible = world.transport_crossing_water({4, 4});
    if (std::any_of(eligible.begin(), eligible.end(), [](uint8_t x) { return x != 0; })) return 1;

    if (!mechanics.empty() && std::getenv("AOE_REAL_MAP_CACHE")) {
        for (const auto& [map_key, exp_x, exp_y] : std::vector<std::tuple<std::string, int, int>>{
                 {"pilgrims#0", 21, 68}, {"graupel#0", 63, 69}}) {
            Simulation sim(7000, 0.5, 120, 1, "none", -1, true, false, mechanics, map_key);
            const Unit* tr = nullptr;
            for (int id : sim.units.order) {
                const Unit* u = sim.units.get(id);
                if (u && u->owner == 1 && u->kind == "transport_ship") {
                    tr = u;
                    break;
                }
            }
            if (!tr) {
                std::cerr << map_key << ": missing spawned transport\n";
                return 1;
            }
            int tx = tile_coord(tr->position.x), ty = tile_coord(tr->position.y);
            auto cross = sim.world.transport_crossing_water(sim.villagers.get(sim.villagers.order.front())->position);
            if (!cross[ty * sim.world.width + tx] || tx != exp_x || ty != exp_y) {
                std::cerr << map_key << ": unexpected transport spawn (" << tx << "," << ty << ")\n";
                return 1;
            }
            std::cout << map_key << " transport spawn (" << tx << "," << ty << ") crossing=1\n";
        }
    }
    std::cout << "inferred transport spawn prefers water connecting two islands\n";
    return 0;
}

// Arena.rms places stone wall 117 on a ring for every player (includes/walls.inc). The saved
// scenario export of that ring was dropped, so a villager could walk through the enclosure.
static int test_imported_walls(const std::string& mechanics) {
    const int n = 20;
    const std::string water(n * n, '0');
    auto buildings = [](bool player2, bool gate_open) {
        std::ostringstream out;
        out << "[";
        bool first = true;
        int id = 1000;
        auto add = [&](const char* kind, int x, int y, int owner, int blocks) {
            if (!first) out << ",";
            first = false;
            out << "[" << id++ << ",\"" << kind << "\"," << x << "," << y << "," << owner << ",1,1," << blocks << "]";
        };
        for (int x = 6; x <= 14; ++x)
            for (int y : {6, 14}) {
                if (x == 10 && y == 6) add("stone_gate", x, y, 1, gate_open ? 0 : 1);
                else add("stone_wall", x, y, 1, 1);
            }
        for (int y = 7; y <= 13; ++y) {
            add("stone_wall", 6, y, 1, 1);
            add("stone_wall", 14, y, 1, 1);
        }
        if (player2) add("stone_wall", 1, 1, 2, 1);
        out << "]";
        return out.str();
    };
    auto table = [&](bool player2, bool gate_open) {
        std::ostringstream out;
        out << "{\"water\":\"" << water << "\",\"resources\":[],\"buildings\":" << buildings(player2, gate_open)
            << ",\"starts\":[[1,10,10]";
        if (player2) out << ",[2,10,4]";
        out << "],\"start_villagers\":1,\"start_scouts\":0}";
        return out.str();
    };
    const std::string cache_path = "/tmp/aoe2-wall-import-cache.json";
    {
        std::ofstream out(cache_path);
        out << "{\"1\":{\"arena#0\":" << table(false, false) << "},\"2\":{\"arena#0\":" << table(true, false)
            << ",\"arena_open#0\":" << table(true, true);
        auto asymmetric = table(true, true);
        asymmetric.pop_back();
        out << ",\"arena_asymmetric#0\":" << asymmetric
            << ",\"player_two_starting_units\":{\"villagers\":4,\"scouts\":1,\"transports\":0,\"fishing_ships\":0}}"
            << ",\"arena_missing#0\":" << table(false, false) << "}}";
    }
    if (setenv("AOE_REAL_MAP_CACHE", cache_path.c_str(), 1) != 0) return 1;

    auto outside = [](const Villager* villager) {
        int x = static_cast<int>(villager->position.x), y = static_cast<int>(villager->position.y);
        return x <= 6 || x >= 14 || y <= 6 || y >= 14;
    };
    auto enemy = [](const Simulation& sim) -> const Villager* {
        for (int id : sim.villagers.order) {
            const Villager* villager = sim.villagers.get(id);
            if (villager && villager->owner == 2) return villager;
        }
        return nullptr;
    };

    Simulation closed(7000, 0.5, n, 2, "none", 0, false, false, mechanics, "arena#0");
    closed.step();
    const Building* gate = nullptr;
    int owner2 = 0;
    for (int id : closed.world.buildings.order) {
        const Building* building = closed.world.buildings.get(id);
        if (!building) return 1;
        if (building->owner == 2) ++owner2;
        if (building->kind == "stone_gate") gate = building;
    }
    const Villager* foe = enemy(closed);
    if (!gate || !gate->blocks_movement || gate->position.x != 10 || gate->position.y != 6 || gate->width != 1 ||
        gate->owner != 1 || owner2 != 1 || !foe || !outside(foe) || closed.world.walkable({10, 6}) ||
        !find_path(closed.world, foe->position, {{10, 10}}).empty()) {
        std::cerr << "closed imported enclosure should stop the enemy villager\n";
        return 1;
    }

    Simulation open(7000, 0.5, n, 2, "none", 0, false, false, mechanics, "arena_open#0");
    const Villager* opener = enemy(open);
    auto route = opener ? find_path(open.world, opener->position, {{10, 10}}) : std::vector<Point>{};
    bool through_gate = false;
    for (const Point& step : route)
        if (step.x == 10 && step.y == 6) through_gate = true;
    const Building* open_gate = nullptr;
    for (int id : open.world.buildings.order) {
        const Building* building = open.world.buildings.get(id);
        if (building && building->kind == "stone_gate") open_gate = building;
    }
    if (!opener || !outside(opener) || !open_gate || open_gate->blocks_movement || route.empty() || !through_gate ||
        !open.world.walkable({10, 6}) || open.world.footprint_free({10, 6}, 1, 1, false)) {
        std::cerr << "open imported gate should be the only way through the enclosure\n";
        return 1;
    }

    Simulation asymmetric(7000, 0.5, n, 2, "none", 0, false, false, mechanics, "arena_asymmetric#0");
    const auto villagers = [&](int player) {
        return std::count_if(asymmetric.villagers.order.begin(), asymmetric.villagers.order.end(),
            [&](int id) { return asymmetric.villagers.get(id)->owner == player; });
    };
    const bool second_scout = std::any_of(asymmetric.units.order.begin(), asymmetric.units.order.end(),
        [&](int id) {
            const auto* unit = asymmetric.units.get(id);
            return unit->kind == "scout" && unit->owner == 2;
        });
    if (villagers(2) - villagers(1) != 3 || !second_scout) {
        std::cerr << "editor counts must come from the corresponding player\n";
        return 1;
    }
    bool missing_start_rejected = false;
    try {
        Simulation missing(7000, 0.5, n, 2, "none", 0, false, false, mechanics, "arena_missing#0");
    } catch (const std::runtime_error& error) {
        missing_start_rejected = std::string(error.what()).find("no Player 2 start") != std::string::npos;
    }
    if (!missing_start_rejected) return 1;

    Simulation solo(7000, 0.5, n, 1, "none", 0, false, false, mechanics, "arena#0");
    for (int id : solo.world.buildings.order) {
        const Building* building = solo.world.buildings.get(id);
        if (building && building->owner != 1) {
            std::cerr << "one-player export should keep player one's enclosure only\n";
            return 1;
        }
    }
    if (!solo.world.buildings.get(1000) || find_path(solo.world, {10, 4}, {{10, 10}}).empty() == false) {
        std::cerr << "one-player enclosure should still be closed\n";
        return 1;
    }
    std::cout << "imported walls and closed gates block the enclosure; an open gate does not\n";
    return 0;
}

static int test_dock_site_under_fog(const std::string& mechanics) {
    // The nearer 3x3 is unexplored. It is a dock only when that hidden ground is water.
    // The farther 3x3 is explored water beside seen land. Both observations match.
    auto prepare = [](Simulation& sim, bool near_water) {
        sim.world.resources = {};
        sim.world.amphibious.clear();
        std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
        const int width = sim.world.width;
        for (int y = 50; y <= 52; ++y)
            for (int x = 34; x <= 36; ++x) sim.world.water[y * width + x] = 1;
        if (near_water)
            for (int y = 32; y <= 34; ++y)
                for (int x = 34; x <= 36; ++x) sim.world.water[y * width + x] = 1;
        sim.world.invalidate();
        FogMap& fog = sim.players[1].fog;
        if (fog.explored.empty()) return false;
        std::fill(fog.explored.begin(), fog.explored.end(), 1);
        std::fill(fog.visible.begin(), fog.visible.end(), 0);
        for (int y = 32; y <= 34; ++y)
            for (int x = 34; x <= 36; ++x) fog.explored[y * width + x] = 0;
        return true;
    };
    Simulation water(7000, 0.5, 64, 1, "none", 0, true, false, mechanics);
    Simulation land = water;
    if (!prepare(water, true) || !prepare(land, false)) {
        std::cerr << "dock fog: fog missing\n";
        return 1;
    }
    if (water.players[1].fog.explored != land.players[1].fog.explored ||
        water.players[1].fog.visible != land.players[1].fog.visible) {
        std::cerr << "dock fog: observations differ\n";
        return 1;
    }
    Point water_site, land_site;
    if (!water.find_dock_site(1, water_site) || !land.find_dock_site(1, land_site)) {
        std::cerr << "dock fog: no site\n";
        return 1;
    }
    if (water_site.x != land_site.x || water_site.y != land_site.y || water_site.x != 34 || water_site.y != 50) {
        std::cerr << "unseen water changed the dock site: water (" << water_site.x << ", " << water_site.y
                  << ") land (" << land_site.x << ", " << land_site.y << ")\n";
        return 1;
    }
    Simulation open_water = water;
    Simulation open_land = land;
    open_water.fog_enabled = false;
    open_land.fog_enabled = false;
    Point open_water_site, open_land_site;
    if (!open_water.find_dock_site(1, open_water_site) || !open_land.find_dock_site(1, open_land_site) ||
        open_water_site.x != 34 || open_water_site.y != 32 || open_land_site.x != 34 || open_land_site.y != 50) {
        std::cerr << "full vision dock water (" << open_water_site.x << ", " << open_water_site.y << ") land ("
                  << open_land_site.x << ", " << open_land_site.y << ")\n";
        return 1;
    }
    std::cout << "dock sites ignore water the player has not seen\n";
    return 0;
}

static int test_land_build_site_under_fog(const std::string& mechanics, const char* kind, const char* label, int size) {
    // The nearer size x size patch is unexplored; the farther patch is explored open land.
    // Under fog both hidden-water and hidden-open-land fixtures must select the explored site.
    auto prepare = [&](Simulation& sim, bool near_land) {
        sim.world.resources = {};
        sim.units = {};
        sim.players[1].known = {};
        while (!sim.world.buildings.order.empty()) sim.world.buildings.erase(sim.world.buildings.order.back());
        std::fill(sim.world.water.begin(), sim.world.water.end(), 0);
        sim.world.amphibious.clear();
        sim.world.nofarm.clear();
        const int n = sim.world.width * sim.world.height;
        sim.world.unbuildable.assign(n, 1);
        const int width = sim.world.width;
        auto open = [&](int x, int y) { sim.world.unbuildable[y * width + x] = 0; };
        for (int y = 50; y < 50 + size; ++y)
            for (int x = 34; x < 34 + size; ++x) open(x, y);
        for (int y = 32; y < 32 + size; ++y)
            for (int x = 34; x < 34 + size; ++x) {
                if (near_land) open(x, y);
                else sim.world.water[y * width + x] = 1;
            }
        while (sim.villagers.order.size() > 1) sim.villagers.erase(sim.villagers.order.back());
        Villager* worker = sim.villagers.order.empty() ? nullptr : sim.villagers.get(sim.villagers.order.front());
        if (!worker) return false;
        worker->position = {33, 40};
        worker->mode = VMode::Idle;
        worker->target_id = -1;
        worker->resume_resource_id = -1;
        worker->path.clear();
        worker->carried_amount = 0;
        worker->has_carried = false;
        worker->has_retreat = false;
        sim.world.invalidate();
        FogMap& fog = sim.players[1].fog;
        if (fog.explored.empty()) return false;
        std::fill(fog.explored.begin(), fog.explored.end(), 1);
        std::fill(fog.visible.begin(), fog.visible.end(), 0);
        for (int y = 32; y < 32 + size; ++y)
            for (int x = 34; x < 34 + size; ++x) fog.explored[y * width + x] = 0;
        return true;
    };
    Simulation water(7000, 0.5, 64, 1, "none", 0, true, false, mechanics);
    Simulation land = water;
    if (!prepare(water, false) || !prepare(land, true)) {
        std::cerr << label << " fog: fixture is missing a villager or fog\n";
        return 1;
    }
    if (water.players[1].fog.explored != land.players[1].fog.explored ||
        water.players[1].fog.visible != land.players[1].fog.visible) {
        std::cerr << label << " fog: observations differ\n";
        return 1;
    }
    const Point from{34, 40};
    Point water_site, land_site;
    if (!water.find_build_site(from, kind, 24, 1, 1, water_site) ||
        !land.find_build_site(from, kind, 24, 1, 1, land_site)) {
        std::cerr << label << " fog: no site\n";
        return 1;
    }
    if (water_site.x != land_site.x || water_site.y != land_site.y || water_site.x != 34 || water_site.y != 50) {
        std::cerr << "unseen ground changed the " << label << " site: water (" << water_site.x << ", " << water_site.y
                  << ") land (" << land_site.x << ", " << land_site.y << ")\n";
        return 1;
    }
    Simulation open_water = water;
    Simulation open_land = land;
    open_water.fog_enabled = false;
    open_land.fog_enabled = false;
    Point open_water_site, open_land_site;
    if (!open_water.find_build_site(from, kind, 24, 1, 1, open_water_site) ||
        !open_land.find_build_site(from, kind, 24, 1, 1, open_land_site) ||
        open_water_site.x != 34 || open_water_site.y != 50 || open_land_site.x != 34 || open_land_site.y != 32) {
        std::cerr << "full vision " << label << " water (" << open_water_site.x << ", " << open_water_site.y
                  << ") land (" << open_land_site.x << ", " << open_land_site.y << ")\n";
        return 1;
    }
    std::cout << label << " sites ignore ground the player has not seen\n";
    return 0;
}

static int test_transport_herdables(const std::string& mechanics) {
    auto add_sheep = [](Simulation& sim, Point pos, int owner) {
        ResourceNode s;
        s.id = sim.next_entity_id++;
        s.kind = "sheep";
        s.position = pos;
        s.amount = 100;
        s.passable = true;
        s.mobile = "herd";
        s.alive = true;
        s.owner = owner;
        s.mode = "idle";
        sim.world.resources.set(s.id, s);
        return s.id;
    };

    // 1. Sheep walks to shore, embarks, stays protected while sailing, unloads onto far island, then can move/gather.
    Simulation sim(7000, 0.5, 64, 2, "none", 0, false, false, mechanics);
    sim.world.resources = {};
    sim.world.buildings = {};
    sim.world.amphibious.clear();
    const int w = sim.world.width, h = sim.world.height;
    sim.world.water.assign(w * h, 0);
    for (int y = 0; y < h; ++y)
        for (int x = 20; x <= 26; ++x) sim.world.water[y * w + x] = 1;
    sim.world.invalidate();

    Unit boat;
    boat.id = sim.next_entity_id++;
    boat.kind = "transport_ship";
    boat.owner = 1;
    boat.hp = boat.max_hp = 70;
    boat.position = {20, 30};
    sim.units.set(boat.id, boat);

    const int gaia_sheep = add_sheep(sim, {19, 30}, 0);
    const int enemy_sheep = add_sheep(sim, {19, 31}, 2);
    if (sim.embark_sheep(boat.id, gaia_sheep) || sim.approach_transport_sheep(boat.id, gaia_sheep)) {
        std::cerr << "gaia sheep should not board\n";
        return 1;
    }
    if (sim.embark_sheep(boat.id, enemy_sheep) || sim.approach_transport_sheep(boat.id, enemy_sheep)) {
        std::cerr << "enemy sheep should not board\n";
        return 1;
    }
    sim.world.resources.erase(gaia_sheep);
    sim.world.resources.erase(enemy_sheep);

    const int sheep_id = add_sheep(sim, {17, 30}, 1);
    Villager* enemy_v = nullptr;
    for (int vid : sim.villagers.order) {
        Villager* v = sim.villagers.get(vid);
        if (v && v->owner == 2) {
            v->position = {19, 31};
            v->mode = VMode::Idle;
            v->path.clear();
            enemy_v = v;
            break;
        }
    }
    Villager* p1_v = nullptr;
    for (int vid : sim.villagers.order) {
        Villager* v = sim.villagers.get(vid);
        if (v && v->owner == 1) {
            v->position = {19, 29};
            v->mode = VMode::Idle;
            v->path.clear();
            p1_v = v;
            break;
        }
    }
    if (!enemy_v || !p1_v) return 1;

    if (!sim.approach_transport_sheep(boat.id, sheep_id)) {
        std::cerr << "sheep boarding approach failed\n";
        return 1;
    }
    for (int i = 0; i < 20 && sim.world.resources.get(sheep_id)->mode == "boarding"; ++i) sim.step();
    ResourceNode* aboard_sheep = sim.world.resources.get(sheep_id);
    Unit* live_ship = sim.units.get(boat.id);
    if (!aboard_sheep || aboard_sheep->mode != "aboard" || !live_ship ||
        live_ship->sheep_passengers != std::vector<int>{sheep_id} || live_ship->passenger_count() != 1) {
        std::cerr << "sheep failed to embark\n";
        return 1;
    }
    if (sim.assign_gather(p1_v->id, sheep_id) || sim.move_sheep(sheep_id, {18, 30}, 1)) {
        std::cerr << "aboard sheep should reject gather and move orders\n";
        return 1;
    }
    for (int i = 0; i < 8; ++i) sim.step();
    if (sim.world.resources.get(sheep_id)->owner != 1 || sim.world.resources.get(sheep_id)->mode != "aboard") {
        std::cerr << "aboard sheep was converted or dislodged\n";
        return 1;
    }
    if (!sim.order_unload(boat.id)) {
        std::cerr << "order_unload with only sheep passenger failed\n";
        return 1;
    }
    for (int i = 0; i < 40 && sim.world.resources.get(sheep_id)->mode == "aboard"; ++i) sim.step();
    ResourceNode* landed_sheep = sim.world.resources.get(sheep_id);
    live_ship = sim.units.get(boat.id);
    if (!landed_sheep || landed_sheep->mode != "idle" || landed_sheep->position.x < 27 ||
        !live_ship || live_ship->has_passengers()) {
        std::cerr << "sheep failed to unload on far shore x=" << (landed_sheep ? landed_sheep->position.x : -1) << "\n";
        return 1;
    }
    p1_v->position = {28, 30};
    if (!sim.move_sheep(sheep_id, {29, 30}, 1) || !sim.assign_gather(p1_v->id, sheep_id)) {
        std::cerr << "landed sheep should accept move and gather\n";
        return 1;
    }

    auto add_villager = [](Simulation& sim, Point pos, int owner) {
        Villager v;
        v.id = sim.next_entity_id++;
        v.position = pos;
        v.owner = owner;
        v.mode = VMode::Idle;
        sim.villagers.set(v.id, v);
        return sim.villagers.get(v.id);
    };
    auto add_scout = [](Simulation& sim, Point pos, int owner) {
        Unit u;
        u.id = sim.next_entity_id++;
        u.kind = "scout";
        u.position = pos;
        u.hp = u.max_hp = 45;
        u.owner = owner;
        u.mode = "idle";
        sim.units.set(u.id, u);
        return sim.units.get(u.id);
    };
    auto set_transport_cap = [](Json& mech, double cap) {
        for (auto& kv1 : mech.o) {
            if (kv1.first != "extensions") continue;
            for (auto& kv2 : kv1.second.o) {
                if (kv2.first != "transport_ship") continue;
                for (auto& kv3 : kv2.second.o) {
                    if (kv3.first == "capacity") kv3.second.n = cap;
                }
            }
        }
    };

    // 2. Enforce upper bound of at most 20 total passengers across villagers + scouts + herdables.
    Simulation cap_sim(7000, 0.5, 64, 1, "none", 0, false, false, mechanics);
    cap_sim.world.resources = {};
    cap_sim.world.buildings = {};
    cap_sim.world.amphibious.clear();
    cap_sim.world.water.assign(cap_sim.world.width * cap_sim.world.height, 0);
    for (int y = 0; y < cap_sim.world.height; ++y)
        for (int x = 30; x <= 34; ++x) cap_sim.world.water[y * cap_sim.world.width + x] = 1;
    cap_sim.world.invalidate();
    set_transport_cap(cap_sim.mechanics, 30.0);
    if (cap_sim.transport_capacity() != 20) {
        std::cerr << "transport_capacity must stay capped at <= 20, got " << cap_sim.transport_capacity() << "\n";
        return 1;
    }
    Unit cap_ship;
    cap_ship.id = cap_sim.next_entity_id++;
    cap_ship.kind = "transport_ship";
    cap_ship.owner = 1;
    cap_ship.hp = cap_ship.max_hp = 70;
    cap_ship.position = {30, 30};
    cap_sim.units.set(cap_ship.id, cap_ship);

    int boarded = 0;
    for (int i = 0; i < 12; ++i) {
        Villager* v = add_villager(cap_sim, {29, 30}, 1);
        if (!v || !cap_sim.embark(cap_ship.id, v->id)) {
            std::cerr << "villager embark failed at " << i << "\n";
            return 1;
        }
        ++boarded;
    }
    Unit* sc = add_scout(cap_sim, {29, 30}, 1);
    if (!sc || !cap_sim.embark_unit(cap_ship.id, sc->id)) {
        std::cerr << "scout embark failed\n";
        return 1;
    }
    ++boarded;
    for (int i = 0; i < 7; ++i) {
        int s = add_sheep(cap_sim, {29, 30}, 1);
        if (!cap_sim.embark_sheep(cap_ship.id, s)) {
            std::cerr << "sheep embark failed at " << i << "\n";
            return 1;
        }
        ++boarded;
    }
    Unit* full_ship = cap_sim.units.get(cap_ship.id);
    if (boarded != 20 || !full_ship || full_ship->passenger_count() != 20) {
        std::cerr << "expected 20 passengers total, got " << (full_ship ? full_ship->passenger_count() : -1) << "\n";
        return 1;
    }
    const int extra_sheep = add_sheep(cap_sim, {29, 30}, 1);
    Villager* extra_v = add_villager(cap_sim, {29, 30}, 1);
    Unit* extra_sc = add_scout(cap_sim, {29, 30}, 1);
    if (cap_sim.embark_sheep(cap_ship.id, extra_sheep) || cap_sim.approach_transport_sheep(cap_ship.id, extra_sheep) ||
        cap_sim.embark(cap_ship.id, extra_v->id) || cap_sim.approach_transport(cap_ship.id, extra_v->id) ||
        cap_sim.embark_unit(cap_ship.id, extra_sc->id) || cap_sim.approach_transport_unit(cap_ship.id, extra_sc->id) ||
        full_ship->passenger_count() != 20) {
        std::cerr << "21st passenger bypassed the 20-passenger ship cap\n";
        return 1;
    }

    // 3. Macro actions board_transport and unload_transport also board and unload herdables within capacity.
    Simulation pol_sim(7000, 0.5, 64, 1, "none", 0, false, false, mechanics);
    pol_sim.world.resources = {};
    pol_sim.world.buildings = {};
    pol_sim.world.amphibious.clear();
    pol_sim.world.water.assign(pol_sim.world.width * pol_sim.world.height, 0);
    for (int y = 0; y < pol_sim.world.height; ++y)
        for (int x = 20; x <= 25; ++x) pol_sim.world.water[y * pol_sim.world.width + x] = 1;
    pol_sim.world.invalidate();
    pol_sim.units = {};
    pol_sim.villagers = {};
    Unit pship;
    pship.id = pol_sim.next_entity_id++;
    pship.kind = "transport_ship";
    pship.owner = 1;
    pship.hp = pship.max_hp = 70;
    pship.position = {20, 20};
    pol_sim.units.set(pship.id, pship);
    const int pv_id = add_villager(pol_sim, {19, 20}, 1)->id;
    int ps1 = add_sheep(pol_sim, {19, 20}, 1);
    int ps2 = add_sheep(pol_sim, {18, 20}, 1);
    Policy pol = Policy::prior_rule();
    pol.ferry_passengers = 3;
    pol.ferry_wait_villagers = 0;
    if (!pol.legal(pol_sim, "board_transport") || !pol.execute(pol_sim, "board_transport")) {
        std::cerr << "policy board_transport failed for villager + sheep\n";
        return 1;
    }
    for (int i = 0; i < 12 && pol_sim.world.resources.get(ps2)->mode == "boarding"; ++i) pol_sim.step();
    Unit* loaded = pol_sim.units.get(pship.id);
    Villager* pv = pol_sim.villagers.get(pv_id);
    if (!loaded || loaded->passengers.size() != 1 || loaded->sheep_passengers.size() != 2 ||
        loaded->passenger_count() != 3 || !pv || pv->mode != VMode::Aboard) {
        std::cerr << "policy board_transport did not board villager and both sheep\n";
        return 1;
    }
    if (!pol.legal(pol_sim, "unload_transport") || !pol.execute(pol_sim, "unload_transport")) {
        std::cerr << "policy unload_transport failed\n";
        return 1;
    }
    for (int i = 0; i < 40 && loaded->has_passengers(); ++i) pol_sim.step();
    if (loaded->has_passengers() || pol_sim.world.resources.get(ps1)->position.x < 26 ||
        pol_sim.world.resources.get(ps2)->position.x < 26) {
        std::cerr << "policy unload_transport did not land herdables\n";
        return 1;
    }

    std::cout << "herdables board, sail, respect the 20-passenger cap, and unload\n";
    return 0;
}

// This check uses the saved Stranded editor map; the unit positions represent
// a later moment after a first passenger has already been ferried.
static int test_ferry_origin_on_stranded(const std::string& mechanics) {
    Simulation sim(7000, 0.5, 132, 1, "none", 0, false, false, mechanics, "stranded#0");
    if (sim.villagers.order.size() < 2) return 1;
    Villager* villager = sim.villagers.get(sim.villagers.order.front());
    const Point anchor = villager->position;
    Point site;
    if (!sim.find_build_site(anchor, "town_center", 16, 1, 0, site, &anchor)) {
        std::cerr << "no starting-island Town Center site\n";
        return 1;
    }
    int town = sim.construct("town_center", site, {villager->id}, 1);
    if (town < 0) return 1;
    sim.world.buildings.get(town)->progress = 1;
    sim.world.invalidate();
    sim.world.recompute_blocked();
    sim.world.recompute_regions();
    WorldMap& w = sim.world;
    const int W = w.width, H = w.height;
    auto region = [&](int x, int y) {
        return w.in_bounds_xy(x, y) ? w.region[y * W + x] : -1;
    };
    const int home = region(static_cast<int>(anchor.x), static_cast<int>(anchor.y));
    if (home < 0) return 1;
    // The largest land region is the mainland on this editor map.
    std::unordered_map<int, int> sizes;
    for (int r : w.region) if (r >= 0 && r != home) ++sizes[r];
    int mainland = -1, largest = 0;
    for (const auto& [r, size] : sizes) if (size > largest) { mainland = r; largest = size; }
    if (mainland < 0 || largest < 1000) return 1;
    Point water{-1, -1}, shore{-1, -1};
    for (int y = 0; y < H && water.x < 0; ++y) for (int x = 0; x < W && water.x < 0; ++x) {
        if (!w.sail_at(x, y)) continue;
        const int dx[] = {1, -1, 0, 0}, dy[] = {0, 0, 1, -1};
        for (int k = 0; k < 4; ++k) if (region(x + dx[k], y + dy[k]) == mainland) {
            water = {double(x), double(y)};
            shore = {double(x + dx[k]), double(y + dy[k])};
            break;
        }
    }
    if (water.x < 0) return 1;
    Unit* ship = nullptr;
    for (int id : sim.units.order) {
        Unit* u = sim.units.get(id);
        if (u && u->owner == 1 && u->kind == "transport_ship") { ship = u; break; }
    }
    if (!ship) return 1;
    ship->position = water;
    sim.villagers.get(sim.villagers.order[1])->position = shore;
    Policy policy = Policy::boom_rule();
    policy.choose_for_ferry = true;
    policy.landing_samples = W * H;
    policy.landing_min_trees = 1;
    policy.landing_min_gold = policy.landing_min_stone = 100000;
    Point destination;
    Policy::LandingLog log;
    if (policy.choose_landing(sim, *ship, destination, log) != 1) {
        std::cerr << "ferry failed to find the mainland after its first landing\n";
        return 1;
    }
    bool adjacent_mainland = false;
    const int dx[] = {1, -1, 0, 0}, dy[] = {0, 0, 1, -1};
    for (int k = 0; k < 4; ++k)
        adjacent_mainland |= region(static_cast<int>(destination.x) + dx[k],
                                   static_cast<int>(destination.y) + dy[k]) == mainland;
    if (!adjacent_mainland) {
        std::cerr << "ferry chose a different shore instead of the mainland\n";
        return 1;
    }
    // Exercise the real ferry decision and unload commands, rather than only
    // checking the destination returned by the helper.
    if (!policy.ferry_destination_ok(sim, *ship)) {
        std::cerr << "ferry gate rejected the mainland\n";
        return 1;
    }
    {
        Simulation pickup = sim;
        Policy ferry_policy = policy;
        ferry_policy.villagers_kept_at_main = 0;
        Building dock;
        dock.id = pickup.next_entity_id++;
        dock.kind = "dock";
        dock.owner = 1;
        dock.position = anchor;
        dock.blocks_movement = false;
        pickup.world.buildings.set(dock.id, dock);
        for (int id : pickup.villagers.order) {
            Villager* v = pickup.villagers.get(id);
            v->mode = VMode::Idle;
            v->target_id = -1;
        }
        const int landed_worker = pickup.villagers.order[1];
        PolicyTestAccess::ferry(ferry_policy, pickup);
        if (pickup.villagers.get(landed_worker)->mode == VMode::Boarding ||
            pickup.villagers.get(landed_worker)->mode == VMode::Aboard) {
            std::cerr << "ferry reboarded the worker already on its destination\n";
            return 1;
        }
        const Unit* returning = pickup.units.get(ship->id);
        if (!returning || returning->mode == "idle") {
            const bool can_meet = pickup.ship_meet(ship->id, anchor);
            std::cerr << "empty ferry did not go back for workers on the home island; "
                      << "direct ship-meet=" << can_meet << " ships=" << pickup.units.order.size()
                      << " villagers=" << pickup.villagers.order.size()
                      << " cache=" << ferry_policy.ferry_ok_cached
                      << " remote mode=" << static_cast<int>(pickup.villagers.get(landed_worker)->mode)
                      << " onboard=" << returning->passenger_count()
                      << " board attempts=" << pickup.commands["transport:board"][0]
                      << " guard=" << pickup.v11_guard << " ship hp=" << returning->hp
                      << " completed tc=" << (pickup.completed_kind(1, "town_center") != nullptr)
                      << " dock=" << (pickup.completed_kind(1, "dock") != nullptr)
                      << " no-path=" << pickup.rejects["transport:board|no_path"]
                      << " full=" << pickup.rejects["transport:board|ship_full"] << "\n";
            return 1;
        }
        bool boarded = false, delivered = false;
        const int waiting = pickup.villagers.order.front();
        for (int i = 0; i < 2000 && !delivered; ++i) {
            if (i % 4 == 0) PolicyTestAccess::ferry(ferry_policy, pickup);
            pickup.step();
            const Villager* v = pickup.villagers.get(waiting);
            boarded = boarded || v->mode == VMode::Aboard;
            Point tile = tile_of(v->position);
            delivered = boarded && v->mode != VMode::Aboard &&
                        region(static_cast<int>(tile.x), static_cast<int>(tile.y)) == mainland;
        }
        if (!delivered) {
            std::cerr << "ferry did not deliver a waiting worker after returning to the home island\n";
            return 1;
        }
    }
    villager->mode = VMode::Aboard;
    villager->position = ship->position;
    villager->target_id = ship->id;
    ship->passengers.push_back(villager->id);
    if (!policy.ferry_unload(sim, *ship)) {
        std::cerr << "ferry could not order an unload on the mainland\n";
        return 1;
    }
    for (int i = 0; i < 200 && villager->mode == VMode::Aboard; ++i) sim.step();
    const Point landed = tile_of(villager->position);
    if (villager->mode == VMode::Aboard ||
        region(static_cast<int>(landed.x), static_cast<int>(landed.y)) != mainland) {
        std::cerr << "ferry passenger did not disembark on the mainland\n";
        return 1;
    }
    std::cout << "ferry can return to the mainland after the first passenger lands\n";
    return 0;
}

static int test_tier1_civs(const std::string& mechanics) {
    auto mk = [&](const std::string& civ) {
        default_civ() = civ;
        Simulation sim(7000, 0.5, 96, 1, "none", 0, false, false, mechanics);
        default_civ() = "generic";
        return sim;
    };
    // Persians: +50 food, +50 wood at start
    {
        Simulation gen = mk("generic");
        Simulation per = mk("persians");
        double diff_food = per.players[1].stock[(int)Resource::Food] - gen.players[1].stock[(int)Resource::Food];
        double diff_wood = per.players[1].stock[(int)Resource::Wood] - gen.players[1].stock[(int)Resource::Wood];
        if (std::abs(diff_food - 50) > 0.5 || std::abs(diff_wood - 50) > 0.5) {
            std::cerr << "Persians start bonus wrong: food+" << diff_food << " wood+" << diff_wood << "\n";
            return 1;
        }
    }
    // Italians: feudal_age costs 85% of generic
    {
        Simulation sim = mk("generic");
        sim.players[1].civ = "italians";
        Json base_cost = sim.research_cost("feudal_age", 0);  // player 0 = no civ modifier
        Json ital_cost = sim.research_cost("feudal_age", 1);
        double base_food = base_cost["food"].n;
        double ital_food = ital_cost["food"].n;
        double expected = std::round(base_food * 0.85);
        if (std::abs(ital_food - expected) > 0.5) {
            std::cerr << "Italians age-up cost wrong: " << ital_food << " vs expected " << expected << "\n";
            return 1;
        }
    }
    // Byzantines: imperial_age costs 67% of generic (from castle age)
    {
        Simulation sim = mk("generic");
        sim.players[1].civ = "byzantines";
        sim.players[1].age = "castle";
        Json base_cost = sim.research_cost("imperial_age", 0);
        Json byz_cost = sim.research_cost("imperial_age", 1);
        double expected = std::round(base_cost["food"].n * 0.67);
        if (std::abs(byz_cost["food"].n - expected) > 0.5) {
            std::cerr << "Byzantines imperial cost wrong: " << byz_cost["food"].n << " vs " << expected << "\n";
            return 1;
        }
    }
    // Malay: feudal_age research time is 60% of generic
    {
        Simulation sim = mk("generic");
        sim.players[1].civ = "malay";
        double base_time = sim.mechanics["research"]["feudal_age"]["time"].n;
        double expected = base_time * 0.6;
        sim.players[1].stock[(int)Resource::Food] = 999999;
        sim.players[1].stock[(int)Resource::Wood] = 999999;
        // Place two completed buildings (barracks + mill) so age_requirements_met passes
        for (const auto& kv : std::vector<std::pair<std::string, int>>{{"barracks", 3}, {"mill", 2}}) {
            Building b;
            b.id = sim.next_entity_id++;
            b.kind = kv.first;
            b.position = {30.0 + (b.id % 10) * 5.0, 30.0};
            b.width = kv.second; b.height = kv.second;
            b.owner = 1; b.progress = 1.0; b.hp = 1;
            sim.world.buildings.set(b.id, std::move(b));
        }
        sim.world.invalidate();
        if (!sim.queue_research_impl("feudal_age", 1, 0) || sim.players[1].queue.empty()) {
            std::cerr << "Malay: queue_research_impl failed\n"; return 1;
        }
        double got = sim.players[1].queue[0].remaining;
        if (std::abs(got - expected) > 0.5) {
            std::cerr << "Malay feudal time wrong: " << got << " vs " << expected << "\n";
            return 1;
        }
    }
    // Saracens: market building costs 75 wood
    {
        Simulation sim = mk("generic");
        sim.players[1].civ = "saracens";
        Json mc = sim.building_cost("market", 1);
        double wood = mc["wood"].n;
        if (std::abs(wood - 75) > 0.5) {
            std::cerr << "Saracens market wood cost wrong: " << wood << "\n";
            return 1;
        }
    }
    // Spanish: on_research_gold = +20 per research
    {
        Simulation sim = mk("spanish");
        double gold_before = sim.players[1].stock[(int)Resource::Gold];
        sim.players[1].stock[(int)Resource::Food] = 999999;
        sim.players[1].stock[(int)Resource::Wood] = 999999;
        sim.queue_research_impl("loom", 1, 0);
        // Run steps until loom is done (loom takes ~25s; tick_seconds=0.5 → ≤60 steps)
        for (int i = 0; i < 120 && sim.players[1].techs.find("loom") == sim.players[1].techs.end(); ++i)
            sim.step();
        bool loom_done = sim.players[1].techs.count("loom") > 0;
        double gold_after = sim.players[1].stock[(int)Resource::Gold];
        const Json& loom_spec = sim.mechanics["research"]["loom"];
        double loom_gold_cost = loom_spec["cost"].has("gold") ? loom_spec["cost"]["gold"].n : 0;
        double expected_gold = gold_before - loom_gold_cost + 20;
        if (!loom_done || std::abs(gold_after - expected_gold) > 0.5) {
            std::cerr << "Spanish on_research_gold: loom_done=" << loom_done
                      << " gold=" << gold_after << " expected=" << expected_gold << "\n";
            return 1;
        }
    }
    std::cout << "Tier-1 civs: Persians start stock, Italians/Byzantines age cost, Malay time, Saracens market, Spanish research gold\n";
    return 0;
}

static int test_tier2_civs(const std::string& mechanics) {
    auto mk = [&](const std::string& civ) {
        default_civ() = civ;
        Simulation sim(7001, 0.5, 96, 1, "none", 0, false, false, mechanics);
        default_civ() = "generic";
        return sim;
    };
    // Vikings: wheelbarrow costs 0
    {
        Simulation sim = mk("generic");
        sim.players[1].civ = "vikings";
        Json vc = sim.research_cost("wheelbarrow", 1);
        double food = vc.has("food") ? vc["food"].n : 0;
        double wood = vc.has("wood") ? vc["wood"].n : 0;
        if (food != 0 || wood != 0) {
            std::cerr << "Vikings wheelbarrow cost wrong: food=" << food << " wood=" << wood << "\n";
            return 1;
        }
    }
    // Hindustanis: villager costs 92% food in dark age
    {
        Simulation sim = mk("hindustanis");
        double base_food = sim.mechanics["villager"]["cost"]["food"].n;
        double expected = std::round(base_food * 0.92);
        sim.players[1].stock[(int)Resource::Food] = 999999;
        double before = sim.players[1].stock[(int)Resource::Food];
        sim.queue_villager(1);
        double after = sim.players[1].stock[(int)Resource::Food];
        double paid = before - after;
        if (std::abs(paid - expected) > 0.5) {
            std::cerr << "Hindustanis villager cost wrong: paid=" << paid << " expected=" << expected << "\n";
            return 1;
        }
    }
    // Malians: mill costs 85% wood
    {
        Simulation sim = mk("generic");
        sim.players[1].civ = "malians";
        double base_wood = sim.mechanics["buildings"]["mill"]["cost"]["wood"].n;
        double expected = std::round(base_wood * 0.85);
        Json mc = sim.building_cost("mill", 1);
        double got = mc["wood"].n;
        if (std::abs(got - expected) > 0.5) {
            std::cerr << "Malians mill wood cost wrong: " << got << " vs " << expected << "\n";
            return 1;
        }
    }
    // Japanese: lumber_camp costs 50% wood
    {
        Simulation sim = mk("generic");
        sim.players[1].civ = "japanese";
        double base_wood = sim.mechanics["buildings"]["lumber_camp"]["cost"]["wood"].n;
        double expected = std::round(base_wood * 0.5);
        Json jc = sim.building_cost("lumber_camp", 1);
        double got = jc["wood"].n;
        if (std::abs(got - expected) > 0.5) {
            std::cerr << "Japanese lumber_camp wood cost wrong: " << got << " vs " << expected << "\n";
            return 1;
        }
    }
    // Ethiopians: feudal_age completion grants 100 food + 100 gold
    {
        Simulation sim = mk("ethiopians");
        sim.players[1].stock[(int)Resource::Food] = 999999;
        sim.players[1].stock[(int)Resource::Wood] = 999999;
        for (const auto& kv : std::vector<std::pair<std::string, int>>{{"barracks", 3}, {"mill", 2}}) {
            Building b;
            b.id = sim.next_entity_id++;
            b.kind = kv.first;
            b.position = {30.0 + (b.id % 10) * 5.0, 30.0};
            b.width = kv.second; b.height = kv.second;
            b.owner = 1; b.progress = 1.0; b.hp = 1;
            sim.world.buildings.set(b.id, std::move(b));
        }
        sim.world.invalidate();
        sim.queue_research_impl("feudal_age", 1, 0);
        double food_before = sim.players[1].stock[(int)Resource::Food];
        double gold_before = sim.players[1].stock[(int)Resource::Gold];
        for (int i = 0; i < 400 && sim.players[1].age != "feudal"; ++i) sim.step();
        bool advanced = sim.players[1].age == "feudal";
        double food_delta = sim.players[1].stock[(int)Resource::Food] - food_before;
        double gold_delta = sim.players[1].stock[(int)Resource::Gold] - gold_before;
        // We expect +100 food and +100 gold from the civ bonus (food also decreases from age-up cost)
        if (!advanced || food_delta < 99.5 || gold_delta < 99.5) {
            std::cerr << "Ethiopians age grant wrong: advanced=" << advanced
                      << " food_delta=" << food_delta << " gold_delta=" << gold_delta << "\n";
            return 1;
        }
    }
    std::cout << "Tier-2 civs: Vikings free tech, Hindustanis vill cost, Malians/Japanese building wood, Ethiopians age grant\n";
    return 0;
}

static int test_sarsa_trace_decay() {
    std::vector<double> trace(4, 0.0);
    accumulate_sarsa_trace(trace, 0, {2.0, 4.0}, 0.25);
    accumulate_sarsa_trace(trace, 1, {1.0, 3.0}, 0.25);
    if (trace != std::vector<double>{0.5, 1.0, 1.0, 3.0}) {
        std::cerr << "SARSA trace failed to decay the unselected action\n";
        return 1;
    }
    accumulate_sarsa_trace(trace, 0, {2.0, 4.0}, 0.25);
    if (trace != std::vector<double>{2.125, 4.25, 0.25, 0.75}) {
        std::cerr << "SARSA trace failed to accumulate after revisiting an action\n";
        return 1;
    }
    accumulate_sarsa_trace(trace, 1, {1.0, 3.0}, 0.0);
    if (trace != std::vector<double>{0.0, 0.0, 1.0, 3.0}) {
        std::cerr << "SARSA lambda=0 failed to retain only the current action features\n";
        return 1;
    }
    std::cout << "SARSA traces decay across all actions and clear with lambda=0\n";
    return 0;
}

static int test_conquest_defects(const std::string& mechanics_path) {
    const std::string mech_path = "/tmp/aoe2-conquest-bug-mechanics.json";
    const std::string cache_path = "/tmp/aoe2-conquest-bug-cache.json";
    struct Temp {
        std::string path;
        ~Temp() {
            if (!path.empty()) std::remove(path.c_str());
        }
    } mech_file{mech_path}, cache_file{cache_path};
    {
        std::ofstream out(mech_path);
        out << R"({
          "starting_state": {"food": 200, "wood": 200, "gold": 100, "stone": 200, "villagers": 3, "scouts": 0},
          "victory": {"default_countdown_key": "standard", "countdown_s_by_map": {"standard": 200}},
          "extensions": {"market_trade": {"start_rate": {}}},
          "villager": {"hp": 25, "armor_melee": 0, "armor_pierce": 0, "los": 2, "speed": 0.8,
                       "attack": 3, "reload": 2, "melee_reach_assumed": 1, "hunt_range_assumed": 1},
          "scout": {"hp": 45, "los": {"dark": 4}, "attack": {"dark": 3}, "speed": {"dark": 1}},
          "tc": {"range": 1},
          "animal_ai_assumed": {"wander_radius_assumed": 3, "wander_pause_s_assumed": 2,
                                "deer_flee_trigger": 2, "deer_flee_distance": 4,
                                "deer_stay_s": 2, "deer_return_prob_per_s": 0.2,
                                "unit_separation": 0.1},
          "buildings": {"town_center": {"hp": 2400, "los": 2, "population": 5},
                        "house": {"hp": 900, "los": 1, "population": 5}},
          "resources": {"sheep": {"los_owned": 2, "amount": 100, "passable": true, "hp": 7},
                        "deer": {"amount": 140, "passable": true, "hp": 25, "armor_pierce": 0,
                                 "speed_walk": 0.4, "speed_run": 0.9}}
        })";
        if (!out) return 1;
    }
    constexpr int side = 40;
    const std::string land(side * side, '0');
    auto tc = [](int id, int x, int y, int owner) {
        return "[" + std::to_string(id) + ",\"town_center\"," + std::to_string(x) + "," + std::to_string(y) + "," +
               std::to_string(owner) + ",4,4]";
    };
    std::ostringstream eight_buildings, eight_starts;
    for (int pid = 1; pid <= 8; ++pid) {
        if (pid > 1) {
            eight_buildings << ",";
            eight_starts << ",";
        }
        int x = ((pid - 1) % 4) * 5;
        int y = ((pid - 1) / 4) * 5;
        eight_buildings << tc(1000 + pid, x, y, pid);
        eight_starts << "[" << pid << "," << x << "," << y << "]";
    }
    {
        std::ofstream out(cache_path);
        out << "{\"1\":{\"solo#0\":{\"water\":\"" << land
            << "\",\"resources\":[],\"buildings\":[" << tc(1000, 0, 0, 1)
            << "],\"starts\":[[1,0,0]],\"start_villagers\":1,\"start_scouts\":0}},\"2\":{\"pair#0\":{\"water\":\"" << land
            << "\",\"resources\":[],\"buildings\":[" << tc(1000, 0, 0, 1) << "," << tc(1001, 36, 36, 2)
            << "],\"starts\":[[1,0,0],[2,36,36]],\"start_villagers\":1,\"start_scouts\":0}},\"8\":{\"eight#0\":{\"water\":\""
            << land << "\",\"resources\":[],\"buildings\":[" << eight_buildings.str() << "],\"starts\":["
            << eight_starts.str() << "],\"start_villagers\":1,\"start_scouts\":0}}}";
        if (!out) return 1;
    }
    if (setenv("AOE_REAL_MAP_CACHE", cache_path.c_str(), 1) != 0) return 1;
    const std::string mech = mech_path;
    (void)mechanics_path;

    Simulation sim(1, 0.5, side, 2, "none", 0, true, false, mech, "pair#0");
    sim.victory_mode = "none";
    Villager* own = nullptr;
    Villager* other = nullptr;
    for (int id : sim.villagers.order) {
        Villager* v = sim.villagers.get(id);
        if (v->owner == 1) own = v;
        if (v->owner == 2) other = v;
    }
    if (!own || !other) {
        std::cerr << "pair map did not spawn both villagers\n";
        return 1;
    }
    const double hp = own->hp;
    const VMode mode = own->mode;
    const double cd = own->attack_cd;
    if (sim.attack(own->id, own->id) || own->hp != hp || own->mode != mode || own->attack_cd != cd) {
        std::cerr << "self attack was accepted or changed the villager\n";
        return 1;
    }
    Unit scout;
    scout.id = sim.next_entity_id++;
    scout.kind = "scout";
    scout.owner = 1;
    scout.hp = scout.max_hp = 45;
    scout.position = own->position;
    sim.units.set(scout.id, scout);
    if (sim.attack(own->id, scout.id) || own->mode != mode || own->attack_cd != cd) {
        std::cerr << "attack on an owned scout was accepted\n";
        return 1;
    }
    other->position = own->position;
    if (!sim.attack(own->id, other->id)) {
        std::cerr << "hostile villager attack was rejected\n";
        return 1;
    }
    own->attack_cd = 0;
    const double other_hp = other->hp;
    sim.villager_attack(*own, 0.5);
    Villager* struck = sim.villagers.get(other->id);
    if (!struck || !(struck->hp < other_hp)) {
        std::cerr << "hostile attack did no damage\n";
        return 1;
    }
    own = sim.villagers.get(own->id);
    own->mode = VMode::Attack;
    own->target_id = own->id;
    own->attack_cd = 0;
    const double after = own->hp;
    sim.villager_attack(*own, 0.5);
    if (sim.villagers.get(own->id)->hp != after) {
        std::cerr << "an in-progress self attack still dealt damage\n";
        return 1;
    }
    ResourceNode deer;
    deer.id = sim.next_entity_id++;
    deer.kind = "deer";
    deer.owner = 0;
    deer.alive = true;
    deer.hp = deer.max_hp = 25;
    deer.amount = 140;
    deer.position = own->position;
    sim.world.resources.set(deer.id, deer);
    if (!sim.attack(own->id, deer.id)) {
        std::cerr << "hunting attack was rejected\n";
        return 1;
    }
    sim.victory_mode = "wonder_race";
    if (sim.attack(own->id, other->id)) {
        std::cerr << "wonder race accepted player combat\n";
        return 1;
    }

    if (sim.players[1].known_buildings.contains(1001)) {
        std::cerr << "player 1 saw the unexplored enemy town center\n";
        return 1;
    }
    own = sim.villagers.get(own->id);
    own->position = sim.world.buildings.get(1001)->center();
    sim.update_fog();
    const KnownBuilding* seen = sim.players[1].known_buildings.get(1001);
    if (!seen || !seen->visible || seen->progress < 1) {
        std::cerr << "scouting did not record the enemy town center\n";
        return 1;
    }
    const double remembered = seen->progress;
    own->position = {1, 1};
    sim.world.buildings.get(1001)->progress = 0.2;
    sim.update_fog();
    seen = sim.players[1].known_buildings.get(1001);
    if (!seen || seen->visible || seen->progress != remembered) {
        std::cerr << "fog replaced a remembered building with its live progress\n";
        return 1;
    }
    Building house;
    house.id = sim.next_entity_id++;
    house.kind = "house";
    house.owner = 2;
    house.position = {36, 36};
    house.width = house.height = 2;
    house.progress = 1;
    house.hp = 900;
    sim.world.buildings.set(house.id, house);
    sim.update_fog();
    if (sim.players[1].known_buildings.contains(house.id)) {
        std::cerr << "a building raised in the fog appeared in the player view\n";
        return 1;
    }

    auto fail_create = [&](int players, const char* map, const char* snippet) {
        void* match = aoe_live_create(1, 0.5, players, side, map, 1, 0, "parametric", mech.c_str());
        if (match) {
            aoe_live_destroy(match);
            std::cerr << "player count " << players << " on " << map << " started a match\n";
            return false;
        }
        const std::string err = aoe_live_last_error();
        if (err.find(snippet) == std::string::npos) {
            std::cerr << "player count " << players << " on " << map << " error: " << err << "\n";
            return false;
        }
        return true;
    };
    if (!fail_create(8, "pair#0", "requested 8") || !fail_create(8, "pair#0", "player counts 2") ||
        !fail_create(0, "pair#0", "1 to 8") || !fail_create(9, "", "1 to 8") ||
        !fail_create(8, "", "generated maps support 1 or 2"))
        return 1;

    void* eight = aoe_live_create(1, 0.5, 8, side, "eight#0", 1, 0, "parametric", mech.c_str());
    if (!eight) {
        std::cerr << "eight-start map: " << aoe_live_last_error() << "\n";
        return 1;
    }
    const int bytes = aoe_live_frame_size(eight);
    std::vector<uint8_t> frame(bytes);
    if (bytes < 28 || aoe_live_copy_frame(eight, frame.data(), bytes) != bytes) {
        std::cerr << "eight-start frame was not copied\n";
        aoe_live_destroy(eight);
        return 1;
    }
    int reported = frame[24] | (frame[25] << 8) | (frame[26] << 16) | (frame[27] << 24);
    aoe_live_destroy(eight);
    if (reported != 8) {
        std::cerr << "eight-start frame reported " << reported << " players\n";
        return 1;
    }
    Simulation seats(1, 0.5, side, 8, "none", 0, true, false, mech, "eight#0");
    std::vector<int> seated(9, 0);
    for (int id : seats.villagers.order) {
        const Villager* v = seats.villagers.get(id);
        if (v) seated[v->owner] += 1;
    }
    for (int pid = 1; pid <= 8; ++pid) {
        if (seated[pid] < 1) {
            std::cerr << "player " << pid << " has no villager\n";
            return 1;
        }
    }
    ResourceNode herd;
    herd.id = seats.next_entity_id++;
    herd.kind = "deer";
    herd.owner = 0;
    herd.alive = true;
    herd.hp = herd.max_hp = 25;
    herd.amount = 140;
    herd.position = {20, 20};
    seats.world.resources.set(herd.id, herd);
    for (int pid = 1; pid <= 8; ++pid) {
        Villager* actor = nullptr;
        for (int id : seats.villagers.order) {
            Villager* v = seats.villagers.get(id);
            if (v && v->owner == pid) actor = v;
        }
        if (!actor) return 1;
        actor->position = herd.position;
        if (!seats.attack(actor->id, herd.id)) {
            std::cerr << "player " << pid << " could not issue an attack\n";
            return 1;
        }
    }
    for (int i = 0; i < 4; ++i) seats.step();
    if (seats.n_players != 8) {
        std::cerr << "eight-player result has " << seats.n_players << " players\n";
        return 1;
    }
    for (int pid = 1; pid <= 8; ++pid) {
        bool alive = false;
        for (int id : seats.villagers.order)
            if (const Villager* v = seats.villagers.get(id); v && v->owner == pid) alive = true;
        if (!alive) {
            std::cerr << "player " << pid << " is missing from the result after the steps\n";
            return 1;
        }
    }

    // The start refactor keeps player 1 on start1 and player 2 on start2.
    Simulation solo_map(1, 0.5, side, 1, "none", 0, true, false, mech, "solo#0");
    if (solo_map.n_players != 1 || solo_map.world.start_for(1).x != solo_map.world.start1.x ||
        solo_map.world.start_for(1).y != solo_map.world.start1.y || solo_map.tc(1) == nullptr) {
        std::cerr << "one-player start changed\n";
        return 1;
    }
    if (seats.n_players != 8 || seats.world.start_for(2).x != seats.world.start2.x) {
        std::cerr << "two-player start alias changed\n";
        return 1;
    }

    struct FrameReader {
        const uint8_t* p;
        int n, i = 0;
        bool ok = true;
        uint32_t u32() {
            if (i + 4 > n) { ok = false; return 0; }
            uint32_t v = p[i] | (p[i + 1] << 8) | (p[i + 2] << 16) | (p[i + 3] << 24);
            i += 4;
            return v;
        }
        int i32() { return static_cast<int>(u32()); }
        uint8_t u8() {
            if (i >= n) { ok = false; return 0; }
            return p[i++];
        }
        uint16_t u16() {
            if (i + 2 > n) { ok = false; return 0; }
            uint16_t v = p[i] | (p[i + 1] << 8);
            i += 2;
            return v;
        }
        float f32() {
            uint32_t u = u32();
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        }
        double f64() {
            if (i + 8 > n) { ok = false; return 0; }
            double d;
            std::memcpy(&d, p + i, 8);
            i += 8;
            return d;
        }
        std::string str() {
            int len = u16();
            if (i + len > n) { ok = false; return {}; }
            std::string s(reinterpret_cast<const char*>(p + i), len);
            i += len;
            return s;
        }
    };
    struct SeatFrame {
        int players = 0;
        std::vector<int> pids;
        std::vector<float> food;
        std::vector<int> fog_sum;
        std::vector<int> villager_owners;
        std::vector<std::pair<int, float>> buildings;
        std::vector<std::string> event_actors;
        bool ok = false;
    };
    auto parse_frame = [&](const std::vector<uint8_t>& bytes, int cells) {
        SeatFrame out;
        FrameReader r{bytes.data(), static_cast<int>(bytes.size())};
        if (r.u32() != 0x31465246u || r.u32() != 1) return out;
        r.f64();
        r.i32();
        r.i32();
        out.players = r.i32();
        for (int p = 0; p < out.players; ++p) {
            out.pids.push_back(r.i32());
            out.food.push_back(r.f32());
            r.f32(); r.f32(); r.f32();
            r.u8();
            r.f32();
            r.i32(); r.i32();
            int nq = r.u16();
            for (int q = 0; q < nq; ++q) { r.str(); r.f32(); }
            int sum = 0;
            for (int c = 0; c < cells; ++c) sum += r.u8();
            out.fog_sum.push_back(sum);
        }
        int nres = r.i32();
        for (int i = 0; i < nres; ++i) {
            r.i32(); r.str(); r.f32(); r.f32(); r.f32(); r.f32(); r.f32(); r.u8(); r.u8(); r.str();
        }
        int nb = r.i32();
        for (int i = 0; i < nb; ++i) {
            int id = r.i32();
            r.str();
            r.i32(); r.i32(); r.i32(); r.i32(); r.i32();
            float progress = r.f32();
            r.i32();
            out.buildings.push_back({id, progress});
        }
        int nv = r.i32();
        for (int i = 0; i < nv; ++i) {
            r.i32();
            r.f32(); r.f32(); r.f32(); r.f32(); r.f32();
            r.i32();
            int owner = r.u8();
            r.str(); r.str();
            if (r.u8()) r.str();
            out.villager_owners.push_back(owner);
        }
        int nu = r.i32();
        for (int i = 0; i < nu; ++i) {
            r.i32(); r.str(); r.f32(); r.f32(); r.f32(); r.f32(); r.i32(); r.u8(); r.str();
        }
        int ne = r.i32();
        for (int i = 0; i < ne; ++i) {
            r.f64(); r.str();
            out.event_actors.push_back(r.str());
            r.str();
        }
        out.ok = r.ok && r.i == r.n;
        return out;
    };
    auto copy_frame = [](void* match) {
        int n = aoe_live_frame_size(match);
        std::vector<uint8_t> bytes(std::max(n, 0));
        if (n > 0) aoe_live_copy_frame(match, bytes.data(), n);
        return bytes;
    };
    const int cells = side * side;
    void* wide = aoe_live_create(1, 0.5, 2, side, "pair#0", 1, 0, "parametric", mech.c_str());
    if (!wide) {
        std::cerr << "pair view: " << aoe_live_last_error() << "\n";
        return 1;
    }
    if (aoe_live_set_view(wide, 0) != 0) return 1;
    const std::vector<uint8_t> spectator = copy_frame(wide);
    aoe_live_destroy(wide);
    void* pair = aoe_live_create(1, 0.5, 2, side, "pair#0", 1, 0, "parametric", mech.c_str());
    if (!pair) {
        std::cerr << "pair view: " << aoe_live_last_error() << "\n";
        return 1;
    }
    if (aoe_live_set_view(pair, 1) != 0) return 1;
    SeatFrame hidden = parse_frame(copy_frame(pair), cells);
    {
        SeatFrame spec = parse_frame(spectator, cells);
        if (!spec.ok || !hidden.ok) {
            std::cerr << "seat frame did not parse\n";
            aoe_live_destroy(pair);
            return 1;
        }
        auto has_owner = [](const SeatFrame& f, int owner) {
            return std::find(f.villager_owners.begin(), f.villager_owners.end(), owner) != f.villager_owners.end();
        };
        if (!has_owner(spec, 2) || has_owner(hidden, 2)) {
            std::cerr << "enemy villager visibility in the seat frame is wrong\n";
            aoe_live_destroy(pair);
            return 1;
        }
        if (hidden.pids.size() < 2 || hidden.food[1] != 0.f || hidden.fog_sum[1] != 0) {
            std::cerr << "player 2 stock or fog leaked into the seat frame\n";
            aoe_live_destroy(pair);
            return 1;
        }
        // Player 1's own villager creation is visible. Player 2's must not be.
        int hidden_villager_events = 0;
        for (const std::string& actor : hidden.event_actors)
            if (actor.rfind("villager:", 0) == 0) ++hidden_villager_events;
        int spec_villager_events = 0;
        for (const std::string& actor : spec.event_actors)
            if (actor.rfind("villager:", 0) == 0) ++spec_villager_events;
        if (spec_villager_events < 2 || hidden_villager_events >= spec_villager_events) {
            std::cerr << "unseen villager events were not filtered\n";
            aoe_live_destroy(pair);
            return 1;
        }
    }
    // Find player 1's villager id from a direct simulation with the same fixture, then move that id.
    int mover = -1;
    for (int id : sim.villagers.order) {
        const Villager* v = sim.villagers.get(id);
        if (v && v->owner == 1) mover = v->id;
    }
    if (mover < 0 || aoe_live_test_move(pair, mover, 37, 37) != 0) {
        std::cerr << "could not walk the scout to the enemy town center\n";
        aoe_live_destroy(pair);
        return 1;
    }
    SeatFrame seen_tc = parse_frame(copy_frame(pair), cells);
    float remembered_progress = -1;
    for (const auto& b : seen_tc.buildings)
        if (b.first == 1001) remembered_progress = b.second;
    if (remembered_progress < 1.f) {
        std::cerr << "scouting did not put the enemy town center in the seat frame\n";
        aoe_live_destroy(pair);
        return 1;
    }
    if (aoe_live_test_move(pair, mover, 1, 1) != 0 || aoe_live_test_progress(pair, 1001, 0.2) != 0) return 1;
    SeatFrame left = parse_frame(copy_frame(pair), cells);
    float shown = -1;
    for (const auto& b : left.buildings)
        if (b.first == 1001) shown = b.second;
    if (shown != remembered_progress) {
        std::cerr << "seat frame showed live building progress " << shown << "\n";
        aoe_live_destroy(pair);
        return 1;
    }
    aoe_live_destroy(pair);
    std::cout << "conquest player count, friendly fire, and fog snapshots\n";
    return 0;
}

static double stock_of(const Simulation& sim, Resource resource) {
    return sim.players[1].stock[static_cast<int>(resource)];
}

static bool near_amount(double got, double expected) { return std::abs(got - expected) < 1e-6; }

// A civilization discount changes the amount charged. Cancelling the foundation, or
// failing to place it, has to return that amount. The catalog price mints resources.
// The bundled mechanics stub has no lumber-camp price, so the catalog numbers live in
// this fixture. The discount itself comes from the civilization table.
static int test_discounted_foundation_refund(const std::string& mechanics) {
    std::ifstream provided(mechanics);
    if (!provided) {
        std::cerr << "cannot open " << mechanics << "\n";
        return 1;
    }
    const char* fixture_path = "/tmp/foundation-refund-mechanics.json";
    {
        std::ofstream fixture(fixture_path);
        if (!fixture) {
            std::cerr << "cannot write " << fixture_path << "\n";
            return 1;
        }
        fixture << R"({
  "starting_state": {"food": 200, "wood": 200, "gold": 100, "stone": 200, "villagers": 3, "scouts": 0},
  "victory": {"default_countdown_key": "standard", "countdown_s_by_map": {"standard": 200}},
  "extensions": {"market_trade": {"start_rate": {}}},
  "wolf": {"per_player_assumed": 0, "spawn_band_assumed": [20, 30]},
  "villager": {"hp": 25, "armor_melee": 0, "armor_pierce": 0, "speed": 0.8},
  "buildings": {
    "town_center": {"hp": 2400, "population": 5},
    "lumber_camp": {"footprint": [2, 2], "cost": {"wood": 100, "stone": 50}}
  },
  "resources": {
    "sheep": {"amount": 100, "passable": true, "hp": 7},
    "boar": {"amount": 340, "passable": true, "hp": 75},
    "deer": {"amount": 140, "passable": true, "hp": 25},
    "berries": {"amount": 125, "passable": true},
    "gold": {"amount": 800, "passable": true},
    "stone": {"amount": 350, "passable": true},
    "wood": {"amount": 100, "passable": false},
    "relic": {"amount": 1, "passable": true}
  }
})";
    }
    auto open = [&](const std::string& civ) {
        Simulation sim(7001, 0.5, 64, 1, "none", 0, false, false, fixture_path);
        sim.players[1].civ = civ;
        sim.world.resources = {};
        sim.world.invalidate();
        sim.villagers.get(sim.villagers.order.front())->position = {10, 10};
        sim.players[1].stock[static_cast<int>(Resource::Wood)] = 500;
        sim.players[1].stock[static_cast<int>(Resource::Stone)] = 500;
        return sim;
    };
    const double catalog_wood = 100;
    const double catalog_stone = 50;
    for (const char* civ : {"japanese", "generic"}) {
        Simulation priced = open(civ);
        const double charged_wood = priced.building_cost("lumber_camp", 1).num("wood");
        const double charged_stone = priced.building_cost("lumber_camp", 1).num("stone");
        if (!near_amount(charged_stone, catalog_stone) ||
            (std::string(civ) == "japanese" && !(charged_wood < catalog_wood - 0.5)) ||
            (std::string(civ) == "generic" && !near_amount(charged_wood, catalog_wood))) {
            std::cerr << civ << " lumber camp charge is wood " << charged_wood << " stone " << charged_stone
                      << "\n";
            return 1;
        }
        for (double progress : {0.0, 0.5}) {
            Simulation sim = open(civ);
            const int builder = sim.villagers.order.front();
            const int id = sim.construct("lumber_camp", {12, 10}, {builder}, 1);
            if (id < 0) {
                std::cerr << civ << " lumber camp was refused: " << sim.reject_why << "\n";
                return 1;
            }
            const double paid_wood = 500 - stock_of(sim, Resource::Wood);
            const double paid_stone = 500 - stock_of(sim, Resource::Stone);
            if (!near_amount(paid_wood, charged_wood) || !near_amount(paid_stone, charged_stone)) {
                std::cerr << civ << " was charged wood " << paid_wood << " stone " << paid_stone << "\n";
                return 1;
            }
            Building* camp = sim.world.buildings.get(id);
            const double recorded_wood = camp && camp->cost_paid.count("wood") ? camp->cost_paid["wood"] : -1;
            const double recorded_stone = camp && camp->cost_paid.count("stone") ? camp->cost_paid["stone"] : -1;
            if (!camp || !near_amount(recorded_wood, paid_wood) || !near_amount(recorded_stone, paid_stone)) {
                std::cerr << civ << " foundation recorded wood " << recorded_wood << " stone " << recorded_stone
                          << " after paying wood " << paid_wood << " stone " << paid_stone << "\n";
                return 1;
            }
            camp->progress = progress;
            if (!sim.delete_building(id)) {
                std::cerr << civ << " foundation could not be cancelled\n";
                return 1;
            }
            const double left = 1.0 - progress;
            const double expect_wood = 500 - paid_wood * progress;
            const double expect_stone = 500 - paid_stone * progress;
            if (!near_amount(stock_of(sim, Resource::Wood), expect_wood) ||
                !near_amount(stock_of(sim, Resource::Stone), expect_stone)) {
                std::cerr << civ << " cancel at progress " << progress << " returned wood "
                          << stock_of(sim, Resource::Wood) << " stone " << stock_of(sim, Resource::Stone)
                          << ", expected wood " << expect_wood << " stone " << expect_stone
                          << " (" << left << " of the amount paid)\n";
                return 1;
            }
        }
    }

    Simulation isolated(7001, 0.5, 64, 1, "none", 0, false, false, fixture_path);
    isolated.players[1].civ = "japanese";
    isolated.world.resources = {};
    std::fill(isolated.world.water.begin(), isolated.world.water.end(), 1);
    isolated.world.water[50 * isolated.world.width + 50] = 0;
    for (int y = 8; y <= 9; ++y)
        for (int x = 8; x <= 9; ++x)
            isolated.world.water[y * isolated.world.width + x] = 0;
    isolated.world.invalidate();
    const int builder = isolated.villagers.order.front();
    isolated.villagers.get(builder)->position = {50, 50};
    isolated.players[1].stock[static_cast<int>(Resource::Wood)] = 500;
    isolated.players[1].stock[static_cast<int>(Resource::Stone)] = 500;
    const int refused = isolated.construct("lumber_camp", {8, 8}, {builder}, 1);
    if (refused >= 0 || isolated.reject_why != "no_path") {
        std::cerr << "separated lumber camp should be refused for no_path, got id " << refused << " reason "
                  << isolated.reject_why << "\n";
        return 1;
    }
    if (!near_amount(stock_of(isolated, Resource::Wood), 500) ||
        !near_amount(stock_of(isolated, Resource::Stone), 500)) {
        std::cerr << "unreachable foundation changed stock to wood " << stock_of(isolated, Resource::Wood)
                  << " stone " << stock_of(isolated, Resource::Stone) << "\n";
        return 1;
    }
    std::cout << "discounted foundation cancel refunds the amount paid\n";
    return 0;
}

int main(int argc, char** argv) {
    std::string cmd = argc > 1 ? argv[1] : "rng";
    if (cmd == "rng") return test_rng() ? 1 : 0;
    if (cmd == "map") return test_map(argv[2], std::atoi(argv[3]), argv[4]);
    if (cmd == "paths") return test_paths(argv[2]) ? 1 : 0;
    if (cmd == "race-combat" && argc == 3) return test_race_combat(argv[2]);
    if (cmd == "utility" && argc == 3) return test_utility(argv[2]);
    if (cmd == "landing-resource-vector" && argc == 3) return test_landing_resource_vector(argv[2]);
    if (cmd == "wall-contingencies" && argc == 3) return test_wall_contingencies(argv[2]);
    if (cmd == "transport-start" && argc == 3) return test_transport_start_settlement(argv[2]);
    if (cmd == "ferry-origin-stranded" && argc == 3) return test_ferry_origin_on_stranded(argv[2]);
    if (cmd == "landing-exploration-window" && argc == 3) return test_landing_exploration_window(argv[2]);
    if (cmd == "abandoned-first-town-center" && argc == 3) return test_abandoned_first_town_center(argv[2]);
    if (cmd == "transport-herdables" && argc == 3) return test_transport_herdables(argv[2]);
    if (cmd == "scout-fog" && argc == 3) return test_scout_target_under_fog(argv[2]);
    if (cmd == "explore-hidden" && argc == 3) return test_walk_explore_ignores_hidden_terrain(argv[2]);
    if (cmd == "scout-resume" && argc == 3) return test_scout_resumes_for_unseen_stone(argv[2]);
    if (cmd == "hunt-known" && argc == 3) return test_hunt_known_animals(argv[2]);
    if (cmd == "water-scout-fog" && argc == 3) return test_water_scout_under_fog(argv[2]);
    if (cmd == "fishing-known" && argc == 3) return test_fishing_ship_known_fish(argv[2]);
    if (cmd == "dropoff-walking-distance" && argc == 3) return test_dropoff_walking_distance(argv[2]);
    if (cmd == "keep-dock-builder" && argc == 3) return test_keep_dock_builder(argv[2]);
    if (cmd == "wonder-clearance" && argc == 3) return test_wonder_clearance(argv[2]);
    if (cmd == "relic-monk-housing" && argc == 3) return test_relic_monk_housing(argv[2]);
    if (cmd == "monk-known-relic" && argc == 3) return test_monk_known_relics(argv[2]);
    if (cmd == "monk-rites" && argc == 3) return test_monk_rites(argv[2]);
    if (cmd == "sanctity-age-gold" && argc == 3) return test_sanctity_saves_age_gold(argv[2]);
    if (cmd == "buy-age-building-wood" && argc == 3) return test_buy_age_building_wood(argv[2]);
    if (cmd == "ice-import" && argc == 3) return test_ice_import(argv[2]);
    if (cmd == "transport-unload-location" && argc == 3) return test_transport_unload_location(argv[2]);
    if (cmd == "transport-reachable-unload" && argc == 3) return test_transport_reachable_unload(argv[2]);
    if (cmd == "satellite-dropoffs" && argc == 3) {
        if (test_satellite_dropoffs(argv[2], false)) return 1;
        return test_satellite_dropoffs(argv[2], true);
    }
    if (cmd == "editor-map-keys" && argc == 3) return test_editor_map_keys(argv[2]);
    if (cmd == "imported-town-centers" && argc == 3) return test_imported_town_centers(argv[2]);
    if (cmd == "import-walls" && argc == 3) return test_imported_walls(argv[2]);
    if (cmd == "dropoff-access" && argc == 3) return test_dropoff_access(argv[2]);
    if (cmd == "map-particles" && argc == 3) return test_map_particles(argv[2]);
    if (cmd == "negative-q") {
        const std::vector<double> weights{-2, -3, 4};
        const std::vector<double> phi{1};
        if (max_linear_q(weights, phi, {0, 1}) != -2 ||
            max_linear_q(weights, phi, {0, 2}) != 4 ||
            max_linear_q(weights, phi, {}) != 0) return 1;
        std::cout << "linear Q bootstrap respects negative legal values\n";
        return 0;
    }
    if (cmd == "ships") return test_ships() ? 1 : 0;
    if (cmd == "open-loop") return test_open_loop_sequences();
    if (cmd == "branch-bound" && argc == 3) return test_branch_bound(argv[2]);
    if (cmd == "search-cells" && argc == 3) return test_search_value_cells(argv[2]);
    if (cmd == "expectimax" && argc == 3) return test_shallow_expectimax(argv[2]);
    if (cmd == "pomcp-scout") return test_pomcp_scout();
    if (cmd == "opening-scout" && argc == 3) return test_opening_scout_sweep(argv[2]);
    if (cmd == "action-scores" && argc == 3) return test_action_scores(argv[2]);
    if (cmd == "town-queues" && argc == 3) return test_town_center_queues(argv[2]);
    if (cmd == "wood-known" && argc == 3) return test_known_wood(argv[2]);
    if (cmd == "site-known" && argc == 3) return test_known_site_resources(argv[2]);
    if (cmd == "landing-known" && argc == 3) return test_landing_known_resources(argv[2]);
    if (cmd == "dock-fog" && argc == 3) return test_dock_site_under_fog(argv[2]);
    if (cmd == "house-fog" && argc == 3) return test_land_build_site_under_fog(argv[2], "house", "house", 2);
    if (cmd == "mining-fog" && argc == 3) return test_land_build_site_under_fog(argv[2], "mining_camp", "mining camp", 2);
    if (cmd == "mill-fog" && argc == 3) return test_land_build_site_under_fog(argv[2], "mill", "mill", 2);
    if (cmd == "farm-fog" && argc == 3) return test_land_build_site_under_fog(argv[2], "farm", "farm", 3);
    if (cmd == "wonder-fog" && argc == 3) return test_land_build_site_under_fog(argv[2], "wonder", "wonder", 5);
    if (cmd == "wall-fog" && argc == 3) return test_land_build_site_under_fog(argv[2], "stone_wall", "stone wall", 1);
    if (cmd == "observation-v2" && argc == 3) return test_observation_v2(argv[2]);
    if (cmd == "mdp-actions" && argc == 3) return test_mdp_actions(argv[2]);
    if (cmd == "transport-crossing-water") return test_transport_crossing_water(argc >= 3 ? argv[2] : "");
    if (cmd == "mcts-visits") return test_mcts_edge_visits();
    if (cmd == "sarsa-traces") return test_sarsa_trace_decay();
    if (cmd == "tier1-civs" && argc == 3) return test_tier1_civs(argv[2]);
    if (cmd == "tier2-civs" && argc == 3) return test_tier2_civs(argv[2]);
    if (cmd == "conquest-bugs" && argc == 3) return test_conquest_defects(argv[2]);
    if (cmd == "foundation-refund" && argc == 3) return test_discounted_foundation_refund(argv[2]);
    return 2;
}
