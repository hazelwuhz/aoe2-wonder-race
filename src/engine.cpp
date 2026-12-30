#include "sim.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace aoe {
namespace {

constexpr double EPS = 1e-9;
constexpr double GATHER_REACH = 1.8;

std::string sid(const char* prefix, int id) { return std::string(prefix) + ":" + std::to_string(id); }

int age_rank(const std::string& a) {
    if (a == "dark") return 0;
    if (a == "feudal") return 1;
    if (a == "castle") return 2;
    return 3;
}

bool ends_age(const std::string& n) { return n.size() >= 4 && n.compare(n.size() - 4, 4, "_age") == 0; }

Resource kind_resource(const std::string& k) {
    if (k == "wood") return Resource::Wood;
    if (k == "gold") return Resource::Gold;
    if (k == "stone") return Resource::Stone;
    return Resource::Food;
}

std::vector<Point> take_start_water(const WorldMap& world, std::vector<uint8_t>& used, Point origin, int n,
                                    const std::vector<uint8_t>& eligible = {}) {
    struct Spot {
        double d;
        int y;
        int x;
    };
    std::vector<Spot> spots;
    if (n <= 0) return {};
    for (int y = 0; y < world.height; ++y) {
        for (int x = 0; x < world.width; ++x) {
            int i = y * world.width + x;
            if (!world.sail_at(x, y) || (i < static_cast<int>(used.size()) && used[i])) continue;
            if (!eligible.empty() && !eligible[i]) continue;
            double dx = x - origin.x, dy = y - origin.y;
            spots.push_back({dx * dx + dy * dy, y, x});
        }
    }
    std::sort(spots.begin(), spots.end(), [](const Spot& a, const Spot& b) {
        if (a.d != b.d) return a.d < b.d;
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    });
    std::vector<Point> out;
    int keep = std::min(n, static_cast<int>(spots.size()));
    for (int i = 0; i < keep; ++i) {
        used[spots[i].y * world.width + spots[i].x] = 1;
        out.push_back({static_cast<double>(spots[i].x), static_cast<double>(spots[i].y)});
    }
    return out;
}

bool kind_in(const std::string& k, const std::vector<std::string>& ks) {
    for (auto& s : ks)
        if (s == k) return true;
    return false;
}

bool drops(const Json& mech, const std::string& bkind, const std::string& nkind) {
    for (auto& x : building_mechanics(mech, bkind)["dropoff"].a)
        if (x.s == nkind) return true;
    return false;
}

const char* sample_kind(Resource r) {
    switch (r) {
        case Resource::Food: return "sheep";
        case Resource::Wood: return "wood";
        case Resource::Gold: return "gold";
        default: return "stone";
    }
}

bool same_tile(Point a, Point b) { return a.x == b.x && a.y == b.y; }

bool tile_in(Point t, const std::vector<Point>& pts) {
    for (auto& p : pts)
        if (same_tile(p, t)) return true;
    return false;
}

}  // namespace

bool Simulation::within_gather_reach(Point p, const ResourceNode& node) const {
    if (gather_edge < 0 || node.passable) return dist(p, node.position) <= GATHER_REACH;
    Point t = tile_of(node.position);
    return dist(p, closest_on_tiles(p, t.x, t.y, t.x, t.y)) <= gather_edge + 1e-9;
}

std::vector<Point> Simulation::node_spots(const ResourceNode& n) const {
    std::vector<Point> out;
    Point t = tile_of(n.position);
    int tx = static_cast<int>(t.x), ty = static_cast<int>(t.y);
    auto open = [&](int x, int y) { return world.in_bounds_xy(x, y) && world.walkable(Point{double(x), double(y)}); };
    const double g = 0.55;
    if (open(tx + 1, ty)) { out.push_back({tx + g, ty - 0.25}); out.push_back({tx + g, ty + 0.25}); }
    if (open(tx - 1, ty)) { out.push_back({tx - g, ty - 0.25}); out.push_back({tx - g, ty + 0.25}); }
    if (open(tx, ty + 1)) { out.push_back({tx - 0.25, ty + g}); out.push_back({tx + 0.25, ty + g}); }
    if (open(tx, ty - 1)) { out.push_back({tx - 0.25, ty - g}); out.push_back({tx + 0.25, ty - g}); }
    const int dg[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    for (auto& d : dg)
        if (open(tx + d[0], ty + d[1]) && !open(tx + d[0], ty) && !open(tx, ty + d[1]))
            out.push_back({tx + d[0] * 0.535, ty + d[1] * 0.535});
    return out;
}

// v11: is there a free standing spot at n that this villager can walk to? (Spot mode; otherwise true.)
bool Simulation::free_spot_for(const Villager& v, const ResourceNode& n) {
    if (!spot_mode || n.passable) return true;
    if (v.spot_node == n.id && spot_free(v.spot, v.id)) return true;
    for (Point s : node_spots(n))
        if (spot_free(s, v.id) && reachable(v.position, s)) return true;
    return false;
}

int Simulation::node_capacity(const ResourceNode& n) const {
    if (spot_mode && !n.passable) return static_cast<int>(node_spots(n).size());
    return static_cast<int>(mechanics["resources"][n.kind]["worker_slots"].n);
}

bool Simulation::spot_free(Point p, int exclude_villager) const {
    for (int id : villagers.order) {
        const Villager* v = villagers.get(id);
        if (!v || v->id == exclude_villager || v->spot_node < 0) continue;
        if (v->target_id != v->spot_node && v->resume_resource_id != v->spot_node) continue;
        if (dist(v->spot, p) < 0.4 - 1e-9) return false;
    }
    return true;
}

const CivInfo& Simulation::civ_info(int pid) const {
    const std::string& c = pid > 0 && pid < static_cast<int>(players.size()) ? players[pid].civ : default_civ();
    return (civ_v10 ? civ_table() : civ_table_legacy()).at(c);
}

Json Simulation::research_cost(const std::string& name, int player) const {
    Json c = mechanics["research"][name]["cost"];
    if (!civ_v10 || player <= 0 || player >= static_cast<int>(players.size())) return c;
    const CivInfo& ci = civ_info(player);
    for (const auto& ft : ci.free_techs)
        if (ft == name) { for (auto& kv : c.o) kv.second.n = 0; return c; }
    int ar = std::clamp(age_rank(players[player].age), 0, 3);
    double mul = ci.research_cost_mul[ar];
    if (ends_age(name)) mul *= ci.age_up_cost_mul[ar];
    if (mul != 1)
        for (auto& kv : c.o) kv.second.n = std::round(kv.second.n * mul);
    return c;
}

Json Simulation::building_cost(const std::string& kind, int player) const {
    Json c = mechanics["buildings"][kind]["cost"];
    if (!civ_v10 || player <= 0 || player >= static_cast<int>(players.size())) return c;
    const CivInfo& ci = civ_info(player);
    if (kind == "town_center") {
        double mul = ci.tc_wood_mul_castle;
        if (mul != 1 && age_rank(players[player].age) >= age_rank("castle"))
            for (auto& kv : c.o)
                if (kv.first == "wood") kv.second.n = std::round(kv.second.n * mul);
    } else if (kind == "market" && ci.market_wood_cost >= 0) {
        for (auto& kv : c.o)
            if (kv.first == "wood") kv.second.n = ci.market_wood_cost;
    } else {
        double wood_mul = (kind != "farm") ? ci.building_wood_mul : 1.0;
        if (kind == "mill" || kind == "lumber_camp" || kind == "mining_camp")
            wood_mul *= ci.eco_building_wood_mul;
        if (wood_mul != 1.0)
            for (auto& kv : c.o)
                if (kv.first == "wood") kv.second.n = std::round(kv.second.n * wood_mul);
    }
    return c;
}

void Simulation::record(const std::string& kind, const std::string& actor, const std::string& research) {
    events.push_back(Event{time, kind, actor, research});
}

Simulation::Simulation(int seed_in, double tick, int map_size, int nplayers, const std::string& water, int wolves_or_neg,
                       bool fog, bool legacy, const std::string& mechanics_path, const std::string& named_map)
    : rng(static_cast<long long>(seed_in) * 7919 + 13) {
    seed = seed_in;
    ts_rng.seed(static_cast<uint32_t>(seed_in) * 2654435761u + 99u);
    tick_seconds = tick;
    legacy_gather_reach = legacy;
    if (const char* ge = std::getenv("AOE_GATHER_EDGE")) gather_edge = std::atof(ge);
    if (const char* de = std::getenv("AOE_DROP_EDGE")) drop_edge = std::atof(de);
    if (legacy) gather_edge = drop_edge = -1;
    if (const char* cl = std::getenv("AOE_CIV_LEGACY")) civ_v10 = std::atoi(cl) == 0;
    if (legacy) civ_v10 = false;
    if (const char* ml = std::getenv("AOE_MOVE_LEGACY")) move_closest = site_needs_builder_region = v11_ferry = std::atoi(ml) == 0;
    // Separate switches for the A/B (each 0 turns one v11 change off).
    if (const char* s = std::getenv("AOE_V11_MOVE")) move_closest = std::atoi(s) != 0;
    if (const char* s = std::getenv("AOE_V11_SITE")) site_needs_builder_region = std::atoi(s) != 0;
    if (const char* s = std::getenv("AOE_V11_FERRY")) v11_ferry = std::atoi(s) != 0;
    if (const char* s = std::getenv("AOE_V11_STAY")) v11_stay = std::atoi(s) != 0;
    if (legacy) move_closest = site_needs_builder_region = v11_ferry = v11_stay = false;
    v11_goto = v11_guard = v11_owntile = v11_ship = move_closest;
    // Defaults chosen by the 17 Nov A/B (50 games x 2 vectors per variant): the general move redirect lowered
    // fitness (sheep and scouts walked to useless spots), so it is off; sheep-to-TC is fixed in the policy instead.
    v11_goto = false;
    if (const char* s = std::getenv("AOE_V11_GOTO")) v11_goto = std::atoi(s) != 0;
    if (const char* s = std::getenv("AOE_V11_GUARD")) v11_guard = std::atoi(s) != 0;
    if (const char* s = std::getenv("AOE_V11_OWNTILE")) v11_owntile = std::atoi(s) != 0;
    if (const char* s = std::getenv("AOE_V11_SHIP")) v11_ship = std::atoi(s) != 0;
    if (legacy) v11_goto = v11_guard = v11_owntile = v11_ship = false;
    if (const char* sp = std::getenv("AOE_V11_SPOTS")) spot_mode = std::atoi(sp) != 0;
    if (const char* sf = std::getenv("AOE_V12_SPAWN")) spawn_fix = std::atoi(sf) != 0;
    if (const char* vsc = std::getenv("AOE_V12_VSCOUT")) v12_vscout = std::atoi(vsc) != 0;
    if (const char* asg = std::getenv("AOE_V12_ASSIST")) v12_assist = std::atoi(asg) != 0;
    if (const char* ws = std::getenv("AOE_V13_WONDER_SITE")) v13_wonder_site = std::atoi(ws) != 0;
    if (const char* kd = std::getenv("AOE_V13_KEEP_DROPOFF")) v13_keep_dropoffs = std::atoi(kd) != 0;
    if (const char* wd = std::getenv("AOE_V13_WIDEN")) v13_widen = std::atoi(wd) != 0;
    if (const char* fd = std::getenv("AOE_V13_FARM_DELETE")) v13_farm_delete = std::atoi(fd) != 0;
    if (legacy) v14_collide = false;
    if (const char* cl = std::getenv("AOE_V14_COLLIDE")) v14_collide = std::atoi(cl) != 0;
    if (const char* pr = std::getenv("AOE_V15_PROMISORY")) v15_promisory = std::atoi(pr) != 0;
    if (const char* ab = std::getenv("AOE_V15_ALLBUILD")) v15_allbuild = std::atoi(ab) != 0;
    if (const char* nf = std::getenv("AOE_V15_NOFOOD")) v15_nofood = std::atoi(nf) != 0;
    if (const char* ld = std::getenv("AOE_V16_LANDING")) v16_landing = std::atoi(ld) != 0;
    if (const char* mk = std::getenv("AOE_V16_MARKET")) v16_market = std::atoi(mk) != 0;
    if (const char* us = std::getenv("AOE_V16_UNSTICK")) v16_unstick = std::atoi(us) != 0;
    if (const char* cp = std::getenv("AOE_V16_CAMPS")) v16_camps = std::atoi(cp) != 0;
    if (const char* st = std::getenv("AOE_V16_STAY")) v16_stay = std::atoi(st) != 0;
    if (const char* wk = std::getenv("AOE_V17_WALK")) v17_walk = std::atoi(wk) != 0;
    if (const char* jg = std::getenv("AOE_V17_JIGGLE")) v17_jiggle = std::atoi(jg) != 0;
    if (legacy) v12_assist = false;
    if (legacy) v12_vscout = false;
    if (legacy) spawn_fix = false;
    if (legacy) spot_mode = false;
    fog_enabled = fog;
    n_players = nplayers;
    if (tick_seconds <= 0) throw std::runtime_error("tick");
    mechanics = load_json_file(mechanics_path);
    ensure_monk_rites();
    if (const char* ns = std::getenv("AOE_NODE_SLOTS")) {
        // v8 experiment: workers allowed on one tree, gold tile, stone tile or berry bush at once
        // (mechanics.json has 1; in the real game several villagers share a tree or a mine).
        double slots = std::atof(ns);
        for (auto& kv : mechanics.o)
            if (kv.first == "resources")
                for (auto& rk : kv.second.o)
                    if (rk.first == "wood" || rk.first == "gold" || rk.first == "stone" || rk.first == "berries")
                        for (auto& f : rk.second.o)
                            if (f.first == "worker_slots" && slots >= 1) f.second.n = slots;
    }
    for (auto& kv : mechanics["extensions"]["market_trade"]["start_rate"].o) market_price[kv.first] = kv.second.n;
    int size = map_size > 0 ? map_size : 120;
    if (!named_map.empty()) world = generate_named(named_map, nplayers, mechanics, size);
    else world = generate_map(seed, size, nplayers, water, wolves_or_neg, mechanics);
    next_entity_id = world.next_id;
    const Json& start = mechanics["starting_state"];
    const Json& victory = mechanics["victory"];
    wonder_countdown = victory["countdown_s_by_map"][victory["default_countdown_key"].s].n;
    players.resize(nplayers + 1);
    std::vector<uint8_t> used_water(world.width * world.height, 0);
    for (int pid = 1; pid <= nplayers; ++pid) {
        Player& p = players[pid];
        p.id = pid;
        p.civ = default_civ();
        const CivInfo& civ = civ_info(pid);
        p.stock[(int)Resource::Food] = start["food"].n;
        p.stock[(int)Resource::Wood] = start["wood"].n;
        p.stock[(int)Resource::Gold] = start["gold"].n;
        p.stock[(int)Resource::Stone] = start["stone"].n;
        p.stock[(int)Resource::Wood] += civ.start_wood;
        p.stock[(int)Resource::Food] = std::max(0.0, p.stock[(int)Resource::Food] + civ.start_food);  // v10
        p.stock[(int)Resource::Gold] += civ.start_gold;
        p.stock[(int)Resource::Stone] += civ.start_stone;
        p.tc_id = pid;
        p.rate_multiplier = civ.rate;
        p.carry_bonus = civ.carry_bonus;
        if (fog) p.fog = FogMap(world.width, world.height);
        // Procedural maps store a Town Center at the player id. Imported editor buildings keep
        // their own ids (1000, 1001, ...), so look the center up by owner instead of by that id.
        Building* tcb = tc(pid);
        std::vector<Point> spawn;
        if (tcb) {
            auto adj = adjacent_tiles(building_tiles(*tcb));
            for (auto pt : adj) {
                int x = static_cast<int>(pt.x), y = static_cast<int>(pt.y);
                if (!world.in_bounds_xy(x, y) || world.blocked_at(x, y)) continue;  // off-map tiles were accepted before 15 Nov 2026
                spawn.push_back(pt);
            }
            std::sort(spawn.begin(), spawn.end(), [](Point a, Point b) {
                if (a.y != b.y) return a.y < b.y;
                return a.x < b.x;
            });
        } else {
            // Nomad start (no Town Center): AoE2 gives +275 wood and +100 stone so the first
            // Town Center is affordable (Fandom, Nomad (map), read 15 Nov 2026). Missing before.
            p.stock[(int)Resource::Wood] += 275;
            p.stock[(int)Resource::Stone] += 100;
            Point origin = world.start_for(pid);
            if (spawn_fix) origin = open_spawn_origin(origin);  // v12: not inside a tiny pocket
            spawn.push_back(origin);
            int origin_region[5];
            int n_or = spawn_fix ? regions_at(origin, origin_region) : 0;
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy) {
                    Point tile{origin.x + dx, origin.y + dy};
                    if (!world.walkable(tile)) continue;
                    if (n_or > 0) {  // v12: neighbours in the same walkable region only
                        int rr[5], nr = regions_at(tile, rr);
                        bool same = false;
                        for (int a = 0; a < nr; ++a)
                            for (int b = 0; b < n_or; ++b) same |= rr[a] == origin_region[b];
                        if (!same) continue;
                    }
                    spawn.push_back(tile);
                }
            std::sort(spawn.begin(), spawn.end(), [](Point a, Point b) {
                if (a.y != b.y) return a.y < b.y;
                return a.x < b.x;
            });
            spawn.erase(std::unique(spawn.begin(), spawn.end(),
                                    [](Point a, Point b) { return a.x == b.x && a.y == b.y; }),
                        spawn.end());
            if (spawn.empty()) spawn.push_back({1, 1});
        }
        const StartingUnits units_at_start = world.starting_units(pid);
        int count = units_at_start.villagers >= 0
                        ? units_at_start.villagers
                        : (civ.start_villagers >= 0 ? civ.start_villagers : static_cast<int>(start["villagers"].n));
        count += civ.start_villagers_add;  // v10: Chinese +3 on any map (v9: 6 only where the map sets none)
        int scouts = units_at_start.scouts >= 0 ? units_at_start.scouts : static_cast<int>(start["scouts"].n);
        for (int i = 0; i < count; ++i) spawn_villager(spawn[i % spawn.size()], pid);
        for (int i = 0; i < scouts; ++i)
            spawn_unit("scout", spawn[(count + i) % spawn.size()], pid);
        Point origin = world.start_for(pid);
        if (units_at_start.transports > 0) {
            const auto eligible = world.transport_crossing_water(spawn.front());
            const auto preferred = take_start_water(world, used_water, origin, units_at_start.transports, eligible);
            for (Point tile : preferred) spawn_unit("transport_ship", tile, pid);
            const int remaining = units_at_start.transports - static_cast<int>(preferred.size());
            for (Point tile : take_start_water(world, used_water, origin, remaining))
                spawn_unit("transport_ship", tile, pid);
        }
        if (units_at_start.fishing_ships > 0) {
            for (Point tile : take_start_water(world, used_water, origin, units_at_start.fishing_ships)) {
                Unit* ship = spawn_unit("fishing_ship", tile, pid);
                if (ship) task_fishing_ship(ship->id);
            }
        }
    }
    for (auto pt : world.wolf_spawns) spawn_unit("wolf", pt, 0);
    record("simulation_start", "world");
    update_fog();
    // Starting ships are tasked before the first sight update, so a second
    // pass can take fish that the opening line of sight actually revealed.
    for (int id : units.order) {
        Unit* ship = units.get(id);
        if (ship && ship->kind == "fishing_ship" && ship->mode == "idle") task_fishing_ship(ship->id);
    }
}

int Simulation::pop_cap(int owner) const {
    // Housing from completed buildings, then the tournament ceiling.
    // The starting town center contributes 5. Houses still cost wood.
    int s = 0;
    bool real = owner > 0 && owner < static_cast<int>(players.size());
    int tc_pop = real ? civ_info(owner).tc_pop : -1;
    for (int id : world.buildings.order) {
        const Building* b = world.buildings.get(id);
        if (b && b->complete() && b->owner == owner)
            s += b->kind == "town_center" && tc_pop >= 0 ? tc_pop
                                                          : static_cast<int>(building_mechanics(mechanics, b->kind)["population"].n);
    }
    int ceiling = 200;
    if (mechanics.has("population_ceiling")) ceiling = static_cast<int>(mechanics["population_ceiling"].n);
    if (real && players[owner].age == "imperial") ceiling += civ_info(owner).imperial_pop_add;  // v10 Goths
    if (owner > 0 && owner < static_cast<int>(players.size()) && civ_table().at(players[owner].civ).no_houses) return ceiling;  // Huns
    return std::min(s, ceiling);
}

int Simulation::population(int owner) const {
    int s = 0;
    for (int id : villagers.order)
        if (const Villager* v = villagers.get(id); v && v->owner == owner) ++s;
    for (int id : units.order)
        if (const Unit* u = units.get(id); u && u->owner == owner) ++s;
    return s;
}

int Simulation::pop_reserved(int owner) const {
    int s = population(owner);
    for (auto& it : players[owner].queue)
        if (it.kind == "villager") ++s;
    for (const auto& kv : players[owner].town_queues)
        for (const auto& it : kv.second)
            if (it.kind == "villager") ++s;
    return s;
}

void Simulation::adopt_primary_town(int owner, int building_id) {
    Player& p = players[owner];
    if (p.tc_id == building_id) return;
    Building* old = world.buildings.get(p.tc_id);
    if (old && old->kind == "town_center" && old->owner == owner && !p.queue.empty()) {
        auto& parked = p.town_queues[p.tc_id];
        parked.insert(parked.end(), p.queue.begin(), p.queue.end());
        p.queue.clear();
    }
    auto found = p.town_queues.find(building_id);
    if (found != p.town_queues.end()) {
        p.queue.insert(p.queue.end(), found->second.begin(), found->second.end());
        p.town_queues.erase(found);
    }
    p.tc_id = building_id;
}

Building* Simulation::tc(int owner) {
    Building* building = world.buildings.get(players[owner].tc_id);
    if (building && building->kind == "town_center" && building->owner == owner) return building;
    for (int id : world.buildings.order) {
        Building* candidate = world.buildings.get(id);
        if (candidate && candidate->owner == owner && candidate->kind == "town_center" && candidate->complete()) {
            adopt_primary_town(owner, candidate->id);
            return candidate;
        }
    }
    return nullptr;
}

int Simulation::completed_town_centers(int player) const {
    int n = 0;
    for (int id : world.buildings.order) {
        const Building* b = world.buildings.get(id);
        if (b && b->owner == player && b->kind == "town_center" && b->complete()) ++n;
    }
    return n;
}

int Simulation::busy_town_centers(int player) const {
    if (player <= 0 || player >= static_cast<int>(players.size())) return 0;
    const Player& p = players[player];
    const Building* primary = world.buildings.get(p.tc_id);
    if (!(primary && primary->kind == "town_center" && primary->owner == player)) {
        primary = nullptr;
        for (int id : world.buildings.order) {
            const Building* candidate = world.buildings.get(id);
            if (candidate && candidate->owner == player && candidate->kind == "town_center" && candidate->complete()) {
                primary = candidate;
                break;
            }
        }
    }
    int n = 0;
    if (primary && primary->complete() && !p.queue.empty()) ++n;
    for (const auto& kv : p.town_queues) {
        if (kv.second.empty()) continue;
        if (primary && kv.first == primary->id) continue;
        const Building* b = world.buildings.get(kv.first);
        if (b && b->owner == player && b->kind == "town_center" && b->complete()) ++n;
    }
    return n;
}

Point Simulation::tc_center(int owner) {
    if (Building* building = tc(owner)) return building->center();
    if (world.has_start_for(owner) || owner == 1 || (owner == 2 && world.has_start2))
        return {world.start_for(owner).x + 0.5, world.start_for(owner).y + 0.5};
    return {world.width / 2.0, world.height / 2.0};
}

bool Simulation::recorded_unit_armor(const std::string& unit_kind, const std::string& damage_kind, int& armor) const {
    const std::string key = std::string("armor_") + damage_kind;
    const Json* spec = nullptr;
    if (unit_kind == "monk" || unit_kind == "scout" || unit_kind == "wolf") {
        if (mechanics.has(unit_kind)) spec = &mechanics[unit_kind];
    } else if (mechanics.has("extensions") && mechanics["extensions"].has(unit_kind)) {
        spec = &mechanics["extensions"][unit_kind];
    }
    if (!spec || !spec->has(key)) return false;
    armor = static_cast<int>((*spec)[key].n);
    return true;
}

bool Simulation::can_afford(const Json& cost, int player) const {
    for (auto& kv : cost.o) {
        if (players[player].stock[(int)resource_from(kv.first)] < kv.second.n - 1e-9) return false;
    }
    return true;
}

void Simulation::pay(const Json& cost, int player) {
    for (auto& kv : cost.o) players[player].stock[(int)resource_from(kv.first)] -= kv.second.n;
}

double Simulation::villager_max_hp(int owner) const {
    double hp = mechanics["villager"]["hp"].n;
    if (players[owner].techs.count("loom")) hp += mechanics["research"]["loom"]["hp_bonus"].n;
    return hp;
}

int Simulation::villager_armor(int owner, const std::string& kind) const {
    int base = static_cast<int>(mechanics["villager"][std::string("armor_") + kind].n);
    if (players[owner].techs.count("loom"))
        base += static_cast<int>(mechanics["research"]["loom"][std::string("armor_") + kind + "_bonus"].n);
    return base;
}

std::unordered_map<std::string, double> Simulation::scout_stats(int owner) const {
    const Json& spec = mechanics["scout"];
    const std::string& age = players[owner].age;
    double hp_mult = 1;
    if (age != "dark") hp_mult = civ_table().at(players[owner].civ).scout_hp_mult_feudal;
    return {{"attack", spec["attack"][age].n},
            {"speed", spec["speed"][age].n},
            {"los", spec["los"][age].n},
            {"max_hp", spec["hp"].n * hp_mult}};
}

double Simulation::villager_speed(const Villager& v) const {
    return mechanics["villager"]["speed"].n * players[v.owner].speed_multiplier;
}

double Simulation::hunt_range() const { return mechanics["villager"]["hunt_range_assumed"].n; }

Villager* Simulation::spawn_villager(Point position, int owner) {
    Villager v;
    v.id = next_entity_id++;
    v.position = position;
    v.owner = owner;
    v.max_hp = villager_max_hp(owner);
    v.hp = v.max_hp;
    v.armor_melee = villager_armor(owner, "melee");
    v.armor_pierce = villager_armor(owner, "pierce");
    int id = v.id;
    villagers.set(id, std::move(v));
    record("villager_created", sid("villager", id));
    return villagers.get(id);
}

Unit* Simulation::spawn_unit(const std::string& kind, Point position, int owner) {
    Unit u;
    u.id = next_entity_id++;
    u.kind = kind;
    u.position = position;
    u.owner = owner;
    if (kind == "scout") {
        auto st = scout_stats(owner);
        u.hp = u.max_hp = st["max_hp"];
        u.mode = "idle";
        u.owner = owner;
        int id = u.id;
        units.set(id, std::move(u));
        record("scout_spawned", sid("unit", id));
        return units.get(id);
    }
    if (kind == "fishing_ship" || kind == "transport_ship") {
        const Json& spec = mechanics["extensions"][kind];
        u.hp = u.max_hp = spec["hp"].n;
        u.mode = "idle";
        u.owner = owner;
        int id = u.id;
        units.set(id, std::move(u));
        record("unit_created", sid("unit", id));
        return units.get(id);
    }
    const Json& spec = mechanics["wolf"];
    u.hp = u.max_hp = spec["hp"].n;
    u.owner = 0;
    u.mode = "idle";
    u.home = position;
    u.has_home = true;
    int id = u.id;
    units.set(id, std::move(u));
    record("wolf_spawn", sid("unit", id));
    return units.get(id);
}

std::unordered_set<std::string> Simulation::completed_buildings(int owner) const {
    std::unordered_set<std::string> s;
    for (int id : world.buildings.order) {
        const Building* b = world.buildings.get(id);
        if (b && b->complete() && b->owner == owner) s.insert(b->kind);
    }
    return s;
}

bool Simulation::age_requirements_met(const std::string& name, int player) const {
    const Player& p = players[player];
    if (civ_table().at(p.civ).no_age_buildings) {  // Khmer
        if (name == "feudal_age") return p.age == "dark";
        if (name == "castle_age") return p.age == "feudal";
        if (name == "imperial_age") return p.age == "castle";
        return true;
    }
    auto done = completed_buildings(player);
    const Json& req = mechanics["age_requirements"];
    auto count_of = [&](const Json& arr) {
        int c = 0;
        for (auto& x : arr.a)
            if (done.count(x.s)) ++c;
        return c;
    };
    if (name == "feudal_age") return p.age == "dark" && count_of(req["feudal_age"]["any_two_of"]) >= 2;
    if (name == "castle_age") return p.age == "feudal" && count_of(req["castle_age"]["any_two_of"]) >= 2;
    if (name == "imperial_age") {
        const Json& r = req["imperial_age"];
        return p.age == "castle" && (count_of(r["any_two_of"]) >= 2 || count_of(r["or_any_of"]) >= 1);
    }
    return true;
}

bool Simulation::enqueue_villager(int player, int building_id) {
    const Json& spec = mechanics["villager"];
    Json cost = spec["cost"];
    if (civ_v10) {
        int ar = std::clamp(age_rank(players[player].age), 0, 3);
        double mul = civ_info(player).villager_cost_mul[ar];
        if (mul != 1)
            for (auto& kv : cost.o)
                if (kv.first == "food") kv.second.n = std::round(kv.second.n * mul);
    }
    if (!can_afford(cost, player)) return reject("cost");
    pay(cost, player);
    std::vector<ProdItem>& q = building_id == players[player].tc_id ? players[player].queue
                                                                    : players[player].town_queues[building_id];
    q.push_back(ProdItem{"villager", spec["train_time"].n});
    record("queue_started", sid("town_center", building_id));
    return true;
}

bool Simulation::queue_villager_impl(int player) {
    const Building* town = tc(player);
    if (!town || !town->complete()) return reject("no_town_center");
    return enqueue_villager(player, town->id);
}

bool Simulation::queue_villager_at_impl(int player, int building_id) {
    const Building* town = world.buildings.get(building_id);
    if (!town || town->owner != player || town->kind != "town_center" || !town->complete())
        return reject("no_town_center");
    return enqueue_villager(player, building_id);
}

bool Simulation::queue_research_impl(const std::string& name, int player, int building_id) {
    Player& p = players[player];
    if (!mechanics["research"].has(name)) return reject("unknown");
    auto queued_in = [&](const std::vector<ProdItem>& q) {
        for (const auto& it : q)
            if (it.kind == name) return true;
        return false;
    };
    if (queued_in(p.queue)) return reject("queued");
    for (const auto& kv : p.town_queues)
        if (queued_in(kv.second)) return reject("queued");
    if (queued_in(p.side_queue)) return reject("queued");
    if (p.techs.count(name)) return reject("researched");
    const Json& spec = mechanics["research"][name];
    std::string required = spec.has("requires_age") ? spec["requires_age"].s : "";
    if (ends_age(name)) {
        if (!age_requirements_met(name, player)) return reject("age_requirements");
    } else if (!required.empty() && age_rank(p.age) < age_rank(required)) {
        return reject("age_locked");
    }
    if (spec.has("requires")) {
        for (const Json& req : spec["requires"].a) {
            if (!p.techs.count(req.s)) return reject("tech_locked");
        }
    }
    std::string bld = spec.has("building") ? spec["building"].s : "town_center";
    if (bld != "town_center") {
        if (building_id != 0) return reject("no_building");
        auto done = completed_buildings(player);
        if (!done.count(bld)) return reject("no_building");
    } else if (building_id != 0) {
        const Building* town = world.buildings.get(building_id);
        if (!town || town->owner != player || town->kind != "town_center" || !town->complete())
            return reject("no_town_center");
    }
    Json cost = research_cost(name, player);
    if (!can_afford(cost, player)) return reject("cost");
    pay(cost, player);
    double time_needed = spec["time"].n;
    if (name == "loom" && civ_table().at(p.civ).instant_loom) time_needed = 0;
    if (civ_v10 && ends_age(name))
        time_needed *= civ_info(player).age_up_time_mul[std::clamp(age_rank(p.age), 0, 3)];
    ProdItem item{name, time_needed};
    if (bld == "town_center") {
        if (building_id == 0 || building_id == p.tc_id) p.queue.push_back(item);
        else p.town_queues[building_id].push_back(item);
    } else {
        p.side_queue.push_back(item);
    }
    record("research_started", bld, name);
    return true;
}

int Simulation::slots_used(int node_id, int exclude) const {
    int c = 0;
    for (int id : villagers.order) {
        const Villager* v = villagers.get(id);
        if (!v || v->id == exclude) continue;
        if (v->target_id == node_id || v->resume_resource_id == node_id) ++c;
    }
    return c;
}

std::vector<Point> Simulation::finish_within_reach(const Villager& villager, const ResourceNode& node, std::vector<Point> path,
                                                   Point start_tile) const {
    if (gather_edge >= 0 && !node.passable) {
        // v9: end the walk half the allowed gap from the tile's edge, inside the free neighbouring tile.
        if (within_gather_reach(villager.position, node) && path.empty()) return path;
        Point stand = path.empty() ? villager.position : path.back();
        Point t = tile_of(node.position);
        Point fin = approach_point(stand, closest_on_tiles(stand, t.x, t.y, t.x, t.y), gather_edge * 0.5);
        if (!same_tile(fin, stand)) path.push_back(fin);
        return path;
    }
    if (path.empty()) {
        if (dist(villager.position, node.position) <= GATHER_REACH) return path;
        path.push_back(start_tile);
    }
    Point stand = path.back();
    double d = dist(stand, node.position);
    if (d > GATHER_REACH) {
        double k = (d - 1.6) / d;
        path.push_back({stand.x + (node.position.x - stand.x) * k, stand.y + (node.position.y - stand.y) * k});
    }
    return path;
}

bool Simulation::assign_gather_impl(int villager_id, int node_id) {
    Villager* villager = villagers.get(villager_id);
    ResourceNode* node = world.resources.get(node_id);
    if (!villager || !node || !(node->amount > EPS)) {
        // v12: the player learns the node is gone (it was retried thousands of times per game from stale knowledge on Graupel).
        if (villager && v12_assist && villager->owner > 0 && villager->owner < static_cast<int>(players.size()))
            if (KnownNode* k = players[villager->owner].known.get(node_id)) k->amount = 0;
        return reject("depleted");
    }
    if (villager->carried_amount > EPS && villager->has_carried) {
        villager->resume_resource_id = node_id;
        std::string kind = villager->gather_kind;
        if (kind.empty()) {
            if (villager->carried_kind == Resource::Wood) kind = "wood";
            else if (villager->carried_kind == Resource::Gold) kind = "gold";
            else if (villager->carried_kind == Resource::Stone) kind = "stone";
            else kind = "sheep";
        }
        send_to_dropoff(*villager, kind);
        if (villager->mode != VMode::Return) return reject("no_dropoff_path");
        return true;
    }
    if (node->kind == "sheep" && node->mode == "aboard") return reject("aboard");
    if (node->kind == "sheep" && node->owner != 0 && node->owner != villager->owner) return reject("enemy_sheep");
    int slots = node_capacity(*node);
    if (slots_used(node_id, villager_id) >= slots) return reject("slots_full");
    Point spot{};
    bool use_spot = false;
    if (spot_mode && !node->passable) {
        // v11: reserve a free standing spot (own spot kept if still free), nearest the villager.
        if (villager->spot_node == node_id && spot_free(villager->spot, villager_id) && reachable(villager->position, villager->spot)) {
            spot = villager->spot;
            use_spot = true;
        } else {
            double bd = 1e300;
            for (Point s : node_spots(*node))
                if (spot_free(s, villager_id) && dist(villager->position, s) < bd && reachable(villager->position, s)) {
                    bd = dist(villager->position, s);
                    spot = s;
                    use_spot = true;
                }
        }
        if (!use_spot) return reject("slots_full");
    }
    auto goals = use_spot ? std::vector<Point>{tile_of(spot)} : adjacent_tiles({tile_of(node->position)});
    if (node->passable && v11_owntile) {
        // v11: a carcass, sheep or farm can be reached by standing on its own tile too (all 8 neighbours
        // blocked, e.g. a sheep wedged between the Town Center and trees, gave no_path before).
        Point nt = tile_of(node->position);
        if (world.walkable(nt)) goals.push_back(nt);
    }
    Point start_tile = tile_of(villager->position);
    auto path = find_path(world, villager->position, goals);
    bool in_goal = tile_in(start_tile, goals);
    if (path.empty() && !in_goal) return reject("no_path");
    if (use_spot) {
        Point last = path.empty() ? villager->position : path.back();
        if (dist(last, spot) > 1e-6) path.push_back(spot);
        villager->spot = spot;
        villager->spot_node = node_id;
    } else if (!legacy_gather_reach && !node->alive) {
        path = finish_within_reach(*villager, *node, path, start_tile);
    }
    villager->mode = VMode::WalkResource;
    villager->target_id = node->id;
    villager->resume_resource_id = -1;
    villager->path = std::move(path);
    villager->has_retreat = false;
    record("task_assigned", sid("villager", villager->id));
    return true;
}

bool Simulation::assign_nearest_impl(int villager_id, const std::vector<std::string>& kinds) {
    Villager* villager = villagers.get(villager_id);
    if (!villager) return false;
    Player& player = players[villager->owner];
    std::vector<ResourceNode*> candidates;
    if (fog_enabled) {
        for (int id : player.known.order) {
            KnownNode* k = player.known.get(id);
            if (!k || !kind_in(k->kind, kinds) || !(k->amount > EPS)) continue;
            if (ResourceNode* n = world.resources.get(k->id)) candidates.push_back(n);
        }
    } else {
        for (int id : world.resources.order) {
            ResourceNode* n = world.resources.get(id);
            if (n && kind_in(n->kind, kinds) && n->amount > EPS) candidates.push_back(n);
        }
    }
    Point pos = villager->position;
    std::stable_sort(candidates.begin(), candidates.end(), [&](ResourceNode* a, ResourceNode* b) {
        return dist(pos, a->position) < dist(pos, b->position);
    });
    std::unordered_map<int, int> used;
    for (int id : villagers.order) {
        Villager* v = villagers.get(id);
        if (!v) continue;
        if (v->target_id >= 0 && (v->mode == VMode::WalkResource || v->mode == VMode::Gather || v->mode == VMode::Attack))
            used[v->target_id] += 1;
        if (v->resume_resource_id >= 0) used[v->resume_resource_id] += 1;
    }
    auto dec = [&](int mine) {
        auto it = used.find(mine);
        if (it != used.end()) it->second -= 1;
    };
    if (villager->target_id >= 0) dec(villager->target_id);
    if (villager->resume_resource_id >= 0) dec(villager->resume_resource_id);
    const int pool = std::max(1, player.node_pool);
    // v7 drop-distance cap and Thompson sampling both use walking distance: an 8-neighbour BFS
    // over walkable tiles from the villager (unit cost per step).
    std::vector<int> wd;
    auto walk_dist = [&](const ResourceNode& n) {
        if (wd.empty()) {
            if (!world.blocked_valid) world.recompute_blocked();
            const int W = world.width, H = world.height;
            wd.assign(static_cast<size_t>(W) * H, -1);
            Point st = tile_of(villager->position);
            int sx = static_cast<int>(st.x), sy = static_cast<int>(st.y);
            std::vector<int> q;
            if (world.in_bounds_xy(sx, sy)) {
                wd[sy * W + sx] = 0;
                q.push_back(sy * W + sx);
            }
            for (size_t h = 0; h < q.size(); ++h) {
                int c = q[h], cx = c % W, cy = c / W;
                for (int dx = -1; dx <= 1; ++dx)
                    for (int dy = -1; dy <= 1; ++dy) {
                        int nx = cx + dx, ny = cy + dy;
                        if ((!dx && !dy) || !world.in_bounds_xy(nx, ny) || wd[ny * W + nx] >= 0 || world.blocked_at(nx, ny)) continue;
                        wd[ny * W + nx] = wd[c] + 1;
                        q.push_back(ny * W + nx);
                    }
            }
        }
        Point nt = tile_of(n.position);
        int best = -1;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy) {
                int x = static_cast<int>(nt.x) + dx, y = static_cast<int>(nt.y) + dy;
                if (!world.in_bounds_xy(x, y)) continue;
                int d = wd[y * world.width + x];
                if (d >= 0 && (best < 0 || d < best)) best = d;
            }
        return best < 0 ? 1e9 : static_cast<double>(best);
    };
    if (player.max_drop_distance > 0) {
        std::vector<ResourceNode*> keep;
        for (ResourceNode* node : candidates) {
            double best = 1e300;
            for (int id : world.buildings.order) {
                const Building* b = world.buildings.get(id);
                if (!b || b->owner != villager->owner || !b->complete() || !drops(mechanics, b->kind, node->kind)) continue;
                best = std::min(best, dist(b->center(), node->position));
            }
            if (best <= player.max_drop_distance) keep.push_back(node);
        }
        if (keep.empty() && !candidates.empty()) return reject("beyond_drop_distance");
        candidates.swap(keep);
    }
    if (player.node_choice == 1) {
        // Thompson sampling over the `pool` nearest reachable nodes with a free slot: each gets
        // theta ~ Beta(1 + deposits, 1 + refusals) for that node, times exp(-walk / tau); the
        // highest score is tried first, a refusal counts against the node and the next is tried.
        std::vector<ResourceNode*> cand;
        int reachable_n = 0;
        for (ResourceNode* node : candidates) {
            if (!node_reachable_from(villager->position, *node)) continue;
            ++reachable_n;
            int slots = node_capacity(*node);
            auto it = used.find(node->id);
            if (it != used.end() && it->second >= slots) continue;
            if (!free_spot_for(*villager, *node)) continue;  // v11
            cand.push_back(node);
            if (static_cast<int>(cand.size()) >= pool) break;
        }
        if (candidates.empty()) return reject("none_known");
        if (reachable_n == 0) return reject("unreachable");
        if (cand.empty()) return reject("slots_full");
        std::vector<std::pair<double, ResourceNode*>> scored;
        for (ResourceNode* node : cand) {
            auto ab = player.ts_ab.count(node->id) ? player.ts_ab[node->id] : std::pair<double, double>{0, 0};
            std::gamma_distribution<double> ga(1.0 + ab.first, 1.0), gb(1.0 + ab.second, 1.0);
            double x = ga(ts_rng), y = gb(ts_rng);
            double theta = x / std::max(1e-12, x + y);
            double tau = std::max(0.5, player.ts_tau);
            scored.push_back({theta * std::exp(-walk_dist(*node) / tau), node});
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (auto& [s, node] : scored) {
            if (assign_gather(villager_id, node->id)) return true;
            player.ts_ab[node->id].second += 1;
        }
        return reject("no_path");
    }
    int tries = 0, reachable = 0;
    for (ResourceNode* node : candidates) {
        if (!node_reachable_from(villager->position, *node)) continue;
        ++reachable;
        int slots = node_capacity(*node);
        int u = 0;
        auto it = used.find(node->id);
        if (it != used.end()) u = it->second;
        if (u >= slots) continue;
        if (!free_spot_for(*villager, *node)) continue;  // v11
        if (assign_gather(villager_id, node->id)) return true;
        ++tries;
        if (tries >= pool) break;
    }
    if (candidates.empty()) return reject("none_known");
    if (reachable == 0) return reject("unreachable");
    if (tries == 0) return reject("slots_full");
    return reject(reject_why == "slots_full" ? "slots_full" : "no_path");
}

// v8: is there a known node of these kinds the villager can reach that has a free slot (and, with
// a drop-distance cap, a drop site close enough)? The same filters assign_nearest_impl applies
// before its path search; not a command, so the policy can look before it orders.
bool Simulation::gather_available(int villager_id, const std::vector<std::string>& kinds) {
    Villager* villager = villagers.get(villager_id);
    if (!villager) return false;
    Player& player = players[villager->owner];
    std::unordered_map<int, int> used;
    for (int id : villagers.order) {
        Villager* v = villagers.get(id);
        if (!v || v->id == villager_id) continue;
        if (v->target_id >= 0 && (v->mode == VMode::WalkResource || v->mode == VMode::Gather || v->mode == VMode::Attack)) used[v->target_id] += 1;
        if (v->resume_resource_id >= 0) used[v->resume_resource_id] += 1;
    }
    auto ok = [&](ResourceNode* n) {
        if (!n || !kind_in(n->kind, kinds) || !(n->amount > EPS)) return false;
        int slots = node_capacity(*n);
        auto it = used.find(n->id);
        if (it != used.end() && it->second >= slots) return false;
        if (player.max_drop_distance > 0) {
            double best = 1e300;
            for (int id : world.buildings.order) {
                const Building* b = world.buildings.get(id);
                if (b && b->owner == villager->owner && b->complete() && drops(mechanics, b->kind, n->kind)) best = std::min(best, dist(b->center(), n->position));
            }
            if (best > player.max_drop_distance) return false;
        }
        return node_reachable_from(villager->position, *n) && free_spot_for(*villager, *n);
    };
    if (fog_enabled) {
        for (int id : player.known.order) {
            KnownNode* k = player.known.get(id);
            if (k && ok(world.resources.get(k->id))) return true;
        }
        return false;
    }
    for (int id : world.resources.order)
        if (ok(world.resources.get(id))) return true;
    return false;
}

int Simulation::workers_on(int owner, const std::vector<std::string>& kinds) const {
    int total = 0;
    for (int id : villagers.order) {
        const Villager* v = villagers.get(id);
        if (!v || v->owner != owner) continue;
        const ResourceNode* t = nullptr;
        if (v->mode == VMode::WalkResource || v->mode == VMode::Gather || v->mode == VMode::Return) {
            if (v->target_id >= 0) t = world.resources.get(v->target_id);
        }
        const ResourceNode* r = v->resume_resource_id >= 0 ? world.resources.get(v->resume_resource_id) : nullptr;
        if ((t && kind_in(t->kind, kinds)) || (r && kind_in(r->kind, kinds))) ++total;
    }
    return total;
}

std::vector<Villager*> Simulation::idle_villagers(int owner) {
    std::vector<Villager*> out;
    for (int id : villagers.order) {
        Villager* v = villagers.get(id);
        if (v && v->owner == owner && v->mode == VMode::Idle) out.push_back(v);
    }
    return out;
}

bool Simulation::footprint_blocked_by_enemy(Point origin, int w, int h, int owner) const {
    int x0 = static_cast<int>(origin.x), y0 = static_cast<int>(origin.y);
    auto inside = [&](Point p) {
        int x = tile_coord(p.x), y = tile_coord(p.y);
        return x >= x0 && x < x0 + w && y >= y0 && y < y0 + h;
    };
    for (int id : villagers.order) {
        const Villager* v = villagers.get(id);
        if (v && v->owner != owner && v->mode != VMode::Garrison && inside(v->position)) return true;
    }
    for (int id : units.order) {
        const Unit* u = units.get(id);
        if (u && u->owner != owner && inside(u->position)) return true;
    }
    return false;
}

int Simulation::construct_impl(const std::string& kind, Point origin, const std::vector<int>& builder_ids, int player) {
    const Json& spec = mechanics["buildings"][kind];
    if (builder_ids.empty()) return reject("no_builder") ? 0 : -1;
    for (int b : builder_ids)
        if (!villagers.contains(b)) return reject("no_builder") ? 0 : -1;
    int owner = player;
    for (int b : builder_ids)
        if (villagers.get(b)->owner != owner) return reject("invalid") ? 0 : -1;
    Player& p = players[owner];
    if (kind == "town_center") {
        // A second Town Center waits for Castle. The first is allowed with no age,
        // so a start that has none can still be built.
        bool already = false;
        for (int id : world.buildings.order) {
            const Building* b = world.buildings.get(id);
            if (b && b->owner == owner && b->kind == "town_center") already = true;
        }
        if (already && age_rank(p.age) < age_rank("castle")) return reject("age_locked") ? 0 : -1;
    } else if (spec.has("age") && age_rank(p.age) < age_rank(spec["age"].s)) return reject("age_locked") ? 0 : -1;
    if (spec.has("requires") && !civ_table().at(p.civ).no_age_buildings) {
        auto have = completed_buildings(owner);
        for (auto& req : spec["requires"].a)
            if (!have.count(req.s)) return reject("requires") ? 0 : -1;
    }
    int width = static_cast<int>(spec["footprint"][0].n);
    int height = static_cast<int>(spec["footprint"][1].n);
    bool on_water = spec.flag("water");
    if (!world.footprint_free(origin, width, height, on_water, kind == "farm")) return reject("footprint") ? 0 : -1;
    if (footprint_blocked_by_enemy(origin, width, height, owner)) {
        record("construction_blocked", sid("player", owner));
        return reject("enemy") ? 0 : -1;
    }
    Json cost = building_cost(kind, owner);
    if (!can_afford(cost, owner)) return reject("cost") ? 0 : -1;
    pay(cost, owner);
    Building bld;
    bld.id = next_entity_id++;
    bld.kind = kind;
    bld.position = {double(static_cast<int>(origin.x)), double(static_cast<int>(origin.y))};
    bld.width = width;
    bld.height = height;
    bld.progress = 0;
    for (int id : builder_ids) bld.builders.add(id);
    bld.owner = owner;
    // Record the amount this player was charged. A civilization discount changes it,
    // and cancelling the foundation refunds that charge rather than the catalog price.
    for (auto& kv : cost.o) bld.cost_paid[kv.first] = kv.second.n;
    int bid = bld.id;
    world.buildings.set(bid, std::move(bld));
    world.invalidate();
    Building* bp = world.buildings.get(bid);
    auto goals = adjacent_tiles(building_tiles(*bp));
    int assigned = 0;
    for (int vid : builder_ids) {
        Villager* v = villagers.get(vid);
        auto path = find_path(world, v->position, goals, bid);
        if (!path.empty() || tile_in(tile_of(v->position), goals)) {
            v->mode = VMode::WalkBuild;
            v->target_id = bid;
            v->path = std::move(path);
            v->has_retreat = false;
            ++assigned;
        }
    }
    if (assigned == 0) {
        world.buildings.erase(bid);
        world.invalidate();
        for (auto& kv : cost.o) p.stock[(int)resource_from(kv.first)] += kv.second.n;
        reject("no_path");
        return -1;
    }
    record("construction_started", sid("building", bid));
    return bid;
}

bool Simulation::delete_building_impl(int building_id) {
    Building* building = world.buildings.get(building_id);
    if (!building || building->kind == "town_center") return false;
    if (!building->complete()) {
        for (auto& kv : building->cost_paid)
            players[building->owner].stock[(int)resource_from(kv.first)] += kv.second * (1.0 - building->progress);
    }
    // v13 (17 Nov 2026, AOE_V13_FARM_DELETE): a farm's food is a separate node at its centre (spawn_farm_node). Deleting the
    // farm left that node, so a "deleted" farm kept feeding villagers from an invisible plot while the land was reused (the AI
    // deletes about 26 farms a game to make room). In the game the food goes with the farm.
    if (v13_farm_delete && building->kind == "farm" && building->complete()) {
        Point c{building->position.x + 1, building->position.y + 1};
        std::vector<int> drop;
        for (int id : world.resources.order) {
            const ResourceNode* n = world.resources.get(id);
            if (n && n->kind == "farm" && n->owner == building->owner && std::abs(n->position.x - c.x) < 1e-9 &&
                std::abs(n->position.y - c.y) < 1e-9)
                drop.push_back(id);
        }
        for (int id : drop) world.resources.erase(id);
    }
    world.buildings.erase(building_id);
    world.invalidate();
    record("deleted", sid("building", building_id));
    return true;
}

bool Simulation::assign_build_impl(int villager_id, int building_id) {
    Building* building = world.buildings.get(building_id);
    Villager* villager = villagers.get(villager_id);
    if (!building || building->complete() || !villager || building->owner != villager->owner) return reject("invalid");
    auto goals = adjacent_tiles(building_tiles(*building));
    auto path = find_path(world, villager->position, goals, building->id);
    if (path.empty() && !tile_in(tile_of(villager->position), goals)) return reject("no_path");
    villager->mode = VMode::WalkBuild;
    villager->target_id = building->id;
    villager->path = std::move(path);
    villager->has_retreat = false;
    building->builders.add(villager_id);
    record("task_assigned", sid("villager", villager->id));
    return true;
}

bool Simulation::find_build_site(Point point, const std::string& kind, int radius, int player, int margin, Point& out,
                                 const Point* reach_from) {
    const Json& spec = mechanics["buildings"][kind];
    int width = static_cast<int>(spec["footprint"][0].n);
    int height = static_cast<int>(spec["footprint"][1].n);
    bool on_water = spec.flag("water");
    int want_region = -1;
    if (reach_from && !on_water) {
        if (!world.blocked_valid) world.recompute_blocked();
        if (!world.region_valid) world.recompute_regions();
        Point t = tile_of(*reach_from);
        int tx = static_cast<int>(t.x), ty = static_cast<int>(t.y);
        if (world.in_bounds_xy(tx, ty)) want_region = world.region[ty * world.width + tx];
        const int nb[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
        for (int k = 0; k < 4 && want_region < 0; ++k)
            if (world.in_bounds_xy(tx + nb[k][0], ty + nb[k][1])) want_region = world.region[(ty + nb[k][1]) * world.width + tx + nb[k][0]];
    }
    // v11: with no reach_from, a site must touch (on its ring of adjacent tiles) a region that holds one of
    // the player's villagers, so some villager can walk to it. Before, sites across water or behind a
    // forest were accepted and construct() refused them with no_path (2.8% of all orders in v9).
    std::vector<int> builder_regions;
    if (!reach_from && site_needs_builder_region && player > 0 && player < static_cast<int>(players.size())) {
        // v13: with site_tc_regions_only the site must touch a region next to one of the player's Town Centers (its own
        // landmass), not any region a villager stands in; used for the wider searches, which otherwise put houses and the
        // Mill on another island (Pilgrims).
        for (int vid : villagers.order) {
            if (site_tc_regions_only) break;
            const Villager* v = villagers.get(vid);
            if (!v || v->owner != player || v->mode == VMode::Aboard) continue;
            int rr[5], nr = regions_at(v->position, rr);
            for (int k = 0; k < nr; ++k)
                if (std::find(builder_regions.begin(), builder_regions.end(), rr[k]) == builder_regions.end())
                    builder_regions.push_back(rr[k]);
        }
        // New villagers appear next to a Town Center, so its neighbouring regions count too (Shipwreck:
        // the only builder stood in a 2-tile pocket by the coast while the TC's other sides open onto
        // the island; without this no house site passed and the policy shipped everyone away).
        for (int bid : world.buildings.order) {
            const Building* b = world.buildings.get(bid);
            if (!b || b->owner != player || b->kind != "town_center") continue;  // foundations too: villagers will spawn there
            for (Point pt : adjacent_tiles(building_tiles(*b))) {
                int x = static_cast<int>(pt.x), y = static_cast<int>(pt.y);
                if (!world.in_bounds_xy(x, y)) continue;
                int r = world.region[y * world.width + x];
                if (r >= 0 && std::find(builder_regions.begin(), builder_regions.end(), r) == builder_regions.end())
                    builder_regions.push_back(r);
            }
        }
    }
    if (site_tc_regions_only && !reach_from && builder_regions.empty()) return false;  // v13: no Town Center, no wider search
    // Under fog, dock, house, mining_camp, mill, farm, wonder, and stone_wall sites only inspect seen tiles.
    const bool fog_guarded_kind = on_water || kind == "house" || kind == "mining_camp" || kind == "mill" ||
                                  kind == "farm" || kind == "wonder" || kind == "stone_wall";
    const bool fog_site = fog_guarded_kind && fog_enabled && player > 0 &&
                          player < static_cast<int>(players.size()) && !players[player].fog.explored.empty();
    auto site_seen = [&](int x, int y) {
        if (!fog_site) return true;
        if (!world.in_bounds_xy(x, y)) return false;
        Point p{static_cast<double>(x), static_cast<double>(y)};
        const FogMap& fog = players[player].fog;
        return fog.is_explored(p) || fog.is_visible(p);
    };
    auto touches_builder = [&](int x, int y) {
        if (builder_regions.empty()) return true;
        for (int xx = x - 1; xx <= x + width; ++xx)
            for (int yy = y - 1; yy <= y + height; ++yy) {
                if (xx >= x && xx < x + width && yy >= y && yy < y + height) continue;
                if (!world.in_bounds_xy(xx, yy)) continue;
                if (fog_site && !site_seen(xx, yy)) continue;
                int r = world.region[yy * world.width + xx];
                if (r >= 0 && std::find(builder_regions.begin(), builder_regions.end(), r) != builder_regions.end()) return true;
            }
        return false;
    };
    int px = static_cast<int>(py_round_half_even(point.x));
    int py = static_cast<int>(py_round_half_even(point.y));
    bool found = false;
    double best_d = 1e18;
    int x_lo = std::max(0, px - radius);
    int x_hi = std::min(world.width - width, px + radius);
    int y_lo = std::max(0, py - radius);
    int y_hi = std::min(world.height - height, py + radius);
    for (int x = x_lo; x <= x_hi; ++x) {
        for (int y = y_lo; y <= y_hi; ++y) {
            double dx = x + (width - 1) / 2.0 - point.x;
            double dy = y + (height - 1) / 2.0 - point.y;
            double d = dx * dx + dy * dy;
            if (d >= best_d) continue;
            Point cand{double(x), double(y)};
            if (fog_site) {
                bool seen_footprint = true;
                for (int ox = 0; ox < width && seen_footprint; ++ox)
                    for (int oy = 0; oy < height; ++oy)
                        if (!site_seen(x + ox, y + oy)) seen_footprint = false;
                if (!seen_footprint) continue;
            }
            if (!world.footprint_free(cand, width, height, on_water, kind == "farm")) continue;
            if (fog_site && on_water) {
                bool amp_only = true;
                for (int ox = 0; ox < width && amp_only; ++ox) {
                    for (int oy = 0; oy < height && amp_only; ++oy) {
                        int i = (y + oy) * world.width + (x + ox);
                        bool amp = i >= 0 && i < static_cast<int>(world.amphibious.size()) && world.amphibious[i];
                        if (!amp) amp_only = false;
                    }
                }
                if (!amp_only) {
                    bool dry = false;
                    for (int xx = x - 1; xx <= x + width && !dry; ++xx) {
                        for (int yy = y - 1; yy <= y + height && !dry; ++yy) {
                            if (xx >= x && xx < x + width && yy >= y && yy < y + height) continue;
                            if (!world.in_bounds_xy(xx, yy) || !site_seen(xx, yy)) continue;
                            if (!world.water[yy * world.width + xx]) dry = true;
                        }
                    }
                    if (!dry) continue;
                }
            }
            if (want_region >= 0 && world.region[y * world.width + x] != want_region) continue;
            if (site_explored_only && player > 0 && player < static_cast<int>(players.size()) &&
                !players[player].fog.is_explored(Point{x + width / 2.0, y + height / 2.0}))
                continue;
            if (!touches_builder(x, y)) continue;
            if (margin && !on_water && kind != "farm") {
                bool bad = false;
                for (int xx = x - margin; xx < x + width + margin && !bad; ++xx) {
                    for (int yy = y - margin; yy < y + height + margin; ++yy) {
                        bool in_fp = xx >= x && xx < x + width && yy >= y && yy < y + height;
                        if (in_fp) continue;
                        if (!world.in_bounds_xy(xx, yy)) continue;
                        if (fog_site && !site_seen(xx, yy)) continue;
                        if (world.blocked_at(xx, yy)) bad = true;
                    }
                }
                if (bad) continue;
            }
            if (footprint_blocked_by_enemy(cand, width, height, player)) continue;
            out = cand;
            best_d = d;
            found = true;
        }
    }
    return found;
}

bool Simulation::find_dock_site(int player, Point& out) {
    int radius = std::max(world.width, world.height);
    return find_build_site(tc_center(player), "dock", radius, player, 0, out);
}

Building* Simulation::completed_kind(int owner, const std::string& kind) {
    for (int id : world.buildings.order) {
        Building* b = world.buildings.get(id);
        if (b && b->owner == owner && b->kind == kind && b->complete()) return b;
    }
    return nullptr;
}

bool Simulation::queue_dock_unit_impl(const std::string& kind, int player, bool ignore_pop) {
    if (!mechanics["extensions"].has(kind)) return reject("unknown");
    const Json& spec = mechanics["extensions"][kind];
    std::string need = (kind == "fishing_ship" || kind == "transport_ship") ? "dock" : "market";
    if (!completed_kind(player, need)) return reject("no_building");
    // A transport is how a cap-0 start reaches a dry patch that can hold the first Town Center.
    // Once a Town Center exists, the normal population check applies.
    // ignore_pop is the stuck-island case: the ship is how those villagers leave.
    bool have_tc = completed_kind(player, "town_center") != nullptr;
    if (!ignore_pop && (have_tc || kind != "transport_ship") &&
        population(player) + static_cast<int>(players[player].dock_queue.size()) >= pop_cap(player))
        return reject("pop_cap");
    if (!can_afford(spec["cost"], player)) return reject("cost");
    pay(spec["cost"], player);
    ProdItem item;
    item.kind = kind;
    item.remaining = spec["train_time"].n;
    players[player].dock_queue.push_back(item);
    record("queue_started", need + ":" + std::to_string(player));
    return true;
}

bool Simulation::market_exchange_impl(int player, const std::string& resource, const std::string& side, int clicks) {
    auto it = market_price.find(resource);
    if (it == market_price.end() || (side != "buy" && side != "sell") || clicks < 1) return reject("invalid");
    if (!completed_kind(player, "market")) return reject("no_market");
    const Json& spec = mechanics["extensions"]["market_trade"];
    double lot = spec["lot"].n;
    const double civ_fee = civ_v10 ? civ_info(player).market_fee : -1.0;
    const double buy_mul = (civ_fee >= 0) ? (1.0 + civ_fee) : spec["buy_multiplier"].n;
    const double sell_mul = (civ_fee >= 0) ? (1.0 - civ_fee) : spec["sell_multiplier"].n;
    int done = 0;
    for (int i = 0; i < clicks; ++i) {
        double rate = market_price[resource];
        double gold = (side == "buy" ? buy_mul : sell_mul) * rate;
        Player& p = players[player];
        if (side == "buy") {
            if (p.stock[(int)Resource::Gold] + 1e-9 < gold) break;
            p.stock[(int)Resource::Gold] -= gold;
            p.stock[(int)resource_from(resource)] += lot;
            rate = std::min(spec["ceiling"].n, rate + spec["step"].n);
        } else {
            if (p.stock[(int)resource_from(resource)] + 1e-9 < lot) break;
            p.stock[(int)resource_from(resource)] -= lot;
            p.stock[(int)Resource::Gold] += gold;
            rate = std::max(spec["floor"].n, rate - spec["step"].n);
        }
        market_price[resource] = rate;
        done += 1;
    }
    if (done == 0) return reject("cost");
    record("market_trade", "player:" + std::to_string(player));
    return true;
}

void Simulation::advance_dock_queue(int pid, double dt) {
    auto& q = players[pid].dock_queue;
    if (q.empty()) return;
    q[0].remaining -= dt;
    if (q[0].remaining > 1e-9) return;
    std::string kind = q[0].kind;
    q.erase(q.begin());
    const Json& spec = mechanics["extensions"][kind];
    std::string need = (kind == "fishing_ship" || kind == "transport_ship") ? "dock" : "market";
    Building* home = completed_kind(pid, need);
    if (!home) return;
    Unit u;
    u.id = next_entity_id++;
    u.kind = kind;
    u.position = home->center();
    u.hp = u.max_hp = spec["hp"].n;
    u.owner = pid;
    u.mode = "idle";
    u.home_id = home->id;
    int id = u.id;
    units.set(id, std::move(u));
    record("unit_trained", sid("unit", id));
    if (kind == "fishing_ship") task_fishing_ship(id);
    else if (kind == "trade_cart") {
        for (int other = 1; other <= n_players; ++other) {
            if (other != pid && completed_kind(other, "market")) {
                task_trade_cart(id, other);
                break;
            }
        }
    }
}

// Fog uses the same known-node list as villager gathering. A shoal that has
// not been seen is not a fishing target, even when it is the nearest one.
static bool known_fish(const Simulation& sim, int owner, const ResourceNode& node) {
    if (!sim.fog_enabled) return true;
    const Player& player = sim.players[owner];
    if (player.fog.explored.empty()) return true;
    const KnownNode* known = player.known.get(node.id);
    return known && known->amount > EPS && (known->kind == "fish" || known->kind == "deep_fish");
}

bool Simulation::task_fishing_ship(int unit_id) {
    Unit* unit = units.get(unit_id);
    if (!unit || unit->kind != "fishing_ship") return false;
    ResourceNode* best = nullptr;
    double best_d = 1e300;
    const double radius = players[unit->owner].fish_radius;  // v7: 0 = no limit
    std::vector<Point> docks;
    if (radius > 0)
        for (int id : world.buildings.order)
            if (const Building* b = world.buildings.get(id); b && b->owner == unit->owner && b->kind == "dock" && b->complete()) docks.push_back(b->center());
    for (int id : world.resources.order) {
        ResourceNode* n = world.resources.get(id);
        if (!n || n->amount <= 0) continue;
        if (n->kind != "fish" && n->kind != "deep_fish") continue;
        if (!known_fish(*this, unit->owner, *n)) continue;
        if (radius > 0) {
            double dd = 1e300;
            for (Point p : docks) dd = std::min(dd, dist(p, n->position));
            if (dd > radius) continue;
        }
        double d = dist(n->position, unit->position);
        if (d < best_d || (d == best_d && best && n->id < best->id)) {
            best_d = d;
            best = n;
        }
    }
    if (!best) {
        unit->target = -1;
        if (unit->mode == "fish") unit->mode = "idle";
        return false;
    }
    unit->target = best->id;
    unit->mode = "fish";
    return true;
}

int Simulation::transport_capacity() const {
    return std::min(20, std::max(0, static_cast<int>(mechanics["extensions"]["transport_ship"]["capacity"].n)));
}

static bool standing_on_tile(Point pos, const std::vector<Point>& tiles) {
    Point here = tile_of(pos);
    for (Point t : tiles)
        if (t.x == here.x && t.y == here.y) return true;
    return false;
}

static bool water_at(const WorldMap& world, int x, int y) {
    return world.in_bounds_xy(x, y) && world.water[y * world.width + x] != 0;
}

static bool sail_at(const WorldMap& world, int x, int y) {
    return world.sail_at(x, y);
}

std::vector<Point> Simulation::boarding_tiles(const Unit& ship) const {
    std::vector<Point> seeds{tile_of(ship.position)};
    const Building* dock = ship.home_id >= 0 ? world.buildings.get(ship.home_id) : nullptr;
    if (dock && dist(ship.position, dock->center()) <= 3.0) {
        for (Point t : building_tiles(*dock)) seeds.push_back(t);
    }
    std::vector<Point> land;
    for (Point tile : seeds) {
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                Point neighbor{tile.x + dx, tile.y + dy};
                if (!world.walkable(neighbor)) continue;
                bool seen = false;
                for (Point p : land)
                    if (p.x == neighbor.x && p.y == neighbor.y) seen = true;
                if (!seen) land.push_back(neighbor);
            }
        }
    }
    return land;
}

bool Simulation::embark(int ship_id, int villager_id) {
    Unit* ship = units.get(ship_id);
    Villager* villager = villagers.get(villager_id);
    if (!ship || !villager || ship->kind != "transport_ship") return false;
    if (villager->owner != ship->owner) return false;
    for (int id : ship->passengers)
        if (id == villager->id) return true;
    if (villager->mode == VMode::Aboard) return false;
    if (ship->passenger_count() >= transport_capacity()) return false;
    if (!standing_on_tile(villager->position, boarding_tiles(*ship))) return false;
    villager->mode = VMode::Aboard;
    villager->path.clear();
    villager->target_id = ship->id;
    if (trace_landings) {
        boarding_origins[villager->id] = villager->position;
        pending_landing_deposits.erase(villager->id);
    }
    villager->position = ship->position;
    ship->passengers.push_back(villager->id);
    record("embarked", sid("villager", villager->id));
    return true;
}

bool Simulation::embark_unit(int ship_id, int unit_id) {
    Unit* ship = units.get(ship_id);
    Unit* unit = units.get(unit_id);
    if (!ship || !unit || ship->kind != "transport_ship" || unit->kind != "scout") return false;
    if (unit->owner != ship->owner || unit->hp <= 0) return false;
    for (int id : ship->passengers)
        if (id == unit->id) return true;
    if (unit->mode == "aboard") return false;
    if (ship->passenger_count() >= transport_capacity()) return false;
    if (!standing_on_tile(unit->position, boarding_tiles(*ship))) return false;
    unit->mode = "aboard";
    unit->path.clear();
    unit->waypoints.clear();
    unit->target = ship->id;
    if (trace_landings) boarding_origins[unit->id] = unit->position;
    unit->position = ship->position;
    ship->passengers.push_back(unit->id);
    record("embarked", sid("unit", unit->id));
    return true;
}

bool Simulation::embark_sheep(int ship_id, int sheep_id) {
    Unit* ship = units.get(ship_id);
    ResourceNode* sheep = world.resources.get(sheep_id);
    if (!ship || !sheep || ship->kind != "transport_ship" || ship->hp <= 0) return false;
    if (sheep->kind != "sheep" || !sheep->alive || sheep->owner != ship->owner) return false;
    for (int id : ship->sheep_passengers)
        if (id == sheep->id) return true;
    if (sheep->mode == "aboard") return false;
    if (ship->passenger_count() >= transport_capacity()) return false;
    if (!standing_on_tile(sheep->position, boarding_tiles(*ship))) return false;
    sheep->mode = "aboard";
    sheep->path.clear();
    sheep->has_goal = false;
    sheep->target_id = ship->id;
    if (trace_landings) boarding_origins[sheep->id] = sheep->position;
    sheep->position = ship->position;
    ship->sheep_passengers.push_back(sheep->id);
    record("embarked", sid("node", sheep->id));
    return true;
}

bool Simulation::approach_transport_impl(int ship_id, int villager_id) {
    if (embark(ship_id, villager_id)) return true;
    Unit* ship = units.get(ship_id);
    Villager* villager = villagers.get(villager_id);
    if (!ship || !villager || ship->kind != "transport_ship") return reject("invalid");
    if (villager->owner != ship->owner || villager->mode == VMode::Aboard) return reject("aboard");
    if (ship->passenger_count() >= transport_capacity()) return reject("ship_full");
    std::vector<Point> tiles = boarding_tiles(*ship);
    if (tiles.empty()) return reject("no_shore_tile");
    std::vector<Point> path = find_path(world, villager->position, tiles);
    if (path.empty() && !standing_on_tile(villager->position, tiles)) return reject("no_path");
    villager->mode = VMode::Boarding;
    villager->target_id = ship->id;
    villager->path = std::move(path);
    return true;
}

bool Simulation::approach_transport_unit_impl(int ship_id, int unit_id) {
    if (embark_unit(ship_id, unit_id)) return true;
    Unit* ship = units.get(ship_id);
    Unit* unit = units.get(unit_id);
    if (!ship || !unit || ship->kind != "transport_ship" || unit->kind != "scout") return reject("invalid");
    if (unit->owner != ship->owner || unit->hp <= 0 || unit->mode == "aboard") return reject("aboard");
    if (ship->passenger_count() >= transport_capacity()) return reject("ship_full");
    std::vector<Point> tiles = boarding_tiles(*ship);
    if (tiles.empty()) return reject("no_shore_tile");
    std::vector<Point> path = find_path(world, unit->position, tiles);
    if (path.empty() && !standing_on_tile(unit->position, tiles)) return reject("no_path");
    unit->mode = "boarding";
    unit->target = ship->id;
    unit->path = std::move(path);
    unit->waypoints.clear();
    return true;
}

bool Simulation::approach_transport_sheep_impl(int ship_id, int sheep_id) {
    if (embark_sheep(ship_id, sheep_id)) return true;
    Unit* ship = units.get(ship_id);
    ResourceNode* sheep = world.resources.get(sheep_id);
    if (!ship || !sheep || ship->kind != "transport_ship" || ship->hp <= 0 ||
        sheep->kind != "sheep" || !sheep->alive || sheep->owner != ship->owner)
        return reject("invalid");
    if (sheep->mode == "aboard") return reject("aboard");
    if (ship->passenger_count() >= transport_capacity()) return reject("ship_full");
    std::vector<Point> tiles = boarding_tiles(*ship);
    if (tiles.empty()) return reject("no_shore_tile");
    std::vector<Point> path = find_path(world, sheep->position, tiles);
    if (path.empty() && !standing_on_tile(sheep->position, tiles)) return reject("no_path");
    sheep->mode = "boarding";
    sheep->target_id = ship->id;
    sheep->path = std::move(path);
    sheep->has_goal = false;
    return true;
}

// Tiles a transport can sail to: 8-neighbour, no diagonal corner cutting, as water_path.
static void mark_reachable_water(const WorldMap& world, Point from, std::vector<char>& wet) {
    const int W = world.width, H = world.height;
    wet.assign(static_cast<size_t>(W) * H, 0);
    Point start = tile_of(from);
    int sx = static_cast<int>(start.x), sy = static_cast<int>(start.y);
    if (!world.in_bounds_xy(sx, sy)) return;
    std::vector<int> q{sy * W + sx};
    wet[sy * W + sx] = 1;
    const int dx8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int dy8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    for (size_t head = 0; head < q.size(); ++head) {
        int c = q[head], cx = c % W, cy = c / W;
        for (int k = 0; k < 8; ++k) {
            int nx = cx + dx8[k], ny = cy + dy8[k];
            if (!world.in_bounds_xy(nx, ny) || wet[ny * W + nx] || !world.sail_at(nx, ny)) continue;
            if (k >= 4 && (!world.sail_at(cx + dx8[k], cy) || !world.sail_at(cx, cy + dy8[k]))) continue;
            wet[ny * W + nx] = 1;
            q.push_back(ny * W + nx);
        }
    }
}

bool Simulation::other_shore(const Unit& ship, Point& out) const {
    const int w = world.width, h = world.height;
    std::vector<int> label(w * h, -1);
    std::vector<std::vector<Point>> comps;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (world.water[y * w + x] || label[y * w + x] >= 0) continue;
            int id = static_cast<int>(comps.size());
            std::vector<Point> comp;
            std::vector<std::pair<int, int>> stack{{x, y}};
            while (!stack.empty()) {
                auto [tx, ty] = stack.back();
                stack.pop_back();
                if (!world.in_bounds_xy(tx, ty) || label[ty * w + tx] >= 0 || world.water[ty * w + tx]) continue;
                label[ty * w + tx] = id;
                comp.push_back({static_cast<double>(tx), static_cast<double>(ty)});
                stack.push_back({tx + 1, ty});
                stack.push_back({tx - 1, ty});
                stack.push_back({tx, ty + 1});
                stack.push_back({tx, ty - 1});
            }
            comps.push_back(std::move(comp));
        }
    }
    auto comp_at = [&](int x, int y) -> int {
        if (!world.in_bounds_xy(x, y) || world.water[y * w + x]) return -1;
        return label[y * w + x];
    };
    int home = -1;
    std::vector<Point> seeds;
    if (const Building* dock = ship.home_id >= 0 ? world.buildings.get(ship.home_id) : nullptr)
        for (Point t : building_tiles(*dock)) seeds.push_back(t);
    seeds.push_back(tile_of(ship.position));
    for (Point tile : seeds) {
        bool found = false;
        for (int dx = -1; dx <= 1 && !found; ++dx) {
            for (int dy = -1; dy <= 1 && !found; ++dy) {
                int c = comp_at(static_cast<int>(tile.x) + dx, static_cast<int>(tile.y) + dy);
                if (c >= 0) {
                    home = c;
                    found = true;
                }
            }
        }
        if (found) break;
    }
    // The largest other landmass can face a different sea. Only a shore on water this ship can
    // reach is usable; otherwise the order used to start a trip with an empty route.
    std::vector<char> reachable;
    mark_reachable_water(world, ship.position, reachable);
    int dest = -1;
    int dest_n = -1;
    Point best{0, 0};
    for (int c = 0; c < static_cast<int>(comps.size()); ++c) {
        if (c == home || comps[c].empty()) continue;
        int n = static_cast<int>(comps[c].size());
        if (n <= dest_n) continue;
        bool any = false;
        double best_d = 1e300;
        Point shore{0, 0};
        for (Point tile : comps[c]) {
            const int dirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            for (auto& dxy : dirs) {
                int wx = static_cast<int>(tile.x) + dxy[0], wy = static_cast<int>(tile.y) + dxy[1];
                if (!water_at(world, wx, wy) || !reachable[wy * w + wx]) continue;
                double dx = wx - ship.position.x, dy = wy - ship.position.y;
                double dist2 = dx * dx + dy * dy;
                if (dist2 < best_d) {
                    best_d = dist2;
                    shore = {static_cast<double>(wx), static_cast<double>(wy)};
                    any = true;
                }
            }
        }
        if (!any) continue;
        dest_n = n;
        dest = c;
        best = shore;
    }
    if (dest < 0) return false;
    out = best;
    return true;
}

int Simulation::unload_passengers(int ship_id) {
    Unit* ship = units.get(ship_id);
    if (!ship || ship->kind != "transport_ship") return 0;
    Point here = tile_of(ship->position);
    // A water tile can touch one shore on a side and another only at a corner.
    // The side shore is the one this tile was sailed to. Use a corner only when
    // no side or center tile is walkable.
    std::vector<Point> beside, corner;
    for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy) {
            Point tile{here.x + dx, here.y + dy};
            if (!world.walkable(tile)) continue;
            if (dx == 0 || dy == 0) beside.push_back(tile);
            else corner.push_back(tile);
        }
    const std::vector<Point>& spots = beside.empty() ? corner : beside;
    if (spots.empty()) return 0;
    const auto trace_landing = [&](int passenger, const char* kind, Point spot) {
        if (!trace_landings) return;
        auto origin = boarding_origins.find(passenger);
        if (origin == boarding_origins.end()) return;
        landing_trace.push_back({time, ship_id, passenger, ship->owner, kind, origin->second, spot});
        boarding_origins.erase(origin);
    };
    const bool had_passengers = ship->has_passengers();
    int landed = 0;
    for (int vid : ship->passengers) {
        Villager* villager = villagers.get(vid);
        Unit* passenger = units.get(vid);
        Point spot = spots[landed % static_cast<int>(spots.size())];
        if (villager && villager->mode == VMode::Aboard) {
            villager->position = spot;
            villager->mode = VMode::Idle;
            villager->path.clear();
            villager->target_id = -1;
            ++landed;
            record("unloaded", sid("villager", vid));
            const auto previous_landings = landing_trace.size();
            trace_landing(vid, "villager", spot);
            if (landing_trace.size() != previous_landings)
                pending_landing_deposits[vid] = previous_landings;
        } else if (passenger && passenger->kind == "scout" && passenger->mode == "aboard") {
            passenger->position = spot;
            passenger->mode = "idle";
            passenger->path.clear();
            passenger->waypoints.clear();
            passenger->target = -1;
            ++landed;
            record("unloaded", sid("unit", vid));
            trace_landing(vid, "scout", spot);
        } else {
            // The entity already left the ship or no longer exists.
            boarding_origins.erase(vid);
        }
    }
    for (int sid_node : ship->sheep_passengers) {
        ResourceNode* sheep = world.resources.get(sid_node);
        Point spot = spots[landed % static_cast<int>(spots.size())];
        if (sheep && sheep->kind == "sheep" && sheep->alive && sheep->mode == "aboard") {
            sheep->position = spot;
            sheep->mode = "idle";
            sheep->path.clear();
            sheep->has_goal = false;
            sheep->target_id = -1;
            ++landed;
            record("unloaded", sid("node", sid_node));
            trace_landing(sid_node, "sheep", spot);
        } else {
            boarding_origins.erase(sid_node);
        }
    }
    if (landed && measure_gathering && ship->owner > 0) {
        auto& stats = gathering_stats[ship->owner];
        ++stats.transport_landings;
        stats.passengers_unloaded += landed;
    }
    if (had_passengers) {
        ship->passengers.clear();
        ship->sheep_passengers.clear();
        ship->mode = "idle";
        ship->has_sail = false;
    }
    return landed;
}

// Breadth-first path over sailable tiles (8-neighbour, no diagonal corner cutting).
// Before 15 Nov 2026 ships only moved in a straight line toward the shore and stuck on
// any coast in between (Graupel, Shipwreck). Returns tile waypoints, empty if none.
static std::vector<Point> water_path(const WorldMap& world, Point from, Point goal) {
    const int W = world.width, H = world.height;
    Point s = tile_of(from), g = tile_of(goal);
    int sx = static_cast<int>(s.x), sy = static_cast<int>(s.y), gx = static_cast<int>(g.x), gy = static_cast<int>(g.y);
    if (!world.in_bounds_xy(sx, sy) || !world.in_bounds_xy(gx, gy)) return {};
    std::vector<int> prev(W * H, -2);
    std::vector<int> q;
    q.reserve(W * H);
    prev[sy * W + sx] = -1;
    q.push_back(sy * W + sx);
    const int dx8[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dy8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    bool found = false;
    for (size_t h = 0; h < q.size(); ++h) {
        int cur = q[h], cx = cur % W, cy = cur / W;
        if (cx == gx && cy == gy) { found = true; break; }
        for (int k = 0; k < 8; ++k) {
            int nx = cx + dx8[k], ny = cy + dy8[k];
            if (!world.in_bounds_xy(nx, ny) || prev[ny * W + nx] != -2) continue;
            bool goal_tile = nx == gx && ny == gy;
            if (!goal_tile && !world.sail_at(nx, ny)) continue;
            if (k >= 4 && (!world.sail_at(cx + dx8[k], cy) || !world.sail_at(cx, cy + dy8[k]))) continue;
            prev[ny * W + nx] = cur;
            q.push_back(ny * W + nx);
        }
    }
    if (!found) return {};
    std::vector<Point> out;
    for (int cur = gy * W + gx; cur != -1 && cur != sy * W + sx; cur = prev[cur])
        out.push_back({static_cast<double>(cur % W), static_cast<double>(cur / W)});
    std::reverse(out.begin(), out.end());
    return out;
}

// v11: sail an idle transport to the nearest sailable tile beside land of the region holding `land_point`, so
// villagers there can board (the policy used to order boarding from a region that could not reach the ship,
// every tick: 18% of all orders on the v11 maps).
bool Simulation::ship_meet(int ship_id, Point land_point) {
    Unit* ship = units.get(ship_id);
    if (!ship || ship->kind != "transport_ship" || ship->mode == "sail_unload") return false;
    int want[5];
    int nw = regions_at(land_point, want);
    if (nw == 0) return false;
    const int W = world.width, H = world.height;
    Point st = tile_of(ship->position);
    int sx = static_cast<int>(st.x), sy = static_cast<int>(st.y);
    if (!world.in_bounds_xy(sx, sy)) return false;
    std::vector<char> seen(static_cast<size_t>(W) * H, 0);
    std::vector<int> q{sy * W + sx};
    seen[sy * W + sx] = 1;
    for (size_t h = 0; h < q.size(); ++h) {
        int c = q[h], cx = c % W, cy = c / W;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy) {
                int nx = cx + dx, ny = cy + dy;
                if ((!dx && !dy) || !world.in_bounds_xy(nx, ny)) continue;
                int r = world.region[ny * W + nx];
                for (int k = 0; k < nw; ++k)
                    if (r >= 0 && r == want[k]) {
                        Point goal{double(cx), double(cy)};
                        if (dist(ship->position, goal) < 1.0) return true;  // already there
                        auto path = water_path(world, ship->position, goal);
                        if (path.empty()) return false;
                        ship->sail_to = goal;
                        ship->has_sail = true;
                        ship->mode = "sail_meet";
                        ship->path = std::move(path);
                        return true;
                    }
            }
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy) {
                int nx = cx + dx, ny = cy + dy;
                if ((!dx && !dy) || !world.in_bounds_xy(nx, ny) || seen[ny * W + nx] || !world.sail_at(nx, ny)) continue;
                seen[ny * W + nx] = 1;
                q.push_back(ny * W + nx);
            }
    }
    return false;
}

bool Simulation::nearest_landing_water(Point from, Point& out) {
    const int W = world.width, H = world.height;
    Point st = tile_of(from);
    int sx = static_cast<int>(st.x), sy = static_cast<int>(st.y);
    if (!world.in_bounds_xy(sx, sy)) return false;
    std::vector<char> seen(static_cast<size_t>(W) * H, 0);
    std::vector<int> q{sy * W + sx};
    seen[sy * W + sx] = 1;
    for (size_t h = 0; h < q.size(); ++h) {
        int c = q[h], cx = c % W, cy = c / W;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                if ((dx || dy) && world.walkable(Point{double(cx + dx), double(cy + dy)})) {
                    out = {double(cx), double(cy)};
                    return true;
                }
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy) {
                int nx = cx + dx, ny = cy + dy;
                if ((!dx && !dy) || !world.in_bounds_xy(nx, ny) || seen[ny * W + nx] || !world.sail_at(nx, ny)) continue;
                seen[ny * W + nx] = 1;
                q.push_back(ny * W + nx);
            }
    }
    return false;
}

bool Simulation::order_unload_impl(int ship_id) {
    Unit* ship = units.get(ship_id);
    if (!ship || ship->kind != "transport_ship" || !ship->has_passengers()) return reject("no_passengers");
    Point goal;
    if (!other_shore(*ship, goal)) return reject("no_shore");
    const Point current_tile = tile_of(ship->position);
    if (current_tile.x == goal.x && current_tile.y == goal.y) {
        if (unload_passengers(ship_id) > 0) return true;
        return reject("no_shore_tile");
    }
    auto path = water_path(world, ship->position, goal);
    if (path.empty()) return reject("no_water_path");
    ship->sail_to = goal;
    ship->has_sail = true;
    ship->mode = "sail_unload";
    ship->path = std::move(path);
    record("transport_ordered", sid("unit", ship->id));
    return true;
}

// v5 (15 Nov 2026): sail to a sailable tile the policy chose next to land, and unload there.
bool Simulation::order_unload_at_impl(int ship_id, Point water_tile) {
    Unit* ship = units.get(ship_id);
    if (!ship || ship->kind != "transport_ship" || !ship->has_passengers()) return reject("no_passengers");
    Point g = tile_of(water_tile);
    int gx = static_cast<int>(g.x), gy = static_cast<int>(g.y);
    if (!world.in_bounds_xy(gx, gy) || !world.sail_at(gx, gy)) return reject("not_water");
    const Point current_tile = tile_of(ship->position);
    if (current_tile.x == g.x && current_tile.y == g.y) {
        if (unload_passengers(ship_id) > 0) return true;
        return reject("no_shore_tile");
    }
    auto path = water_path(world, ship->position, g);
    if (path.empty()) return reject("no_water_path");
    ship->sail_to = g;
    ship->has_sail = true;
    ship->mode = "sail_unload";
    ship->path = std::move(path);
    record("transport_ordered", sid("unit", ship->id));
    return true;
}

bool Simulation::order_unload_at(int ship_id, Point water_tile) {
    std::string key = "transport:unload";
    enter_cmd();
    bool r = order_unload_at_impl(ship_id, water_tile);
    leave_cmd();
    tally(key, r);
    return r;
}

void Simulation::ship_toward(Unit& unit, Point goal, double speed, double dt) {
    double dx = goal.x - unit.position.x, dy = goal.y - unit.position.y;
    double d = py_hypot(dx, dy);
    if (d < 1e-9) return;
    double step = std::min(speed * dt, d);
    Point goal_tile = tile_of(goal);
    struct Dir { double x, y; };
    std::vector<Dir> attempts{{dx / d, dy / d}};
    if (dx != 0.0) attempts.push_back({dx > 0 ? 1.0 : -1.0, 0.0});
    if (dy != 0.0) attempts.push_back({0.0, dy > 0 ? 1.0 : -1.0});
    for (Dir s : attempts) {
        double norm = py_hypot(s.x, s.y);
        if (norm < 1e-9) continue;
        double nx = std::min(std::max(unit.position.x + s.x / norm * step, 0.0), world.width - 1.0);
        double ny = std::min(std::max(unit.position.y + s.y / norm * step, 0.0), world.height - 1.0);
        Point tile = tile_of(Point{nx, ny});
        int tx = static_cast<int>(tile.x), ty = static_cast<int>(tile.y);
        if (sail_at(world, tx, ty) || (tile.x == goal_tile.x && tile.y == goal_tile.y)) {
            unit.position = {nx, ny};
            return;
        }
    }
}

void Simulation::advance_transport(Unit& unit, double speed, double dt) {
    if (unit.mode == "sail_meet" && unit.has_sail) {  // v11: empty trip to pick villagers up
        while (!unit.path.empty() && dist(unit.position, unit.path.front()) < 0.3) unit.path.erase(unit.path.begin());
        if (unit.path.size() > 1) ship_toward(unit, unit.path.front(), speed, dt);
        else if (dist(unit.position, unit.sail_to) >= 0.4) ship_toward(unit, unit.sail_to, speed, dt);
        if (dist(unit.position, unit.sail_to) < 0.6 || unit.path.empty()) {
            unit.mode = "idle";
            unit.has_sail = false;
        }
    }
    if (unit.mode == "sail_unload" && unit.has_sail) {
        while (!unit.path.empty() && dist(unit.position, unit.path.front()) < 0.3) unit.path.erase(unit.path.begin());
        if (unit.path.size() > 1) ship_toward(unit, unit.path.front(), speed, dt);
        else if (dist(unit.position, unit.sail_to) >= 0.4) ship_toward(unit, unit.sail_to, speed, dt);
        const Point current_tile = tile_of(unit.position);
        const bool arrived = current_tile.x == unit.sail_to.x &&
                             current_tile.y == unit.sail_to.y &&
                             dist(unit.position, unit.sail_to) < 0.6;
        int landed = arrived ? unload_passengers(unit.id) : 0;
        if (v11_ship && unit.mode == "sail_unload") {
            // v11: a transport that cannot land where it was sent (no walkable tile beside it) or makes no
            // progress for 20 s used to wait there for the rest of the game with everyone aboard
            // (Migration: 20 villagers from 1,750 s on). Now it lands at the nearest reachable shore.
            if (dist(unit.position, unit.unload_stuck_at) > 0.05) {
                unit.unload_stuck_at = unit.position;
                unit.unload_stuck_s = 0;
            } else {
                unit.unload_stuck_s += dt;
            }
            if ((arrived && landed == 0) || unit.unload_stuck_s > 20) {
                unit.unload_stuck_s = 0;
                Point shore;
                if (nearest_landing_water(unit.position, shore)) {
                    if (dist(unit.position, shore) < 1.2) unload_passengers(unit.id);
                    else {
                        unit.sail_to = shore;
                        unit.path = water_path(world, unit.position, shore);
                    }
                }
            }
        }
    }
    Unit* ship = units.get(unit.id);
    if (!ship) return;
    for (int vid : ship->passengers) {
        if (Villager* villager = villagers.get(vid)) {
            if (villager->mode == VMode::Aboard) villager->position = ship->position;
            continue;
        }
        if (Unit* passenger = units.get(vid)) {
            if (passenger->mode == "aboard") passenger->position = ship->position;
        }
    }
    for (int sid_node : ship->sheep_passengers) {
        if (ResourceNode* sheep = world.resources.get(sid_node)) {
            if (sheep->mode == "aboard") sheep->position = ship->position;
        }
    }
}

double Simulation::trade_cart_d(Point a, Point b) const {
    const Json& spec = mechanics["extensions"]["market_trade"];
    double inset = spec["trade_cart_edge_inset"].n;
    double dx = std::max(0.0, std::abs(a.x - b.x) - inset);
    double dy = std::max(0.0, std::abs(a.y - b.y) - inset);
    return std::max(spec["trade_cart_d_floor"].n, py_hypot(dx, dy));
}

Building* Simulation::farthest_market(int owner, Point other) {
    Building* best = nullptr;
    double best_d = -1;
    for (int id : world.buildings.order) {
        Building* b = world.buildings.get(id);
        if (!b || b->owner != owner || b->kind != "market" || !b->complete()) continue;
        double d = dist(b->center(), other);
        if (!best || d > best_d) {
            best = b;
            best_d = d;
        }
    }
    return best;
}

Building* Simulation::closest_market(int owner, Point point) {
    Building* best = nullptr;
    double best_d = 1e300;
    for (int id : world.buildings.order) {
        Building* b = world.buildings.get(id);
        if (!b || b->owner != owner || b->kind != "market" || !b->complete()) continue;
        double d = dist(b->center(), point);
        if (d < best_d) {
            best = b;
            best_d = d;
        }
    }
    return best;
}

bool Simulation::task_trade_cart(int unit_id, int other_player) {
    Unit* unit = units.get(unit_id);
    if (!unit || unit->kind != "trade_cart" || other_player == unit->owner) return false;
    Building* other = completed_kind(other_player, "market");
    Building* own = other ? farthest_market(unit->owner, other->center()) : nullptr;
    if (!other || !own) return false;
    unit->home_id = own->id;
    unit->target = other->id;
    unit->mode = "trade";
    unit->timer = 0;
    return true;
}

bool Simulation::cart_arrived(const Unit& unit, Point goal) const {
    if (dist(unit.position, goal) < 1.6) return true;
    const Building* building = nullptr;
    for (int bid : {unit.home_id, unit.target}) {
        const Building* candidate = bid >= 0 ? world.buildings.get(bid) : nullptr;
        if (candidate && dist(candidate->center(), goal) < 0.1) building = candidate;
    }
    if (!building) return false;
    Point tile = tile_of(unit.position);
    auto tiles = building_tiles(*building);
    auto adj = adjacent_tiles(tiles);
    for (Point t : tiles)
        if (t.x == tile.x && t.y == tile.y) return true;
    for (Point t : adj)
        if (t.x == tile.x && t.y == tile.y) return true;
    return false;
}

void Simulation::follow_trade_path(Unit& unit, Point goal, double speed, double dt) {
    const Building* building = nullptr;
    for (int bid : {unit.home_id, unit.target}) {
        const Building* candidate = bid >= 0 ? world.buildings.get(bid) : nullptr;
        if (candidate && dist(candidate->center(), goal) < 0.1) building = candidate;
    }
    std::vector<Point> goals;
    if (building) {
        for (Point t : adjacent_tiles(building_tiles(*building)))
            if (world.walkable(t)) goals.push_back(t);
    }
    std::vector<Point> path = goals.empty() ? std::vector<Point>{} : find_path(world, unit.position, goals);
    Point step_goal = path.empty() ? goal : path[0];
    std::vector<Point> ignore;
    for (int bid : {unit.home_id, unit.target}) {
        const Building* b = bid >= 0 ? world.buildings.get(bid) : nullptr;
        if (!b) continue;
        for (Point t : building_tiles(*b)) ignore.push_back(t);
    }
    auto stepped = step_free(unit.position, step_goal, speed, dt, &ignore);
    unit.position = stepped.first;
}

void Simulation::advance_ship(Unit& unit, double dt) {
    const Json& spec = mechanics["extensions"][unit.kind];
    double speed = spec["speed"].n;
    if ((unit.kind == "fishing_ship" || unit.kind == "transport_ship") && unit.mode == "explore") {
        if (!unit.has_sail) {
            unit.mode = "idle";
            return;
        }
        while (!unit.path.empty() && dist(unit.position, unit.path.front()) < 0.3)
            unit.path.erase(unit.path.begin());
        if (dist(unit.position, unit.sail_to) >= 0.8 && unit.path.empty() &&
            world.sail_at(tile_coord(unit.sail_to.x), tile_coord(unit.sail_to.y))) {
            unit.path = water_path(world, unit.position, unit.sail_to);
            if (measure_gathering && !unit.path.empty())
                ++gathering_stats[unit.owner].water_scout_routes;
        }
        if (!unit.path.empty()) {
            ship_toward(unit, unit.path.front(), speed, dt);
        } else {
            unit.mode = "idle";
            unit.has_sail = false;
        }
        return;
    }
    if (unit.kind == "transport_ship") {
        advance_transport(unit, speed, dt);
        return;
    }
    if (unit.kind == "trade_cart" && unit.mode == "trade") {
        Building* other = unit.target >= 0 ? world.buildings.get(unit.target) : nullptr;
        if (!other || !other->complete() || other->kind != "market") {
            unit.mode = "idle";
            return;
        }
        bool carrying = unit.timer >= 0.5;
        Building* own = nullptr;
        Point goal;
        if (carrying) {
            own = unit.home_id >= 0 ? world.buildings.get(unit.home_id) : nullptr;
            if (!own || !own->complete() || own->kind != "market" || own->owner != unit.owner) {
                own = closest_market(unit.owner, unit.position);
                if (!own) {
                    unit.mode = "idle";
                    record("trade_no_market", sid("unit", unit.id));
                    return;
                }
                unit.home_id = own->id;
            }
            goal = own->center();
        } else {
            goal = other->center();
            own = unit.home_id >= 0 ? world.buildings.get(unit.home_id) : nullptr;
        }
        follow_trade_path(unit, goal, speed, dt);
        if (!cart_arrived(unit, goal)) return;
        if (!carrying) {
            Building* far = farthest_market(unit.owner, other->center());
            if (!far) {
                unit.mode = "idle";
                return;
            }
            unit.home_id = far->id;
            unit.timer = 1;
            unit.carried_amount = 1;
            return;
        }
        if (!own) return;
        double d = trade_cart_d(own->center(), other->center());
        const Json& trade = mechanics["extensions"]["market_trade"];
        double gold = trade["trade_cart_coefficient"].n * d * (d / world.width + trade["trade_cart_size_term"].n);
        players[unit.owner].stock[(int)Resource::Gold] += gold;
        record("trade_trip", sid("unit", unit.id));
        unit.timer = 0;
        unit.carried_amount = 0;
        if (Building* far = farthest_market(unit.owner, other->center())) unit.home_id = far->id;
        return;
    }
    if (unit.kind != "fishing_ship") return;
    if (unit.mode == "idle") task_fishing_ship(unit.id);
    if (unit.mode != "fish") return;
    double carry_cap = spec["carry"].n;
    if (spec.has("fishing_techs")) {
        for (auto& kv : spec["fishing_techs"].o)
            if (players[unit.owner].techs.count(kv.first)) carry_cap += kv.second["carry_bonus"].n;
    }
    if (civ_v10) carry_cap += civ_info(unit.owner).fish_carry_add;
    if (unit.carried_amount + 1e-9 >= carry_cap) {
        Building* dock = unit.home_id >= 0 ? world.buildings.get(unit.home_id) : nullptr;
        if (!dock) return;
        ship_toward(unit, dock->center(), speed, dt);
        if (dist(unit.position, dock->center()) < 1.6) {
            players[unit.owner].stock[(int)Resource::Food] += unit.carried_amount;
            record("deposit", sid("unit", unit.id));
            unit.carried_amount = 0;
        }
        return;
    }
    ResourceNode* node = unit.target >= 0 ? world.resources.get(unit.target) : nullptr;
    if (!node || (node->kind != "fish" && node->kind != "deep_fish") || node->amount <= 0 ||
        !known_fish(*this, unit.owner, *node)) {
        task_fishing_ship(unit.id);
        Unit* self = units.get(unit.id);
        node = self && self->target >= 0 ? world.resources.get(self->target) : nullptr;
        if (self) unit.mode = self->mode;
    }
    if (!node) return;
    if (dist(unit.position, node->position) < 1.3) {
        double mult = node->kind == "deep_fish" ? spec["deep_multiplier"].n : spec["shore_multiplier"].n;
        double rate = spec["work_rate"].n * mult;
        double carry = spec["carry"].n;
        if (spec.has("fishing_techs")) {
            for (auto& kv : spec["fishing_techs"].o) {
                if (!players[unit.owner].techs.count(kv.first)) continue;
                rate += spec["work_rate"].n * mult * kv.second["rate_bonus"].n;
                carry += kv.second["carry_bonus"].n;
            }
        }
        if (civ_v10) {
            const CivInfo& ci = civ_info(unit.owner);
            int ar = std::clamp(age_rank(players[unit.owner].age), 0, 3);
            rate *= ci.fish_work_mul[ar];
            carry += ci.fish_carry_add;
        }
        double room = carry - unit.carried_amount;
        double take = std::min(rate * dt, std::min(node->amount, room));
        if (measure_gathering && take > 0) gathering_stats[unit.owner].fishing_ship_food_taken += take;
        node->amount -= take;
        unit.carried_amount += take;
    } else {
        ship_toward(unit, node->position, speed, dt);
    }
}

bool Simulation::garrison_impl(int villager_id) {
    Villager* villager = villagers.get(villager_id);
    if (!villager) return false;
    Building* tcb = tc(villager->owner);
    if (!tcb) return false;
    int cap = static_cast<int>(mechanics["tc"]["garrison_capacity"].n);
    if ((int)tcb->garrison.size() >= cap) return false;
    if (dist(villager->position, tcb->center()) > 7.5) return false;
    if (villager->has_carried && villager->carried_amount > 0) {
        players[villager->owner].stock[(int)villager->carried_kind] += villager->carried_amount;
        villager->carried_amount = 0;
        villager->has_carried = false;
    }
    villager->mode = VMode::Garrison;
    villager->path.clear();
    villager->target_id = tcb->id;
    villager->resume_resource_id = -1;
    villager->has_retreat = false;
    tcb->garrison.add(villager->id);
    record("garrisoned", sid("villager", villager->id));
    return true;
}

bool Simulation::ungarrison_impl(int villager_id) {
    Villager* villager = villagers.get(villager_id);
    if (!villager || villager->mode != VMode::Garrison) return false;
    Building* tcb = tc(villager->owner);
    if (!tcb) return false;
    tcb->garrison.discard(villager_id);
    auto tiles = adjacent_tiles(building_tiles(*tcb));
    std::vector<Point> free;
    for (auto pt : tiles) {
        int x = static_cast<int>(pt.x), y = static_cast<int>(pt.y);
        if (!world.in_bounds_xy(x, y) || world.blocked_at(x, y)) continue;  // off-map tiles were accepted before 15 Nov 2026
        free.push_back(pt);
    }
    Point pos = villager->position;
    std::sort(free.begin(), free.end(), [&](Point a, Point b) {
        double da = dist(a, pos), db = dist(b, pos);
        if (da != db) return da < db;
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    });
    if (!free.empty()) villager->position = free[0];
    villager->mode = VMode::Idle;
    villager->target_id = -1;
    return true;
}

bool Simulation::retreat_impl(int villager_id, bool to_point, Point point) {
    Villager* villager = villagers.get(villager_id);
    if (!villager) return false;
    if (villager->mode == VMode::Garrison) return true;
    Building* tcb = tc(villager->owner);
    std::vector<Point> goals;
    Point dest;
    bool has_dest = false;
    // No Town Center (nomad starts): same fallback as Python retreat, run toward tc_center.
    if (!to_point && tcb) {
        goals = adjacent_tiles(building_tiles(*tcb));
    } else {
        if (!to_point) point = tc_center(villager->owner);
        goals = {tile_of(point)};
        dest = point;
        has_dest = true;
    }
    auto path = find_path(world, villager->position, goals);
    if (path.empty() && !tile_in(tile_of(villager->position), goals)) return false;
    villager->mode = VMode::Flee;
    villager->path = std::move(path);
    if (has_dest) {
        villager->retreat_to = dest;
        villager->has_retreat = true;
    } else {
        villager->retreat_to = {-1, -1};
        villager->has_retreat = true;
    }
    villager->target_id = -1;
    villager->resume_resource_id = -1;
    record("retreat", sid("villager", villager->id));
    return true;
}

bool Simulation::race_protects_target(int attacker_owner, int target_id) const {
    if (victory_mode != "wonder_race" || attacker_owner <= 0) return false;
    if (const Villager* v = villagers.get(target_id)) return v->owner > 0;
    if (const Unit* u = units.get(target_id)) return u->owner > 0;
    if (const ResourceNode* n = world.resources.get(target_id))
        return n->owner > 0 && n->owner != attacker_owner;
    return false;
}

bool Simulation::attacks_own(int attacker_owner, int target_id) const {
    if (attacker_owner <= 0) return false;
    if (const Villager* v = villagers.get(target_id)) return v->owner == attacker_owner;
    if (const Unit* u = units.get(target_id)) return u->owner == attacker_owner;
    if (const ResourceNode* n = world.resources.get(target_id)) return n->owner == attacker_owner;
    return false;
}

bool Simulation::attack_impl(int villager_id, int target_id) {
    Villager* villager = villagers.get(villager_id);
    if (!villager) return reject("invalid");
    if (attacks_own(villager->owner, target_id)) return reject("own");
    Point storage;
    if (!entity_pos(target_id, storage) || race_protects_target(villager->owner, target_id)) return false;
    ResourceNode* node = world.resources.get(target_id);
    if (node && !node->alive) return false;
    if (node && node->kind == "sheep" && node->owner == villager->owner) return false;
    villager->mode = VMode::Attack;
    villager->target_id = target_id;
    villager->path.clear();
    villager->resume_resource_id = -1;
    villager->has_retreat = false;
    return true;
}

bool Simulation::unit_goto_impl(int unit_id, Point point, const std::string& mode) {
    Unit* unit = units.get(unit_id);
    if (!unit) return reject("invalid");
    Point goal = world.clamp(point);
    Point goal_tile = tile_of(goal);
    std::vector<Point> goals;
    int gx = static_cast<int>(goal_tile.x), gy = static_cast<int>(goal_tile.y);
    if (world.in_bounds_xy(gx, gy) && !world.blocked_at(gx, gy)) goals = {goal_tile};
    else goals = adjacent_tiles({goal_tile});
    auto path = find_path(world, unit->position, goals);
    if (path.empty() && !tile_in(tile_of(unit->position), goals) && v11_goto && !world.walkable(goal_tile)) {
        // v11: a target inside a building or a forest: walk to the closest reachable tile within 4 tiles of it.
        // (Redirecting every unreachable target anywhere in the region sent scouts and sheep on useless walks.)
        Point near;
        if (closest_reachable_tile(unit->position, goal, near, 4.0)) {
            goals = {near};
            path = find_path(world, unit->position, goals);
        }
    }
    if (path.empty() && !tile_in(tile_of(unit->position), goals)) return reject("no_path");
    unit->path = std::move(path);
    unit->mode = mode;
    unit->target = -1;
    return true;
}

void Simulation::scout_explore_impl(int unit_id, const std::vector<Point>& waypoints) {
    Unit* unit = units.get(unit_id);
    if (!unit) return;
    unit->waypoints.clear();
    for (auto p : waypoints) unit->waypoints.push_back(world.clamp(p));
    unit->mode = "explore";
    unit->path.clear();
    unit->target = -1;
}

bool Simulation::order_water_scout_impl(int unit_id) {
    Unit* unit = units.get(unit_id);
    if (!unit || unit->hp <= 0) return false;
    if (unit->kind != "fishing_ship" && unit->kind != "transport_ship") return false;
    const FogMap& fog = players[unit->owner].fog;
    bool use_fog = fog_enabled && !fog.explored.empty();
    // Fog orders name an unexplored tile. sail_at on that tile would reveal hidden water.
    const bool observed_only = use_fog;
    if (observed_only && unit->mode == "explore" && unit->has_sail) return true;
    Point best{-1, -1};
    double best_d = 1e300;
    if (observed_only) {
        for (int y = 0; y < world.height; ++y) {
            for (int x = 0; x < world.width; ++x) {
                if (x >= fog.width || y >= fog.height) continue;
                const int index = y * fog.width + x;
                if (fog.explored[index] || unit->water_scout_attempts.count(index)) continue;
                bool borders_known_water = false;
                for (const auto& offset : {std::pair{1, 0}, std::pair{-1, 0}, std::pair{0, 1}, std::pair{0, -1}}) {
                    const int nx = x + offset.first, ny = y + offset.second;
                    if (nx >= 0 && nx < fog.width && ny >= 0 && ny < fog.height &&
                        fog.explored[ny * fog.width + nx] && world.sail_at(nx, ny)) {
                        borders_known_water = true;
                        break;
                    }
                }
                if (!borders_known_water) continue;
                double dx = x - unit->position.x, dy = y - unit->position.y;
                double d = dx * dx + dy * dy;
                if (d < best_d) {
                    best_d = d;
                    best = {static_cast<double>(x), static_cast<double>(y)};
                }
            }
        }
    } else {
        const int W = world.width, H = world.height;
        const Point start_tile = tile_of(unit->position);
        const int sx = static_cast<int>(start_tile.x), sy = static_cast<int>(start_tile.y);
        std::vector<uint8_t> vis;
        if (world.in_bounds_xy(sx, sy) && world.sail_at(sx, sy)) {
            vis.assign(static_cast<size_t>(W * H), 0);
            std::vector<int> q;
            vis[static_cast<size_t>(sy * W + sx)] = 1;
            q.push_back(sy * W + sx);
            const int dx8[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dy8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
            for (size_t h = 0; h < q.size(); ++h) {
                const int cur = q[h], cx = cur % W, cy = cur / W;
                for (int k = 0; k < 8; ++k) {
                    const int nx = cx + dx8[k], ny = cy + dy8[k];
                    if (!world.in_bounds_xy(nx, ny) || vis[static_cast<size_t>(ny * W + nx)]) continue;
                    if (!world.sail_at(nx, ny)) continue;
                    if (k >= 4 && (!world.sail_at(cx + dx8[k], cy) || !world.sail_at(cx, cy + dy8[k]))) continue;
                    vis[static_cast<size_t>(ny * W + nx)] = 1;
                    q.push_back(ny * W + nx);
                }
            }
        }
        best_d = -1;
        for (int pass = 0; pass < 2 && best.x < 0; ++pass) {
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    if (!world.sail_at(x, y)) continue;
                    if (pass == 0 && (vis.empty() || !vis[static_cast<size_t>(y * W + x)])) continue;
                    double dx = x - unit->position.x, dy = y - unit->position.y;
                    double d = dx * dx + dy * dy;
                    if (d > best_d) {
                        best_d = d;
                        best = {static_cast<double>(x), static_cast<double>(y)};
                    }
                }
            }
        }
    }
    if (best.x < 0) return false;
    if (observed_only) unit->water_scout_attempts.insert(tile_coord(best.y) * fog.width + tile_coord(best.x));
    unit->sail_to = best;
    unit->has_sail = true;
    unit->mode = "explore";
    unit->target = -1;
    unit->path.clear();
    if (measure_gathering && unit->owner > 0) ++gathering_stats[unit->owner].water_scout_targets;
    record("water_scout", sid("unit", unit->id));
    return true;
}

bool Simulation::move_sheep_impl(int sheep_id, Point target, int player) {
    ResourceNode* node = world.resources.get(sheep_id);
    if (!node || node->kind != "sheep" || !node->alive || node->owner != player) return reject("invalid");
    if (node->mode == "aboard") return reject("aboard");
    Point goal = tile_of(world.clamp(target));
    std::vector<Point> goals;
    int gx = static_cast<int>(goal.x), gy = static_cast<int>(goal.y);
    if (world.in_bounds_xy(gx, gy) && !world.blocked_at(gx, gy)) goals = {goal};
    else goals = adjacent_tiles({goal});
    auto path = find_path(world, node->position, goals);
    if (path.empty() && !tile_in(tile_of(node->position), goals) && v11_goto && !world.walkable(goal)) {
        // v11: "sheep to the Town Center" aimed at the TC's centre tile, whose neighbours are all inside
        // the 4x4 footprint, so it always failed. Like the game, go to the closest reachable tile instead.
        Point near;
        if (closest_reachable_tile(node->position, goal, near, 4.0)) {
            goals = {near};
            goal = near;
            path = find_path(world, node->position, goals);
        }
    }
    if (path.empty() && !tile_in(tile_of(node->position), goals)) return reject("no_path");
    node->path = std::move(path);
    node->mode = "move";
    node->target_id = -1;
    node->goal = {goal.x, goal.y};
    node->has_goal = true;
    record("sheep_move", sid("node", node->id));
    return true;
}

std::vector<int> Simulation::owned_sheep(int player) {
    std::vector<int> out;
    for (int id : world.resources.order) {
        ResourceNode* n = world.resources.get(id);
        if (n && n->kind == "sheep" && n->alive && n->owner == player) out.push_back(id);
    }
    return out;
}

bool Simulation::reseed_farm_impl(int node_id, int player) {
    ResourceNode* node = world.resources.get(node_id);
    if (!node || node->kind != "farm") return reject("invalid");
    const Json& cost = mechanics["resources"]["farm"]["reseed_cost"];
    if (!can_afford(cost, player)) return reject("cost");
    pay(cost, player);
    node->amount = mechanics["resources"]["farm"]["amount"].n * civ_info(player).farm_food_mul;
    record("farm_reseeded", sid("node", node_id));
    return true;
}

std::vector<SeenUnit> Simulation::observation_units(int player) {
    std::vector<SeenUnit> out;
    Player& p = players[player];
    auto push_v = [&](Villager* v) { out.push_back({v->id, "villager", v->owner, v->position, v->hp}); };
    auto push_u = [&](Unit* u) { out.push_back({u->id, u->kind, u->owner, u->position, u->hp}); };
    if (!fog_enabled) {
        for (int id : villagers.order)
            if (Villager* v = villagers.get(id)) push_v(v);
        for (int id : units.order)
            if (Unit* u = units.get(id)) push_u(u);
        return out;
    }
    for (int id : villagers.order) {
        Villager* v = villagers.get(id);
        if (!v) continue;
        if (v->owner == player || (v->mode != VMode::Garrison && p.fog.is_visible(v->position))) push_v(v);
    }
    for (int id : units.order) {
        Unit* u = units.get(id);
        if (!u) continue;
        if (u->owner == player || p.fog.is_visible(u->position)) push_u(u);
    }
    return out;
}

std::vector<Point> Simulation::free_tiles_near(const Building& tcb) {
    auto adj = adjacent_tiles(building_tiles(tcb));
    std::vector<Point> free;
    for (auto pt : adj) {
        int x = static_cast<int>(pt.x), y = static_cast<int>(pt.y);
        if (!world.in_bounds_xy(x, y) || world.blocked_at(x, y)) continue;  // off-map tiles were accepted before 15 Nov 2026
        free.push_back(pt);
    }
    std::sort(free.begin(), free.end(), [](Point a, Point b) {
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    });
    return free;
}

std::vector<Point> Simulation::free_tiles_near_tc(int pid) {
    Building* tcb = tc(pid);
    if (!tcb) return {};
    return free_tiles_near(*tcb);
}

void Simulation::build_grid() {
    grid_.clear();
    for (int id : villagers.order) {
        Villager* v = villagers.get(id);
        if (!v || v->mode == VMode::Garrison) continue;
        CellKey k{py_cell(v->position.x, 4), py_cell(v->position.y, 4)};
        grid_[k].push_back({v->id, "villager", v->owner, v->position.x, v->position.y});
    }
    for (int id : units.order) {
        Unit* u = units.get(id);
        if (!u) continue;
        CellKey k{py_cell(u->position.x, 4), py_cell(u->position.y, 4)};
        grid_[k].push_back({u->id, u->kind, u->owner, u->position.x, u->position.y});
    }
}

std::vector<NearEnt> Simulation::nearby(double x, double y, double radius) const {
    std::vector<NearEnt> out;
    double r2 = radius * radius;
    int cx0 = py_cell(x - radius, 4), cx1 = py_cell(x + radius, 4);
    int cy0 = py_cell(y - radius, 4), cy1 = py_cell(y + radius, 4);
    for (int cx = cx0; cx <= cx1; ++cx) {
        for (int cy = cy0; cy <= cy1; ++cy) {
            auto it = grid_.find(CellKey{cx, cy});
            if (it == grid_.end()) continue;
            for (auto& ent : it->second) {
                double dx = ent.x - x, dy = ent.y - y;
                double d2 = dx * dx + dy * dy;
                if (d2 <= r2) out.push_back({ent.id, ent.kind, ent.owner, ent.x, ent.y, std::sqrt(d2)});
            }
        }
    }
    return out;
}

Point* Simulation::entity_pos(int eid, Point& storage) {
    if (eid < 0) return nullptr;
    if (Villager* v = villagers.get(eid)) {
        if (v->mode == VMode::Garrison) return nullptr;
        storage = v->position;
        return &storage;
    }
    if (Unit* u = units.get(eid)) {
        storage = u->position;
        return &storage;
    }
    if (ResourceNode* n = world.resources.get(eid)) {
        storage = n->position;
        return &storage;
    }
    return nullptr;
}

bool Simulation::move_path(Point& pos, std::vector<Point>& path, double speed, double dt) {
    double remaining = speed * dt;
    while (!path.empty() && remaining > 1e-12) {
        Point t = path.front();
        double dx = t.x - pos.x, dy = t.y - pos.y;
        double d = py_hypot(dx, dy);
        if (d <= remaining + 1e-12) {
            pos = t;
            remaining -= d;
            path.erase(path.begin());
        } else {
            double f = remaining / d;
            pos = {pos.x + dx * f, pos.y + dy * f};
            remaining = 0;
        }
    }
    return path.empty();
}

std::pair<Point, double> Simulation::step_free(Point pos, Point goal, double speed, double dt,
                                                     const std::vector<Point>* ignore) {
    double dx = goal.x - pos.x, dy = goal.y - pos.y;
    double d = py_hypot(dx, dy);
    if (d < 1e-9) return {pos, 0};
    double step = std::min(speed * dt, d);
    double dirs[3][2] = {{dx / d, dy / d},
                         {dx > 0 ? 1.0 : (dx < 0 ? -1.0 : 0.0), 0.0},
                         {0.0, dy > 0 ? 1.0 : (dy < 0 ? -1.0 : 0.0)}};
    for (auto& s : dirs) {
        double sx = s[0], sy = s[1];
        if (sx == 0 && sy == 0) continue;
        double norm = py_hypot(sx, sy);
        double nx = pos.x + sx / norm * step;
        double ny = pos.y + sy / norm * step;
        nx = std::min(std::max(nx, 0.0), world.width - 1.0);
        ny = std::min(std::max(ny, 0.0), world.height - 1.0);
        int tx = tile_coord(nx), ty = tile_coord(ny);
        bool blocked = world.blocked_at(tx, ty);
        if (blocked && ignore) {
            for (Point t : *ignore)
                if (t.x == tx && t.y == ty) blocked = false;
        }
        if (blocked) continue;
        double moved = py_hypot(nx - pos.x, ny - pos.y);
        return {{nx, ny}, moved};
    }
    return {pos, 0};
}

void Simulation::kill_villager(Villager& villager, const std::string& cause) {
    int id = villager.id;
    int owner = villager.owner;
    for (int bid : world.buildings.order) {
        if (Building* b = world.buildings.get(bid)) {
            b->builders.discard(id);
            b->garrison.discard(id);
        }
    }
    villagers.erase(id);
    players[owner].villager_deaths += 1;
    record("villager_died", sid("villager", id));
    (void)cause;
}

bool Simulation::deal_villager(int attacker, Villager& target, double base, const std::string& akind, const std::string& label) {
    double dmg = std::max(0.0, base - villager_armor(target.owner, akind));
    target.hp -= dmg;
    target.last_hit_time = time;
    target.last_attacker = attacker;
    int id = target.id;
    record(label, sid("villager", id));
    if (target.hp > 0) {
        if (target.mode != VMode::Flee && target.mode != VMode::Garrison && target.mode != VMode::Attack) {
            target.mode = VMode::Idle;
            target.path.clear();
        }
        return false;
    }
    kill_villager(target, label);
    return true;
}

bool Simulation::deal_unit(int attacker, Unit& target, double base, const std::string& akind, const std::string& label) {
    int armor = 0;
    bool has_armor = recorded_unit_armor(target.kind, akind, armor);
    double dmg = has_armor ? std::max(0.0, base - armor) : std::max(0.0, base);
    target.hp -= dmg;
    target.last_hit_time = time;
    target.last_attacker = attacker;
    int id = target.id;
    std::string ukind = target.kind;
    int owner = target.owner;
    record(label, sid("unit", id));
    if (target.hp > 0) return false;
    if (target.kind == "monk") drop_monk_relic(target);
    if (target.kind == "transport_ship" && target.has_passengers()) {
        unload_passengers(id);
        if (Unit* ship = units.get(id)) {
            for (int vid : ship->passengers) {
                if (Villager* passenger = villagers.get(vid)) {
                    if (passenger->mode == VMode::Aboard) {
                        passenger->mode = VMode::Idle;
                        passenger->target_id = -1;
                    }
                }
                if (Unit* scout = units.get(vid)) {
                    if (scout->mode == "aboard") {
                        scout->mode = "idle";
                        scout->target = -1;
                        scout->path.clear();
                    }
                }
            }
            for (int sid_node : ship->sheep_passengers) {
                if (ResourceNode* sheep = world.resources.get(sid_node)) {
                    if (sheep->mode == "aboard") {
                        sheep->mode = "idle";
                        sheep->target_id = -1;
                        sheep->path.clear();
                    }
                }
            }
            ship->passengers.clear();
            ship->sheep_passengers.clear();
        }
    }
    int killer = 0;
    if (const Villager* v = villagers.get(attacker)) killer = v->owner;
    else if (const Unit* u = units.get(attacker)) killer = u->owner;
    else if (const Building* b = world.buildings.get(attacker)) killer = b->owner;
    if (owner > 0 && killer > 0 && killer != owner && ukind != "scout") {
        players[killer].destroyed_enemy_unit_cost += score_resource_cost(mechanics["extensions"].find(ukind));
    }
    units.erase(id);
    record("unit_died", sid("unit", id));
    return true;
}

void Simulation::kill_animal(ResourceNode& node, int killer) {
    node.alive = false;
    node.hp = 0;
    node.mode = "carcass";
    node.target_id = -1;
    node.path.clear();
    const Json& spec = mechanics["resources"][node.kind];
    node.rot_per_s = spec.has("rot_per_s") ? spec["rot_per_s"].n : 0;
    record("animal_killed", sid("node", node.id));
    (void)killer;
}

void Simulation::hit_animal(ResourceNode& node, double base, int attacker_id, bool has_pos, Point attacker_pos) {
    const Json& spec = mechanics["resources"][node.kind];
    int armor = spec.has("armor_pierce") ? static_cast<int>(spec["armor_pierce"].n) : 0;
    double dmg = std::max(0.0, base - armor);
    node.hp -= dmg;
    node.last_hit_by = attacker_id;
    if (node.hp <= 0) {
        kill_animal(node, attacker_id);
        return;
    }
    if (node.kind == "boar" && attacker_id >= 0) {
        Point storage;
        if (node.mode != "chase" || !entity_pos(node.target_id, storage)) {
            node.mode = "chase";
            node.target_id = attacker_id;
            node.timer = 0;
            node.stuck = 0;
            record("boar_aggro", sid("node", node.id));
        }
    } else if (node.kind == "deer" && has_pos) {
        deer_flee_from(node, {{attacker_pos.x, attacker_pos.y, 1.0}});
    }
}

void Simulation::step() {
    struct TurnGuard { bool& f; bool saved; ~TurnGuard() { f = saved; } } guard{policy_turn, policy_turn};
    policy_turn = false;
    double dt = tick_seconds;
    time += dt;
    tick += 1;
    for (int pid = 1; pid <= n_players; ++pid) {
        advance_queue(pid, dt);
        advance_dock_queue(pid, dt);
    }
    build_grid();
    advance_animals(dt);
    {
        auto ids = villagers.ids();
        for (int id : ids)
            if (Villager* v = villagers.get(id)) advance_villager(*v, dt);
    }
    {
        auto ids = units.ids();
        for (int id : ids)
            if (Unit* u = units.get(id)) advance_unit(*u, dt);
    }
    advance_tc_arrows(dt);
    separate_units();
    advance_construction(dt);
    rot_resources(dt);
    if (mechanics["resources"].has("relic") && mechanics["resources"]["relic"].has("gold_per_second")) {
        double rate = mechanics["resources"]["relic"]["gold_per_second"].n;
        if (rate > 0) {
            for (int id : world.resources.order) {
                ResourceNode* n = world.resources.get(id);
                if (!n || n->kind != "relic" || n->mode != "garrisoned") continue;
                Building* b = n->target_id >= 0 ? world.buildings.get(n->target_id) : nullptr;
                if (b && b->kind == "monastery" && b->complete())
                    players[b->owner].stock[(int)Resource::Gold] += rate * dt;
            }
        }
    }
    if (tick % 4 == 0) {
        convert_sheep();
        update_fog();
    }
    check_victory();
}

void Simulation::run_until(double end_time, const std::function<void(Simulation&)>& update, bool stop_on_victory) {
    while (time + 1e-9 < end_time) {
        if (update) update(*this);
        step();
        if (stop_on_victory && winner >= 0) break;
    }
}

void Simulation::check_victory() {
    if (winner >= 0 || victory_mode != "wonder_race") return;
    double first_time = -1;
    for (int pid = 1; pid <= n_players; ++pid) {
        const double finish = players[pid].wonder_done_at;
        if (finish < 0) continue;
        if (first_time < 0 || finish < first_time) {
            first_time = finish;
            winner = pid;
        } else if (finish == first_time) {
            winner = 0;  // simultaneous completion
        }
    }
    if (winner >= 0) record("victory", winner == 0 ? "draw" : sid("player", winner));
}

void Simulation::capture_imperial(int pid) {
    if (imperial_snap.set) return;
    imperial_snap.set = true;
    imperial_snap.time = time;
    for (int i = 0; i < 4; ++i) imperial_snap.gathered[i] = players[pid].gathered[i];
    int nv = 0;
    for (int id : villagers.order)
        if (const Villager* v = villagers.get(id); v && v->owner == pid) ++nv;
    imperial_snap.villagers = nv;
    imperial_snap.explored = players[pid].fog.explored_fraction();
    int nb = 0;
    for (int id : world.buildings.order) {
        const Building* b = world.buildings.get(id);
        if (b && b->owner == pid && b->complete() && b->kind != "wonder") ++nb;
    }
    imperial_snap.buildings = nb;
}

void Simulation::advance_owned_town_queue(int pid, int building_id, std::vector<ProdItem>& q, double dt) {
    if (q.empty()) return;
    Player& player = players[pid];
    ProdItem& item = q[0];
    if (civ_v10) dt *= civ_info(pid).tc_work_mul[std::clamp(age_rank(player.age), 0, 3)];
    item.remaining -= dt;
    if (item.remaining > 1e-9) return;
    if (item.kind == "villager" && population(pid) >= pop_cap(pid)) {
        item.remaining = 0;
        player.pop_capped_seconds += dt;
        return;
    }
    std::string kind = item.kind;
    q.erase(q.begin());
    if (kind == "villager") {
        Building* town = world.buildings.get(building_id);
        if (!town || town->owner != pid || town->kind != "town_center" || !town->complete()) {
            player.stock[(int)Resource::Food] += mechanics["villager"]["cost"]["food"].n;
        } else {
            auto free = free_tiles_near(*town);
            if (!free.empty()) spawn_villager(free[villagers.size() % free.size()], pid);
        }
    } else {
        finish_research(kind, pid, building_id);
    }
}

void Simulation::advance_queue(int pid, double dt) {
    Player& player = players[pid];
    if (auto same = player.town_queues.find(player.tc_id); same != player.town_queues.end()) {
        player.queue.insert(player.queue.end(), same->second.begin(), same->second.end());
        player.town_queues.erase(same);
    }
    if (!player.queue.empty()) {
        ProdItem& item = player.queue[0];
        double eff_dt = civ_v10 ? dt * civ_info(pid).tc_work_mul[std::clamp(age_rank(player.age), 0, 3)] : dt;
        item.remaining -= eff_dt;
        bool capped = false;
        if (item.remaining <= 1e-9) {
            if (item.kind == "villager" && population(pid) >= pop_cap(pid)) {
                item.remaining = 0;
                capped = true;
            } else {
                std::string kind = item.kind;
                player.queue.erase(player.queue.begin());
                if (kind == "villager") {
                    Building* town = tc(pid);
                    if (!town) {
                        player.stock[(int)Resource::Food] += mechanics["villager"]["cost"]["food"].n;
                    } else {
                        auto free = free_tiles_near_tc(pid);
                        if (!free.empty()) {
                            spawn_villager(free[villagers.size() % free.size()], pid);
                            if (measure_gathering) ++gathering_stats[pid].villagers_trained;
                        }
                    }
                } else {
                    finish_research(kind, pid);
                }
            }
        }
        if (capped) player.pop_capped_seconds += dt;
    } else {
        player.tc_idle_seconds += dt;
    }
    if (!player.town_queues.empty()) {
        std::vector<int> extra_towns;
        extra_towns.reserve(player.town_queues.size());
        for (const auto& kv : player.town_queues) extra_towns.push_back(kv.first);
        for (int building_id : extra_towns) {
            auto it = player.town_queues.find(building_id);
            if (it == player.town_queues.end()) continue;
            advance_owned_town_queue(pid, building_id, it->second, dt);
            if (it->second.empty()) player.town_queues.erase(it);
        }
    }
    if (!player.side_queue.empty()) {
        std::string kind = player.side_queue[0].kind;
        player.side_queue[0].remaining -= dt;
        if (player.side_queue[0].remaining <= 1e-9) {
            player.side_queue.erase(player.side_queue.begin());
            if (kind == "monk") spawn_monk(pid);
            else finish_research(kind, pid);
        }
    }
    player.food_wood_integral += dt * (player.stock[(int)Resource::Food] + player.stock[(int)Resource::Wood]);
}

void Simulation::finish_research(const std::string& name, int pid, int building_id) {
    Player& p = players[pid];
    p.techs.insert(name);
    const Json& spec = mechanics["research"][name];
    if (name == "feudal_age") p.age = "feudal";
    else if (name == "castle_age") p.age = "castle";
    else if (name == "imperial_age") p.age = "imperial";
    if (ends_age(name)) {
        const int rank = age_rank(p.age);
        if (rank > 0 && rank <= 3 && p.age_completed_at[rank - 1] < 0) p.age_completed_at[rank - 1] = time;
        auto st = scout_stats(pid);
        for (int id : units.order) {
            Unit* u = units.get(id);
            if (u && u->kind == "scout" && u->owner == pid) {
                double gain = st["max_hp"] - u->max_hp;
                u->max_hp = st["max_hp"];
                u->hp += std::max(0.0, gain);
            }
        }
        if (civ_v10) {
            const CivInfo& ci = civ_info(pid);
            p.stock[(int)Resource::Food] += ci.age_grant_food;
            p.stock[(int)Resource::Wood] += ci.age_grant_wood;
            p.stock[(int)Resource::Gold] += ci.age_grant_gold;
        }
    } else if (name == "loom") {
        double bonus = spec["hp_bonus"].n;
        for (int id : villagers.order) {
            Villager* v = villagers.get(id);
            if (v && v->owner == pid) {
                v->max_hp = villager_max_hp(pid);
                v->hp = std::min(v->max_hp, v->hp + bonus);
                v->armor_melee = villager_armor(pid, "melee");
                v->armor_pierce = villager_armor(pid, "pierce");
            }
        }
    } else if (name == "wheelbarrow") {
        p.speed_multiplier = spec["speed_multiplier"].n;
        p.carry_multiplier = spec["carry_multiplier"].n;
        // v10: the game data multiplies carry by 1.2695 ("Wheelbarrow" effect), not 1.25.
        if (civ_v10 && spec.has("carry_multiplier_dat")) p.carry_multiplier = spec["carry_multiplier_dat"].n;
    } else if (name == "double_bit_axe") {
        p.wood_rate_multiplier = spec["wood_rate_multiplier"].n;
    } else if (name == "sanctity") {
        const double hp = monk_max_hp(pid);
        for (int id : units.order) {
            Unit* u = units.get(id);
            if (!u || u->kind != "monk" || u->owner != pid) continue;
            const double gain = hp - u->max_hp;
            u->max_hp = hp;
            u->hp = std::min(u->max_hp, u->hp + std::max(0.0, gain));
        }
    }
    record("research_completed", sid("town_center", building_id >= 0 ? building_id : p.tc_id), name);
    if (civ_v10) {
        double bonus_gold = civ_info(pid).on_research_gold;
        if (bonus_gold > 0) p.stock[(int)Resource::Gold] += bonus_gold;
    }
    if (name == "imperial_age") capture_imperial(pid);
}

void Simulation::advance_animals(double dt) {
    for (int id : world.resources.order) {
        ResourceNode* node = world.resources.get(id);
        if (!node || !node->alive) continue;
        if (node->kind == "boar") boar_ai(*node, dt);
        else if (node->kind == "deer") deer_ai(*node, dt);
        else if (node->kind == "sheep") sheep_move(*node, dt);
    }
}

bool Simulation::clear_line(Point origin, Point goal) const {
    double span = dist(origin, goal);
    int steps = std::max(1, static_cast<int>(span / 0.45));
    for (int i = 1; i <= steps; ++i) {
        double t = static_cast<double>(i) / steps;
        Point p{origin.x + (goal.x - origin.x) * t, origin.y + (goal.y - origin.y) * t};
        if (!world.walkable(p)) return false;
    }
    return true;
}

bool Simulation::pick_roam_goal(Point origin, Point home, Point& out) {
    const Json& ai = mechanics["animal_ai_assumed"];
    double radius = ai["wander_radius_assumed"].n;
    for (int i = 0; i < 8; ++i) {
        double ang = rng.uniform(0, 2 * py_pi());
        double step = rng.uniform(1.0, radius);
        double gx = std::min(std::max(home.x + std::cos(ang) * step, 0.0), world.width - 1.0);
        double gy = std::min(std::max(home.y + std::sin(ang) * step, 0.0), world.height - 1.0);
        Point goal{gx, gy};
        if (clear_line(origin, goal)) {
            out = goal;
            return true;
        }
    }
    return false;
}

void Simulation::roam(Point& pos, std::string& mode, Point& goal, bool& has_goal, double& timer, Point home, double speed, double dt) {
    double pause = mechanics["animal_ai_assumed"]["wander_pause_s_assumed"].n;
    if (mode == "wander" && has_goal) {
        auto stepped = step_free(pos, goal, speed, dt);
        pos = stepped.first;
        if (dist(pos, goal) < 0.2) {
            mode = "idle";
            has_goal = false;
            timer = 0;
            return;
        }
        if (stepped.second > 0) return;
        mode = "idle";
        has_goal = false;
        timer = pause;
    }
    timer += dt;
    if (timer < pause) {
        mode = "idle";
        return;
    }
    Point picked;
    timer = 0;
    if (!pick_roam_goal(pos, home, picked)) {
        mode = "idle";
        has_goal = false;
        return;
    }
    goal = picked;
    has_goal = true;
    mode = "wander";
}

void Simulation::boar_deaggro(ResourceNode& node) {
    node.mode = "return";
    node.target_id = -1;
    node.timer = 0;
    node.stuck = 0;
    record("boar_deaggro", sid("node", node.id));
}

void Simulation::boar_ai(ResourceNode& node, double dt) {
    const Json& spec = mechanics["resources"]["boar"];
    const Json& ai = mechanics["animal_ai_assumed"];
    node.attack_cd = std::max(0.0, node.attack_cd - dt);
    if (node.mode == "chase") {
        Point storage;
        Point* pos = entity_pos(node.target_id, storage);
        if (!pos) {
            int alt = node.last_hit_by;
            Point ast;
            Point* apos = entity_pos(alt, ast);
            if (apos && dist(*apos, node.position) <= ai["boar_deaggro_radius"].n * 1.5) {
                node.target_id = alt;
                storage = *apos;
                pos = &storage;
            } else {
                boar_deaggro(node);
                return;
            }
        }
        double distn = dist(node.position, *pos);
        if (distn > ai["boar_deaggro_radius"].n) {
            node.timer += dt;
            if (node.timer >= ai["boar_deaggro_grace_s"].n) {
                boar_deaggro(node);
                return;
            }
        } else {
            node.timer = 0;
        }
        if (distn <= ai["melee_reach"].n) {
            if (node.attack_cd <= 0) {
                if (Villager* tv = villagers.get(node.target_id)) deal_villager(node.id, *tv, spec["attack"].n, "melee", "boar_hit");
                else if (Unit* tu = units.get(node.target_id)) deal_unit(node.id, *tu, spec["attack"].n, "melee", "boar_hit");
                node.attack_cd = spec["reload"].n;
            }
            node.stuck = 0;
            return;
        }
        auto stepped = step_free(node.position, *pos, spec["speed_run"].n, dt);
        node.position = stepped.first;
        if (stepped.second < 0.1 * spec["speed_run"].n * dt) {
            node.stuck += dt;
            if (node.stuck >= ai["boar_stuck_s"].n) boar_deaggro(node);
        } else {
            node.stuck = 0;
        }
    } else if (node.mode == "return") {
        Point home = node.has_home ? node.home : node.position;
        if (dist(node.position, home) <= ai["boar_home_radius"].n * 0.2) {
            node.mode = "idle";
            return;
        }
        auto stepped = step_free(node.position, home, spec["speed_walk"].n, dt);
        node.position = stepped.first;
        if (stepped.second == 0) node.mode = "idle";
    } else {
        Point home = node.has_home ? node.home : node.position;
        roam(node.position, node.mode, node.goal, node.has_goal, node.timer, home, spec["speed_walk"].n, dt);
    }
}

void Simulation::deer_flee_from(ResourceNode& node, const std::vector<std::tuple<double, double, double>>& threats) {
    const Json& ai = mechanics["animal_ai_assumed"];
    double vx = 0, vy = 0;
    for (auto& th : threats) {
        double tx = std::get<0>(th), ty = std::get<1>(th), w = std::get<2>(th);
        double dx = node.position.x - tx, dy = node.position.y - ty;
        double d2 = std::max(dx * dx + dy * dy, 0.04);
        vx += w * dx / d2;
        vy += w * dy / d2;
    }
    double norm = py_hypot(vx, vy);
    double angle0;
    if (norm < 1e-9) angle0 = rng.uniform(0, 2 * py_pi());
    else angle0 = std::atan2(vy, vx);
    double flee_d = ai["deer_flee_distance"].n;
    const int ks[] = {0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6};
    bool found = false;
    double gx = 0, gy = 0;
    for (int k : ks) {
        double a = angle0 + k * py_pi() / 6.0;
        gx = std::min(std::max(node.position.x + std::cos(a) * flee_d, 0.0), world.width - 1.0);
        gy = std::min(std::max(node.position.y + std::sin(a) * flee_d, 0.0), world.height - 1.0);
        if (clear_line(node.position, {gx, gy})) {
            found = true;
            break;
        }
    }
    if (!found) return;
    node.goal = {gx, gy};
    node.has_goal = true;
    node.mode = "flee";
    node.timer = 0;
    record("deer_flee", sid("node", node.id));
}

void Simulation::deer_ai(ResourceNode& node, double dt) {
    const Json& spec = mechanics["resources"]["deer"];
    const Json& ai = mechanics["animal_ai_assumed"];
    double trigger = ai["deer_flee_trigger"].n;
    auto near = nearby(node.position.x, node.position.y, trigger);
    std::vector<std::tuple<double, double, double>> threats;
    for (auto& e : near) threats.emplace_back(e.x, e.y, 1.0);
    if (!threats.empty() && (node.mode != "flee" || !node.has_goal || dist(node.position, node.goal) < 0.15))
        deer_flee_from(node, threats);
    if (node.mode == "flee" && node.has_goal) {
        auto stepped = step_free(node.position, node.goal, spec["speed_run"].n, dt);
        node.position = stepped.first;
        if (dist(node.position, node.goal) < 0.15) {
            node.mode = "stay";
            node.timer = 0;
        } else if (stepped.second == 0) {
            node.mode = "stay";
            node.has_goal = false;
            node.timer = 0;
        }
        return;
    }
    if (node.mode == "stay") {
        node.timer += dt;
        if (node.timer >= ai["deer_stay_s"].n) {
            double p = 1.0 - std::pow(1.0 - ai["deer_return_prob_per_s"].n, dt);
            if (rng.random() < p) node.mode = "return";
        }
        return;
    }
    if (node.mode == "return") {
        Point home = node.has_home ? node.home : node.position;
        if (dist(node.position, home) < 0.2) {
            node.mode = "idle";
            return;
        }
        auto stepped = step_free(node.position, home, spec["speed_walk"].n, dt);
        node.position = stepped.first;
        if (stepped.second == 0) node.mode = "idle";
        return;
    }
    if (node.mode == "idle" || node.mode == "wander") {
        Point home = node.has_home ? node.home : node.position;
        roam(node.position, node.mode, node.goal, node.has_goal, node.timer, home, spec["speed_walk"].n, dt);
    }
}

void Simulation::sheep_move(ResourceNode& node, double dt) {
    if (node.mode == "aboard") return;
    if (node.mode == "boarding") {
        Unit* ship = node.target_id >= 0 ? units.get(node.target_id) : nullptr;
        if (!ship || ship->kind != "transport_ship" || ship->hp <= 0 || node.owner != ship->owner) {
            node.mode = "idle";
            node.target_id = -1;
            node.path.clear();
            return;
        }
        if (embark_sheep(ship->id, node.id)) return;
        if (ship->mode == "sail_unload" || ship->passenger_count() >= transport_capacity()) {
            node.mode = "idle";
            node.target_id = -1;
            node.path.clear();
            return;
        }
        if (node.path.empty()) {
            std::vector<Point> tiles = boarding_tiles(*ship);
            if (!tiles.empty()) node.path = find_path(world, node.position, tiles);
            if (node.path.empty() && !standing_on_tile(node.position, tiles)) {
                node.mode = "idle";
                node.target_id = -1;
                return;
            }
        }
        if (!node.path.empty()) {
            double speed = mechanics["resources"]["sheep"]["speed"].n;
            if (move_path(node.position, node.path, speed, dt)) embark_sheep(ship->id, node.id);
        }
        return;
    }
    if ((node.mode == "move" || node.mode == "move_parked") && !node.path.empty()) {
        double speed = mechanics["resources"]["sheep"]["speed"].n;
        if (move_path(node.position, node.path, speed, dt)) node.mode = node.mode == "move_parked" ? "parked" : "idle";
    }
}

void Simulation::convert_sheep() {
    const Json& sp = mechanics["resources"]["sheep"];
    for (int id : world.resources.order) {
        ResourceNode* node = world.resources.get(id);
        if (!node || node->kind != "sheep" || !node->alive || node->mode == "aboard") continue;
        double radius = node->owner == 0 ? sp["los_neutral"].n : sp["los_owned"].n;
        auto all = nearby(node->position.x, node->position.y, radius);
        std::vector<NearEnt> near;
        for (auto& e : all)
            if (e.owner > 0 && (e.kind == "villager" || e.kind == "scout")) near.push_back(e);
        if (near.empty()) continue;
        std::unordered_set<int> owners;
        for (auto& e : near) owners.insert(e.owner);
        bool owner_present = owners.count(node->owner) != 0;
        bool steal = false;
        if (node->owner > 0) {
            for (int o : owners) {
                if (o == node->owner) continue;
                const CivInfo& co = civ_table().at(players[o].civ);
                const CivInfo& cown = civ_table().at(players[node->owner].civ);
                if (co.steal_sheep && !cown.steal_sheep) steal = true;
            }
        }
        if (owner_present && !steal) continue;
        int new_owner = -1;
        if (node->owner == 0) {
            const NearEnt* best = &near[0];
            for (auto& e : near) {
                if (e.d < best->d || (e.d == best->d && e.id < best->id)) best = &e;
            }
            new_owner = best->owner;
        } else {
            std::vector<int> thieves;
            for (int o : owners)
                if (o != node->owner) thieves.push_back(o);
            std::sort(thieves.begin(), thieves.end());
            if (!thieves.empty()) {
                std::vector<int> celts;
                for (int o : thieves) {
                    if (civ_table().at(players[o].civ).steal_sheep && !civ_table().at(players[node->owner].civ).steal_sheep)
                        celts.push_back(o);
                }
                if (!celts.empty()) new_owner = celts[0];
                else if (!owners.count(node->owner)) new_owner = thieves[0];
            }
        }
        if (new_owner >= 0 && new_owner != node->owner) {
            record("sheep_converted", sid("node", node->id));
            node->owner = new_owner;
            if (node->mode == "boarding") {
                node->target_id = -1;
                node->path.clear();
            }
            if (node->mode != "move" && node->mode != "move_parked") node->mode = "idle";
        }
    }
}

void Simulation::advance_villager(Villager& villager, double dt) {
    villager.attack_cd = std::max(0.0, villager.attack_cd - dt);
    VMode mode = villager.mode;
    if (mode == VMode::Idle) {
        villager.idle_seconds += dt;
        return;
    }
    // Per-mode time accumulation
    if      (mode == VMode::Gather)       villager.time_gather_s       += dt;
    else if (mode == VMode::WalkResource) villager.time_walk_resource_s += dt;
    else if (mode == VMode::Build)        villager.time_build_s         += dt;
    else if (mode == VMode::WalkBuild)    villager.time_walk_build_s    += dt;
    else if (mode == VMode::Return)       villager.time_return_s        += dt;
    if (mode == VMode::Garrison || mode == VMode::Aboard) return;
    if (mode == VMode::Boarding) {
        Unit* ship = villager.target_id >= 0 ? units.get(villager.target_id) : nullptr;
        if (!ship || ship->kind != "transport_ship") {
            villager.mode = VMode::Idle;
            villager.target_id = -1;
            villager.path.clear();
            return;
        }
        if (embark(ship->id, villager.id)) return;
        if (v11_ship && (ship->mode == "sail_unload" || ship->passenger_count() >= transport_capacity())) {
            // v11: the ship left (or is full) without this villager; stop waiting (it blocked every later trip).
            villager.mode = VMode::Idle;
            villager.target_id = -1;
            villager.path.clear();
            return;
        }
        if (villager.path.empty()) {
            std::vector<Point> tiles = boarding_tiles(*ship);
            if (!tiles.empty()) villager.path = find_path(world, villager.position, tiles);
            if (v11_ship && villager.path.empty() && !tile_in(tile_of(villager.position), tiles)) {
                // v11: no way to the ship. Before, the villager stayed in Boarding for the rest of the game,
                // and the policy (which waits while anyone is boarding) never sailed (Migration).
                villager.mode = VMode::Idle;
                villager.target_id = -1;
                return;
            }
        }
        if (!villager.path.empty()) move_path_walk(villager, dt);
        return;
    }
    if (mode == VMode::Flee) {
        if (move_path_walk(villager, dt)) {
            if (villager.has_retreat && villager.retreat_to.x < 0) {
                if (!garrison(villager.id)) villager.mode = VMode::Idle;
            } else {
                villager.mode = VMode::Idle;
            }
            if (Villager* v = villagers.get(villager.id)) v->has_retreat = false;
        }
        return;
    }
    if (mode == VMode::Attack) {
        villager_attack(villager, dt);
        return;
    }
    if (mode == VMode::WalkResource || mode == VMode::Return || mode == VMode::WalkBuild) {
        if (mode == VMode::Return && !villager.path.empty()) {
            Point nxt = villager.path.front();
            if (world.blocked_at(static_cast<int>(std::floor(nxt.x + 0.5)), static_cast<int>(std::floor(nxt.y + 0.5)))) {
                std::string kind = !villager.gather_kind.empty() ? villager.gather_kind : "wood";
                send_to_dropoff(villager, kind);
            }
        }
        if (mode == VMode::WalkResource) {
            ResourceNode* node = villager.target_id >= 0 ? world.resources.get(villager.target_id) : nullptr;
            if (node && node->alive && node->amount > EPS && dist(villager.position, node->position) <= hunt_range())
                villager.path.clear();
        }
        bool arrived = move_path_walk(villager, dt);
        if (!arrived) return;
        if (mode == VMode::WalkResource) {
            villager.mode = VMode::Gather;
            record("arrived", sid("villager", villager.id));
        } else if (mode == VMode::Return) {
            deposit(villager);
        } else {
            villager.mode = VMode::Build;
            record("arrived", sid("villager", villager.id));
        }
        return;
    }
    if (mode == VMode::Gather) gather(villager, dt);
    else if (mode == VMode::Build) villager.active_seconds += dt;
}

static Json monk_num(double value) {
    Json json;
    json.type = Json::Num;
    json.n = value;
    return json;
}

static Json monk_str(const std::string& value) {
    Json json;
    json.type = Json::Str;
    json.s = value;
    return json;
}

static void monk_put(Json& object, const std::string& key, Json value) {
    for (auto& kv : object.o) {
        if (kv.first == key) {
            kv.second = std::move(value);
            return;
        }
    }
    object.o.push_back({key, std::move(value)});
}

static Json& monk_object(Json& parent, const std::string& key) {
    for (auto& kv : parent.o)
        if (kv.first == key) return kv.second;
    Json created;
    created.type = Json::Obj;
    parent.o.push_back({key, std::move(created)});
    return parent.o.back().second;
}

void Simulation::ensure_monk_rites() {
    if (!mechanics.has("monk") || !mechanics.has("research")) return;
    Json& monk = monk_object(mechanics, "monk");
    if (!monk.has("conversion_range")) monk_put(monk, "conversion_range", monk_num(9));
    if (!monk.has("heal_range")) monk_put(monk, "heal_range", monk_num(4));
    if (!monk.has("heal_per_second")) monk_put(monk, "heal_per_second", monk_num(2.5));
    if (!monk.has("faith_recharge_seconds")) monk_put(monk, "faith_recharge_seconds", monk_num(62));
    if (!monk.has("conversion_interval")) monk_put(monk, "conversion_interval", monk_num(1.25));
    if (!monk.has("conversion_chance")) monk_put(monk, "conversion_chance", monk_num(0.38));
    Json& research = monk_object(mechanics, "research");
    if (!research.has("sanctity")) {
        Json sanctity;
        sanctity.type = Json::Obj;
        monk_put(sanctity, "time", monk_num(60));
        Json cost;
        cost.type = Json::Obj;
        monk_put(cost, "gold", monk_num(175));
        monk_put(sanctity, "cost", std::move(cost));
        monk_put(sanctity, "requires_age", monk_str("castle"));
        monk_put(sanctity, "building", monk_str("monastery"));
        monk_put(sanctity, "hp_bonus", monk_num(15));
        monk_put(sanctity, "aztec_hp_bonus", monk_num(20));
        monk_put(research, "sanctity", std::move(sanctity));
    }
}

double Simulation::monk_max_hp(int owner) const {
    double hp = mechanics.has("monk") ? mechanics["monk"].num("hp", 30) : 30;
    if (owner >= 0 && owner < static_cast<int>(players.size()) && players[owner].techs.count("sanctity")) {
        const Json& sanctity = mechanics["research"]["sanctity"];
        hp += players[owner].civ == "aztecs" ? sanctity.num("aztec_hp_bonus", 20) : sanctity.num("hp_bonus", 15);
    }
    return hp;
}

static bool monk_ship_or_siege(const std::string& kind) {
    return kind == "fishing_ship" || kind == "transport_ship" || kind == "galley" || kind == "fire_ship" ||
           kind == "demolition_ship" || kind == "cannon_galleon" || kind == "ram" || kind == "mangonel" ||
           kind == "scorpion" || kind == "trebuchet" || kind == "bombard_cannon" || kind == "siege_tower";
}

static bool monk_can_convert_kind(const std::string& kind) {
    if (kind == "monk" || kind == "wolf" || kind == "sheep") return false;
    if (kind == "ram" || kind == "mangonel" || kind == "scorpion" || kind == "trebuchet" ||
        kind == "bombard_cannon" || kind == "siege_tower")
        return false;
    return true;
}

static void monk_conversion_window(const std::string& kind, int& min_ci, int& max_ci, int& resistance) {
    min_ci = 5;
    max_ci = 9;
    resistance = 1;
    if (kind == "scout" || kind == "eagle_scout" || kind == "camel_scout") {
        min_ci = 8;
        max_ci = 10;
        resistance = 2;
    } else if (kind == "fishing_ship" || kind == "transport_ship" || kind == "galley" || kind == "fire_ship" ||
               kind == "demolition_ship" || kind == "cannon_galleon") {
        min_ci = 7;
        max_ci = 11;
    }
}

bool Simulation::queue_monk_impl(int player) {
    if (!mechanics.has("monk")) return false;
    const Json& spec = mechanics["monk"];
    Player& p = players[player];
    if (age_rank(p.age) < age_rank("castle")) return false;
    if (!completed_kind(player, "monastery")) return false;
    for (auto& it : p.side_queue)
        if (it.kind == "monk") return false;
    if (population(player) >= pop_cap(player)) return false;
    if (!can_afford(spec["cost"], player)) return false;
    pay(spec["cost"], player);
    p.side_queue.push_back(ProdItem{"monk", spec["train_time"].n});
    record("queue_started", sid("monastery", player));
    return true;
}

void Simulation::spawn_monk(int player) {
    const Json& spec = mechanics["monk"];
    Building* monastery = completed_kind(player, "monastery");
    if (!monastery) {
        players[player].stock[(int)Resource::Gold] += spec["cost"]["gold"].n;
        return;
    }
    Point spot = monastery->center();
    for (Point t : adjacent_tiles(building_tiles(*monastery))) {
        if (world.walkable(t)) {
            spot = t;
            break;
        }
    }
    Unit u;
    u.id = next_entity_id++;
    u.kind = "monk";
    u.position = spot;
    u.hp = u.max_hp = monk_max_hp(player);
    u.owner = player;
    u.mode = "idle";
    u.faith = 1;
    int id = u.id;
    units.set(id, std::move(u));
    record("unit_trained", sid("unit", id));
}

void Simulation::drop_monk_relic(const Unit& monk) {
    for (int id : world.resources.order) {
        ResourceNode* n = world.resources.get(id);
        if (!n || n->kind != "relic" || n->target_id != monk.id || n->mode == "garrisoned") continue;
        n->mode = "idle";
        n->target_id = -1;
        n->position = monk.position;
        record("relic_dropped", sid("node", n->id));
    }
}

void Simulation::monk_rites(Unit& unit, double dt) {
    if (unit.kind != "monk" || unit.hp <= 0 || unit.owner <= 0) return;
    for (int id : world.resources.order) {
        const ResourceNode* relic = world.resources.get(id);
        if (relic && relic->kind == "relic" && relic->mode == "carried" && relic->target_id == unit.id) return;
    }
    const double heal_range = mechanics["monk"].num("heal_range", 4);
    const double convert_range = mechanics["monk"].num("conversion_range", 9);
    const double heal_rate = mechanics["monk"].num("heal_per_second", 2.5);
    const double interval = mechanics["monk"].num("conversion_interval", 1.25);
    const double chance = mechanics["monk"].num("conversion_chance", 0.38);
    const double speed = mechanics["monk"].num("speed", 0.7);

    auto allied = [&](int other) { return other == unit.owner; };
    auto hostile = [&](int other) { return other > 0 && other != unit.owner; };
    auto seen = [&](Point pos) {
        if (!fog_enabled || unit.owner >= static_cast<int>(players.size())) return true;
        if (players[unit.owner].fog.visible.empty()) return true;
        return players[unit.owner].fog.is_visible(pos);
    };
    auto clear_task = [&]() {
        unit.mode = "idle";
        unit.target = -1;
        unit.path.clear();
        unit.convert_clock = 0;
        unit.convert_ci = 0;
    };

    auto heal_hp = [&](int id, double& hp, double max_hp, Point pos, int owner, const std::string& kind) {
        if (!allied(owner) || id == unit.id || hp <= 0 || hp + 1e-9 >= max_hp) return false;
        if (monk_ship_or_siege(kind)) return false;
        return dist(unit.position, pos) <= heal_range && seen(pos);
    };

    if (unit.mode == "heal") {
        double* hp = nullptr;
        double max_hp = 0;
        Point pos{};
        int owner = 0;
        std::string kind;
        if (Villager* villager = villagers.get(unit.target)) {
            hp = &villager->hp;
            max_hp = villager->max_hp;
            pos = villager->position;
            owner = villager->owner;
            kind = "villager";
            if (villager->mode == VMode::Garrison || villager->mode == VMode::Aboard) hp = nullptr;
        } else if (Unit* other = units.get(unit.target)) {
            hp = &other->hp;
            max_hp = other->max_hp;
            pos = other->position;
            owner = other->owner;
            kind = other->kind;
            if (other->mode == "aboard") hp = nullptr;
        }
        if (!hp || !heal_hp(unit.target, *hp, max_hp, pos, owner, kind)) {
            clear_task();
        } else {
            int others = 0;
            for (int id : units.order) {
                const Unit* monk = units.get(id);
                if (monk && monk->id != unit.id && monk->kind == "monk" && monk->hp > 0 && monk->owner == unit.owner &&
                    monk->mode == "heal" && monk->target == unit.target)
                    ++others;
            }
            const double rate = others == 0 ? heal_rate : heal_rate * 0.5;
            *hp = std::min(max_hp, *hp + rate * dt);
            return;
        }
    }

    auto finish_conversion = [&](int target_id) {
        if (Villager* villager = villagers.get(target_id)) {
            villager->owner = unit.owner;
            villager->mode = VMode::Idle;
            villager->target_id = -1;
            villager->path.clear();
        } else if (Unit* converted = units.get(target_id)) {
            converted->owner = unit.owner;
            converted->mode = "idle";
            converted->target = -1;
            converted->path.clear();
            converted->convert_clock = 0;
            converted->convert_ci = 0;
        } else {
            return;
        }
        for (int id : units.order) {
            Unit* monk = units.get(id);
            if (!monk || monk->kind != "monk" || monk->mode != "convert" || monk->target != target_id) continue;
            monk->faith = 0;
            monk->mode = "idle";
            monk->target = -1;
            monk->path.clear();
            monk->convert_clock = 0;
            monk->convert_ci = 0;
        }
        record("unit_converted", sid("unit", target_id));
    };

    if (unit.mode == "convert") {
        Point pos{};
        int owner = 0;
        std::string kind;
        bool alive = false;
        if (const Villager* villager = villagers.get(unit.target)) {
            pos = villager->position;
            owner = villager->owner;
            kind = "villager";
            alive = villager->hp > 0 && villager->mode != VMode::Garrison && villager->mode != VMode::Aboard;
        } else if (const Unit* other = units.get(unit.target)) {
            pos = other->position;
            owner = other->owner;
            kind = other->kind;
            alive = other->hp > 0 && other->mode != "aboard";
        }
        if (!alive || !hostile(owner) || !monk_can_convert_kind(kind) || !seen(pos) || unit.faith < 1.0 - 1e-9) {
            clear_task();
        } else if (dist(unit.position, pos) > convert_range) {
            if (unit.path.empty()) unit.path = find_path(world, unit.position, {tile_of(pos)});
            if (!unit.path.empty()) move_path(unit.position, unit.path, speed, dt);
            return;
        } else {
            unit.path.clear();
            unit.convert_clock += dt;
            int min_ci = 5, max_ci = 9, resistance = 1;
            monk_conversion_window(kind, min_ci, max_ci, resistance);
            while (unit.convert_clock + 1e-9 >= interval) {
                unit.convert_clock -= interval;
                ++unit.convert_ci;
                if (unit.convert_ci < min_ci) continue;
                const bool guaranteed = unit.convert_ci >= max_ci;
                if (guaranteed || rng.random() < chance / std::max(1, resistance)) {
                    finish_conversion(unit.target);
                    return;
                }
            }
            return;
        }
    }

    int heal_id = -1;
    double heal_dist = 1e9;
    bool heal_taken = true;
    auto consider_heal = [&](int id, double hp, double max_hp, Point pos, int owner, const std::string& kind, bool blocked) {
        if (blocked || !allied(owner) || id == unit.id || hp <= 0 || hp + 1e-9 >= max_hp) return;
        if (monk_ship_or_siege(kind) || !seen(pos)) return;
        const double d = dist(unit.position, pos);
        if (d > heal_range + 4) return;
        bool taken = false;
        for (int other_id : units.order) {
            const Unit* monk = units.get(other_id);
            if (monk && monk->id != unit.id && monk->kind == "monk" && monk->hp > 0 && monk->owner == unit.owner &&
                monk->mode == "heal" && monk->target == id)
                taken = true;
        }
        if (heal_id < 0 || (heal_taken && !taken) || (heal_taken == taken && d < heal_dist)) {
            heal_id = id;
            heal_dist = d;
            heal_taken = taken;
        }
    };
    for (int id : villagers.order) {
        const Villager* villager = villagers.get(id);
        if (!villager) continue;
        consider_heal(villager->id, villager->hp, villager->max_hp, villager->position, villager->owner, "villager",
                      villager->mode == VMode::Garrison || villager->mode == VMode::Aboard);
    }
    for (int id : units.order) {
        const Unit* other = units.get(id);
        if (!other) continue;
        consider_heal(other->id, other->hp, other->max_hp, other->position, other->owner, other->kind, other->mode == "aboard");
    }
    if (heal_id >= 0 && !heal_taken) {
        unit.mode = "heal";
        unit.target = heal_id;
        Point pos{};
        if (const Villager* villager = villagers.get(heal_id)) pos = villager->position;
        else if (const Unit* other = units.get(heal_id)) pos = other->position;
        if (dist(unit.position, pos) > heal_range) {
            if (unit.path.empty()) unit.path = find_path(world, unit.position, {tile_of(pos)});
            if (!unit.path.empty()) move_path(unit.position, unit.path, speed, dt);
        }
        return;
    }

    if (unit.faith < 1.0 - 1e-9) return;
    int convert_id = -1;
    double convert_dist = 1e9;
    std::string convert_kind;
    Point convert_pos{};
    auto consider_convert = [&](int id, Point pos, int owner, const std::string& kind, bool alive) {
        if (!alive || !hostile(owner) || !monk_can_convert_kind(kind) || !seen(pos)) return;
        const double d = dist(unit.position, pos);
        if (d > convert_range || d >= convert_dist) return;
        convert_id = id;
        convert_dist = d;
        convert_kind = kind;
        convert_pos = pos;
    };
    for (int id : villagers.order) {
        const Villager* villager = villagers.get(id);
        if (!villager) continue;
        consider_convert(villager->id, villager->position, villager->owner, "villager",
                         villager->hp > 0 && villager->mode != VMode::Garrison && villager->mode != VMode::Aboard);
    }
    for (int id : units.order) {
        const Unit* other = units.get(id);
        if (!other) continue;
        consider_convert(other->id, other->position, other->owner, other->kind, other->hp > 0 && other->mode != "aboard");
    }
    if (convert_id < 0) return;
    unit.mode = "convert";
    unit.target = convert_id;
    unit.convert_clock = 0;
    unit.convert_ci = 0;
    unit.path.clear();
    (void)convert_kind;
    (void)convert_pos;
}

void Simulation::monk_ai(Unit& unit, double dt) {
    const double recharge = mechanics["monk"].num("faith_recharge_seconds", 62.0);
    if (recharge > 0) unit.faith = std::min(1.0, unit.faith + dt / recharge);
    double speed = mechanics["monk"]["speed"].n;
    auto carried_of = [&]() -> ResourceNode* {
        for (int id : world.resources.order) {
            ResourceNode* n = world.resources.get(id);
            if (n && n->kind == "relic" && n->mode == "carried" && n->target_id == unit.id) return n;
        }
        return nullptr;
    };
    if (unit.mode == "fetch") {
        ResourceNode* relic = unit.target >= 0 ? world.resources.get(unit.target) : nullptr;
        if (!relic || relic->kind != "relic" || (relic->mode != "claimed" && relic->mode != "idle") ||
            (relic->mode == "claimed" && relic->target_id != unit.id)) {
            unit.mode = "idle";
            unit.target = -1;
            unit.path.clear();
            return;
        }
        if (dist(unit.position, relic->position) <= 0.8) {
            relic->mode = "carried";
            relic->target_id = unit.id;
            relic->position = unit.position;
            unit.mode = "return";
            unit.path.clear();
            record("relic_picked", sid("node", relic->id));
            return;
        }
        if (unit.path.empty()) {
            Point goal = tile_of(relic->position);
            std::vector<Point> goals;
            if (world.walkable(goal)) goals.push_back(goal);
            else {
                for (Point t : adjacent_tiles({goal}))
                    if (world.walkable(t)) goals.push_back(t);
            }
            if (!goals.empty()) unit.path = find_path(world, unit.position, goals);
        }
        if (!unit.path.empty()) move_path(unit.position, unit.path, speed, dt);
        return;
    }
    if (unit.mode == "return") {
        ResourceNode* carried = carried_of();
        if (!carried) {
            unit.mode = "idle";
            unit.path.clear();
            return;
        }
        carried->position = unit.position;
        Building* monastery = completed_kind(unit.owner, "monastery");
        if (!monastery) {
            carried->mode = "idle";
            carried->target_id = -1;
            unit.mode = "idle";
            unit.path.clear();
            return;
        }
        auto tiles = building_tiles(*monastery);
        auto door = adjacent_tiles(tiles);
        Point here = tile_of(unit.position);
        bool at_door = false;
        for (Point t : door)
            if (t.x == here.x && t.y == here.y) at_door = true;
        if (at_door && unit.path.empty()) {
            Point inside = tiles.front();
            double best = 1e9;
            for (Point t : tiles) {
                double d = dist(unit.position, t);
                if (d < best) {
                    best = d;
                    inside = t;
                }
            }
            unit.position = inside;
            here = tile_of(unit.position);
        }
        bool inside = false;
        for (Point t : tiles)
            if (t.x == here.x && t.y == here.y) inside = true;
        if (inside) {
            carried->mode = "garrisoned";
            carried->target_id = monastery->id;
            carried->position = monastery->center();
            unit.mode = "idle";
            unit.target = -1;
            unit.path.clear();
            for (Point t : door) {
                if (world.walkable(t)) {
                    unit.position = t;
                    break;
                }
            }
            record("relic_garrisoned", sid("node", carried->id));
            return;
        }
        if (unit.path.empty()) {
            std::vector<Point> goals;
            for (Point t : door)
                if (world.walkable(t)) goals.push_back(t);
            if (!goals.empty()) unit.path = find_path(world, unit.position, goals);
        }
        if (!unit.path.empty()) {
            move_path(unit.position, unit.path, speed, dt);
            carried->position = unit.position;
        }
    }
    if (unit.mode != "fetch" && unit.mode != "return") monk_rites(unit, dt);
}

// v14 (17 Nov 2026): grid of standing villagers (1-tile cells), rebuilt once per tick.
void Simulation::rebuild_stand_hash() {
    stand_hash_.clear();
    for (int id : villagers.order) {
        const Villager* v = villagers.get(id);
        if (!v) continue;
        if (v->mode != VMode::Gather && v->mode != VMode::Build && v->mode != VMode::Idle && v->mode != VMode::Attack) continue;
        long long key = (static_cast<long long>(std::floor(v->position.x)) << 32) ^ static_cast<long long>(std::floor(v->position.y) + 1000000);
        stand_hash_[key].push_back(id);
    }
    stand_hash_time_ = time;
}

// v14: extra walking distance (tiles) for the straight step from `from` to `p`. Each standing villager whose disc of radius
// R = 0.4 (two villager radii of 0.2) the step enters is passed by a smooth detour: sidestep by R - h over a forward run of
// 2R and back, i.e. 2 * (sqrt((R - h)^2 + R^2) - R), where h is the closest approach of the straight step (0.33 tiles head-on,
// 0.09 at h = 0.2). Charged once, when the step enters the disc; a walker that starts inside a disc is not charged for it.
double Simulation::crowd_extra(Point p, Point from, int self_id) {
    if (stand_hash_time_ != time) rebuild_stand_hash();
    const double R = 0.4;
    double extra = 0;
    double sx = p.x - from.x, sy = p.y - from.y, len2 = sx * sx + sy * sy;
    int cx = static_cast<int>(std::floor(p.x)), cy = static_cast<int>(std::floor(p.y));
    for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy) {
            long long key = (static_cast<long long>(cx + dx) << 32) ^ static_cast<long long>(cy + dy + 1000000);
            auto it = stand_hash_.find(key);
            if (it == stand_hash_.end()) continue;
            for (int id : it->second) {
                if (id == self_id) continue;
                const Villager* s = villagers.get(id);
                if (!s || dist(from, s->position) < R) continue;
                double t = len2 > 1e-12 ? ((s->position.x - from.x) * sx + (s->position.y - from.y) * sy) / len2 : 0.0;
                t = std::max(0.0, std::min(1.0, t));
                double h = dist(Point{from.x + t * sx, from.y + t * sy}, s->position);
                if (h < R) extra += 2.0 * (std::sqrt((R - h) * (R - h) + R * R) - R);
            }
        }
    return extra;
}

// ---- v17 walking collisions (18 Nov 2026) ----
static long long walk_cell(Point p) {
    return (static_cast<long long>(std::floor(p.x)) << 32) ^ static_cast<long long>(std::floor(p.y) + 1000000);
}

static bool on_land(const Villager& v) { return v.mode != VMode::Aboard && v.mode != VMode::Garrison; }

void Simulation::rebuild_walk_hash() {
    walk_hash_.clear();
    for (int id : villagers.order) {
        const Villager* v = villagers.get(id);
        if (v && on_land(*v)) walk_hash_[walk_cell(v->position)].push_back(id);
    }
    walk_hash_time_ = time;
}

void Simulation::walk_hash_move(int id, Point from, Point to) {
    long long a = walk_cell(from), b = walk_cell(to);
    if (a == b) return;
    auto it = walk_hash_.find(a);
    if (it != walk_hash_.end()) it->second.erase(std::remove(it->second.begin(), it->second.end(), id), it->second.end());
    walk_hash_[b].push_back(id);
}

// True when standing at cand would bring this villager within 0.4 tile of another villager and closer to it than it is at
// `from` (so villagers that already overlap, e.g. just trained at the same spot, may always move apart).
bool Simulation::walk_blocked(Point cand, Point from, int self_id, std::vector<int>* blockers) {
    const double D = 0.4;
    bool blocked = false;
    int cx = static_cast<int>(std::floor(cand.x)), cy = static_cast<int>(std::floor(cand.y));
    for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy) {
            long long key = (static_cast<long long>(cx + dx) << 32) ^ static_cast<long long>(cy + dy + 1000000);
            auto it = walk_hash_.find(key);
            if (it == walk_hash_.end()) continue;
            for (int id : it->second) {
                if (id == self_id) continue;
                const Villager* u = villagers.get(id);
                if (!u || !on_land(*u)) continue;
                // A villager walking the same way (within 60 degrees) moves on this tick; it is not an obstacle (villagers are
                // moved one after another, so the one in front may not have moved yet).
                if (!u->path.empty()) {
                    double mx = cand.x - from.x, my = cand.y - from.y, ux = u->path.front().x - u->position.x, uy = u->path.front().y - u->position.y;
                    double nm = std::sqrt(mx * mx + my * my), nu = std::sqrt(ux * ux + uy * uy);
                    if (nm > 1e-9 && nu > 1e-9 && (mx * ux + my * uy) / (nm * nu) > 0.5) continue;
                }
                double dn = dist(cand, u->position);
                if (dn < D - 1e-9 && dn < dist(from, u->position) - 1e-9) {
                    if (!blockers) return true;
                    blocked = true;
                    blockers->push_back(id);
                }
            }
        }
    return blocked;
}

// One ring of builders around the footprint: 2 per open tile along an edge, 1 per open corner tile.
int Simulation::build_spots(const Building& b) {
    int x0 = static_cast<int>(b.position.x), y0 = static_cast<int>(b.position.y), w = b.width, h = b.height;
    auto open = [&](int x, int y) { return world.in_bounds_xy(x, y) && world.walkable(Point{double(x), double(y)}); };
    int n = 0;
    for (int x = x0; x < x0 + w; ++x) n += 2 * (open(x, y0 - 1) + open(x, y0 + h));
    for (int y = y0; y < y0 + h; ++y) n += 2 * (open(x0 - 1, y) + open(x0 + w, y));
    n += open(x0 - 1, y0 - 1) + open(x0 + w, y0 - 1) + open(x0 - 1, y0 + h) + open(x0 + w, y0 + h);
    return std::max(1, n);
}

bool Simulation::move_path_walk(Villager& villager, double dt) {
    if (villager.path.empty()) return true;
    villager.walking_seconds += dt;
    Point before = villager.position;
    bool r;
    if (v17_walk) {
        if (walk_hash_time_ != time) rebuild_walk_hash();
        double speed = villager_speed(villager);
        std::vector<Point> saved = villager.path;
        Point p = before;
        r = move_path(p, villager.path, speed, dt);
        double step = dist(before, p);
        std::vector<int> blockers;
        auto accept = [&](Point q, bool free_step) {
            walk_hash_move(villager.id, before, q);
            villager.position = q;
            if (free_step) villager.block_wait = 0;
        };
        if (r || step < 1e-9 || !walk_blocked(p, before, villager.id, &blockers)) {
            accept(p, true);  // free step, or the final step onto the goal
        } else {
            Point dir{(p.x - before.x) / step, (p.y - before.y) / step}, nrm{-dir.y, dir.x};
            bool done = false;
            // 1. sidestep: a push vector perpendicular to the walking direction, on the full or a half step. A sidestep counts
            //    toward the 3 s limit like a wait, so a walker that keeps swerving around the same villagers does pass in the end.
            for (double f : {1.0, 0.5})
                for (double k : {0.25, -0.25, 0.45, -0.45}) {
                    if (done) break;
                    Point c{before.x + (p.x - before.x) * f + nrm.x * k, before.y + (p.y - before.y) * f + nrm.y * k};
                    if (!world.walkable(tile_of(c)) || walk_blocked(c, before, villager.id, nullptr)) continue;
                    if ((c.x - before.x) * dir.x + (c.y - before.y) * dir.y < 0.25 * step * f) continue;
                    if (villager.block_wait + dt > 3.0) break;  // swerving for 3 s: pass instead (below)
                    accept(c, false);
                    villager.block_wait += dt * 0.5;
                    ++probes["v17_sidestep"];
                    done = true;
                }
            if (!done) {  // 2. idle villagers in the way step aside
                bool all_idle = true;
                for (int id : blockers)
                    if (const Villager* u = villagers.get(id); !u || u->mode != VMode::Idle) all_idle = false;
                if (all_idle) {
                    for (int id : blockers) {
                        Villager* u = villagers.get(id);
                        double side = ((u->position.x - p.x) * nrm.x + (u->position.y - p.y) * nrm.y) >= 0 ? 1.0 : -1.0;
                        Point q{u->position.x + nrm.x * side * 0.45, u->position.y + nrm.y * side * 0.45};
                        if (world.walkable(tile_of(q)) && !walk_blocked(q, u->position, u->id, nullptr)) {
                            walk_hash_move(u->id, u->position, q);
                            u->position = q;
                            ++probes["v17_push"];
                        }
                    }
                    if (!walk_blocked(p, before, villager.id, nullptr)) {
                        accept(p, true);
                        done = true;
                    }
                }
            }
            if (!done && v17_jiggle) {
                // 2b. jiggle (18 Nov 2026, AOE_V17_JIGGLE): in a crowd (4+ other villagers within 1 tile), step a random 0.3-0.5 tile
                // to a free walkable spot instead of waiting, which scatters jams at drop-off sites. The direction comes from a hash
                // of the villager id and the tick, so a game stays deterministic.
                int crowd = 0;
                int cx = static_cast<int>(std::floor(before.x)), cy = static_cast<int>(std::floor(before.y));
                for (int dx = -1; dx <= 1; ++dx)
                    for (int dy = -1; dy <= 1; ++dy) {
                        auto it = walk_hash_.find((static_cast<long long>(cx + dx) << 32) ^ static_cast<long long>(cy + dy + 1000000));
                        if (it == walk_hash_.end()) continue;
                        for (int id : it->second)
                            if (id != villager.id)
                                if (const Villager* u = villagers.get(id); u && on_land(*u) && dist(u->position, before) < 1.0) ++crowd;
                    }
                if (crowd >= 4) {
                    unsigned h = static_cast<unsigned>(villager.id) * 2654435761u ^ static_cast<unsigned>(tick) * 40503u;
                    for (int k = 0; k < 8 && !done; ++k) {
                        double ang = ((h >> 3) % 360 + 45.0 * k) * 3.14159265358979 / 180.0;
                        double rad = 0.3 + 0.2 * ((h >> 11) % 100) / 100.0;
                        Point c{before.x + rad * std::cos(ang), before.y + rad * std::sin(ang)};
                        if (!world.walkable(tile_of(c)) || walk_blocked(c, before, villager.id, nullptr)) continue;
                        walk_hash_move(villager.id, before, c);
                        villager.position = c;
                        villager.path = saved;  // keep the route; the next step heads back to it
                        villager.block_wait += dt * 0.5;
                        ++probes["v17_jiggle"];
                        done = true;
                        r = false;
                    }
                }
            }
            if (!done) {  // 3. wait; 4. after 3 s blocked in a row, pass
                villager.block_wait += dt;
                if (villager.block_wait > 3.0) {
                    accept(p, true);
                    ++probes["v17_pass_through"];
                } else {
                    villager.path = saved;
                    villager.position = before;
                    ++probes["v17_wait"];
                    r = false;
                }
            }
        }
    } else if (!v14_collide) {
        r = move_path(villager.position, villager.path, villager_speed(villager), dt);
    } else {
        // v14: tentative step; the detours around standing villagers it passes shorten it by their extra length.
        double speed = villager_speed(villager);
        std::vector<Point> saved = villager.path;
        Point p = before;
        r = move_path(p, villager.path, speed, dt);
        double extra = crowd_extra(p, before, villager.id) + villager.crowd_wait;  // crowd_wait: detour left over from last tick
        if (extra <= 1e-12) {
            villager.position = p;
        } else {
            double budget = speed * dt;
            double use = std::min(extra, budget);
            villager.crowd_wait = extra - use;
            villager.crowd_seconds += use / std::max(speed, 1e-9);
            villager.path = saved;
            p = before;
            r = budget - use > 1e-12 ? move_path(p, villager.path, (budget - use) / dt, dt) : false;
            villager.position = p;
        }
    }
    double moved = dist(before, villager.position);
    villager.walked += moved;
    if (measure_gathering && villager.mode == VMode::Return && villager.has_carried) {
        gathering_stats[villager.owner].return_tiles[static_cast<int>(villager.carried_kind)] += moved;
        villager.loaded_return_tiles += moved;
    }
    if (moved < 1e-9 && !villager.path.empty()) villager.stuck_seconds += dt;
    return r;
}


// ---- command tally wrappers (15 Nov 2026) ----

// v12 (17 Nov 2026): nomad and ship starts put villagers on the start tile and its 8 neighbours. On Shipwreck the
// start tile lies in a 2-tile pocket (trees and the wreck around it), so two of three villagers were trapped and no
// Town Center was ever built. Use the nearest tile (by rings around the start) whose walkable region has 30+ tiles.
Point Simulation::open_spawn_origin(Point origin) {
    WorldMap& w = world;
    if (!w.blocked_valid) w.recompute_blocked();
    if (!w.region_valid) w.recompute_regions();
    std::unordered_map<int, int> size;
    for (int r : w.region)
        if (r >= 0) ++size[r];
    Point t = tile_of(origin);
    int ox = static_cast<int>(t.x), oy = static_cast<int>(t.y);
    for (int rad = 0; rad <= 24; ++rad)
        for (int dy = -rad; dy <= rad; ++dy)
            for (int dx = -rad; dx <= rad; ++dx) {
                if (std::max(std::abs(dx), std::abs(dy)) != rad) continue;
                int x = ox + dx, y = oy + dy;
                if (!w.in_bounds_xy(x, y)) continue;
                int r = w.region[y * w.width + x];
                if (r >= 0 && size[r] >= 30) return {double(x), double(y)};
            }
    return origin;
}

int Simulation::regions_at(Point p, int out[5]) {
    WorldMap& w = world;
    if (!w.blocked_valid) w.recompute_blocked();
    // At most one region recompute per tick for these queries (the map changes every few seconds as trees
    // fall; recomputing on every query was most of the CPU). Within a tick the regions may be one change old.
    if (!w.region_valid && (region_tick_ != tick || w.region.empty())) {
        w.recompute_regions();
        region_tick_ = tick;
    }
    Point t = tile_of(p);
    int x = static_cast<int>(t.x), y = static_cast<int>(t.y);
    int n = 0;
    if (w.in_bounds_xy(x, y) && w.region[y * w.width + x] >= 0) {
        out[n++] = w.region[y * w.width + x];
        return n;
    }
    const int nb[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    for (auto& d : nb) {
        int nx = x + d[0], ny = y + d[1];
        if (w.in_bounds_xy(nx, ny) && w.region[ny * w.width + nx] >= 0) out[n++] = w.region[ny * w.width + nx];
    }
    return n;
}

// v12: can a villager at `from` walk to a tile next to building b (help-build orders)?
bool Simulation::can_reach_building(Point from, const Building& b) {
    int a[5];
    int na = regions_at(from, a);
    if (na == 0) return true;
    for (Point pt : adjacent_tiles(building_tiles(b))) {
        int x = static_cast<int>(pt.x), y = static_cast<int>(pt.y);
        if (!world.in_bounds_xy(x, y)) continue;
        int r = world.region[y * world.width + x];
        for (int k = 0; k < na; ++k)
            if (r >= 0 && r == a[k]) return true;
    }
    return false;
}

bool Simulation::reachable(Point from, Point to) {
    int a[5], b[5];
    int na = regions_at(from, a), nb = regions_at(to, b);
    if (na == 0 || nb == 0) return true;
    for (int i = 0; i < na; ++i)
        for (int j = 0; j < nb; ++j)
            if (a[i] == b[j]) return true;
    return false;
}

bool Simulation::closest_reachable_tile(Point from, Point target, Point& out, double max_d) {
    int a[5];
    int na = regions_at(from, a);
    if (na == 0) return false;
    const WorldMap& w = world;
    double best = 1e300;
    bool found = false;
    for (int y = 0; y < w.height; ++y)
        for (int x = 0; x < w.width; ++x) {
            int r = w.region[y * w.width + x];
            if (r < 0) continue;
            bool mine = false;
            for (int k = 0; k < na; ++k) mine |= r == a[k];
            if (!mine) continue;
            double d = (x - target.x) * (x - target.x) + (y - target.y) * (y - target.y);
            if (d > max_d * max_d) continue;
            if (d < best) {
                best = d;
                out = {double(x), double(y)};
                found = true;
            }
        }
    return found;
}

bool Simulation::node_reachable_from(Point from, const ResourceNode& node) {
    if (!reach_filter) return true;
    WorldMap& w = world;
    if (!w.blocked_valid) w.recompute_blocked();
    if (!w.region_valid) w.recompute_regions();
    auto regions_at = [&](int x, int y, int* out) {
        int n = 0;
        if (w.in_bounds_xy(x, y) && w.region[y * w.width + x] >= 0) { out[n++] = w.region[y * w.width + x]; return n; }
        const int nb[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
        for (auto& d : nb) {
            int nx = x + d[0], ny = y + d[1];
            if (w.in_bounds_xy(nx, ny) && w.region[ny * w.width + nx] >= 0) out[n++] = w.region[ny * w.width + nx];
        }
        return n;
    };
    Point st = tile_of(from);
    int a[5], na = regions_at(static_cast<int>(st.x), static_cast<int>(st.y), a);
    if (na == 0) return true;  // cannot tell; let A* decide
    Point nt = tile_of(node.position);
    for (auto g : adjacent_tiles({nt})) {
        int gx = static_cast<int>(g.x), gy = static_cast<int>(g.y);
        if (!w.in_bounds_xy(gx, gy)) continue;
        int r = w.region[gy * w.width + gx];
        for (int k = 0; k < na; ++k)
            if (r >= 0 && r == a[k]) return true;
    }
    // the node's own tile (passable nodes such as farms or carcasses)
    int r = w.in_bounds_xy(static_cast<int>(nt.x), static_cast<int>(nt.y)) ? w.region[static_cast<int>(nt.y) * w.width + static_cast<int>(nt.x)] : -1;
    for (int k = 0; k < na; ++k)
        if (r >= 0 && r == a[k]) return true;
    return false;
}

std::string Simulation::node_kind(int node_id) const {
    const ResourceNode* n = world.resources.get(node_id);
    return n ? n->kind : std::string("unknown");
}

std::string Simulation::building_kind(int building_id) const {
    const Building* b = world.buildings.get(building_id);
    return b ? b->kind : std::string("unknown");
}

bool Simulation::queue_villager(int player) {
    std::string key = "train:villager";
    enter_cmd();
    bool r = queue_villager_impl(player);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::queue_villager_at(int player, int building_id) {
    std::string key = "train:villager";
    enter_cmd();
    bool r = queue_villager_at_impl(player, building_id);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::queue_research(const std::string& name, int player) {
    std::string key = "research:" + name;
    enter_cmd();
    bool r = queue_research_impl(name, player);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::queue_research_at(const std::string& name, int player, int building_id) {
    std::string key = "research:" + name;
    enter_cmd();
    bool r = queue_research_impl(name, player, building_id);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::queue_monk(int player) {
    std::string key = "train:monk";
    enter_cmd();
    bool r = queue_monk_impl(player);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::assign_gather(int villager_id, int node_id) {
    std::string key = "gather:" + node_kind(node_id);
    enter_cmd();
    bool r = assign_gather_impl(villager_id, node_id);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::assign_nearest(int villager_id, const std::vector<std::string>& kinds) {
    std::string key = "gather:nearest_" + (kinds.empty() ? std::string("any") : kinds[0]);
    enter_cmd();
    bool r = assign_nearest_impl(villager_id, kinds);
    leave_cmd();
    tally(key, r);
    return r;
}

int Simulation::construct(const std::string& kind, Point origin, const std::vector<int>& builders, int player) {
    std::string key = "build:" + kind;
    enter_cmd();
    int r = construct_impl(kind, origin, builders, player);
    leave_cmd();
    tally(key, r >= 0);
    return r;
}

bool Simulation::assign_build(int villager_id, int building_id) {
    std::string key = "build_assist:" + building_kind(building_id);
    enter_cmd();
    bool r = assign_build_impl(villager_id, building_id);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::queue_dock_unit(const std::string& kind, int player, bool ignore_pop) {
    std::string key = "train:" + kind;
    enter_cmd();
    bool r = queue_dock_unit_impl(kind, player, ignore_pop);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::approach_transport(int ship_id, int villager_id) {
    std::string key = "transport:board";
    enter_cmd();
    bool r = approach_transport_impl(ship_id, villager_id);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::approach_transport_unit(int ship_id, int unit_id) {
    std::string key = "transport:board";
    enter_cmd();
    bool r = approach_transport_unit_impl(ship_id, unit_id);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::approach_transport_sheep(int ship_id, int sheep_id) {
    std::string key = "transport:board";
    enter_cmd();
    bool r = approach_transport_sheep_impl(ship_id, sheep_id);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::order_unload(int ship_id) {
    std::string key = "transport:unload";
    enter_cmd();
    bool r = order_unload_impl(ship_id);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::market_exchange(int player, const std::string& resource, const std::string& side, int clicks) {
    std::string key = "market:" + side + "_" + resource;
    enter_cmd();
    bool r = market_exchange_impl(player, resource, side, clicks);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::garrison(int villager_id) {
    std::string key = "garrison";
    enter_cmd();
    bool r = garrison_impl(villager_id);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::ungarrison(int villager_id) {
    std::string key = "ungarrison";
    enter_cmd();
    bool r = ungarrison_impl(villager_id);
    leave_cmd();
    tally(key, r);
    return r;
}

// v16 unstick (17 Nov 2026): leave the Town Center on a free tile of the given walkable region, the one nearest the
// villager (in the game, units leave a building on the side of its gather point). No free tile there: plain ungarrison.
bool Simulation::ungarrison_to_region(int villager_id, int region) {
    std::string key = "ungarrison_to_region";
    enter_cmd();
    bool r = false;
    Villager* villager = villagers.get(villager_id);
    Building* tcb = villager ? tc(villager->owner) : nullptr;
    if (villager && villager->mode == VMode::Garrison && tcb) {
        std::vector<Point> free;
        for (auto pt : adjacent_tiles(building_tiles(*tcb))) {
            int x = static_cast<int>(pt.x), y = static_cast<int>(pt.y);
            if (!world.in_bounds_xy(x, y) || world.blocked_at(x, y) || world.region.empty()) continue;
            if (world.region[y * world.width + x] == region) free.push_back(pt);
        }
        if (free.empty()) {
            r = ungarrison_impl(villager_id);
        } else {
            tcb->garrison.discard(villager_id);
            Point pos = villager->position;
            std::sort(free.begin(), free.end(), [&](Point a, Point b) {
                double da = dist(a, pos), db = dist(b, pos);
                if (da != db) return da < db;
                if (a.y != b.y) return a.y < b.y;
                return a.x < b.x;
            });
            villager->position = free[0];
            villager->path.clear();
            villager->mode = VMode::Idle;
            villager->target_id = -1;
            r = true;
        }
    }
    leave_cmd();
    tally(key, r);
    return r;
}

// v5: walk a villager to a point (the retreat walk; the villager turns idle on arrival). The
// policy uses it to look for resources when it knows of none it can reach.
bool Simulation::villager_explore(int villager_id, Point point) {
    std::string key = "villager:explore";
    enter_cmd();
    bool r = retreat_impl(villager_id, true, point);
    if (!r) {
        Villager* villager = villagers.get(villager_id);
        Point near;
        if (villager && closest_reachable_tile(villager->position, point, near) &&
            (near.x != point.x || near.y != point.y))
            r = retreat_impl(villager_id, true, near);
    }
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::retreat(int villager_id, bool to_point, Point point) {
    std::string key = "retreat";
    enter_cmd();
    bool r = retreat_impl(villager_id, to_point, point);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::attack(int villager_id, int target_id) {
    std::string key = "attack";
    enter_cmd();
    bool r = attack_impl(villager_id, target_id);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::unit_goto(int unit_id, Point point, const std::string& mode) {
    std::string key = "unit_move:" + mode;
    enter_cmd();
    bool r = unit_goto_impl(unit_id, point, mode);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::order_water_scout(int unit_id) {
    std::string key = "scout:water";
    enter_cmd();
    bool r = order_water_scout_impl(unit_id);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::move_sheep(int sheep_id, Point target, int player) {
    std::string key = "sheep:move";
    enter_cmd();
    bool r = move_sheep_impl(sheep_id, target, player);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::delete_building(int building_id) {
    std::string key = "delete_building";
    enter_cmd();
    bool r = delete_building_impl(building_id);
    leave_cmd();
    tally(key, r);
    return r;
}

bool Simulation::reseed_farm(int node_id, int player) {
    std::string key = "build:farm_reseed";
    enter_cmd();
    bool r = reseed_farm_impl(node_id, player);
    leave_cmd();
    tally(key, r);
    return r;
}

void Simulation::scout_explore(int unit_id, const std::vector<Point>& waypoints) {
    enter_cmd();
    scout_explore_impl(unit_id, waypoints);
    leave_cmd();
    tally("scout:explore", true);
}

}  // namespace aoe
