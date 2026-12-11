#pragma once

#include "pymath.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace aoe {

enum class Resource { Food = 0, Wood = 1, Gold = 2, Stone = 3 };

inline const char* resource_name(Resource r) {
    switch (r) {
        case Resource::Food: return "food";
        case Resource::Wood: return "wood";
        case Resource::Gold: return "gold";
        default: return "stone";
    }
}

inline Resource resource_from(const std::string& s) {
    if (s == "food") return Resource::Food;
    if (s == "wood") return Resource::Wood;
    if (s == "gold") return Resource::Gold;
    if (s == "stone") return Resource::Stone;
    throw std::runtime_error("bad resource " + s);
}

enum class VMode {
    Idle,
    WalkResource,
    Gather,
    Return,
    WalkBuild,
    Build,
    Garrison,
    Attack,
    Flee,
    Boarding,
    Aboard
};

struct Point {
    double x = 0, y = 0;
};

inline int tile_coord(double v) { return static_cast<int>(std::floor(v + 0.5)); }

inline Point tile_of(Point p) { return {static_cast<double>(tile_coord(p.x)), static_cast<double>(tile_coord(p.y))}; }

inline double dist(Point a, Point b) { return py_hypot(a.x - b.x, a.y - b.y); }

inline bool point_eq(Point a, Point b) { return a.x == b.x && a.y == b.y; }

struct ResourceNode {
    int id = 0;
    std::string kind;
    Point position;
    double amount = 0;
    bool passable = true;
    std::string mobile;
    double rot_per_s = 0;
    Point home;
    bool has_home = false;
    double hp = 0, max_hp = 0;
    bool alive = false;
    int owner = 0;
    std::string mode = "idle";
    int target_id = -1;
    double attack_cd = 0, timer = 0, stuck = 0;
    std::vector<Point> path;
    Point goal;
    bool has_goal = false;
    int last_hit_by = -1;
};

struct ISet {
    std::vector<int> order;
    bool contains(int id) const {
        for (int v : order)
            if (v == id) return true;
        return false;
    }
    void add(int id) {
        if (!contains(id)) order.push_back(id);
    }
    void discard(int id) { order.erase(std::remove(order.begin(), order.end(), id), order.end()); }
    size_t size() const { return order.size(); }
    void clear() { order.clear(); }
};

struct Building {
    int id = 0;
    std::string kind;
    Point position;
    int width = 1, height = 1;
    double progress = 1;
    ISet builders;
    int owner = 1;
    double hp = 0;
    // Closed walls and gates block walking. An open gate stays on the map and does not.
    bool blocks_movement = true;
    ISet garrison;
    std::unordered_map<std::string, double> cost_paid;
    double arrow_cd = 0;
    bool complete() const { return progress >= 1.0 - 1e-9; }
    Point center() const {
        return {position.x + (width - 1) / 2.0, position.y + (height - 1) / 2.0};
    }
    bool covers(int x, int y) const {
        return x >= static_cast<int>(position.x) && x < static_cast<int>(position.x) + width &&
               y >= static_cast<int>(position.y) && y < static_cast<int>(position.y) + height;
    }
};

struct Villager {
    int id = 0;
    Point position;
    VMode mode = VMode::Idle;
    int target_id = -1;
    int resume_resource_id = -1;
    std::vector<Point> path;
    Resource carried_kind = Resource::Food;
    bool has_carried = false;
    double carried_amount = 0;
    double active_seconds = 0, walking_seconds = 0, idle_seconds = 0;
    // Per-mode time breakdowns (seconds spent in each VMode)
    double time_gather_s      = 0;
    double time_walk_resource_s = 0;
    double time_build_s       = 0;
    double time_walk_build_s  = 0;
    double time_return_s      = 0;
    double walked = 0;  // tiles walked (15 Nov 2026)
    double loaded_return_tiles = 0;
    double stuck_seconds = 0;  // seconds with a path but no movement (blocked by units/buildings)
    double crowd_wait = 0;     // v14: detour length (tiles) still to walk from the last step
    double crowd_seconds = 0;  // v14: total seconds spent on detours around standing villagers (diagnostic)
    double block_wait = 0;     // v17: seconds blocked in a row by other villagers (walking collisions)
    double hp = 25, max_hp = 25;
    int armor_melee = 0, armor_pierce = 0;
    std::string gather_kind;
    int owner = 1;
    double attack_cd = 0;
    double last_hit_time = -1e9;
    int last_attacker = -1;
    Point retreat_to;
    bool has_retreat = false;
    // v11 (17 Nov 2026): standing spot reserved beside a tree, mine tile or berry bush (spot mode). It holds
    // while spot_node is still the villager's target or resume node.
    Point spot;
    int spot_node = -1;
};

struct Unit {
    int id = 0;
    std::string kind;
    Point position;
    double hp = 0, max_hp = 0;
    int owner = 0;
    int target = -1;
    std::string mode = "idle";
    std::vector<Point> path;
    std::vector<Point> waypoints;
    double attack_cd = 0;
    Point home;
    bool has_home = false;
    Point goal;
    bool has_goal = false;
    double timer = 0, stuck = 0;
    double last_hit_time = -1e9;
    int last_attacker = -1;
    std::vector<int> passengers;
    std::vector<int> sheep_passengers;
    int passenger_count() const {
        return static_cast<int>(passengers.size() + sheep_passengers.size());
    }
    bool has_passengers() const { return !passengers.empty() || !sheep_passengers.empty(); }
    int home_id = -1;
    double carried_amount = 0;
    Point sail_to;
    bool has_sail = false;
    std::unordered_set<int> water_scout_attempts;
    Point unload_stuck_at;          // v11: where a sailing transport last made progress
    double unload_stuck_s = 0;      // v11: seconds without progress toward sail_to
};

struct ProdItem {
    std::string kind;
    double remaining = 0;
};

struct KnownNode {
    int id = 0;
    std::string kind;
    double x = 0, y = 0;
    double amount = 0;
    bool visible = false;
    double last_seen = 0;
    int owner = 0;
    bool alive = false;
    Point position() const { return {x, y}; }
};

struct Event {
    double time = 0;
    std::string kind;
    std::string actor;
    std::string research;
};

template <class T>
struct OMap {
    std::vector<int> order;
    std::unordered_map<int, T> data;

    T* get(int id) {
        auto it = data.find(id);
        return it == data.end() ? nullptr : &it->second;
    }
    const T* get(int id) const {
        auto it = data.find(id);
        return it == data.end() ? nullptr : &it->second;
    }
    bool contains(int id) const { return data.find(id) != data.end(); }
    void set(int id, T v) {
        if (!contains(id)) order.push_back(id);
        data[id] = std::move(v);
    }
    void erase(int id) {
        if (!data.erase(id)) return;
        order.erase(std::remove(order.begin(), order.end(), id), order.end());
    }
    size_t size() const { return data.size(); }
    std::vector<int> ids() const { return order; }
};

struct FogMap {
    int width = 0, height = 0;
    std::vector<uint8_t> explored, visible;
    explicit FogMap(int w = 0, int h = 0) : width(w), height(h), explored(w * h), visible(w * h) {}
    void update(const std::vector<std::tuple<double, double, double>>& sources);
    bool is_visible(Point p) const;
    bool is_explored(Point p) const;
    double explored_fraction() const;
};

struct StartingUnits {
    int villagers, scouts, transports, fishing_ships;
};

struct WorldMap {
    int width = 0, height = 0;
    OMap<ResourceNode> resources;
    OMap<Building> buildings;
    std::vector<uint8_t> water;
    // Mangrove shallows: walked, sailed, and built on. Empty means none. Not in water.
    std::vector<uint8_t> amphibious;
    // Walkable tiles that refuse a building footprint. Empty means none. Not water.
    std::vector<uint8_t> unbuildable;
    // Ordinary shallows (map cache v13, 18 Nov 2026): walked and built on, but a farm may not cover one (in the game a Town
    // Center can stand on shallows, a farm cannot). Empty means none. Not water.
    std::vector<uint8_t> nofarm;
    std::string map_key;
    // -1 keeps mechanics.json starting_state.
    int start_villagers = -1;
    int start_scouts = -1;
    int start_fishing_ships = 0;
    int start_transports = 0;
    std::optional<StartingUnits> player_two_starting_units;
    // Players 3..8 of an imported 8-player editor map (issue #135). Players 1 and 2 keep the fields above.
    std::map<int, StartingUnits> extra_starting_units;
    StartingUnits starting_units(int player) const {
        if (player == 2 && player_two_starting_units) return *player_two_starting_units;
        if (auto it = extra_starting_units.find(player); it != extra_starting_units.end()) return it->second;
        return {start_villagers, start_scouts, start_transports, start_fishing_ships};
    }
    std::vector<Point> wolf_spawns;
    std::string option = "none";
    int next_id = 1;
    std::vector<uint8_t> blocked;
    bool blocked_valid = false;
    // 4-connected region id of each unblocked tile (-1 = blocked). Rebuilt with blocked.
    std::vector<int> region;
    bool region_valid = false;
    void recompute_regions();
    // Four-connected non-water terrain, ignoring resources and buildings.
    std::vector<int> terrain_land_components() const;
    std::vector<uint8_t> transport_crossing_water(Point start);
    Point start1, start2;
    bool has_start2 = false;
    std::map<int, Point> extra_starts;  // players 3..8 of an imported 8-player editor map
    bool has_start(int player) const {
        return player == 1 || (player == 2 && has_start2) || extra_starts.count(player) != 0;
    }
    // A player's start; one without its own start falls back to player 1's, as before.
    Point start_of(int player) const {
        if (player == 2 && has_start2) return start2;
        if (auto it = extra_starts.find(player); it != extra_starts.end()) return it->second;
        return start1;
    }

    bool in_bounds_pt(Point p) const { return p.x >= 0 && p.y >= 0 && p.x < width && p.y < height; }
    bool in_bounds_xy(int x, int y) const { return x >= 0 && y >= 0 && x < width && y < height; }
    Point clamp(Point p, double margin = 0) const {
        return {std::min(std::max(p.x, margin), width - 1 - margin),
                std::min(std::max(p.y, margin), height - 1 - margin)};
    }
    void invalidate() { blocked_valid = false; }
    void recompute_blocked();
    bool blocked_at(int x, int y, int ignore_building = -1) const;
    bool walkable(Point p) const;
    bool sail_at(int x, int y) const;
    bool footprint_free(Point origin, int w, int h, bool on_water, bool farm = false) const;
};

struct Player {
    int id = 1;
    std::string civ = "generic";
    double stock[4] = {0, 0, 0, 0};
    // Sum of villager deposit amounts, same total the Python imperial milestone sums from deposit events.
    double gathered[4] = {0, 0, 0, 0};
    std::string age = "dark";
    std::unordered_set<std::string> techs;
    // `queue` is the primary Town Center (tc_id). Every other Town Center keeps its own queue.
    std::vector<ProdItem> queue, side_queue, dock_queue;
    std::unordered_map<int, std::vector<ProdItem>> town_queues;
    int tc_id = 0;
    FogMap fog;
    OMap<KnownNode> known;
    double speed_multiplier = 1, carry_multiplier = 1, carry_bonus = 0, wood_rate_multiplier = 1;
    std::unordered_map<std::string, double> rate_multiplier;
    double tc_idle_seconds = 0, pop_capped_seconds = 0, food_wood_integral = 0;
    int villager_deaths = 0;
    double wonder_done_at = -1;
    double age_completed_at[3] = {-1, -1, -1};  // Feudal, Castle, Imperial
    double destroyed_enemy_unit_cost = 0;
    // Report-only counters (score and losses). They never feed a policy, reward or training utility.
    // Non-villager units of this player that died, with their nominal resource cost, by kind.
    int unit_deaths = 0;
    double unit_loss_cost = 0;
    std::map<std::string, int> unit_deaths_by_kind;
    // Nominal cost of every enemy unit, villager and building this player destroyed (scouts included,
    // unlike destroyed_enemy_unit_cost, which the training utility reads and is left unchanged).
    double score_destroyed_cost = 0;
    // Resources actually paid for technologies that finished (civilization discounts and free
    // technologies included), and the amount paid for research still in progress.
    double research_paid_done = 0;
    std::unordered_map<std::string, double> research_paid_pending;
    // v7 (16 Nov 2026): gather-order options the policy sets each decision (engine defaults = v6).
    int node_choice = 0;             // 0: nearest by straight line (v6); 1: Thompson sampling, see assign_nearest_impl
    int node_pool = 6;               // reachable free nodes considered per gather order (v6 tried 6)
    double ts_tau = 8.0;             // Thompson sampling: walking-distance scale, weight exp(-d / tau)
    double max_drop_distance = 0;    // 0 off; nodes farther (walking) than this from a drop site of their kind are skipped
    double fish_radius = 0;          // 0 off; fishing ships only take fish within this distance of one of the player's docks
    std::unordered_map<int, std::pair<double, double>> ts_ab;  // per node: deposits, refused orders
};

struct NearEnt {
    int id;
    std::string kind;
    int owner;
    double x, y, d;
};

struct CivInfo {
    std::unordered_map<std::string, double> rate;
    double carry_bonus = 0;
    int start_villagers = -1;
    bool instant_loom = false;
    double scout_hp_mult_feudal = 1;
    bool steal_sheep = false;
    // v6 (16 Nov 2026), from the installed game's civilization text:
    bool no_houses = false;           // Huns: "Do not need houses, but start with -100 wood"
    double start_wood = 0;            //   (the -100)
    bool no_age_buildings = false;    // Khmer: "No buildings required to advance to the next Age or to unlock other buildings"
    bool farm_drop_in_place = false;  // Khmer: "Farmers don't require Mills or Town Centers to drop off food"
    // v10 (17 Nov 2026): values read from the installed game's data file (empires2_x2_p1.dat, civ bonus
    // effects decoded by name, e.g. "C-Bonus, -200f -50w", "C-Bonus Chinese TC POP"). Not in v9 and earlier.
    int start_villagers_add = 0;      // added to the map's starting villagers (Chinese +3; replaces the absolute 6)
    double start_food = 0, start_gold = 0, start_stone = 0;
    double research_cost_mul[4] = {1, 1, 1, 1};  // by the age a research is started in: dark, feudal, castle, imperial
    int tc_pop = -1;                  // Town Center population space (-1: the mechanics value, 5)
    double tc_los_add = 0;            // Town Center line of sight
    double farm_food_mul = 1;         // food in a new or reseeded farm (Chinese team bonus, applies to self)
    double hunt_carry_add = 0;        // boar and deer carry
    double hunt_yield_mul = 1;        // food credited per unit taken from boar or deer (Goths: animals last longer)
    int imperial_pop_add = 0;         // population ceiling in Imperial Age
    double tc_wood_mul_castle = 1;    // Town Center wood cost from Castle Age on
    bool nomad_scout = false;         // Huns: the first Town Center on a nomad start spawns a scouting unit
    // v11 Tier-1 scalar civs (25 Nov 2026). Effects decoded from civilizations.json wiki data.
    double build_speed_mul = 1;       // Spanish: 1.3 for all buildings except wonder
    double wonder_build_speed_mul = 1;// Spanish: 1.2 for wonder
    double on_research_gold = 0;      // Spanish: +20g on each completed research
    double age_up_cost_mul[4] = {1, 1, 1, 1}; // per age-rank of *current* age when queuing the age-up tech
                                               // Italians: {0.85,0.85,0.85,1}; Byzantines: {1,1,0.67,1}
    double age_up_time_mul[4] = {1, 1, 1, 1}; // per age-rank: Malay {0.6,0.6,0.6,1} (40% faster age-ups)
    double market_fee = -1;           // Saracens: 0.05; -1 = use mechanics value
    double market_wood_cost = -1;     // Saracens: 75 wood for market; -1 = use mechanics value
    double tc_work_mul[4] = {1, 1, 1, 1}; // Persians: 1.05/1.10/1.15/1.20 TC production rate per age
    // v11 Tier-2 scalar civs (3 Dec 2026).
    std::vector<std::string> free_techs;   // Vikings: ["wheelbarrow"]; Burmese: ["double_bit_axe"]
    double age_grant_food = 0;             // Ethiopians: 100; grant on each age-up completion
    double age_grant_wood = 0;             // Dravidians: 200
    double age_grant_gold = 0;             // Ethiopians: 100
    double villager_cost_mul[4] = {1, 1, 1, 1}; // Hindustanis: 0.92/0.87/0.82/0.77 per age
    double building_wood_mul = 1;          // Malians: 0.85 for all non-farm buildings
    double eco_building_wood_mul = 1;      // Japanese: 0.5 for mill/lumber_camp/mining_camp
    double fish_work_mul[4] = {1, 1, 1, 1}; // Japanese: 1.05/1.10/1.15/1.20 fish gather rate per age
    double fish_carry_add = 0;             // Dravidians: +15
};

// Civ given to every player at Simulation construction. Set once before games start.
inline std::string& default_civ() {
    thread_local std::string c = "generic";  // per thread: parallel games may use different civs
    return c;
}

// v9 and earlier table, kept so old results can be reproduced (AOE_CIV_LEGACY=1 or legacy play).
inline const std::unordered_map<std::string, CivInfo>& civ_table_legacy() {
    static std::unordered_map<std::string, CivInfo> t = [] {
        std::unordered_map<std::string, CivInfo> m;
        m["generic"] = {};
        CivInfo brit;
        brit.rate["sheep"] = 1.25;
        m["britons"] = brit;
        CivInfo fr;
        fr.rate["berries"] = 1.15;
        fr.scout_hp_mult_feudal = 1.2;
        m["franks"] = fr;
        CivInfo mo;
        mo.rate["boar"] = 1.4;
        mo.rate["deer"] = 1.4;
        m["mongols"] = mo;
        CivInfo ch;
        ch.start_villagers = 6;
        m["chinese"] = ch;
        CivInfo ce;
        ce.rate["wood"] = 1.15;
        ce.steal_sheep = true;
        m["celts"] = ce;
        CivInfo go;
        go.instant_loom = true;
        m["goths"] = go;
        CivInfo az;
        az.carry_bonus = 3;
        m["aztecs"] = az;
        CivInfo hu;
        hu.no_houses = true;
        hu.start_wood = -100;
        m["huns"] = hu;
        CivInfo km;
        km.no_age_buildings = true;
        km.farm_drop_in_place = true;
        m["khmer"] = km;
        return m;
    }();
    return t;
}

// v10 (17 Nov 2026). Each number is a decoded effect command from the installed game's data file:
//   Chinese  "C-Bonus, -200f -50w": start food -200, wood -50. "C-Bonus, Start w/ 6 villagers": +3 villagers.
//            "C-Bonus, Tec Cost": research cost modifier 0.95 / 0.90 / 0.85, set on reaching Feudal / Castle /
//            Imperial (so it also discounts Castle and Imperial Age). "C-Bonus Chinese TC POP": Town Center
//            population storage set to 15 (the in-game text says "+15"; the data sets 15), line of sight +7.
//            "Chinese TB (Reapply)": farm food x1.1 (a team bonus also applies to the player).
//   Goths    "C-Bonus, Hunting bonuses": hunter carry +15, hunter work rate x0.813, hunt food x1.23
//            (same food per second, animals last longer). "C-Bonus, +10 pop": +10 population in Imperial.
//   Aztecs   "C-Bonus, +50g": start gold +50 (missing before). Carry +3 unchanged.
//   Khmer    "C-Bonus, Instant Farmers": farmer work rate x0.95 (missing before).
//   Britons  "C-Bonus, 1/2 TCs": Town Center wood cost x0.5 from Castle Age (missing before).
//   Huns     "C-Bonus, Start w/ Horse": a scouting horse from the first Town Center on nomad starts (missing).
inline const std::unordered_map<std::string, CivInfo>& civ_table() {
    static std::unordered_map<std::string, CivInfo> t = [] {
        std::unordered_map<std::string, CivInfo> m = civ_table_legacy();
        CivInfo& ch = m["chinese"];
        ch.start_villagers = -1;
        ch.start_villagers_add = 3;
        ch.start_food = -200;
        ch.start_wood = -50;
        ch.research_cost_mul[1] = 0.95;
        ch.research_cost_mul[2] = 0.90;
        ch.research_cost_mul[3] = 0.85;
        ch.tc_pop = 15;
        ch.tc_los_add = 7;
        ch.farm_food_mul = 1.1;
        CivInfo& go = m["goths"];
        go.hunt_carry_add = 15;
        go.rate["boar"] = 0.813;
        go.rate["deer"] = 0.813;
        go.hunt_yield_mul = 1.23;
        go.imperial_pop_add = 10;
        m["aztecs"].start_gold = 50;
        m["khmer"].rate["farm"] = 0.95;
        m["britons"].tc_wood_mul_castle = 0.5;
        m["huns"].nomad_scout = true;
        // v11: Tier-1 scalar civs. Effects from civilizations.json wiki data.
        {
            CivInfo sp;
            sp.build_speed_mul = 1.3;
            sp.wonder_build_speed_mul = 1.2;
            sp.on_research_gold = 20;
            m["spanish"] = sp;
        }
        {
            CivInfo sa;
            sa.market_fee = 0.05;
            sa.market_wood_cost = 75;
            m["saracens"] = sa;
        }
        {
            CivInfo ma;
            ma.age_up_time_mul[0] = 0.6;
            ma.age_up_time_mul[1] = 0.6;
            ma.age_up_time_mul[2] = 0.6;
            m["malay"] = ma;
        }
        {
            CivInfo it;
            it.age_up_cost_mul[0] = 0.85;
            it.age_up_cost_mul[1] = 0.85;
            it.age_up_cost_mul[2] = 0.85;
            m["italians"] = it;
        }
        {
            CivInfo by;
            by.age_up_cost_mul[2] = 0.67;
            m["byzantines"] = by;
        }
        {
            CivInfo pe;
            pe.start_food = 50;
            pe.start_wood = 50;
            pe.tc_work_mul[0] = 1.05;
            pe.tc_work_mul[1] = 1.10;
            pe.tc_work_mul[2] = 1.15;
            pe.tc_work_mul[3] = 1.20;
            m["persians"] = pe;
        }
        // v11 Tier-2 scalar civs
        {
            CivInfo vi;
            vi.free_techs = {"wheelbarrow"};
            m["vikings"] = vi;
        }
        {
            CivInfo bu;
            bu.free_techs = {"double_bit_axe"};
            m["burmese"] = bu;
        }
        {
            CivInfo ma;
            ma.start_villagers_add = 1;
            ma.start_food = -50;
            ma.farm_food_mul = 1.15;
            ma.rate["sheep"] = 1.15;
            ma.rate["boar"] = 1.15;
            ma.rate["deer"] = 1.15;
            ma.rate["berries"] = 1.15;
            ma.rate["wood"] = 1.15;
            ma.rate["gold"] = 1.15;
            ma.rate["stone"] = 1.15;
            m["maya"] = ma;
        }
        {
            CivInfo et;
            et.age_grant_food = 100;
            et.age_grant_gold = 100;
            m["ethiopians"] = et;
        }
        {
            CivInfo dr;
            dr.age_grant_wood = 200;
            dr.fish_carry_add = 15;
            m["dravidians"] = dr;
        }
        {
            CivInfo hi;
            hi.villager_cost_mul[0] = 0.92;
            hi.villager_cost_mul[1] = 0.87;
            hi.villager_cost_mul[2] = 0.82;
            hi.villager_cost_mul[3] = 0.77;
            m["hindustanis"] = hi;
        }
        {
            CivInfo ml;
            ml.rate["gold"] = 1.1;
            ml.building_wood_mul = 0.85;
            m["malians"] = ml;
        }
        {
            CivInfo ja;
            ja.eco_building_wood_mul = 0.5;
            ja.fish_work_mul[0] = 1.05;
            ja.fish_work_mul[1] = 1.10;
            ja.fish_work_mul[2] = 1.15;
            ja.fish_work_mul[3] = 1.20;
            m["japanese"] = ja;
        }
        {
            CivInfo ko;
            ko.rate["stone"] = 1.2;
            m["koreans"] = ko;
        }
        return m;
    }();
    return t;
}

}  // namespace aoe
