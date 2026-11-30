#pragma once

#include "pymath.hpp"

#include <algorithm>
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
    double villager_food_paid = -1;  // actual price for refunds after an age change; -1 is nominal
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
    std::vector<Point> wolf_spawns;
    std::string option = "none";
    int next_id = 1;
    std::vector<uint8_t> blocked;
    bool blocked_valid = false;
    // 4-connected region id of each unblocked tile (-1 = blocked). Rebuilt with blocked.
    std::vector<int> region;
    bool region_valid = false;
    void recompute_regions();
    std::vector<uint8_t> transport_crossing_water(Point start);
    Point start1, start2;
    bool has_start2 = false;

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
    bool start_town_herdable = false;
    double town_center_food = 0;    // food granted once for each completed Town Center
    double research_cost_mul[4] = {1, 1, 1, 1};  // by the age a research is started in: dark, feudal, castle, imperial
    std::unordered_map<std::string, double> tech_cost_mul;  // additional factors for named research
    int tc_pop = -1;                  // Town Center population space (-1: the mechanics value, 5)
    double tc_los_add = 0;            // Town Center line of sight
    double dock_los_add = 0;          // Dock line of sight
    double building_los_add[4] = {}; // completed buildings covered by Town Watch and Town Patrol
    double farm_food_mul = 1;         // food in a new or reseeded farm (Chinese team bonus, applies to self)
    double hunt_carry_add = 0;        // boar and deer carry
    double shore_fish_carry_add = 0;  // food carried by villagers gathering shore fish
    double hunt_yield_mul = 1;        // food credited per unit taken from boar or deer (Goths: animals last longer)
    double gather_yield_mul = 1;      // resources credited per unit removed from the node
    int imperial_pop_add = 0;         // population ceiling in Imperial Age
    double tc_wood_mul_castle = 1;    // Town Center wood cost from Castle Age on
    bool nomad_scout = false;         // Huns: the first Town Center on a nomad start spawns a scouting unit
    double construction_rate_mul = 1;
    double age_research_time_mul = 1;
    double age_gold_cost_mul = 1;
    double age_cost_mul = 1;
    double imperial_age_cost_mul = 1;
    double age_reward[4] = {};        // food, wood, gold, stone on advancing an age
    int villagers_per_town_on_age_up = 0;
    const char* free_research_on_age_up[4] = {};
    bool reveal_starting_relics = false;
    double villager_speed_mul[4] = {1, 1, 1, 1};
    double villager_carry_mul[4] = {1, 1, 1, 1};
    double villager_food_cost_mul[4] = {1, 1, 1, 1};
    double villager_los_add = 0;
    double scout_los_add = 0;
    double ship_speed_mul = 1;
    int transport_capacity_mul = 1;
    double transport_hp_mul = 1;
    double tc_dock_work_rate[4] = {1, 1, 1, 1};
    double fishing_ship_rate[4] = {1, 1, 1, 1};
    double fishing_ship_carry_add = 0;
    double fishing_ship_wood_cost_mul = 1;
    double market_fee = -1;          // negative uses the simulator's standard rates
    double market_wood_cost_add = 0;
    std::unordered_map<std::string, double> building_wood_cost_mul;
    double tc_stone_cost_mul = 1;
    int house_pop_add = 0;
    std::unordered_map<std::string, double> construction_time_mul;

    bool has_special_age_cost() const {
        return age_gold_cost_mul != 1 || age_cost_mul != 1 || imperial_age_cost_mul != 1;
    }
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
        m["mongols"].scout_los_add = 2;
        // Verified from the base DE data by tools/read_civ_timing.py.
        m["spanish"].construction_rate_mul = 1.3;
        m["malay"].age_research_time_mul = 0.60241;
        m["malay"].dock_los_add = 6;
        // Scalar effects verified against the standard VER 8.9 DAT. Effect IDs
        // and uncovered mechanics are tracked in docs/civilization_coverage.md.
        m["teutons"].building_wood_cost_mul["farm"] = 0.6;
        CivInfo& japanese = m["japanese"];
        japanese.building_wood_cost_mul = {{"mill", 0.5}, {"lumber_camp", 0.5}, {"mining_camp", 0.5}};
        for (int age = 0; age < 4; ++age) japanese.fishing_ship_rate[age] = 1.05 + 0.05 * age;
        CivInfo& persians = m["persians"];
        persians.start_food = persians.start_wood = 50;
        for (int age = 0; age < 4; ++age) persians.tc_dock_work_rate[age] = 1.05 + 0.05 * age;
        m["saracens"].market_fee = 0.05;
        m["saracens"].market_wood_cost_add = -100;
        m["saracens"].transport_capacity_mul = 2;
        m["saracens"].transport_hp_mul = 2;
        m["turks"].rate["gold"] = 1.25;
        m["mayans"].start_food = -50;
        m["mayans"].start_villagers_add = 1;
        CivInfo& mayans = m["mayans"];
        mayans.gather_yield_mul = 1.15;
        for (const char* kind : {"wood", "gold", "stone", "berries", "sheep", "boar", "deer", "fish"})
            mayans.rate[kind] = 0.87;
        mayans.rate["farm"] = 0.81;
        for (double& rate : mayans.fishing_ship_rate) rate = 0.87;
        m["hindustanis"].villager_food_cost_mul[0] = 0.92;
        m["hindustanis"].villager_food_cost_mul[1] = 0.87;
        m["hindustanis"].villager_food_cost_mul[2] = 0.82;
        m["hindustanis"].villager_food_cost_mul[3] = 0.77;
        m["lithuanians"].town_center_food = 100;
        m["koreans"].rate["stone"] = 1.2;
        m["koreans"].villager_los_add = 3;
        m["slavs"].rate["farm"] = 1.23;
        m["ethiopians"].age_reward[0] = m["ethiopians"].age_reward[2] = 100;
        for (int age = 0; age < 4; ++age) m["berbers"].villager_speed_mul[age] = age == 0 ? 1.05 : 1.1;
        m["berbers"].ship_speed_mul = 1.1;
        m["dravidians"].age_reward[1] = 200;
        m["dravidians"].fishing_ship_carry_add = 15;
        m["dravidians"].shore_fish_carry_add = 15;
        m["bengalis"].villagers_per_town_on_age_up = 2;
        m["burmese"].free_research_on_age_up[1] = "double_bit_axe";
        m["burmese"].reveal_starting_relics = true;
        m["vikings"].free_research_on_age_up[1] = "wheelbarrow";
        for (int age : {2, 3}) {
            m["vikings"].villager_speed_mul[age] = 1.1;
            m["vikings"].villager_carry_mul[age] = 1.5;
        }
        CivInfo& romans = m["romans"];
        romans.construction_rate_mul = 1.05;
        for (const char* kind : {"wood", "gold", "stone", "berries", "sheep", "boar", "deer", "fish"})
            romans.rate[kind] = 1.05;
        romans.rate["farm"] = 1.05 * 1.0381;
        m["muisca"].age_gold_cost_mul = 0.5;
        m["italians"].age_cost_mul = 0.85;
        m["italians"].fishing_ship_wood_cost_mul = 0.85;
        m["italians"].tech_cost_mul = {{"fishing_lines", 0.75}, {"gillnets", 0.75}};
        m["byzantines"].imperial_age_cost_mul = 0.67;
        m["byzantines"].building_los_add[1] = 4;
        m["byzantines"].building_los_add[2] = m["byzantines"].building_los_add[3] = 8;
        m["bulgarians"].tc_stone_cost_mul = 0.5;
        m["incas"].house_pop_add = 5;
        m["incas"].tc_stone_cost_mul = 0.85;
        m["incas"].start_town_herdable = true;
        m["sicilians"].start_stone = 100;
        m["sicilians"].construction_time_mul = {{"town_center", 0.5}, {"castle", 0.66667}};
        CivInfo& tupi = m["tupi"];
        tupi.start_food = tupi.start_wood = tupi.start_gold = tupi.start_stone = 25;
        return m;
    }();
    return t;
}

}  // namespace aoe
