#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <map>

#include "json.hpp"
#include "model.hpp"

#include <functional>
#include <random>
#include <string>
#include <vector>

namespace aoe {

// Nominal cost for Python score.py compatibility, independent of civilization discounts.
inline double score_resource_cost(const Json* record) {
    const Json* cost = record ? record->find("cost") : nullptr;
    return cost ? cost->num("food") + cost->num("wood") + cost->num("gold") + cost->num("stone") : 0;
}

// In-game score, split the way the Age of Empires II score screen splits it. The weights follow the
// community "Score" page (ageofempires.fandom.com/wiki/Score, read 11 Dec 2026); they have NOT been
// checked against the game's own data or a recorded game, so report them as unverified:
//   military   = 20% of the resource value of enemy units and buildings destroyed
//   economy    = 10% of resources held (plus tribute paid; the engine has no tribute, so 0)
//                + 20% of the value of surviving units and buildings other than Castles and Wonders
//   technology = 20% of the resource value of technologies researched (free ones count 0)
//                + 10 points per 1% of the map explored
//   society    = 20% of the cost of completed Castles and Wonders
// Values use the nominal mechanics.json cost of units and buildings and the amount actually paid for
// research. Unfinished buildings and research still in progress count nothing.
struct GameScore {
    double military = 0, economy = 0, technology = 0, society = 0;
    double total() const { return military + economy + technology + society; }
};
inline constexpr const char* k_score_formula = "fandom-wiki-unverified-v1";

// Editor imports name fortified walls and gates even though mechanics.json only lists the
// base wall. Those pieces share the base wall's cost, HP, LOS, and population.
inline const Json& building_mechanics(const Json& mechanics, const std::string& kind) {
    const Json& buildings = mechanics["buildings"];
    if (const Json* found = buildings.find(kind)) return *found;
    const char* alias = nullptr;
    if (kind == "fortified_wall" || kind == "stone_gate") alias = "stone_wall";
    else if (kind == "fortified_palisade_wall" || kind == "palisade_gate") alias = "palisade_wall";
    if (alias) return buildings[alias];
    return buildings[kind];
}

std::vector<Point> building_tiles(const Building& b);
std::vector<Point> adjacent_tiles(const std::vector<Point>& pts);

// v9 (16 Nov 2026): tiles are centred on integer coordinates (tile k spans k-0.5 .. k+0.5).
// Closest point to p of the rectangle covering tiles x0..x1, y0..y1 (p itself when inside).
inline Point closest_on_tiles(Point p, double x0, double y0, double x1, double y1) {
    return {std::clamp(p.x, x0 - 0.5, x1 + 0.5), std::clamp(p.y, y0 - 0.5, y1 + 0.5)};
}
// The point `gap` tiles out from `closest` toward `from` (from itself when already that close).
inline Point approach_point(Point from, Point closest, double gap) {
    double dx = from.x - closest.x, dy = from.y - closest.y;
    double d = std::sqrt(dx * dx + dy * dy);
    if (d <= gap || d <= 0) return from;
    return {closest.x + dx * (gap / d), closest.y + dy * (gap / d)};
}
std::vector<Point> find_path(WorldMap& world, Point start, const std::vector<Point>& goals, int ignore_building = -1,
                            const std::vector<uint8_t>* extra_blocked = nullptr);

WorldMap generate_map(int seed, int size, int n_players, const std::string& water, int wolves_or_neg, const Json& mechanics);
WorldMap generate_named(const std::string& key, int n_players, const Json& mechanics, int size = 120);
std::string named_map_fingerprint(const WorldMap& world);
bool named_map_key(const std::string& key);
std::string named_base_key(const std::string& key);

struct SeenUnit {
    int id = 0;
    std::string kind;
    int owner = 0;
    Point pos;
    double hp = 0;
};

struct GridEnt {
    int id;
    std::string kind;
    int owner;
    double x, y;
};

class Simulation {
public:
    struct GatheringStats {
        std::unordered_map<int, double> deer_taken;
        std::unordered_map<int, double> boar_taken;
        std::unordered_map<int, double> sheep_taken;
        double berry_food_taken = 0;
        double farm_food_taken = 0;
        double villager_shore_fish_food_taken = 0;
        double fishing_ship_food_taken = 0;
        double return_tiles[4] = {};
        double delivered_return_tiles[4] = {};
        int deposits[4] = {};
        int villagers_trained = 0;
        int scout_waypoints_checked = 0;
        int scout_waypoints_with_path = 0;
        int water_scout_targets = 0;
        int water_scout_routes = 0;
        int transport_landings = 0;
        int passengers_unloaded = 0;
    };
    bool measure_gathering = false;
    // Indexed by player id; 9 covers the 8 players of an imported 8-player editor map.
    GatheringStats gathering_stats[9];
    struct LandingTrace {
        double time;
        int ship, passenger, player;
        const char* kind;
        Point from, to;
        double first_deposit = -1;
    };
    bool trace_landings = false;
    std::unordered_map<int, Point> boarding_origins;
    std::vector<LandingTrace> landing_trace;
    std::unordered_map<int, size_t> pending_landing_deposits;
    double first_wood_delivery[9] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};

    int seed = 0;
    double tick_seconds = 0.5;
    double time = 0;
    int tick = 0;
    bool legacy_gather_reach = false;
    // v9 (16 Nov 2026) reach rules, measured from the edge of what is reached.
    // gather_edge >= 0: a villager works a tree, gold tile, stone tile or berry bush only while it stands
    // within gather_edge tiles of that tile's edge (v8 and earlier: within 1.8 tiles of the tile's centre).
    // drop_edge >= 0: a villager deposits only within drop_edge tiles of the drop-off building's footprint
    // (v8: within 1.5 tiles of any footprint tile's centre). Negative = the v8 rule.
    // Env overrides: AOE_GATHER_EDGE, AOE_DROP_EDGE. 17 Nov 2026: drop_edge default 0.1 (was -1).
    double gather_edge = 0.1;
    double drop_edge = 0.1;
    bool within_gather_reach(Point p, const ResourceNode& node) const;
    // v10 (17 Nov 2026): civilization bonuses from the game's data file (civ_table) and carry stacking as
    // in the game (civ carry bonus added first, Wheelbarrow multiplies after). false: the v9 table and
    // stacking (AOE_CIV_LEGACY=1, or legacy play).
    bool civ_v10 = true;
    const CivInfo& civ_info(int pid) const;
    // Cost after civilization modifiers (Chinese research discount, Britons Town Center wood).
    Json research_cost(const std::string& name, int player) const;
    Json building_cost(const std::string& kind, int player) const;
    // Report-only score for one player (see GameScore). Reads state; changes nothing.
    GameScore game_score(int player) const;
    bool fog_enabled = true;
    int n_players = 1;
    Json mechanics;
    WorldMap world;
    PyRandom rng;
    std::mt19937 ts_rng{12345};  // v7: Thompson sampling draws only (keeps rng's sequence unchanged)
    OMap<Villager> villagers;
    OMap<Unit> units;
    std::vector<Player> players;  // index by player id; [0] unused
    std::vector<Event> events;
    // Agent command tally (15 Nov 2026). A call counts only when made outside step(), i.e. by a
    // policy or search, not by the engine's own automatic re-tasking. Value: {calls, succeeded}.
    bool policy_turn = true;
    std::map<std::string, std::array<long, 2>> commands;
    // v5 (15 Nov 2026): only the outermost call counts. Before, assign_nearest's internal
    // assign_gather tries were also tallied as commands of their own. A refused call records
    // why ("key|reason" in rejects); the *_impl function sets reject_why where it returns false.
    // probe_depth > 0 marks a policy feasibility check (a fallback chain trying one option
    // after another): a refused probe goes to probes, not to commands.
    int cmd_depth = 0;
    int probe_depth = 0;
    std::string reject_why;
    std::map<std::string, long> rejects;
    std::map<std::string, long> probes;
    void enter_cmd() {
        if (cmd_depth == 0) reject_why.clear();
        ++cmd_depth;
    }
    void leave_cmd() { --cmd_depth; }
    bool reject(const char* why) {
        reject_why = why;
        return false;
    }
    void tally(const std::string& key, bool ok) {
        if (!policy_turn || cmd_depth > 0) return;
        std::string why = key + "|" + (reject_why.empty() ? std::string("other") : reject_why);
        if (!ok && probe_depth > 0) {
            ++probes[why];
            return;
        }
        auto& c = commands[key];
        ++c[0];
        if (ok) ++c[1];
        else ++rejects[why];
    }
    std::string node_kind(int node_id) const;
    // True when some tile next to the node is in the walkable region the point stands in
    // (4-connected regions, same rule as find_path). Used to skip unreachable nodes before
    // trying A* (15 Nov 2026). Points on a blocked tile use their open neighbours.
    bool node_reachable_from(Point from, const ResourceNode& node);
    // v11 (17 Nov 2026). Walkable 4-connected regions of a point: its own tile, else its open
    // 4-neighbours (up to 4). reachable(): the two points share a region (true when either has none,
    // i.e. cannot tell). closest_reachable_tile(): the walkable tile in from's region nearest to target,
    // which is where the game sends a unit ordered to an unreachable spot.
    int regions_at(Point p, int out[5]);
    bool reachable(Point from, Point to);
    bool can_reach_building(Point from, const Building& b);  // v12
    bool closest_reachable_tile(Point from, Point target, Point& out, double max_d = 1e9);
    int region_tick_ = -1;  // v11: tick of the last region recompute done by regions_at
    bool nearest_landing_water(Point from, Point& out);  // v11: nearest sailable tile beside walkable land
    bool ship_meet(int ship_id, Point land_point);       // v11: sail an idle transport to the region of land_point
    std::vector<Point> boarding_tiles_public(const Unit& ship) const { return boarding_tiles(ship); }
    // v11: AoE2 move semantics (an unreachable move target sends the unit to the closest reachable
    // tile instead of refusing). AOE_MOVE_LEGACY=1 restores the v10 refusal.
    bool move_closest = true;
    // v11: building sites must touch a region holding one of the player's villagers.
    bool site_needs_builder_region = true;
    // v11 A/B switches for the ferry rules (policy.cpp): v11_ferry = home is the majority landmass and a
    // ferry trip needs home to fail the landing check; v11_stay = a working home base never escapes.
    bool v11_ferry = false, v11_stay = false;  // off by default: the 17 Nov A/B found both harmful or neutral
    // Parts of move_closest, each switchable for the A/B (AOE_V11_GOTO, _GUARD, _OWNTILE, _SHIP; default = move_closest):
    // goto = an unreachable move target goes to the closest reachable tile (units, sheep); guard = the policy checks
    // reachability before a gather order; owntile = a passable node's own tile is a standing goal; ship = boarding
    // give-up and stuck-transport relanding.
    bool v11_goto = true, v11_guard = true, v11_owntile = true, v11_ship = true;
    // v11 spot mode (AOE_V11_SPOTS): the number of villagers on a tree, gold or stone tile or berry bush is the
    // free standing room around it, not a per-type number. Each open side gives 2 spots (0.5 tile apart, 0.05
    // tile outside the edge); a diagonal neighbour gives 1 corner spot when both sides next to it are closed.
    // Reserved spots of different villagers stay at least 0.4 tile apart (a villager is about 0.4 tile wide).
    bool spot_mode = true;
    std::vector<Point> node_spots(const ResourceNode& n) const;
    int node_capacity(const ResourceNode& n) const;
    bool spot_free(Point p, int exclude_villager) const;
    bool free_spot_for(const Villager& v, const ResourceNode& n);
    bool v12_assist = true;  // v12: builders, helpers and the deer-pushing scout must be able to reach their target (AOE_V12_ASSIST)
    bool v12_vscout = true;  // v12: one villager scouts for 8 minutes when there is no scout (AOE_V12_VSCOUT)
    bool spawn_fix = true;  // v12: nomad/ship-start villagers spawn on a walkable area of 30+ tiles (AOE_V12_SPAWN)
    // v13 (17 Nov 2026): when the v12 Wonder-site rule finds nothing, relax the margin, widen the search to explored land,
    // then clear own farms/houses from the best 5x5 near the TC (AOE_V13_WONDER_SITE). site_explored_only: find_build_site
    // accepts only sites whose centre the player has explored (set by the caller around one call).
    bool v13_wonder_site = true;
    bool site_explored_only = false;
    bool site_tc_regions_only = false;  // v13: find_build_site keeps to the Town Centers' own regions (set by the caller)
    bool v13_keep_dropoffs = true;  // v13: making room never deletes a drop-off building or the market (AOE_V13_KEEP_DROPOFF)
    bool v13_widen = true;          // v13: wider radii before deleting to make room; no farm replaces a farm (AOE_V13_WIDEN)
    // v14 (17 Nov 2026, AOE_V14_COLLIDE): standing villagers (gathering, building, idle, fighting) take room: a walking
    // villager whose straight step passes within 0.4 tiles (two radii of 0.2) of one loses the length of a smooth detour
    // around it. Walking villagers still pass each other.
    bool v14_collide = true;
    // v15 (17 Nov 2026, AOE_V15_PROMISORY): the Wonder Race rules of the game's own AI (Promisory). In Imperial while saving for
    // the Wonder, spare villagers go to wood, gold or stone instead of farms once food covers a reserve, and food gatherers are
    // moved off; once the Wonder is placed, every villager who can reach it builds it.
    bool v15_promisory = true;
    bool v15_allbuild = true;  // v15 part 1: every villager builds the placed Wonder (AOE_V15_ALLBUILD; needs v15_promisory)
    bool v15_nofood = true;    // v15 part 2: no farming while saving for the Wonder in Imperial (AOE_V15_NOFOOD; needs v15_promisory)
    // v16 (tried 17 Nov 2026, OFF by default): a ship start does not settle on land with under 400 walkable tiles while the
    // transport can look elsewhere (AOE_V16_LANDING=1). On Pilgrims it moved the Town Center from 54 s to 76 s and left one seed
    // in the Dark Age (all fixes 0.487 -> 0.075); not adopted.
    bool v16_landing = false;
    // v16 market (17 Nov 2026, W14 "market policy", AOE_V16_MARKET; ON by default from build_v16, adopted after the build_v16d A/B):
    // when a resource the next goal needs
    // (the next age, or the Wonder in Imperial) has no known node any villager can walk to, buy it with gold the goal does
    // not need; when gold is what is missing, sell surplus for it; Imperial's spare villagers skip that resource and
    // gather the gold to buy it. Found on Shipwreck: stone only across water (no_path probes), 0 stone gathered, no Wonder.
    bool v16_market = true;
    // v16 unstick (17 Nov 2026, AOE_V16_UNSTICK; ON by default from build_v16, adopted with the market rule; S4 stuck detector, first
    // form): a villager idle for 20 s
    // in a walkable pocket of under 40 tiles beside the Town Center, while the Town Center also touches a region of 200+
    // tiles, garrisons and leaves on that side. Found on Shipwreck: the first Town Center cut a 2-tile strip of shore off
    // the island with 3 of the 7 villagers on it, idle until the Feudal Age.
    bool v16_unstick = true;
    // v16 camps (17 Nov 2026, AOE_V16_CAMPS=1; S5 satellite camps): when 2+ villagers stand in a walkable
    // region with a known resource that has no local drop-off, one of them builds one by that resource.
    // Prioritize stone and gold needed for the Wonder in Castle and Imperial, then wood, other minerals, or food.
    // Found on Shipwreck: ferried villagers idle on a 5,142-tile island ("no drop-off path", 16,048 refused orders a game).
    // Issue #110 Defect 3: ON by default so ferried villagers on the mainland can establish drop-offs.
    // The original "no gain" benchmark result predates the ferry fix (Defects 1 & 2); on standard land starts
    // the feature still rarely triggers (all resources already have a local drop-off), so it cannot regress.
    bool v16_camps = true;
    // v16 stay (18 Nov 2026, AOE_V16_STAY; ON by default from build_v16b, adopted after its A/B: never a Wonder lost, +1/+2 on the
    // benchmark, +2/+3 on test for the best v15 vectors): see island_should_sail in policy.cpp.
    bool v16_stay = true;
    double stand_hash_time_ = -1;
    std::unordered_map<long long, std::vector<int>> stand_hash_;
    void rebuild_stand_hash();
    double crowd_extra(Point p, Point from, int self_id);
    // v17 (18 Nov 2026, AOE_V17_WALK, OFF by default until tested): walking villagers collide with every other villager on land,
    // walkers included (discs 0.4 tile wide). A blocked step first sidesteps (a push vector perpendicular to the walking
    // direction, 0.25 or 0.45 tile either side), then pushes idle villagers in the way aside, then waits; after 3 s blocked in a
    // row it passes (so no deadlock), counted. The final step onto the goal is not checked (standing spots handle resources).
    // Replaces the v14 detour charge when on. Construction counts at most build_spots() builders (one ring around the footprint).
    bool v17_walk = false;
    bool v17_jiggle = false;  // v17 jiggle (AOE_V17_JIGGLE): a blocked walker in a crowd steps a random 0.3-0.5 tile instead of waiting
    std::unordered_map<long long, std::vector<int>> walk_hash_;
    double walk_hash_time_ = -1;
    void rebuild_walk_hash();
    void walk_hash_move(int id, Point from, Point to);
    bool walk_blocked(Point cand, Point from, int self_id, std::vector<int>* blockers);
    int build_spots(const Building& b);
    bool v13_farm_delete = true;    // v13: deleting a farm also removes its food node (AOE_V13_FARM_DELETE)
    Point open_spawn_origin(Point origin);
    bool reach_filter = true;
    std::string building_kind(int building_id) const;
    int next_entity_id = 1;
    std::string victory_mode = "none";
    double wonder_countdown = 1000;
    int winner = -1;
    double rotted_food = 0;
    // Economy at imperial_age completion, before Wonder construction. Set once.
    struct ImperialSnap {
        bool set = false;
        double time = -1;
        double gathered[4] = {0, 0, 0, 0};
        int villagers = 0;
        double explored = 0;
        int buildings = 0;
    };
    ImperialSnap imperial_snap;
    std::unordered_map<std::string, double> market_price;

    Simulation(int seed, double tick_seconds, int map_size, int n_players, const std::string& water, int wolves_or_neg,
               bool fog, bool legacy, const std::string& mechanics_path, const std::string& named_map = "");

    void step();
    void run_until(double end_time, const std::function<void(Simulation&)>& update, bool stop_on_victory = false);

    int pop_cap(int owner) const;
    int population(int owner) const;
    int pop_reserved(int owner) const;
    Building* tc(int owner);
    Point tc_center(int owner);
    bool can_afford(const Json& cost, int player) const;
    bool queue_villager(int player);
    bool queue_villager_impl(int player);
    bool queue_villager_at(int player, int building_id);
    bool queue_villager_at_impl(int player, int building_id);
    bool queue_research(const std::string& name, int player);
    bool queue_research_at(const std::string& name, int player, int building_id);
    bool queue_research_impl(const std::string& name, int player, int building_id = 0);
    // Completed owned Town Centers, and how many of those have production or research in their own queue.
    int completed_town_centers(int player) const;
    int busy_town_centers(int player) const;
    bool queue_monk(int player);
    bool queue_monk_impl(int player);
    bool queue_feudal_age(int player) { return queue_research("feudal_age", player); }
    bool age_requirements_met(const std::string& name, int player) const;
    int slots_used(int node_id, int exclude) const;
    bool assign_gather(int villager_id, int node_id);
    bool assign_gather_impl(int villager_id, int node_id);
    void send_to_dropoff(Villager& v, const std::string& node_kind);
    bool assign_nearest(int villager_id, const std::vector<std::string>& kinds);
    bool assign_nearest_impl(int villager_id, const std::vector<std::string>& kinds);
    bool gather_available(int villager_id, const std::vector<std::string>& kinds);  // v8, not a command
    int workers_on(int owner, const std::vector<std::string>& kinds) const;
    std::vector<Villager*> idle_villagers(int owner);
    int construct(const std::string& kind, Point origin, const std::vector<int>& builders, int player);
    int construct_impl(const std::string& kind, Point origin, const std::vector<int>& builders, int player);
    bool assign_build(int villager_id, int building_id);
    bool assign_build_impl(int villager_id, int building_id);
    // reach_from (v5): when set, the footprint must lie in the walkable region of that point, so
    // a builder standing there can walk to it (the nearest free footprint can be behind a forest).
    bool find_build_site(Point point, const std::string& kind, int radius, int player, int margin, Point& out,
                         const Point* reach_from = nullptr);
    bool find_dock_site(int player, Point& out);
    Building* completed_kind(int owner, const std::string& kind);
    bool queue_dock_unit(const std::string& kind, int player, bool ignore_pop = false);
    bool queue_dock_unit_impl(const std::string& kind, int player, bool ignore_pop);
    bool task_fishing_ship(int unit_id);
    int transport_capacity() const;
    bool embark(int ship_id, int villager_id);
    bool embark_unit(int ship_id, int unit_id);
    bool embark_sheep(int ship_id, int sheep_id);
    bool approach_transport(int ship_id, int villager_id);
    bool approach_transport_impl(int ship_id, int villager_id);
    bool approach_transport_unit(int ship_id, int unit_id);
    bool approach_transport_unit_impl(int ship_id, int unit_id);
    bool approach_transport_sheep(int ship_id, int sheep_id);
    bool approach_transport_sheep_impl(int ship_id, int sheep_id);
    bool order_unload(int ship_id);
    bool order_unload_impl(int ship_id);
    // v5: sail to a chosen sailable tile next to land and unload there (the policy picks it).
    bool order_unload_at(int ship_id, Point water_tile);
    bool order_unload_at_impl(int ship_id, Point water_tile);
    int unload_passengers(int ship_id);
    bool task_trade_cart(int unit_id, int other_player);
    double trade_cart_d(Point a, Point b) const;
    bool market_exchange(int player, const std::string& resource, const std::string& side, int clicks = 1);
    bool market_exchange_impl(int player, const std::string& resource, const std::string& side, int clicks);
    bool garrison(int villager_id);
    bool garrison_impl(int villager_id);
    bool ungarrison(int villager_id);
    bool ungarrison_impl(int villager_id);
    bool ungarrison_to_region(int villager_id, int region);  // v16 unstick
    bool retreat(int villager_id, bool to_point, Point point);
    bool villager_explore(int villager_id, Point point);  // v5
    bool retreat_impl(int villager_id, bool to_point, Point point);
    bool attack(int villager_id, int target_id);
    bool race_protects_target(int attacker_owner, int target_id) const;
    bool attack_impl(int villager_id, int target_id);
    bool unit_goto(int unit_id, Point point, const std::string& mode);
    bool unit_goto_impl(int unit_id, Point point, const std::string& mode);
    void scout_explore(int unit_id, const std::vector<Point>& waypoints);
    void scout_explore_impl(int unit_id, const std::vector<Point>& waypoints);
    bool order_water_scout(int unit_id);
    bool order_water_scout_impl(int unit_id);
    bool move_sheep(int sheep_id, Point target, int player);
    bool move_sheep_impl(int sheep_id, Point target, int player);
    bool delete_building(int building_id);
    bool delete_building_impl(int building_id);
    std::vector<int> owned_sheep(int player);
    bool reseed_farm(int node_id, int player);
    bool reseed_farm_impl(int node_id, int player);
    std::vector<SeenUnit> observation_units(int player);
    double villager_speed(const Villager& v) const;
    double villager_max_hp(int owner) const;
    int villager_armor(int owner, const std::string& kind) const;
    std::unordered_map<std::string, double> scout_stats(int owner) const;

    void record(const std::string& kind, const std::string& actor, const std::string& research = "");

private:
    struct CellKey {
        int x, y;
        bool operator==(const CellKey& o) const { return x == o.x && y == o.y; }
    };
    struct CellHash {
        size_t operator()(const CellKey& k) const {
            return std::hash<long long>{}((static_cast<long long>(static_cast<unsigned int>(k.x)) << 32) ^
                                          static_cast<unsigned int>(k.y));
        }
    };
    std::unordered_map<CellKey, std::vector<GridEnt>, CellHash> grid_;

    void pay(const Json& cost, int player);
    std::unordered_set<std::string> completed_buildings(int owner) const;
    Villager* spawn_villager(Point position, int owner);
    Unit* spawn_unit(const std::string& kind, Point position, int owner);
    std::vector<Point> finish_within_reach(const Villager& villager, const ResourceNode& node, std::vector<Point> path,
                                           Point start_tile) const;
    void build_grid();
    std::vector<NearEnt> nearby(double x, double y, double radius) const;
    Point* entity_pos(int eid, Point& storage);
    bool move_path(Point& pos, std::vector<Point>& path, double speed, double dt);
    bool move_path_walk(Villager& villager, double dt);
    std::pair<Point, double> step_free(Point pos, Point goal, double speed, double dt,
                                       const std::vector<Point>* ignore = nullptr);
    void kill_villager(Villager& v, const std::string& cause);
    // True when mechanics.json records armor_<damage_kind> on this unit. Fishing ships,
    // transports, and trade carts have no such fields; callers must not borrow scout or wolf armor.
    bool recorded_unit_armor(const std::string& unit_kind, const std::string& damage_kind, int& armor) const;
    bool deal_villager(int attacker, Villager& target, double base, const std::string& akind, const std::string& label);
    bool deal_unit(int attacker, Unit& target, double base, const std::string& akind, const std::string& label);
    void kill_animal(ResourceNode& node, int killer);
    void hit_animal(ResourceNode& node, double base, int attacker_id, bool has_pos, Point attacker_pos);
    void advance_queue(int pid, double dt);
    void advance_owned_town_queue(int pid, int building_id, std::vector<ProdItem>& q, double dt);
    void adopt_primary_town(int owner, int building_id);
    bool enqueue_villager(int player, int building_id);
    void advance_dock_queue(int pid, double dt);
    void ship_toward(Unit& unit, Point goal, double speed, double dt);
    void advance_ship(Unit& unit, double dt);
    void advance_transport(Unit& unit, double speed, double dt);
    std::vector<Point> boarding_tiles(const Unit& ship) const;
    bool other_shore(const Unit& ship, Point& out) const;
    Building* farthest_market(int owner, Point other);
    Building* closest_market(int owner, Point point);
    bool cart_arrived(const Unit& unit, Point goal) const;
    void follow_trade_path(Unit& unit, Point goal, double speed, double dt);
    void finish_research(const std::string& name, int pid, int building_id = -1);
    void advance_animals(double dt);
    void boar_ai(ResourceNode& node, double dt);
    void boar_deaggro(ResourceNode& node);
    bool clear_line(Point origin, Point goal) const;
    bool pick_roam_goal(Point origin, Point home, Point& out);
    void roam(Point& pos, std::string& mode, Point& goal, bool& has_goal, double& timer, Point home, double speed, double dt);
    void deer_flee_from(ResourceNode& node, const std::vector<std::tuple<double, double, double>>& threats);
    void deer_ai(ResourceNode& node, double dt);
    void sheep_move(ResourceNode& node, double dt);
    void convert_sheep();
    void advance_villager(Villager& v, double dt);
    void villager_attack(Villager& v, double dt);
    void gather(Villager& v, double dt);
    void deposit(Villager& v);
    void advance_unit(Unit& u, double dt);
    void monk_ai(Unit& u, double dt);
    void drop_monk_relic(const Unit& monk);
    void spawn_monk(int player);
    void scout_ai(Unit& u, double dt);
    void wolf_ai(Unit& u, double dt);
    void advance_tc_arrows(double dt);
    void separate_units();
    void clear_footprint(Building& b);
    void advance_construction(double dt);
    void spawn_farm_node(Building& b);
    void rot_resources(double dt);
    void check_victory();
    void capture_imperial(int pid);
    void update_fog();
    std::vector<std::tuple<double, double, double>> los_sources(int pid) const;
    double hunt_range() const;
    bool footprint_blocked_by_enemy(Point origin, int w, int h, int owner) const;
    std::vector<Point> free_tiles_near(const Building& building);
    std::vector<Point> free_tiles_near_tc(int pid);
};

}  // namespace aoe
