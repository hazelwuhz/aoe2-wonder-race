#pragma once
#include <functional>
#include <memory>
#include "sim.hpp"
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace aoe {

class Policy {
public:
    int player = 1;
    bool auto_macro = true;
    int villager_goal_fixed = 0;
    bool go_wonder = true;
    std::string age_pending;
    double age_pending_since = 0;
    int villager_cap = 21;
    int lumber_at = 6, mill_at = 10, barracks_at = 16;
    int house_margin = 1, house_lead = 1;
    int food_before_wood = 6;
    bool tc_shoot_boar_allowed = true;
    int sheep_scouting_count = 0, sheep_at_tc_count = 4;
    double sheep_herd_distance = 3, sheep_min_distance = 1;
    double boar_retreat_distance = 3, boar_lure_max_distance = 24;
    int boar_lure_count = 2, boar_lure_at = 9;
    int per_sheep = 5, per_deer = 3, per_boar = 7;
    int berry_villagers = 4;
    int wood_stage[4] = {4, 8, 12, 14};
    int gold_at[4] = {0, 3, 6, 6};
    int stone_at[4] = {0, 0, 0, 0};
    int loom_at = 16, farm_at = 24, farm_count = 6;
    bool mill_first = false;
    bool sell_food_for_age_gold = false;  // C++-only extra market rule; off to match the Python reference
    int first_tc_landings = 0;  // runtime: unloads ordered by ensure_first_tc
    // Landing rule for a start with no Town Center and a transport (15 Nov 2026).
    // 1 (v5): before unloading, sample landing_samples random coastal drop-off points and count
    //   the resource nodes reachable on foot from each. Under fog a node counts only when the
    //   player knows it or its tile has been explored; with fog off every node still counts.
    //   Sail to the nearest point that passes (trees, gold, stone and a Town Center site), else the
    //   best-scoring one, and settle there. 0 (v4): the engine's choice (largest other
    //   landmass, shore nearest the ship), re-boarding when the landing fails the tree check.
    int landing_rule = 1;
    int landing_samples = 64;
    // Only trees with an open neighbour count as reachable (the edge of a forest), so 25 is
    // stricter than it looks; v4's settle rule used 20.
    int landing_min_trees = 25, landing_min_gold = 4, landing_min_stone = 4;
    struct LandingLog {
        int kind = 0;  // 0 first-Town-Center landing, 1 ferry check, 2 ferry unload
        double t = -1;
        int candidates = 0, sampled = 0, passed = 0;
        int trees = 0, gold = 0, stone = 0, food = 0;
        bool site = false;
        double dist = 0;
    };
    std::vector<LandingLog> landing_log;
    bool last_landing_vetted = false;  // the last unload went to a checked drop-off point
    // v5 prospecting: a villager left idle because no reachable known node has room walks to the
    // nearest unexplored tile it can reach. One at a time, at most every prospect_every seconds.
    int prospect_rule = 1;
    double prospect_every = 15, next_prospect = 0;
    int prospector = -1, prospect_orders = 0;
    // v6 (16 Nov 2026): parameters for the stall causes found in the 2-hour diagnosis. All 0 in
    // the start vector, which keeps v5 behavior. Search coordinates 103-107.
    //   wonder_reserve     1: in Imperial before the Wonder is placed, no spending (farms, houses,
    //                      reseeds, techs, villagers, market) that would take wood, gold or stone
    //                      below the Wonder's cost.
    //   age_bank           0 off; k = 1..3: for the last k age-ups (3 = from Feudal on), once the
    //                      villager quota for the next age is met, no spending below its food/gold.
    //   market_gold_floor  1: market buys never take gold below what the next age or the Wonder needs.
    //   prospect_needed    1: when the next stage needs gold or stone and none is known, one villager
    //                      goes looking (not only idle ones).
    //   farm_when_no_food  1: with no natural food known, farm at once (a Mill by the Town Center if
    //                      there is none) instead of waiting for farm_at villagers.
    int wonder_reserve = 0, age_bank = 0, market_gold_floor = 0, prospect_needed = 0, farm_when_no_food = 0;
    // v7 (16 Nov 2026), search coordinates 108-118; defaults reproduce v6.
    //   node_choice/node_pool/ts_tau: gather-node choice (see Player in model.hpp)
    //   max_drop_distance: skip nodes farther than this from a drop site (0 off); fish_radius likewise for fishing ships
    //   max_farms/max_houses: caps on the number of farms/houses (0 = no cap)
    //   landing_explore_s/landing_backoff: after a landing, explore for landing_explore_s * backoff^(landing-1)
    //     seconds and settle only if enough trees were seen; otherwise sail to another random point (0 = settle at once)
    int node_choice = 0, node_pool = 6;
    double ts_tau = 8.0, max_drop_distance = 0, fish_radius = 0;
    int max_farms = 0, max_houses = 0;
    double landing_explore_s = 0, landing_backoff = 2.0;
    double landed_at = -1;
    bool landing_settled = false;
    double next_need_prospect = 0;
    void set_floors(Simulation& sim);
    bool unload_vetted(Simulation& sim, Unit& ship);
    double ferry_checked_at = -1;
    bool ferry_ok_cached = false;
    double home_checked_at = -1e9;  // v11: home island re-checked every 60 s before a ferry trip
    int villager_scout = -1;  // v12: villager exploring on a start with no scout
    bool home_ok_cached = false;
    bool choose_for_ferry = false;
    bool ferry_target_set = false, first_target_set = false;
    Point ferry_target, first_target;
    bool unload_home(Simulation& sim, Unit& ship, const Building* foundation = nullptr);
    int choose_landing(Simulation& sim, Unit& ship, Point& water_tile, LandingLog& lg);
    bool ferry_destination_ok(Simulation& sim, Unit& ship);
    bool ferry_unload(Simulation& sim, Unit& ship);
    // The landing test applied to the land at p (used before the first boarding: a start on land
    // that passes does not sail at all).
    bool land_passes(Simulation& sim, Point p);
    std::string scout_mode = "spiral";
    double scout_duration = 150;
    std::string scout_then = "push_deer";
    double hunt_vs_berry = 0.5;
    bool deer_push = true;
    double deer_push_distance = 5.5;
    int fish_villagers = 0, dock_at = 0;
    int fishing_ships = 0;  // fishing ships to keep once a dock stands (search coord 102); 0 = none
    int ferry_wait_villagers = 0, ferry_passengers = 0;
    int villagers_kept_at_main = 0, villagers_to_new_island = 0, villagers_per_other_island = 0;
    // Builder score is distance + busy weight (0 when idle) + carry weight * carried.
    double builder_busy_weight = 3, builder_carry_weight = 0.5;
    // Carry must be strictly below these. The literals were 5, with no comment.
    int lure_max_carry = 5, hunt_max_carry = 5;
    // Cap on villagers_per_boar - 1. The old code also stopped at a hard 4.
    int boar_extra_hunters = 4;
    // 0: a villager walking home to drop off is not taken for the boar. 1: they may be.
    int lure_include_returning = 0;
    // Age-food path builds farms while under this count, then may hunt. 0 keeps the old "any full farm" hunt.
    int age_farm_cap = 4;
    // 0: houses and camps may sit in the old search. Above 0, a non-farm building
    // whose center or tiles fall within this distance of a Town Center center is pushed out.
    double tc_farm_radius = 0;
    // 0: other buildings may sit next to a mill. Above 0, only farms are placed that close.
    double mill_farm_radius = 0;
    // 0: farms alternate between the mill and the Town Center. Above 0, this is the
    // extra tiles allowed between a farm and both drop-offs before one new mill
    // (or Town Center, when extra_town_centers and the age allow it).
    double farm_max_distance = 0;
    // 0 keeps the old 7-tile lumber test. Above 0, a wood clump farther than this gets a camp.
    double wood_camp_distance = 0;
    // 0 does not require a tree count. Above 0, a clump must have at least this many trees.
    int wood_camp_min_trees = 0;
    // 0 keeps nearest-wood assignment. Above 0, a new wood villager avoids a drop-off that already has more than this.
    int wood_vills_per_camp = 0;
    double gold_camp_distance = 0;
    int gold_camp_min_piles = 0;
    int gold_vills_per_camp = 0;
    double stone_camp_distance = 0;
    int stone_camp_min_piles = 0;
    int stone_vills_per_camp = 0;
    // Extra cap on one resource node. 0 does not add a cap.
    int max_villagers_per_node = 0;
    int age_wood_min = 6, age_food_min = 4, age_gold_min = 2, age_research_wood_min = 4;
    double age_wood_fraction = 2.0 / 3.0, age_food_fraction = 0.5, age_gold_fraction = 0.2;
    double age_research_wood_fraction = 1.0 / 3.0;
    // Small-island boarding may take builders when fewer than the wanted seats can board.
    int ferry_take_builders = 1;
    int rebalance_count = 3;
    double rebalance_carry_limit = 2;
    // Same window fight() used. Garrison prefers villagers hit inside it.
    double recent_hit_seconds = 3;
    // 1: a wood shortage for the next age's buildings clears non-essential builders.
    int pull_builders_when_wood_short = 1;
    // Share of eligible villagers sent to wood when no Town Center can be paid for.
    double no_tc_wood_fraction = 0.5;
    int ferry_landings = 0;
    int feudal_villager_count = 0;
    int castle_villager_count = 30, imperial_villager_count = 45;
    int wonder_builders = 25, wonder_gold_miners = 8, wonder_stone_miners = 8;
    int extra_town_centers = 0;
    int market_at = 0;
    int sell_food_above = 0, sell_wood_above = 0, sell_stone_above = 0;
    int buy_food_below = 0, buy_wood_below = 0, buy_stone_below = 0;
    std::string idle_rule = "balanced";
    double flee_hp_fraction = 0.5;
    bool flee_if_faster = true, fight_back = false, eco_techs = true;
    int dba_at = 6, max_camps = 4;
    std::string priority = "balanced";
    std::string castle_buildings[2] = {"market", "blacksmith"};
    std::string imperial_buildings[2] = {"university", "monastery"};

    bool initialized = false;
    std::unordered_set<std::string> requested;
    double scout_started = 0;
    std::string scout_phase = "explore";
    // Empty means the scripted schedule. "push_deer" or "explore" is a chosen action.
    std::string scout_job;
    int exploring_scout = -1;
    std::unordered_set<int> attempted_scout_tiles;
    // Explore orders already given. A tile stays a candidate until it is ordered or seen.
    std::unordered_set<int> attempted_explore_tiles;
    bool lure_on = false;
    int lure_boar = -1, lure_lurer = -1, lure_tries = 0, lures_done = 0;
    double lure_t0 = 0;
    std::string lure_phase;
    bool threat_set = false;
    double threat_since = 0;
    int last_decision_tick = -10;
    bool wonder_started = false;
    double stone_camp_next = -1e9;
    double wonder_site_next = -1e9;  // v13: next time the widened Wonder-site search may run after a failure

    static Policy prior_rule();
    static Policy boom_rule();

    void update(Simulation& sim);
    bool legal(Simulation& sim, const std::string& action);
    bool execute(Simulation& sim, const std::string& action);
    std::string prior_action(Simulation& sim);

private:
    friend struct PolicyTestAccess;
    Player& pl(Simulation& sim) { return sim.players[player]; }
    std::vector<Villager*> vils(Simulation& sim);
    bool is_lurer(int id) const { return lure_on && id == lure_lurer; }
    int feudal_trigger() const { return feudal_villager_count > 0 ? feudal_villager_count : villager_cap; }
    int villager_goal(Simulation& sim);
    bool should_click_age(Simulation& sim);
    void place_blocking_age_buildings(Simulation& sim);
    bool have(Simulation& sim, const std::string& kind, bool complete = false);
    int count_b(Simulation& sim, const std::string& kind, bool complete = false);
    KnownNode* nearest_known(Simulation& sim, const std::string& kind, Point p);
    double task_score(const Villager& v, Point site) const;
    int staff_target(int villagers, int minimum, double fraction) const;
    Villager* pick_builder(Simulation& sim, Point site);
    Villager* pick_garrison(Simulation& sim);
    bool assign_kind(Simulation& sim, Villager& v, const std::vector<std::string>& kinds);
    int build(Simulation& sim, const std::string& kind, Point near, int margin = 1, int radius = 10);
    double dropoff_distance(Simulation& sim, const std::string& kind, Point p);
    bool farm_layout_on() const;
    bool origin_in_farm_zone(Simulation& sim, const std::string& kind, Point origin, int w, int h) const;
    bool locate_site(Simulation& sim, const std::string& kind, Point near, int radius, int margin, Point& out);
    int build_at(Simulation& sim, const std::string& kind, Point origin);
    struct FarmSpot {
        int x = 0, y = 0;
        int touching = 1;
        int outside = 0;
        int gap = 1000000;
        int gap_tc = 1000000;
        int gap_mill = 1000000;
        double walk = 1e18;
    };
    bool place_one_farm(Simulation& sim, Point fallback, int fallback_radius);
    void collect_farm_spots(Simulation& sim, std::vector<FarmSpot>& out);
    bool place_farm_dropoff(Simulation& sim, Point near);
    bool dropoff_pending(Simulation& sim);
    void camp_params(const std::string& kind, double& distance, int& minimum, int& per_camp) const;
    bool camp_site(Simulation& sim, const std::string& kind, bool extend_precheck, Point& out);
    int nearest_dropoff_id(Simulation& sim, const std::string& kind, Point p);
    bool assign_resource(Simulation& sim, Villager& v, const std::string& kind);
    void init(Simulation& sim);
    void micro(Simulation& sim);
    void lure_step(Simulation& sim);
    void send_hunters(Simulation& sim, ResourceNode& boar);
    Point outside_tc(Simulation& sim, ResourceNode& boar);
    void production(Simulation& sim);
    bool ensure_first_tc(Simulation& sim);
    // First lumber camp and first Town Center only. A footprint that holds resources is cleared.
    // Under fog the score uses known resources and explored tiles.
    bool place_over_resources(Simulation& sim, const std::string& kind, Point near, int radius);
    const char* next_age_name(Simulation& sim);
    double age_building_wood(Simulation& sim);
    bool hold_villagers_for_age(Simulation& sim);
    bool age_food_needs_hunt(Simulation& sim);
    void gather_for_next_age(Simulation& sim);
    void buildings(Simulation& sim);
    void resource_targets(Simulation& sim, int& wood_t, int& gold_t, int& stone_t);
    void extend_camps(Simulation& sim);
    void research_eco_techs(Simulation& sim);
    void macro_plan(Simulation& sim);
    void place_extra_town_centers(Simulation& sim);
    void place_wonder(Simulation& sim);
    bool start_wonder(Simulation& sim);
    void stone_camp_for_wonder(Simulation& sim);
    void market_desk(Simulation& sim);
    // v16 market (AOE_V16_MARKET): which of wood/gold/stone have no known node any villager on land can walk to
    // (rechecked every 30 s), the goal's cost, the gold needed to buy what is missing, and the buy/sell rule itself.
    void update_reach(Simulation& sim);
    void goal_need(Simulation& sim, double need[4]);
    double missing_buy_cost(Simulation& sim, const double target[4]);
    void need_market(Simulation& sim);
    bool unreachable_[4] = {false, false, false, false};
    double reach_next = -1e9, need_market_next = -1e9;
    int v16_buys = 0, v16_sells = 0;
    void unstick(Simulation& sim);  // v16 unstick (AOE_V16_UNSTICK)
    std::unordered_map<int, double> idle_since_;
    double unstick_next = -1e9;
    void satellite_camps(Simulation& sim);  // v16 camps (AOE_V16_CAMPS)
    double camps_next = -1e9;
    void ferry(Simulation& sim, int passengers = -1, int wait = -1, bool escape = false);
    void relic_monks(Simulation& sim);
    void fight(Simulation& sim);
    void manage_sheep(Simulation& sim);
    void assign(Simulation& sim);
    void resume(Simulation& sim);
    void rebalance(Simulation& sim, int k);
    bool promisory_saving(Simulation& sim, double reserve);  // v15
    int land_tiles(Simulation& sim, Point p);                 // v16
    void release_food_gatherers(Simulation& sim, int k);     // v15
    std::vector<std::string> group_order(Simulation& sim);
    bool try_group(Simulation& sim, Villager& v, const std::string& group);
    bool assign_meat(Simulation& sim, Villager& v, const std::string& only = "");
    Unit* scout_unit(Simulation& sim);
    std::vector<Point> waypoints(Simulation& sim);
};

// Components match the scaled fields of Python score.training_utility.
struct TrainingUtility {
    double age = 0, exploration = 0, military = 0, economy = 0, technology = 0, society = 0;
    double total() const { return age + exploration + military + economy + technology + society; }
};
TrainingUtility training_utility(const Simulation& sim, double horizon, bool include_wonder, int player = 1);

struct MacroEnv {
    Simulation sim;
    Policy pol;
    double horizon = 1800, interval = 20;
    bool play_to_wonder = false;
    bool done = false;
    double ret = 0;
    int n_players = 1;
    // Solo games only. The intermediate steps pay (H - t) / H for each age reached, and the
    // last step brings the return to training_utility().total(), which counts ages at a third
    // of that weight, so the last step takes back two thirds of the age rewards already paid.
    // When set, the last step keeps them: the ages count at full weight in the final return
    // (the Wonder term and the other utility terms are unchanged). Learners set it (rl_train
    // --reward-mode cpp, the AC-MCTS actor); planners' searches leave it off. 23 Dec 2026.
    bool keep_age_rewards = false;
    Policy opponent;
    // When set, replaces the prior checklist wherever MacroEnv asks for the prior action
    // (MCTS expansion order and rollouts). Used for actor-critic + MCTS (15 Nov 2026).
    std::shared_ptr<std::function<int(MacroEnv&)>> prior_fn;
    // Map side for the seed generator. 96 matches the Python MacroEnv; 120 matches the
    // parameter-vector games, so algorithms can be compared on the same maps.
    static int gen_map_size;
    MacroEnv(int seed, double seconds, double tick, bool legacy, const std::string& mechanics,
             const std::string& named_map = "", int n_players = 1);
    double step(int action);
    void apply_action(int action);  // the decision part of step(), without advancing time
    double run_prior(double until);
    void enable_wonder(double horizon_s);
    int prior_index();
    std::vector<int> legal_indices();
};

const std::vector<std::string>& macro_action_names();
std::vector<double> macro_features(MacroEnv& env);

// Versioned observation schemas ("v1", "v2", "v2_priority", "v3", "v3_priority").
// Scales record the divisor applied to raw counts/stocks (1.0 when unscaled or binary/fraction).
bool valid_macro_observation_version(const std::string& version);
std::vector<const char*> macro_observation_names(const std::string& version);
std::vector<double> macro_observation_scales(const std::string& version);
std::vector<double> macro_observation(MacroEnv& env, const std::string& version);

// Walking distance from villagers assigned to a resource to a completed drop-off
// that accepts it. Five values per food, wood, gold, and stone: assigned workers,
// workers with no route, then mean, median, and nearest-rank p90 of the routes
// that exist. Unreachable workers stay out of those three summaries.
const std::vector<const char*>& dropoff_access_feature_names();
std::vector<double> dropoff_access_features(Simulation& sim, int player);

// Same UCT wrapper as aoe2_revised/mcts.py: prior action expanded first, then
// the other legal macro actions, rollout is prior_action. The shuffle is
// PyRandom, the same Fisher-Yates as random.Random.shuffle. Zero simulations
// is the prior checklist at `interval`. `mean` is the backed-up MacroEnv
// return of the chosen child, not macro_score_state. `searched` is false when
// choose returns the prior or the only legal action without simulating.
struct MctsPick {
    int action = -1;
    int visits = 0;
    double mean = 0;
    bool searched = false;
    int prior_action = -1;
};

struct Mcts {
    int n_sims = 4;
    double c = 0.3;
    double lookahead = 240;
    int max_depth = 3;
    // Expand the checklist's action (MacroEnv::prior_index()) first at every
    // node. With few simulations this guarantees the checklist is considered;
    // false leaves it in the shuffled order like any other action.
    bool prior_first = true;
    PyRandom rng;
    explicit Mcts(int sims, uint32_t seed = 0);
    int choose(MacroEnv& env);
    MctsPick choose_pick(MacroEnv& env);
};

// Depth-two deterministic backup: one visit and one return per traversed edge.
int test_mcts_edge_visits();

}  // namespace aoe
