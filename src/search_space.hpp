#pragma once
// Policy search space shared by aoe2sim and the live viewer library (moved out of main.cpp 15 Nov 2026).
// Revision search-space-119-1: SEARCH_SPACE.md, checked by analysis/check_search_space_spec.py.
// Index order follows experiments.SEARCH_SPACE plus two C++-only coordinates (101, 102).
#include "policy.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace aoe {

static constexpr int LEGACY_NCOORD = 119;
static constexpr int NCOORD = 121;  // Appended minimum accessible gold and stone piles at a landing.
static constexpr int PHASE_VALUES = 3 * 31;  // Optional per-age micro settings after the base vector.
static const double BOX_LO[NCOORD] = {
    14, 4, 6, 8, 0, 3, 0.8, 6, 0, 2, 4, 6, 0, 0, 4, 12, 0, 20, 30, 0, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    5, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 2.5, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0,
    0, 0, 0, 0, 0,
    0, 2, 2, 0, 0, 0, 0, 4, 5, 0, 1,
    1, 1,
};
static const double BOX_HI[NCOORD] = {
    34, 14, 18, 40, 4, 12, 4, 16, 8, 12, 24, 30, 10, 16, 30, 40, 24, 50, 70, 8, 10, 16, 8, 8, 3,
    40, 4000, 4000, 4000, 2000, 2000, 2000, 40, 10, 10,
    12, 5, 40, 6, 20, 20, 12, 1, 30, 12, 40, 1, 40, 1, 40, 1, 40, 1, 1, 20, 20, 30, 1, 1,
    16, 16, 12, 24, 30, 20, 24, 12, 20, 24, 12, 20,
    60, 20, 20, 16, 10, 10, 10, 4, 8, 100, 6, 4, 8, 4, 12, 400, 1, 1, 8, 1, 1, 1, 1, 1, 2, 3, 2, 3, 10, 40,
    1, 20,
    1, 3, 1, 1, 1,
    1, 30, 40, 40, 60, 60, 60, 128, 80, 300, 3,
    12, 12,
};
static const int BOX_INT[NCOORD] = {
    1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0,
    0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1,
    1, 1, 1, 1, 1,
    1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0,
    1, 1,
};

inline double clip_coord(int i, double x) {
    return std::min(BOX_HI[i], std::max(BOX_LO[i], x));
}

inline void apply_search_vector(Policy& pol, const double* x) {
    auto ri = [&](int i) { return (int)std::lround(clip_coord(i, x[i])); };
    pol.feudal_villager_count = ri(0);
    pol.lumber_at = ri(1);
    pol.mill_at = ri(2);
    pol.barracks_at = ri(3);
    pol.house_margin = ri(4);
    pol.food_before_wood = ri(5);
    pol.boar_retreat_distance = clip_coord(6, x[6]);
    pol.boar_lure_at = ri(7);
    pol.berry_villagers = ri(8);
    pol.wood_stage[0] = ri(9);
    pol.wood_stage[1] = ri(10);
    pol.wood_stage[2] = ri(11);
    pol.gold_at[1] = ri(12);
    pol.gold_at[2] = ri(13);
    pol.loom_at = ri(14);
    pol.farm_at = ri(15);
    pol.farm_count = ri(16);
    pol.castle_villager_count = ri(17);
    pol.imperial_villager_count = ri(18);
    pol.sheep_at_tc_count = ri(19);
    pol.per_boar = ri(20);
    pol.dba_at = ri(21);
    pol.ferry_wait_villagers = ri(22);
    pol.ferry_passengers = ri(23);
    pol.extra_town_centers = ri(24);
    pol.market_at = ri(25);
    pol.sell_food_above = ri(26);
    pol.sell_wood_above = ri(27);
    pol.sell_stone_above = ri(28);
    pol.buy_food_below = ri(29);
    pol.buy_wood_below = ri(30);
    pol.buy_stone_below = ri(31);
    pol.villagers_kept_at_main = ri(32);
    pol.villagers_to_new_island = ri(33);
    pol.villagers_per_other_island = ri(34);
    pol.builder_busy_weight = clip_coord(35, x[35]);
    pol.builder_carry_weight = clip_coord(36, x[36]);
    pol.boar_lure_max_distance = clip_coord(37, x[37]);
    pol.boar_lure_count = ri(38);
    pol.lure_max_carry = ri(39);
    pol.hunt_max_carry = ri(40);
    pol.boar_extra_hunters = ri(41);
    pol.lure_include_returning = ri(42);
    pol.age_farm_cap = ri(43);
    pol.max_villagers_per_node = ri(44);
    pol.age_wood_min = ri(45);
    pol.age_wood_fraction = clip_coord(46, x[46]);
    pol.age_food_min = ri(47);
    pol.age_food_fraction = clip_coord(48, x[48]);
    pol.age_gold_min = ri(49);
    pol.age_gold_fraction = clip_coord(50, x[50]);
    pol.age_research_wood_min = ri(51);
    pol.age_research_wood_fraction = clip_coord(52, x[52]);
    pol.ferry_take_builders = ri(53);
    pol.rebalance_count = ri(54);
    pol.rebalance_carry_limit = clip_coord(55, x[55]);
    pol.recent_hit_seconds = clip_coord(56, x[56]);
    pol.pull_builders_when_wood_short = ri(57);
    pol.no_tc_wood_fraction = clip_coord(58, x[58]);
    pol.tc_farm_radius = clip_coord(59, x[59]);
    pol.mill_farm_radius = clip_coord(60, x[60]);
    pol.farm_max_distance = clip_coord(61, x[61]);
    pol.wood_camp_distance = clip_coord(62, x[62]);
    pol.wood_camp_min_trees = ri(63);
    pol.wood_vills_per_camp = ri(64);
    pol.gold_camp_distance = clip_coord(65, x[65]);
    pol.gold_camp_min_piles = ri(66);
    pol.gold_vills_per_camp = ri(67);
    pol.stone_camp_distance = clip_coord(68, x[68]);
    pol.stone_camp_min_piles = ri(69);
    pol.stone_vills_per_camp = ri(70);
    // Appended coordinates 71..101.
    auto flag = [&](int i) { return clip_coord(i, x[i]) >= 0.5; };
    static const char* const SCOUT_MODE[] = {"spiral", "sweep", "stay"};
    static const char* const SCOUT_THEN[] = {"push_deer", "herd_sheep", "harass", "idle"};
    static const char* const IDLE_RULE[] = {"balanced", "wood_first", "food_first"};
    static const char* const PRIORITY[] = {"balanced", "food", "wood", "gold"};
    pol.wonder_builders = ri(71);
    pol.wonder_stone_miners = ri(72);
    pol.wonder_gold_miners = ri(73);
    pol.gold_at[3] = ri(74);
    pol.stone_at[1] = ri(75);
    pol.stone_at[2] = ri(76);
    pol.stone_at[3] = ri(77);
    pol.house_lead = ri(78);
    pol.max_camps = ri(79);
    pol.villager_goal_fixed = ri(80);
    pol.per_sheep = ri(81);
    pol.per_deer = ri(82);
    pol.sheep_herd_distance = clip_coord(83, x[83]);
    pol.sheep_min_distance = clip_coord(84, x[84]);
    pol.deer_push_distance = clip_coord(85, x[85]);
    pol.scout_duration = clip_coord(86, x[86]);
    pol.hunt_vs_berry = clip_coord(87, x[87]);
    pol.flee_hp_fraction = clip_coord(88, x[88]);
    pol.sheep_scouting_count = ri(89);
    pol.mill_first = flag(90);
    pol.eco_techs = flag(91);
    pol.fight_back = flag(92);
    pol.flee_if_faster = flag(93);
    pol.deer_push = flag(94);
    pol.scout_mode = SCOUT_MODE[ri(95)];
    pol.scout_then = SCOUT_THEN[ri(96)];
    pol.idle_rule = IDLE_RULE[ri(97)];
    pol.priority = PRIORITY[ri(98)];
    pol.fish_villagers = ri(99);
    pol.dock_at = ri(100);
    pol.sell_food_for_age_gold = ri(101) != 0;
    pol.fishing_ships = ri(102);
    pol.wonder_reserve = ri(103);
    pol.age_bank = ri(104);
    pol.market_gold_floor = ri(105);
    pol.prospect_needed = ri(106);
    pol.farm_when_no_food = ri(107);
    pol.node_choice = ri(108);
    pol.node_pool = ri(109);
    pol.ts_tau = clip_coord(110, x[110]);
    pol.max_drop_distance = clip_coord(111, x[111]);
    pol.fish_radius = clip_coord(112, x[112]);
    pol.max_farms = ri(113);
    pol.max_houses = ri(114);
    pol.landing_samples = ri(115);
    pol.landing_min_trees = ri(116);
    pol.landing_explore_s = clip_coord(117, x[117]);
    pol.landing_backoff = clip_coord(118, x[118]);
    pol.landing_min_gold = ri(119);
    pol.landing_min_stone = ri(120);
}

inline void start_vector(double* x) {
    // boom_30 sheet. feudal_villager_count 0 is clipped up to the box floor 14.
    double raw[NCOORD] = {
        14, 6, 10, 16, 1, 6, 3, 9, 5, 5, 12, 16, 3, 8, 18, 22, 10, 40, 60, 4, 7, 6, 0, 3, 0, 18, 0, 600, 800, 450, 80, 0, 0, 0, 0,
        3, 0.5, 24, 2, 5, 5, 4, 0, 4, 0, 6, 2.0 / 3.0, 4, 0.5, 2, 0.2, 4, 1.0 / 3.0, 1, 3, 2, 3, 1, 0.5,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    25, 8, 8, 8, 0, 0, 0, 1, 4, 0, 5, 3, 3, 1, 5.5, 150, 0.5, 0.5, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0,
    0, 0,
    0, 0, 0, 0, 0,
    0, 6, 8, 0, 0, 0, 0, 64, 25, 0, 2,
    4, 4,
    };
    for (int i = 0; i < NCOORD; ++i) x[i] = clip_coord(i, raw[i]);
}

// Micro coordinates only (villager-, hunt- and scout-level settings), as macroeval --micro uses:
// copies those fields of src into dst (v6: shared by aoe2sim and the live library).
inline void copy_micro(Policy& dst, const Policy& t) {
    dst.boar_retreat_distance = t.boar_retreat_distance;
    dst.boar_lure_at = t.boar_lure_at;
    dst.sheep_at_tc_count = t.sheep_at_tc_count;
    dst.per_boar = t.per_boar;
    dst.builder_busy_weight = t.builder_busy_weight;
    dst.builder_carry_weight = t.builder_carry_weight;
    dst.boar_lure_max_distance = t.boar_lure_max_distance;
    dst.boar_lure_count = t.boar_lure_count;
    dst.lure_max_carry = t.lure_max_carry;
    dst.hunt_max_carry = t.hunt_max_carry;
    dst.boar_extra_hunters = t.boar_extra_hunters;
    dst.lure_include_returning = t.lure_include_returning;
    dst.max_villagers_per_node = t.max_villagers_per_node;
    dst.rebalance_count = t.rebalance_count;
    dst.rebalance_carry_limit = t.rebalance_carry_limit;
    dst.recent_hit_seconds = t.recent_hit_seconds;
    dst.per_sheep = t.per_sheep;
    dst.per_deer = t.per_deer;
    dst.sheep_herd_distance = t.sheep_herd_distance;
    dst.sheep_min_distance = t.sheep_min_distance;
    dst.deer_push_distance = t.deer_push_distance;
    dst.scout_duration = t.scout_duration;
    dst.hunt_vs_berry = t.hunt_vs_berry;
    dst.flee_hp_fraction = t.flee_hp_fraction;
    dst.sheep_scouting_count = t.sheep_scouting_count;
    dst.fight_back = t.fight_back;
    dst.flee_if_faster = t.flee_if_faster;
    dst.deer_push = t.deer_push;
    dst.scout_mode = t.scout_mode;
    dst.scout_then = t.scout_then;
    dst.idle_rule = t.idle_rule;
    // v6 stall fixes travel with the micro settings
    dst.wonder_reserve = t.wonder_reserve;
    dst.age_bank = t.age_bank;
    dst.market_gold_floor = t.market_gold_floor;
    dst.prospect_needed = t.prospect_needed;
    dst.farm_when_no_food = t.farm_when_no_food;
    // v7 gather-node choice and landing settings
    dst.node_choice = t.node_choice;
    dst.node_pool = t.node_pool;
    dst.ts_tau = t.ts_tau;
    dst.max_drop_distance = t.max_drop_distance;
    dst.fish_radius = t.fish_radius;
    dst.landing_samples = t.landing_samples;
    dst.landing_min_trees = t.landing_min_trees;
    dst.landing_min_gold = t.landing_min_gold;
    dst.landing_min_stone = t.landing_min_stone;
    dst.landing_explore_s = t.landing_explore_s;
    dst.landing_backoff = t.landing_backoff;
}

// The optional phase suffix follows the base. Its first two values in a legacy
// row must never be interpreted as the gold and stone thresholds.
inline int base_vector_size(size_t count) {
    if (count == LEGACY_NCOORD || count == LEGACY_NCOORD + PHASE_VALUES) return LEGACY_NCOORD;
    if (count == NCOORD || count == NCOORD + PHASE_VALUES) return NCOORD;
    return 0;
}

inline bool append_vector_line(std::string line, std::vector<double>& values) {
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream in(line);
    while (in >> std::ws && !in.eof()) {
        double value;
        if (!(in >> value) || !std::isfinite(value)) return false;
        values.push_back(value);
    }
    return true;
}

inline bool read_vector_file(const std::string& path, double* x) {
    start_vector(x);
    std::ifstream in(path);
    std::vector<double> values;
    std::string line;
    int first_complete_row = 0;
    while (std::getline(in, line)) {
        if (!append_vector_line(line, values)) return false;
        if (!first_complete_row) first_complete_row = base_vector_size(values.size());
        // Single-vector commands historically accept a multi-row candidate file
        // and use its first policy. evalvecs reads all rows separately.
        if (values.size() > NCOORD + PHASE_VALUES && first_complete_row) {
            values.resize(first_complete_row);
            break;
        }
    }
    if (in.bad() || values.empty()) return false;
    // Older single-vector checkpoints can contain just a prefix of the settings.
    int count = values.size() < LEGACY_NCOORD ? static_cast<int>(values.size()) : base_vector_size(values.size());
    for (int i = 0; i < count; ++i) x[i] = clip_coord(i, values[i]);
    return count > 0;
}

}  // namespace aoe
