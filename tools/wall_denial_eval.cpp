// Issue #21: Validate economic interaction, resource denial, and treaty wall placement
// on commercial Scenario Editor map `arabia#0` (seed 7000, 2-player `wonder_race`),
// comparing closed wall rings against matched 1-tile open-gap controls across:
//   1. Wall around opponent's gold mine deposit (empty carry & partial carry)
//   2. Wall around opponent's villager (empty carry & partial carry)
//   3. Wall around opponent's drop-off Town Center (partial carry & full gather return)

#include "policy.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace aoe;

namespace {

const char* mode_str(VMode m) {
    switch (m) {
        case VMode::Idle: return "idle";
        case VMode::WalkResource: return "walk_resource";
        case VMode::Gather: return "gather";
        case VMode::Return: return "return";
        case VMode::WalkBuild: return "walk_build";
        case VMode::Build: return "build";
        case VMode::Garrison: return "garrison";
        case VMode::Attack: return "attack";
        case VMode::Flee: return "flee";
        case VMode::Boarding: return "boarding";
        case VMode::Aboard: return "aboard";
    }
    return "unknown";
}

struct CaseRow {
    std::string map_key;
    int seed = 7000;
    std::string scenario;
    std::string carry_case;
    std::string condition;
    std::string target_desc;
    int wall_segments = 0;
    double pre_gather_taken = 0.0;
    double wall_start_s = 0.0;
    double wall_done_s = 0.0;
    bool builder_exit_ok = false;
    double opp_carry_before = 0.0;
    double opp_gold_before = 0.0;
    double mine_before = 0.0;
    bool order_accepted = false;
    int path_len = 0;
    std::string mode_after_order;
    double opp_carry_after = 0.0;
    double opp_gold_after = 0.0;
    double mine_after = 0.0;
};

int first_villager_of(const Simulation& sim, int owner) {
    for (int id : sim.villagers.order) {
        const Villager* v = sim.villagers.get(id);
        if (v && v->owner == owner) return id;
    }
    return -1;
}

int nearest_gold_to_p2(const Simulation& sim) {
    const Building* tc2 = sim.world.buildings.get(sim.players.at(2).tc_id);
    Point ref = tc2 ? tc2->center() : Point{45, 27};
    int best_id = -1;
    double best_d = 1e30;
    for (int id : sim.world.resources.order) {
        const ResourceNode* n = sim.world.resources.get(id);
        if (!n || n->kind != "gold" || n->amount <= 0) continue;
        double d = std::hypot(n->position.x - ref.x, n->position.y - ref.y);
        if (d < best_d) {
            best_d = d;
            best_id = id;
        }
    }
    return best_id;
}

std::vector<Point> ring_around_box(int x0, int y0, int w, int h) {
    std::vector<Point> pts;
    for (int x = x0 - 1; x <= x0 + w; ++x) {
        pts.push_back({static_cast<double>(x), static_cast<double>(y0 - 1)});
        pts.push_back({static_cast<double>(x), static_cast<double>(y0 + h)});
    }
    for (int y = y0; y < y0 + h; ++y) {
        pts.push_back({static_cast<double>(x0 - 1), static_cast<double>(y)});
        pts.push_back({static_cast<double>(x0 + w), static_cast<double>(y)});
    }
    return pts;
}

bool build_wall_ring(Simulation& sim, int builder_id, const std::vector<Point>& ring, bool leave_gap,
                     int& built_count, double& t_start, double& t_done) {
    sim.players[1].stock[static_cast<int>(Resource::Stone)] = 1000.0;
    t_start = sim.time;
    built_count = 0;
    const size_t limit = (leave_gap && !ring.empty()) ? (ring.size() - 1) : ring.size();
    if (!ring.empty()) {
        Point p0 = ring.front();
        const int dirs[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        for (auto& d : dirs) {
            Point cand{p0.x + d[0], p0.y + d[1]};
            bool in_ring = false;
            for (const Point& rp : ring)
                if (static_cast<int>(rp.x) == static_cast<int>(cand.x) &&
                    static_cast<int>(rp.y) == static_cast<int>(cand.y)) in_ring = true;
            if (!in_ring && sim.world.walkable(cand)) {
                sim.villagers.get(builder_id)->position = cand;
                break;
            }
        }
    }
    for (size_t i = 0; i < limit; ++i) {
        Point tile = ring[i];
        if (!sim.world.footprint_free(tile, 1, 1, false, false)) continue;
        // Keep builder adjacent on exterior walkable tile if disconnected by order
        Villager* b = sim.villagers.get(builder_id);
        int bid = sim.construct("stone_wall", tile, {builder_id}, 1);
        if (bid < 0) {
            const int dirs[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
            for (auto& d : dirs) {
                Point cand{tile.x + d[0], tile.y + d[1]};
                bool in_ring = false;
                for (const Point& rp : ring)
                    if (static_cast<int>(rp.x) == static_cast<int>(cand.x) &&
                        static_cast<int>(rp.y) == static_cast<int>(cand.y)) in_ring = true;
                if (!in_ring && sim.world.walkable(cand)) {
                    b->position = cand;
                    bid = sim.construct("stone_wall", tile, {builder_id}, 1);
                    if (bid >= 0) break;
                }
            }
        }
        if (bid < 0) return false;
        ++built_count;
        int guard = 0;
        while (!sim.world.buildings.get(bid)->complete() && guard++ < 400) {
            sim.step();
        }
        if (!sim.world.buildings.get(bid)->complete()) return false;
    }
    t_done = sim.time;
    return true;
}

bool builder_can_reach_home(Simulation& sim, int builder_id) {
    const Villager* b = sim.villagers.get(builder_id);
    const Building* tc1 = sim.world.buildings.get(sim.players.at(1).tc_id);
    if (!b || !tc1) return false;
    auto goals = adjacent_tiles(building_tiles(*tc1));
    return !find_path(sim.world, b->position, goals).empty();
}

Simulation make_base_arabia(const std::string& mech) {
    default_civ() = "aztecs";
    Simulation sim(7000, 0.5, 120, 2, "none", -1, true, false, mech, "arabia#0");
    sim.victory_mode = "wonder_race";
    bool kept_p1 = false, kept_p2 = false;
    for (int id : sim.villagers.order) {
        Villager* v = sim.villagers.get(id);
        if (!v) continue;
        if (v->owner == 1) {
            if (!kept_p1) kept_p1 = true;
            else v->position = {70, 95};
        } else if (v->owner == 2) {
            if (!kept_p2) kept_p2 = true;
            else v->position = {44, 32};
        }
    }
    return sim;
}

CaseRow run_mine_case(const std::string& mech, bool leave_gap, double initial_carry) {
    Simulation sim = make_base_arabia(mech);
    int b1 = first_villager_of(sim, 1);
    int v2 = first_villager_of(sim, 2);
    int gold_id = nearest_gold_to_p2(sim);
    ResourceNode* gold = sim.world.resources.get(gold_id);
    std::vector<int> erase_ids;
    for (int id : sim.world.resources.order) {
        if (id == gold_id) continue;
        const ResourceNode* n = sim.world.resources.get(id);
        if (n && std::hypot(n->position.x - gold->position.x, n->position.y - gold->position.y) <= 4.5)
            erase_ids.push_back(id);
    }
    for (int id : erase_ids) sim.world.resources.erase(id);
    sim.world.invalidate();

    const double gold_init = gold->amount;
    sim.villagers.get(v2)->position = {gold->position.x - 1.0, gold->position.y};
    if (!sim.assign_gather(v2, gold_id)) throw std::runtime_error("pre-wall gather rejected");
    for (int i = 0; i < 24; ++i) sim.step();
    const double pre_taken = gold_init - gold->amount;

    Villager* opp = sim.villagers.get(v2);
    opp->mode = VMode::Idle;
    opp->target_id = -1;
    opp->path.clear();
    opp->spot_node = -1;
    opp->position = {46, 26};
    opp->has_carried = initial_carry > 0.0;
    opp->carried_kind = Resource::Gold;
    opp->carried_amount = initial_carry;
    opp->gather_kind = initial_carry > 0.0 ? "gold" : "";

    auto ring = ring_around_box(static_cast<int>(gold->position.x), static_cast<int>(gold->position.y), 1, 1);
    std::rotate(ring.begin(), ring.end() - 1, ring.end());

    CaseRow row;
    row.map_key = "arabia#0";
    row.seed = 7000;
    row.scenario = "1_wall_around_mine";
    row.carry_case = initial_carry > 0.0 ? "partial_carry_4.5" : "empty_carry_0.0";
    row.condition = leave_gap ? "open_gap_control" : "closed_wall";
    std::ostringstream td;
    td << "gold:" << gold_id << "@(" << gold->position.x << "," << gold->position.y << ")";
    row.target_desc = td.str();
    row.pre_gather_taken = pre_taken;

    if (!build_wall_ring(sim, b1, ring, leave_gap, row.wall_segments, row.wall_start_s, row.wall_done_s))
        throw std::runtime_error("failed to build mine wall ring");
    row.builder_exit_ok = builder_can_reach_home(sim, b1);

    row.opp_carry_before = opp->carried_amount;
    row.opp_gold_before = sim.players[2].stock[static_cast<int>(Resource::Gold)];
    row.mine_before = gold->amount;

    row.order_accepted = sim.assign_gather(v2, gold_id);
    row.path_len = static_cast<int>(opp->path.size());
    row.mode_after_order = mode_str(opp->mode);

    for (int i = 0; i < 160; ++i) sim.step();
    row.opp_carry_after = opp->carried_amount;
    row.opp_gold_after = sim.players[2].stock[static_cast<int>(Resource::Gold)];
    row.mine_after = gold->amount;
    return row;
}

CaseRow run_villager_case(const std::string& mech, bool leave_gap, double initial_carry) {
    Simulation sim = make_base_arabia(mech);
    int b1 = first_villager_of(sim, 1);
    int v2 = first_villager_of(sim, 2);
    int gold_id = nearest_gold_to_p2(sim);
    ResourceNode* gold = sim.world.resources.get(gold_id);

    Villager* opp = sim.villagers.get(v2);
    opp->position = {41, 27};
    opp->mode = VMode::Idle;
    opp->path.clear();
    opp->has_carried = initial_carry > 0.0;
    opp->carried_kind = Resource::Gold;
    opp->carried_amount = initial_carry;
    opp->gather_kind = initial_carry > 0.0 ? "gold" : "";

    auto ring = ring_around_box(41, 27, 1, 1);
    CaseRow row;
    row.map_key = "arabia#0";
    row.seed = 7000;
    row.scenario = "2_wall_around_villager";
    row.carry_case = initial_carry > 0.0 ? "partial_carry_5.5" : "empty_carry_0.0";
    row.condition = leave_gap ? "open_gap_control" : "closed_wall";
    row.target_desc = "p2_villager@41,27";

    if (!build_wall_ring(sim, b1, ring, leave_gap, row.wall_segments, row.wall_start_s, row.wall_done_s))
        throw std::runtime_error("failed to build villager wall ring");
    row.builder_exit_ok = builder_can_reach_home(sim, b1);

    row.opp_carry_before = opp->carried_amount;
    row.opp_gold_before = sim.players[2].stock[static_cast<int>(Resource::Gold)];
    row.mine_before = gold->amount;

    if (initial_carry > 0.0) {
        row.order_accepted = sim.assign_gather(v2, -1);
        row.path_len = static_cast<int>(opp->path.size());
        row.mode_after_order = mode_str(opp->mode);
        for (int i = 0; i < 60; ++i) sim.step();
        if (opp->mode == VMode::Idle && !opp->has_carried) {
            sim.assign_gather(v2, gold_id);
            for (int i = 0; i < 140; ++i) sim.step();
        }
    } else {
        row.order_accepted = sim.assign_gather(v2, gold_id);
        row.path_len = static_cast<int>(opp->path.size());
        row.mode_after_order = mode_str(opp->mode);
        for (int i = 0; i < 180; ++i) sim.step();
    }

    row.opp_carry_after = opp->carried_amount;
    row.opp_gold_after = sim.players[2].stock[static_cast<int>(Resource::Gold)];
    row.mine_after = gold->amount;
    return row;
}

CaseRow run_dropoff_case(const std::string& mech, bool leave_gap, bool manual_partial_deposit) {
    Simulation sim = make_base_arabia(mech);
    int b1 = first_villager_of(sim, 1);
    int v2 = first_villager_of(sim, 2);
    int gold_id = nearest_gold_to_p2(sim);
    ResourceNode* gold = sim.world.resources.get(gold_id);
    const Building* tc2 = sim.world.buildings.get(sim.players[2].tc_id);

    for (int id : sim.villagers.order) {
        Villager* v = sim.villagers.get(id);
        if (v && v->owner == 2) v->position = {gold->position.x - 1.0, gold->position.y + 1.0};
    }
    for (int id : sim.units.order) {
        Unit* u = sim.units.get(id);
        if (u && u->owner == 2) u->position = {35.0, 27.0};
    }
    for (int id : sim.world.resources.order) {
        ResourceNode* r = sim.world.resources.get(id);
        if (r && r->kind == "sheep") r->position = {35.0, 28.0};
    }
    sim.world.invalidate();
    Villager* opp = sim.villagers.get(v2);
    opp->mode = VMode::Idle;
    opp->path.clear();

    if (!sim.assign_gather(v2, gold_id)) throw std::runtime_error("dropoff pre-gather rejected");
    const double gold_init = gold->amount;
    int pre_steps = manual_partial_deposit ? 20 : 4;
    for (int i = 0; i < pre_steps; ++i) sim.step();
    const double pre_taken = gold_init - gold->amount;
    opp->mode = VMode::Idle;
    opp->path.clear();

    auto ring = ring_around_box(static_cast<int>(tc2->position.x), static_cast<int>(tc2->position.y),
                                tc2->width, tc2->height);

    CaseRow row;
    row.map_key = "arabia#0";
    row.seed = 7000;
    row.scenario = "3_wall_around_dropoff_tc";
    row.carry_case = manual_partial_deposit ? "partial_carry_return" : "gather_to_full_return";
    row.condition = leave_gap ? "open_gap_control" : "closed_wall";
    std::ostringstream td;
    td << "town_center:" << tc2->id << "@(" << tc2->position.x << "," << tc2->position.y << ")";
    row.target_desc = td.str();
    row.pre_gather_taken = pre_taken;

    if (!build_wall_ring(sim, b1, ring, leave_gap, row.wall_segments, row.wall_start_s, row.wall_done_s))
        throw std::runtime_error("failed to build dropoff TC wall ring");
    row.builder_exit_ok = builder_can_reach_home(sim, b1);

    row.opp_carry_before = opp->carried_amount;
    row.opp_gold_before = sim.players[2].stock[static_cast<int>(Resource::Gold)];
    row.mine_before = gold->amount;

    if (manual_partial_deposit) {
        row.order_accepted = sim.assign_gather(v2, -1);
        row.path_len = static_cast<int>(opp->path.size());
        row.mode_after_order = mode_str(opp->mode);
        for (int i = 0; i < 120; ++i) sim.step();
    } else {
        row.order_accepted = sim.assign_gather(v2, gold_id);
        row.path_len = static_cast<int>(opp->path.size());
        row.mode_after_order = mode_str(opp->mode);
        for (int i = 0; i < 180; ++i) sim.step();
    }

    row.opp_carry_after = opp->carried_amount;
    row.opp_gold_after = sim.players[2].stock[static_cast<int>(Resource::Gold)];
    row.mine_after = gold->amount;
    return row;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mech = AOE2_REVISED_DIR "/data/mechanics.json";
    std::string out_csv;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mechanics" && i + 1 < argc) mech = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_csv = argv[++i];
    }

    std::vector<CaseRow> rows = {
        run_mine_case(mech, false, 0.0),
        run_mine_case(mech, true,  0.0),
        run_mine_case(mech, false, 4.5),
        run_mine_case(mech, true,  4.5),
        run_villager_case(mech, false, 0.0),
        run_villager_case(mech, true,  0.0),
        run_villager_case(mech, false, 5.5),
        run_villager_case(mech, true,  5.5),
        run_dropoff_case(mech, false, true),
        run_dropoff_case(mech, true,  true),
        run_dropoff_case(mech, false, false),
        run_dropoff_case(mech, true,  false),
    };

    auto emit = [&](std::ostream& os) {
        os << "map_key,seed,scenario,carry_case,condition,target_desc,wall_segments,pre_gather_taken,"
              "wall_start_s,wall_done_s,builder_exit_ok,opp_carry_before,opp_gold_before,mine_before,"
              "order_accepted,path_len,mode_after_order,opp_carry_after,opp_gold_after,mine_after\n";
        os << std::fixed << std::setprecision(2);
        for (const auto& r : rows) {
            os << r.map_key << "," << r.seed << "," << r.scenario << "," << r.carry_case << ","
               << r.condition << ",\"" << r.target_desc << "\"," << r.wall_segments << ","
               << r.pre_gather_taken << "," << r.wall_start_s << "," << r.wall_done_s << ","
               << (r.builder_exit_ok ? 1 : 0) << "," << r.opp_carry_before << "," << r.opp_gold_before << ","
               << r.mine_before << "," << (r.order_accepted ? 1 : 0) << "," << r.path_len << ","
               << r.mode_after_order << "," << r.opp_carry_after << "," << r.opp_gold_after << ","
               << r.mine_after << "\n";
        }
    };
    emit(std::cout);
    if (!out_csv.empty()) {
        std::ofstream f(out_csv);
        if (!f) return 1;
        emit(f);
    }

    auto assert_cond = [](bool ok, const char* msg) {
        if (!ok) {
            std::cerr << "ASSERTION FAILED: " << msg << "\n";
            std::exit(1);
        }
    };
    assert_cond(!rows[0].order_accepted && rows[0].mine_after == rows[0].mine_before && rows[0].builder_exit_ok,
                "closed mine (empty carry) must block gathering");
    assert_cond(rows[1].order_accepted && rows[1].mine_after < rows[1].mine_before && rows[1].opp_gold_after > rows[1].opp_gold_before,
                "open mine control (empty carry) must gather and deposit");
    assert_cond(!rows[2].order_accepted && rows[2].mine_after == rows[2].mine_before && rows[2].opp_carry_after == 4.5,
                "closed mine (partial carry) must reject gathering and keep partial load");
    assert_cond(rows[3].order_accepted && rows[3].mine_after < rows[3].mine_before && rows[3].opp_gold_after > rows[3].opp_gold_before,
                "open mine control (partial carry) must top up load and deposit");

    assert_cond(!rows[4].order_accepted && rows[4].mine_after == rows[4].mine_before,
                "closed villager ring (empty carry) must prevent exit to mine");
    assert_cond(rows[5].order_accepted && rows[5].mine_after < rows[5].mine_before,
                "open villager ring (empty carry) must allow exit to mine");
    assert_cond(!rows[6].order_accepted && rows[6].opp_carry_after == 5.5 && rows[6].opp_gold_after == rows[6].opp_gold_before,
                "closed villager ring (partial carry) must block return deposit");
    assert_cond(rows[7].order_accepted && rows[7].opp_gold_after > rows[7].opp_gold_before,
                "open villager ring (partial carry) must deposit and resume work");

    assert_cond(!rows[8].order_accepted && rows[8].opp_carry_after > 0.0 && rows[8].opp_gold_after == rows[8].opp_gold_before,
                "closed drop-off TC (partial carry) must block manual deposit");
    assert_cond(rows[9].order_accepted && rows[9].opp_carry_after == 0.0 && rows[9].opp_gold_after > rows[9].opp_gold_before,
                "open drop-off TC control (partial carry) must deposit partial carry");
    assert_cond(rows[10].order_accepted && rows[10].opp_carry_after > rows[10].opp_carry_before &&
                rows[10].opp_gold_after == rows[10].opp_gold_before,
                "closed drop-off TC (full gather) allows mining outside wall but blocks deposit at walled TC");
    assert_cond(rows[11].order_accepted && rows[11].opp_gold_after > rows[11].opp_gold_before,
                "open drop-off TC control (full gather) deposits full load into stockpile");
    return 0;
}
