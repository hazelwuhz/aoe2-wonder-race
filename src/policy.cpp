#include "paths.hpp"
#include "policy.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <tuple>
#include <unordered_map>

namespace aoe {
namespace {
const std::vector<std::string> MEAT = {"sheep", "boar", "deer"};
bool in_set(const std::string& k, const std::vector<std::string>& ks) {
    for (auto& s : ks)
        if (s == k) return true;
    return false;
}

// Tiles between two inclusive ranges. -1 when the ranges overlap. 0 when they touch.
int axis_sep(int a0, int a1, int b0, int b1) {
    if (a1 < b0) return b0 - a1 - 1;
    if (b1 < a0) return a0 - b1 - 1;
    return -1;
}

// Chebyshev gap between two footprints. -1 when they overlap.
int rect_gap(int ax, int ay, int aw, int ah, int bx, int by, int bw, int bh) {
    int sx = axis_sep(ax, ax + aw - 1, bx, bx + bw - 1);
    int sy = axis_sep(ay, ay + ah - 1, by, by + bh - 1);
    if (sx < 0 && sy < 0) return -1;
    if (sx < 0) return sy;
    if (sy < 0) return sx;
    return sx > sy ? sx : sy;
}


bool market_order(const std::string& action, std::string& side, std::string& resource, int& clicks) {
    if (action.rfind("market_", 0) != 0) return false;
    std::string rest = action.substr(std::string("market_").size());
    clicks = 1;
    if (rest.size() > 4 && rest.compare(rest.size() - 4, 4, "_500") == 0) {
        clicks = 5;
        rest.resize(rest.size() - 4);
    } else if (rest.size() > 5 && rest.compare(rest.size() - 5, 5, "_1000") == 0) {
        clicks = 10;
        rest.resize(rest.size() - 5);
    }
    auto us = rest.find('_');
    if (us == std::string::npos) return false;
    side = rest.substr(0, us);
    resource = rest.substr(us + 1);
    return (side == "buy" || side == "sell") &&
           (resource == "food" || resource == "wood" || resource == "stone");
}
}  // namespace

// v6 spending floors (16 Nov 2026), set by Policy::set_floors before each decision: a spend that
// would take a resource below its floor is skipped. t_market_gold is the gold market buys keep.
thread_local double t_floor[4] = {0, 0, 0, 0};
thread_local double t_market_gold = 0;

static bool above_floor(Simulation& sim, const Json& cost, int player) {
    const Player& p = sim.players[player];
    for (auto& kv : cost.o) {
        int r = static_cast<int>(resource_from(kv.first));
        if (t_floor[r] > 0 && p.stock[r] - kv.second.n < t_floor[r] - 1e-9) return false;
    }
    return true;
}

// v5 (15 Nov 2026): skip orders the game would refuse for reasons the player can see (already
// researched or queued, not enough resources). A refused order changes nothing, so outcomes are
// identical; the command tally just stops counting these as rejected commands.
static bool research_if_ready(Simulation& sim, const std::string& name, int player) {
    Player& p = sim.players[player];
    if (p.techs.count(name)) return false;
    for (auto& it : p.queue)
        if (it.kind == name) return false;
    for (const auto& kv : p.town_queues)
        for (const auto& it : kv.second)
            if (it.kind == name) return false;
    for (auto& it : p.side_queue)
        if (it.kind == name) return false;
    if (sim.mechanics["research"].has(name) && !sim.can_afford(sim.research_cost(name, player), player)) return false;
    bool is_age = name.size() > 4 && name.compare(name.size() - 4, 4, "_age") == 0;
    if (!is_age && sim.mechanics["research"].has(name) && !above_floor(sim, sim.research_cost(name, player), player)) return false;
    return sim.queue_research(name, player);
}

static bool train_villager_if_ready(Simulation& sim, int player) {
    if (!sim.can_afford(sim.mechanics["villager"]["cost"], player)) return false;
    if (!above_floor(sim, sim.mechanics["villager"]["cost"], player)) return false;
    return sim.queue_villager(player);
}

static bool market_if_ready(Simulation& sim, int player, const std::string& resource, const std::string& side, int clicks = 1) {
    auto it = sim.market_price.find(resource);
    if (it != sim.market_price.end() && clicks >= 1) {
        const Json& spec = sim.mechanics["extensions"]["market_trade"];
        const Player& p = sim.players[player];
        double price = spec["buy_multiplier"].n * it->second;
        if (side == "buy" && p.stock[(int)Resource::Gold] + 1e-9 < price) return false;
        if (side == "sell" && p.stock[(int)resource_from(resource)] + 1e-9 < spec["lot"].n) return false;
        double gold_keep = std::max(t_market_gold, t_floor[(int)Resource::Gold]);
        if (side == "buy" && gold_keep > 0 && p.stock[(int)Resource::Gold] - price < gold_keep - 1e-9) return false;
        int r = static_cast<int>(resource_from(resource));
        if (side == "sell" && t_floor[r] > 0 && p.stock[r] - spec["lot"].n < t_floor[r] - 1e-9) return false;
    }
    return sim.market_exchange(player, resource, side, clicks);
}

static std::string next_age_building(Policy& pol, Simulation& sim);
static bool has_water(const Simulation& sim);
static Point nearest_unexplored(Policy& pol, Simulation& sim, Point origin);
static bool delete_to_place(Simulation& sim, int player, const std::string& kind, Point near, int radius, int margin);

Policy Policy::prior_rule() {
    Policy p;
    p.auto_macro = false;
    p.villager_goal_fixed = 70;
    p.go_wonder = true;
    p.villager_cap = 30;
    p.food_before_wood = 6;
    p.berry_villagers = 5;
    p.wood_stage[0] = 5;
    p.wood_stage[1] = 12;
    p.wood_stage[2] = 16;
    p.wood_stage[3] = 18;
    p.gold_at[0] = 0;
    p.gold_at[1] = 3;
    p.gold_at[2] = 8;
    p.gold_at[3] = 8;
    p.loom_at = 18;
    p.castle_villager_count = 40;
    p.imperial_villager_count = 60;
    p.farm_at = 22;
    p.farm_count = 10;
    // Boarding does not wait for a villager count. Three board. A passenger
    // count of 0 would make board_transport impossible, so 3 stays a parameter.
    p.ferry_wait_villagers = 0;
    p.ferry_passengers = 3;
    p.villagers_kept_at_main = 6;
    p.villagers_to_new_island = 4;
    p.villagers_per_other_island = 2;
    return p;
}

Policy Policy::boom_rule() {
    Policy p = prior_rule();
    p.auto_macro = true;
    p.villager_goal_fixed = 0;
    p.go_wonder = true;
    p.market_at = 18;
    p.sell_wood_above = 600;
    p.sell_stone_above = 800;
    p.buy_food_below = 450;
    p.buy_wood_below = 80;
    p.ferry_wait_villagers = 0;
    p.ferry_passengers = 3;
    p.villagers_kept_at_main = 6;
    p.villagers_to_new_island = 4;
    p.villagers_per_other_island = 2;
    return p;
}

std::vector<Villager*> Policy::vils(Simulation& sim) {
    std::vector<Villager*> out;
    for (int id : sim.villagers.order) {
        Villager* v = sim.villagers.get(id);
        if (v && v->owner == player) out.push_back(v);
    }
    return out;
}

int Policy::villager_goal(Simulation& sim) {
    // Housing is the built total, already clamped at mechanics.json population_ceiling (200).
    // boom_30 used to stop at imperial_villager_count 60, and again at max(60, wonder_builders+20).
    // Training now goes up to the housing that exists. Dark still uses the Feudal click count,
    // capped by that housing, so a player does not start at 200 villagers.
    int housed = std::max(0, sim.pop_cap(player));
    if (villager_goal_fixed > 0) return std::min(villager_goal_fixed, housed);
    std::string age = pl(sim).age;
    if (age == "dark" || !auto_macro) return std::min(feudal_trigger(), housed);
    return housed;
}

bool Policy::have(Simulation& sim, const std::string& kind, bool complete) {
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (b && b->kind == kind && b->owner == player && (b->complete() || !complete)) return true;
    }
    return false;
}

int Policy::count_b(Simulation& sim, const std::string& kind, bool complete) {
    int c = 0;
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (b && b->kind == kind && b->owner == player && (b->complete() || !complete)) ++c;
    }
    return c;
}

KnownNode* Policy::nearest_known(Simulation& sim, const std::string& kind, Point p) {
    KnownNode* best = nullptr;
    double bd = 1e18;
    for (int id : pl(sim).known.order) {
        KnownNode* k = pl(sim).known.get(id);
        if (!k || k->kind != kind || !(k->amount > 0)) continue;
        double d = dist(k->position(), p);
        if (d < bd) {
            best = k;
            bd = d;
        }
    }
    return best;
}

double Policy::task_score(const Villager& v, Point site) const {
    double busy = v.mode == VMode::Idle ? 0.0 : builder_busy_weight;
    return dist(v.position, site) + busy + v.carried_amount * builder_carry_weight;
}

int Policy::staff_target(int villagers, int minimum, double fraction) const {
    int scaled = static_cast<int>(std::floor(villagers * fraction + 1e-9));
    return std::max(minimum, scaled);
}

Villager* Policy::pick_builder(Simulation& sim, Point site) {
    // Boarding is the walk to a transport. Aboard is already on it. Either one
    // is taken only when no villager is off that trip.
    Villager* best = nullptr;
    Villager* ship_best = nullptr;
    double bd = 1e18, sd = 1e18;
    bool other = false;
    for (Villager* v : vils(sim)) {
        bool ship = v->mode == VMode::Boarding || v->mode == VMode::Aboard;
        if (!ship) other = true;
        if (v->mode == VMode::Build || v->mode == VMode::WalkBuild || v->mode == VMode::Garrison || v->mode == VMode::Flee ||
            v->mode == VMode::Attack)
            continue;
        if (is_lurer(v->id)) continue;
        if (sim.v12_assist && !sim.reachable(v->position, site)) continue;  // v12: only builders who can walk there
        double d = task_score(*v, site);
        if (ship) {
            if (d < sd) {
                ship_best = v;
                sd = d;
            }
            continue;
        }
        if (d < bd) {
            best = v;
            bd = d;
        }
    }
    if (best) return best;
    if (!other) return ship_best;
    return nullptr;
}

Villager* Policy::pick_garrison(Simulation& sim) {
    // Lowest health fraction among villagers hit inside recent_hit_seconds.
    // If nobody was hit in that window, the lowest health fraction. Already
    // garrisoned villagers are skipped. Ties keep creation order.
    Villager* recent = nullptr;
    Villager* any = nullptr;
    double recent_f = 2, any_f = 2;
    for (Villager* v : vils(sim)) {
        if (v->mode == VMode::Garrison || !(v->max_hp > 0)) continue;
        double frac = v->hp / v->max_hp;
        if (!any || frac < any_f) {
            any = v;
            any_f = frac;
        }
        if (sim.time - v->last_hit_time <= recent_hit_seconds && (!recent || frac < recent_f)) {
            recent = v;
            recent_f = frac;
        }
    }
    return recent ? recent : any;
}

bool Policy::assign_kind(Simulation& sim, Villager& v, const std::vector<std::string>& kinds) {
    // max_villagers_per_node 0 is today's nearest node, including its mechanics slot cap.
    if (max_villagers_per_node <= 0) {
        // v8: look before ordering. With no known, reachable node that has a free slot the order
        // would be refused (none_known / unreachable / slots_full), so it is not sent.
        if (!sim.gather_available(v.id, kinds)) return false;
        return sim.assign_nearest(v.id, kinds);
    }
    std::vector<ResourceNode*> candidates;
    if (sim.fog_enabled) {
        for (int id : pl(sim).known.order) {
            KnownNode* k = pl(sim).known.get(id);
            if (!k || !in_set(k->kind, kinds) || !(k->amount > 0)) continue;
            if (ResourceNode* n = sim.world.resources.get(k->id)) candidates.push_back(n);
        }
    } else {
        for (int id : sim.world.resources.order) {
            ResourceNode* n = sim.world.resources.get(id);
            if (n && in_set(n->kind, kinds) && n->amount > 0) candidates.push_back(n);
        }
    }
    Point pos = v.position;
    std::stable_sort(candidates.begin(), candidates.end(), [&](ResourceNode* a, ResourceNode* b) {
        return dist(pos, a->position) < dist(pos, b->position);
    });
    int tries = 0;
    for (ResourceNode* node : candidates) {
        if (!sim.node_reachable_from(v.position, *node)) continue;
        int slots = sim.node_capacity(*node);
        int used = sim.slots_used(node->id, v.id);
        if (used >= slots || used >= max_villagers_per_node) continue;
        if (sim.v11_guard && !sim.node_reachable_from(v.position, *node)) continue;  // v11: check before ordering
        if (sim.assign_gather(v.id, node->id)) return true;
        if (++tries >= 6) break;
    }
    return false;
}

int Policy::build(Simulation& sim, const std::string& kind, Point near, int margin, int radius) {
    Point site;
    if (!sim.mechanics["buildings"].has(kind)) return -1;
    if (!sim.can_afford(sim.building_cost(kind, player), player)) return -1;
    if (kind != "wonder" && !above_floor(sim, sim.building_cost(kind, player), player)) return -1;  // v6 reserves
    if (kind == "house" && max_houses > 0 && count_b(sim, "house") >= max_houses) return -1;           // v7 caps
    if (kind == "farm" && max_farms > 0 && count_b(sim, "farm") >= max_farms) return -1;
    if (!locate_site(sim, kind, near, radius, margin, site)) {
        // v13 (17 Nov 2026, AOE_V13_WIDEN): look farther out before deleting anything. v12 deleted one of its own buildings
        // (farms first, about 26 a game) whenever the first radius was full, and only then tried wider radii. Drop-off
        // buildings keep their radius (a camp far from its resource is useless); a farm never replaces another farm.
        bool found = false;
        bool dropoff_kind = !sim.mechanics["buildings"][kind]["dropoff"].a.empty();
        if (sim.v13_widen && kind != "farm" && !dropoff_kind) {
            sim.site_tc_regions_only = true;  // farther out, but on the Town Center's own land
            for (int r : {radius * 2, 32})
                if (r > radius && locate_site(sim, kind, near, r, margin, site)) {
                    found = true;
                    break;
                }
            sim.site_tc_regions_only = false;
        }
        if (!found) {
            if (sim.v13_widen && kind == "farm") return -1;
            if (!delete_to_place(sim, player, kind, near, radius, margin)) return -1;
            if (!locate_site(sim, kind, near, radius, margin, site)) return -1;
        }
    }
    Villager* b = pick_builder(sim, site);
    if (!b) return -1;
    return sim.construct(kind, site, {b->id}, player);
}

double Policy::dropoff_distance(Simulation& sim, const std::string& kind, Point p) {
    double best = 1e9;
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (!b || b->owner != player) continue;
        bool ok = false;
        for (auto& x : building_mechanics(sim.mechanics, b->kind)["dropoff"].a)
            if (x.s == kind) ok = true;
        if (ok) best = std::min(best, dist(b->center(), p));
    }
    return best;
}

bool Policy::farm_layout_on() const {
    return tc_farm_radius > 0.0 || mill_farm_radius > 0.0 || farm_max_distance > 0.0;
}

bool Policy::origin_in_farm_zone(Simulation& sim, const std::string& kind, Point origin, int w, int h) const {
    if (kind == "farm" || (tc_farm_radius <= 0.0 && mill_farm_radius <= 0.0)) return false;
    std::vector<Point> pts;
    pts.push_back({origin.x + (w - 1) / 2.0, origin.y + (h - 1) / 2.0});
    int x0 = static_cast<int>(origin.x), y0 = static_cast<int>(origin.y);
    for (int x = x0; x < x0 + w; ++x)
        for (int y = y0; y < y0 + h; ++y) pts.push_back({double(x), double(y)});
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (!b || b->owner != player) continue;
        double limit = b->kind == "town_center" ? tc_farm_radius : b->kind == "mill" ? mill_farm_radius : 0.0;
        if (!(limit > 0.0)) continue;
        for (const Point& p : pts)
            if (dist(p, b->center()) <= limit) return true;
    }
    return false;
}

bool Policy::locate_site(Simulation& sim, const std::string& kind, Point near, int radius, int margin, Point& out) {
    if (kind == "farm" || (tc_farm_radius <= 0.0 && mill_farm_radius <= 0.0))
        return sim.find_build_site(near, kind, radius, player, margin, out);
    const Json& spec = sim.mechanics["buildings"][kind];
    int width = static_cast<int>(spec["footprint"][0].n);
    int height = static_cast<int>(spec["footprint"][1].n);
    Point plain;
    bool plain_ok = sim.find_build_site(near, kind, radius, player, margin, plain);
    if (plain_ok && !origin_in_farm_zone(sim, kind, plain, width, height)) {
        out = plain;
        return true;
    }
    bool on_water = spec.flag("water");
    int rad = radius + static_cast<int>(std::ceil(std::max(tc_farm_radius, mill_farm_radius))) + 4;
    int px = static_cast<int>(py_round_half_even(near.x));
    int pyv = static_cast<int>(py_round_half_even(near.y));
    bool found = false;
    double best_d = 1e18;
    int x_lo = std::max(0, px - rad);
    int x_hi = std::min(sim.world.width - width, px + rad);
    int y_lo = std::max(0, pyv - rad);
    int y_hi = std::min(sim.world.height - height, pyv + rad);
    for (int x = x_lo; x <= x_hi; ++x) {
        for (int y = y_lo; y <= y_hi; ++y) {
            double dx = x + (width - 1) / 2.0 - near.x;
            double dy = y + (height - 1) / 2.0 - near.y;
            double d = dx * dx + dy * dy;
            if (d >= best_d) continue;
            Point cand{double(x), double(y)};
            if (!sim.world.footprint_free(cand, width, height, on_water, kind == "farm")) continue;
            if (margin && !on_water && kind != "farm") {
                bool bad = false;
                for (int xx = x - margin; xx < x + width + margin && !bad; ++xx) {
                    for (int yy = y - margin; yy < y + height + margin; ++yy) {
                        if (xx >= x && xx < x + width && yy >= y && yy < y + height) continue;
                        if (!sim.world.in_bounds_xy(xx, yy)) continue;
                        if (sim.world.blocked_at(xx, yy)) bad = true;
                    }
                }
                if (bad) continue;
            }
            Point accepted;
            if (!sim.find_build_site(cand, kind, 0, player, margin, accepted)) continue;
            if (static_cast<int>(accepted.x) != x || static_cast<int>(accepted.y) != y) continue;
            if (origin_in_farm_zone(sim, kind, cand, width, height)) continue;
            out = cand;
            best_d = d;
            found = true;
        }
    }
    if (found) return true;
    if (plain_ok) {
        out = plain;
        return true;
    }
    return false;
}

int Policy::build_at(Simulation& sim, const std::string& kind, Point origin) {
    if (!sim.mechanics["buildings"].has(kind)) return -1;
    if (!sim.can_afford(sim.building_cost(kind, player), player)) return -1;
    Villager* b = pick_builder(sim, origin);
    if (!b) return -1;
    return sim.construct(kind, origin, {b->id}, player);
}

void Policy::collect_farm_spots(Simulation& sim, std::vector<FarmSpot>& out) {
    out.clear();
    if (!sim.mechanics["buildings"].has("farm")) return;
    int fw = static_cast<int>(sim.mechanics["buildings"]["farm"]["footprint"][0].n);
    int fh = static_cast<int>(sim.mechanics["buildings"]["farm"]["footprint"][1].n);
    struct Anchor {
        int x, y, w, h;
        std::string kind;
        Point center;
    };
    std::vector<Anchor> anchors;
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (!b || b->owner != player) continue;
        if (b->kind != "town_center" && b->kind != "mill" && b->kind != "farm") continue;
        anchors.push_back({static_cast<int>(b->position.x), static_cast<int>(b->position.y), b->width, b->height,
                           b->kind, b->center()});
    }
    int reach = 0;
    if (farm_max_distance > 0.0) reach = static_cast<int>(std::floor(farm_max_distance));
    if (tc_farm_radius > 0.0) reach = std::max(reach, static_cast<int>(std::ceil(tc_farm_radius)));
    if (mill_farm_radius > 0.0) reach = std::max(reach, static_cast<int>(std::ceil(mill_farm_radius)));
    if (reach > 18) reach = 18;
    bool restrict_radius = tc_farm_radius > 0.0 || mill_farm_radius > 0.0;
    std::set<std::pair<int, int>> seen;
    auto near_disc = [&](Point center, double limit, int fx, int fy) {
        if (!(limit > 0.0)) return false;
        Point fc{fx + (fw - 1) / 2.0, fy + (fh - 1) / 2.0};
        if (dist(fc, center) <= limit) return true;
        for (int x = fx; x < fx + fw; ++x)
            for (int y = fy; y < fy + fh; ++y)
                if (dist(Point{double(x), double(y)}, center) <= limit) return true;
        return false;
    };
    for (const Anchor& a : anchors) {
        for (int fx = a.x - fw - reach; fx <= a.x + a.w + reach; ++fx) {
            for (int fy = a.y - fh - reach; fy <= a.y + a.h + reach; ++fy) {
                if (!seen.insert({fx, fy}).second) continue;
                if (fx < 0 || fy < 0 || fx + fw > sim.world.width || fy + fh > sim.world.height) continue;
                bool overlap = false;
                int gap_tc = 1000000, gap_mill = 1000000, touching = 1;
                double walk = 1e18;
                bool inside = !restrict_radius;
                Point fc{fx + (fw - 1) / 2.0, fy + (fh - 1) / 2.0};
                for (const Anchor& b : anchors) {
                    int g = rect_gap(b.x, b.y, b.w, b.h, fx, fy, fw, fh);
                    if (g < 0) {
                        overlap = true;
                        break;
                    }
                    if (g == 0) touching = 0;
                    if (b.kind == "town_center") {
                        if (g < gap_tc) gap_tc = g;
                        double eu = dist(fc, b.center);
                        if (eu < walk) walk = eu;
                        if (near_disc(b.center, tc_farm_radius, fx, fy)) inside = true;
                    } else if (b.kind == "mill") {
                        if (g < gap_mill) gap_mill = g;
                        double eu = dist(fc, b.center);
                        if (eu < walk) walk = eu;
                        if (near_disc(b.center, mill_farm_radius, fx, fy)) inside = true;
                    }
                }
                if (overlap) continue;
                Point origin{double(fx), double(fy)};
                Point accepted;
                if (!sim.find_build_site(origin, "farm", 0, player, 0, accepted)) continue;
                if (static_cast<int>(accepted.x) != fx || static_cast<int>(accepted.y) != fy) continue;
                FarmSpot spot;
                spot.x = fx;
                spot.y = fy;
                spot.touching = touching;
                spot.outside = inside ? 0 : 1;
                spot.gap_tc = gap_tc;
                spot.gap_mill = gap_mill;
                spot.gap = std::min(gap_tc, gap_mill);
                spot.walk = walk;
                out.push_back(spot);
            }
        }
    }
}

bool Policy::dropoff_pending(Simulation& sim) {
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (!b || b->owner != player || b->complete()) continue;
        if (b->kind == "mill" || b->kind == "town_center") return true;
    }
    return false;
}

bool Policy::place_farm_dropoff(Simulation& sim, Point near) {
    std::string age = pl(sim).age;
    if ((age == "castle" || age == "imperial") && extra_town_centers > 0 &&
        count_b(sim, "town_center") < 1 + extra_town_centers) {
        if (build(sim, "town_center", near, 1, 6) >= 0) return true;
    }
    return build(sim, "mill", near, 0, 4) >= 0;
}

bool Policy::place_one_farm(Simulation& sim, Point fallback, int fallback_radius) {
    if (!above_floor(sim, sim.mechanics["buildings"]["farm"]["cost"], player)) return false;  // v6 reserves
    if (max_farms > 0 && count_b(sim, "farm") >= max_farms) return false;                     // v7 cap
    if (!farm_layout_on()) return build(sim, "farm", fallback, 0, fallback_radius) >= 0;
    std::vector<FarmSpot> spots;
    collect_farm_spots(sim, spots);
    auto too_far = [&](const FarmSpot& s) {
        return farm_max_distance > 0.0 && static_cast<double>(s.gap_tc) > farm_max_distance &&
               static_cast<double>(s.gap_mill) > farm_max_distance;
    };
    auto sort_spots = [&]() {
        std::sort(spots.begin(), spots.end(), [](const FarmSpot& a, const FarmSpot& b) {
            if (a.touching != b.touching) return a.touching < b.touching;
            if (a.outside != b.outside) return a.outside < b.outside;
            if (a.gap != b.gap) return a.gap < b.gap;
            if (a.walk != b.walk) return a.walk < b.walk;
            if (a.y != b.y) return a.y < b.y;
            return a.x < b.x;
        });
    };
    auto outer_edge = [&]() {
        Point tc = sim.tc_center(player);
        Building* outer = nullptr;
        double best = -1;
        for (int id : sim.world.buildings.order) {
            Building* b = sim.world.buildings.get(id);
            if (!b || b->owner != player || b->kind != "farm") continue;
            double d = dist(b->center(), tc);
            if (!outer || d > best) {
                outer = b;
                best = d;
            }
        }
        return outer ? outer->center() : tc;
    };
    bool made = false;
    if (spots.empty()) {
        if (count_b(sim, "farm") > 0 && farm_max_distance > 0.0 && !dropoff_pending(sim) &&
            place_farm_dropoff(sim, outer_edge())) {
            made = true;
            collect_farm_spots(sim, spots);
            if (spots.empty()) return true;
        }
        if (spots.empty()) return build(sim, "farm", fallback, 0, fallback_radius) >= 0;
    }
    sort_spots();
    FarmSpot best = spots.front();
    if (too_far(best)) {
        if (made) return true;
        if (dropoff_pending(sim)) return false;
        int fw = static_cast<int>(sim.mechanics["buildings"]["farm"]["footprint"][0].n);
        int fh = static_cast<int>(sim.mechanics["buildings"]["farm"]["footprint"][1].n);
        Point edge{best.x + (fw - 1) / 2.0, best.y + (fh - 1) / 2.0};
        if (!place_farm_dropoff(sim, edge)) return build_at(sim, "farm", Point{double(best.x), double(best.y)}) >= 0;
        collect_farm_spots(sim, spots);
        if (spots.empty()) return true;
        sort_spots();
        best = spots.front();
        if (too_far(best)) return true;
    }
    return build_at(sim, "farm", Point{double(best.x), double(best.y)}) >= 0;
}

void Policy::camp_params(const std::string& kind, double& distance, int& minimum, int& per_camp) const {
    if (kind == "wood") {
        distance = wood_camp_distance;
        minimum = wood_camp_min_trees;
        per_camp = wood_vills_per_camp;
    } else if (kind == "gold") {
        distance = gold_camp_distance;
        minimum = gold_camp_min_piles;
        per_camp = gold_vills_per_camp;
    } else {
        distance = stone_camp_distance;
        minimum = stone_camp_min_piles;
        per_camp = stone_vills_per_camp;
    }
}

int Policy::nearest_dropoff_id(Simulation& sim, const std::string& kind, Point p) {
    int best = -1;
    double best_d = 0;
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (!b || b->owner != player) continue;
        bool ok = false;
        for (auto& x : building_mechanics(sim.mechanics, b->kind)["dropoff"].a)
            if (x.s == kind) ok = true;
        if (!ok) continue;
        double d = dist(b->center(), p);
        if (best < 0 || d < best_d || (d == best_d && b->id < best)) {
            best = b->id;
            best_d = d;
        }
    }
    return best;
}

bool Policy::camp_site(Simulation& sim, const std::string& kind, bool extend_precheck, Point& out) {
    double distance = 0;
    int minimum = 0, per_camp = 0;
    camp_params(kind, distance, minimum, per_camp);
    Point tc = sim.tc_center(player);
    auto legacy = [&](bool precheck) -> bool {
        if (precheck) {
            KnownNode* scored = nullptr;
            double best_key = 0;
            for (int id : pl(sim).known.order) {
                KnownNode* k = pl(sim).known.get(id);
                if (!k || k->kind != kind || !(k->amount > 0)) continue;
                double key = dropoff_distance(sim, kind, k->position()) + 0.2 * dist(k->position(), tc);
                if (!scored || key < best_key) {
                    scored = k;
                    best_key = key;
                }
            }
            if (!scored) return false;
            if (!(dropoff_distance(sim, kind, scored->position()) > 7.0)) return false;
        }
        KnownNode* far = nullptr;
        double far_d = 0;
        for (int id : pl(sim).known.order) {
            KnownNode* k = pl(sim).known.get(id);
            if (!k || k->kind != kind || !(k->amount > 0)) continue;
            if (!(dropoff_distance(sim, kind, k->position()) > 7.0)) continue;
            double d = dist(k->position(), tc);
            if (!far || d < far_d) {
                far = k;
                far_d = d;
            }
        }
        if (!far) return false;
        out = far->position();
        return true;
    };
    if (!(distance > 0.0) && minimum <= 0 && per_camp <= 0) return legacy(extend_precheck);
    double threshold = distance > 0.0 ? distance : 7.0;
    struct Item {
        KnownNode* k;
        int tx, ty;
    };
    std::vector<Item> items;
    for (int id : pl(sim).known.order) {
        KnownNode* k = pl(sim).known.get(id);
        if (!k || k->kind != kind || !(k->amount > 0)) continue;
        items.push_back({k, tile_coord(k->position().x), tile_coord(k->position().y)});
    }
    if (items.empty()) return false;
    std::vector<char> seen(items.size(), 0);
    struct Cand {
        KnownNode* k;
        double tc_d;
        int drop;
    };
    std::vector<Cand> cands;
    for (size_t i = 0; i < items.size(); ++i) {
        if (seen[i]) continue;
        std::vector<int> stack(1, static_cast<int>(i));
        seen[i] = 1;
        std::vector<int> group;
        while (!stack.empty()) {
            int u = stack.back();
            stack.pop_back();
            group.push_back(u);
            for (size_t v = 0; v < items.size(); ++v) {
                if (seen[v]) continue;
                if (std::max(std::abs(items[v].tx - items[u].tx), std::abs(items[v].ty - items[u].ty)) <= 2) {
                    seen[v] = 1;
                    stack.push_back(static_cast<int>(v));
                }
            }
        }
        if (minimum > 0 && static_cast<int>(group.size()) < minimum) continue;
        KnownNode* rep = nullptr;
        double rep_d = 0;
        for (int idx : group) {
            KnownNode* k = items[idx].k;
            double d = dist(k->position(), tc);
            if (!rep || d < rep_d || (d == rep_d && k->id < rep->id)) {
                rep = k;
                rep_d = d;
            }
        }
        if (!rep || !(dropoff_distance(sim, kind, rep->position()) > threshold)) continue;
        cands.push_back({rep, rep_d, nearest_dropoff_id(sim, kind, rep->position())});
    }
    if (cands.empty()) return false;
    if (per_camp > 0) {
        std::unordered_map<int, int> counts;
        for (Villager* w : vils(sim)) {
            if (w->mode != VMode::Gather && w->mode != VMode::WalkResource && w->mode != VMode::Return) continue;
            ResourceNode* node = nullptr;
            if (w->target_id >= 0) {
                ResourceNode* t = sim.world.resources.get(w->target_id);
                if (t && t->kind == kind) node = t;
            }
            if (!node && w->resume_resource_id >= 0) {
                ResourceNode* r = sim.world.resources.get(w->resume_resource_id);
                if (r && r->kind == kind) node = r;
            }
            if (!node) continue;
            int did = nearest_dropoff_id(sim, kind, node->position);
            if (did >= 0) counts[did] += 1;
        }
        bool any_open = false;
        for (const Cand& c : cands) {
            int n = c.drop >= 0 ? counts[c.drop] : 0;
            if (c.drop < 0 || n <= per_camp) any_open = true;
        }
        if (any_open) {
            std::vector<Cand> keep;
            for (const Cand& c : cands) {
                int n = c.drop >= 0 ? counts[c.drop] : 0;
                if (c.drop < 0 || n <= per_camp) keep.push_back(c);
            }
            cands.swap(keep);
        }
    }
    Cand* best = nullptr;
    for (Cand& c : cands) {
        if (!best || c.tc_d < best->tc_d || (c.tc_d == best->tc_d && c.k->id < best->k->id)) best = &c;
    }
    if (!best) return false;
    out = best->k->position();
    return true;
}

bool Policy::assign_resource(Simulation& sim, Villager& v, const std::string& kind) {
    double distance = 0;
    int minimum = 0, per_camp = 0;
    camp_params(kind, distance, minimum, per_camp);
    if (per_camp <= 0) return assign_kind(sim, v, {kind});
    std::vector<ResourceNode*> candidates;
    if (sim.fog_enabled) {
        for (int id : pl(sim).known.order) {
            KnownNode* k = pl(sim).known.get(id);
            if (!k || k->kind != kind || !(k->amount > 0)) continue;
            if (ResourceNode* n = sim.world.resources.get(k->id)) candidates.push_back(n);
        }
    } else {
        for (int id : sim.world.resources.order) {
            ResourceNode* n = sim.world.resources.get(id);
            if (n && n->kind == kind && n->amount > 0) candidates.push_back(n);
        }
    }
    Point pos = v.position;
    std::stable_sort(candidates.begin(), candidates.end(), [&](ResourceNode* a, ResourceNode* b) {
        return dist(pos, a->position) < dist(pos, b->position);
    });
    std::unordered_map<int, int> counts;
    for (Villager* w : vils(sim)) {
        if (w->mode != VMode::Gather && w->mode != VMode::WalkResource && w->mode != VMode::Return) continue;
        ResourceNode* node = nullptr;
        if (w->target_id >= 0) {
            ResourceNode* t = sim.world.resources.get(w->target_id);
            if (t && t->kind == kind) node = t;
        }
        if (!node && w->resume_resource_id >= 0) {
            ResourceNode* r = sim.world.resources.get(w->resume_resource_id);
            if (r && r->kind == kind) node = r;
        }
        if (!node) continue;
        int did = nearest_dropoff_id(sim, kind, node->position);
        if (did >= 0) counts[did] += 1;
    }
    std::vector<ResourceNode*> open;
    for (ResourceNode* node : candidates) {
        int did = nearest_dropoff_id(sim, kind, node->position);
        int n = did >= 0 ? counts[did] : 0;
        if (did < 0 || n <= per_camp) open.push_back(node);
    }
    const std::vector<ResourceNode*>& use = open.empty() ? candidates : open;
    int tries = 0;
    for (ResourceNode* node : use) {
        if (!sim.node_reachable_from(v.position, *node)) continue;
        int slots = sim.node_capacity(*node);
        int used = sim.slots_used(node->id, v.id);
        if (used >= slots) continue;
        if (max_villagers_per_node > 0 && used >= max_villagers_per_node) continue;
        if (sim.v11_guard && !sim.node_reachable_from(v.position, *node)) continue;  // v11
        if (sim.assign_gather(v.id, node->id)) return true;
        if (++tries >= 6) break;
    }
    return false;
}

Unit* Policy::scout_unit(Simulation& sim) {
    for (int id : sim.units.order) {
        Unit* u = sim.units.get(id);
        if (u && u->kind == "scout" && u->owner == player) return u;
    }
    return nullptr;
}

std::vector<Point> Policy::waypoints(Simulation& sim) {
    Point tc = sim.tc_center(player);
    int w = sim.world.width, h = sim.world.height;
    std::vector<Point> pts;
    if (scout_mode == "spiral") {
        double r = 9;
        while (r < std::max(w, h)) {
            int n = std::max(8, static_cast<int>((2 * py_pi() * r) / 10.0));
            for (int i = 0; i < n; ++i) {
                double a = 2 * py_pi() * i / n + 0.3 * r;
                Point p{tc.x + std::cos(a) * r, tc.y + std::sin(a) * r};
                if (p.x >= 0 && p.x <= w - 1 && p.y >= 0 && p.y <= h - 1) pts.push_back(p);
            }
            r += 9;
        }
    } else if (scout_mode == "sweep") {
        // Lawn mower from policies.py. Rows every 8 tiles, nearest the Town Center first.
        // Columns every 12 tiles, reversing each row. Map size and the Town Center only.
        std::vector<int> rows;
        for (int y = 4; y < h - 3; y += 8) rows.push_back(y);
        std::stable_sort(rows.begin(), rows.end(), [&](int a, int b) {
            return std::abs(a - tc.y) < std::abs(b - tc.y);
        });
        for (size_t k = 0; k < rows.size(); ++k) {
            std::vector<int> xs;
            for (int x = 2; x < w - 2; x += 12) xs.push_back(x);
            if (k % 2) std::reverse(xs.begin(), xs.end());
            for (int x : xs) pts.push_back({static_cast<double>(x), static_cast<double>(rows[k])});
        }
    }
    return pts;
}

void Policy::init(Simulation& sim) {
    initialized = true;
    scout_started = sim.time;
    Point tc = sim.tc_center(player);
    std::vector<KnownNode*> sheep;
    for (int id : pl(sim).known.order) {
        KnownNode* k = pl(sim).known.get(id);
        if (k && k->kind == "sheep" && (k->owner == 0 || k->owner == player)) sheep.push_back(k);
    }
    std::stable_sort(sheep.begin(), sheep.end(), [&](KnownNode* a, KnownNode* b) {
        return dist(a->position(), tc) < dist(b->position(), tc);
    });
    std::vector<int> ids;
    for (Villager* v : vils(sim)) ids.push_back(v->id);
    std::sort(ids.begin(), ids.end());
    for (size_t i = 0; i < ids.size(); ++i)
        if (!sheep.empty()) {
            KnownNode* sh = sheep[i % sheep.size()];
            Villager* vv = sim.villagers.get(ids[i]);
            ResourceNode* real = sim.world.resources.get(sh->id);
            if (sim.v11_guard && vv && real && !sim.node_reachable_from(vv->position, *real)) continue;  // v11
            sim.assign_gather(ids[i], sh->id);
        }
    train_villager_if_ready(sim,player);
    if (Unit* u = scout_unit(sim)) {
        if ((scout_mode == "spiral" || scout_mode == "sweep") && scout_duration > 0) {
            sim.scout_explore(u->id, waypoints(sim));
            scout_phase = "explore";
        } else {
            scout_phase = "second";
        }
    }
}

void Policy::send_hunters(Simulation& sim, ResourceNode& boar) {
    int want = std::max(0, per_boar - 1);
    int sent = 0;
    std::vector<Villager*> meat;
    for (Villager* v : vils(sim)) {
        bool returning = lure_include_returning && v->mode == VMode::Return;
        if ((v->mode == VMode::Gather || v->mode == VMode::WalkResource || returning) && !is_lurer(v->id))
            meat.push_back(v);
    }
    Point tc = sim.tc_center(player);
    std::stable_sort(meat.begin(), meat.end(), [&](Villager* a, Villager* b) {
        return dist(a->position, tc) < dist(b->position, tc);
    });
    for (Villager* v : meat) {
        if (sent >= std::min(want, std::max(0, boar_extra_hunters))) break;
        ResourceNode* node = v->target_id >= 0 ? sim.world.resources.get(v->target_id) : nullptr;
        // Farms count: a full farm is the case that should give up a villager to the boar.
        if (node && (in_set(node->kind, MEAT) || node->kind == "farm")) {
            if (sim.v11_guard && !sim.node_reachable_from(v->position, boar)) continue;  // v11
            if (sim.assign_gather(v->id, boar.id)) ++sent;
        }
    }
}

Point Policy::outside_tc(Simulation& sim, ResourceNode& boar) {
    Point tc = sim.tc_center(player);
    Point away{boar.position.x - tc.x, boar.position.y - tc.y};
    double norm = std::max(py_hypot(away.x, away.y), 1e-6);
    double r = sim.mechanics["tc"]["range"].n + 2.0 + 1.5;
    Point p{tc.x + away.x / norm * r, tc.y + away.y / norm * r};
    return tile_of(sim.world.clamp(p));
}

void Policy::lure_step(Simulation& sim) {
    // The usual lure waits for boar_lure_at villagers. Castle food with every farm
    // slot taken does not: a boar (or the nearest deer) is hunted at that point.
    // Fog uses the same known-node list as villager gathering. An unseen boar or
    // deer is not a destination, even when it is the nearest one.
    auto revealed = [&](const ResourceNode& node) {
        if (!sim.fog_enabled || pl(sim).fog.explored.empty()) return true;
        const KnownNode* known = pl(sim).known.get(node.id);
        if (!known || known->kind != node.kind || !(known->amount > 0)) return false;
        if (node.kind == "boar" && !known->alive) return false;
        return true;
    };
    if (lure_on) {
        ResourceNode* current = sim.world.resources.get(lure_boar);
        if (current && current->alive && !revealed(*current)) {
            if (Villager* lurer = sim.villagers.get(lure_lurer)) {
                if (lurer->target_id == current->id) {
                    lurer->mode = VMode::Idle;
                    lurer->target_id = -1;
                    lurer->resume_resource_id = -1;
                    lurer->path.clear();
                    lurer->has_retreat = false;
                }
            }
            lure_on = false;
        }
    }
    bool hunt = age_food_needs_hunt(sim);
    if (!hunt && (boar_lure_count <= 0 || lures_done >= boar_lure_count)) return;
    Point tc = sim.tc_center(player);
    if (!lure_on) {
        if (!hunt && ((int)vils(sim).size() < boar_lure_at || sim.tick % 4 != 0)) return;
        if (hunt && sim.tick % 4 != 0) return;
        std::vector<KnownNode*> boars;
        for (int id : pl(sim).known.order) {
            KnownNode* k = pl(sim).known.get(id);
            if (!k || k->kind != "boar" || !k->alive || !(k->amount > 0)) continue;
            if (dist(k->position(), tc) < boar_lure_max_distance) boars.push_back(k);
        }
        if (boars.empty()) {
            if (!hunt) return;
            ResourceNode* boar = nullptr;
            double boar_d = 1e300;
            for (int id : sim.world.resources.order) {
                ResourceNode* node = sim.world.resources.get(id);
                if (!node || node->kind != "boar" || !node->alive || !(node->amount > 0) || !revealed(*node)) continue;
                double d = dist(node->position, tc);
                if (d < boar_d) {
                    boar_d = d;
                    boar = node;
                }
            }
            if (boar) {
                Villager* lurer = nullptr;
                double ld = 1e300;
                for (Villager* v : vils(sim)) {
                    if (is_lurer(v->id) || v->carried_amount >= hunt_max_carry) continue;
                    bool returning = lure_include_returning && v->mode == VMode::Return;
                    if (v->mode != VMode::Gather && v->mode != VMode::WalkResource && v->mode != VMode::Idle && !returning)
                        continue;
                    double d = dist(v->position, boar->position);
                    if (d < ld) {
                        ld = d;
                        lurer = v;
                    }
                }
                if (lurer && sim.attack(lurer->id, boar->id)) {
                    lure_on = true;
                    lure_boar = boar->id;
                    lure_lurer = lurer->id;
                    lure_t0 = sim.time;
                    lure_phase = "shoot";
                    lure_tries = 1;
                }
                return;
            }
            for (Villager* v : vils(sim)) {
                if (v->target_id < 0) continue;
                if (v->mode != VMode::Gather && v->mode != VMode::WalkResource) continue;
                ResourceNode* node = sim.world.resources.get(v->target_id);
                if (!node || node->kind != "deer" || revealed(*node)) continue;
                v->mode = VMode::Idle;
                v->target_id = -1;
                v->resume_resource_id = -1;
                v->path.clear();
            }
            ResourceNode* deer = nullptr;
            double best = 1e300;
            for (int id : sim.world.resources.order) {
                ResourceNode* node = sim.world.resources.get(id);
                if (!node || node->kind != "deer" || !(node->amount > 0) || !revealed(*node)) continue;
                double d = dist(node->position, tc);
                if (d < best) {
                    best = d;
                    deer = node;
                }
            }
            if (!deer) return;
            Villager* hunter = nullptr;
            double hd = 1e300;
            for (Villager* v : vils(sim)) {
                if (is_lurer(v->id)) continue;
                if (v->mode != VMode::Gather && v->mode != VMode::WalkResource && v->mode != VMode::Idle &&
                    v->mode != VMode::Return)
                    continue;
                double d = dist(v->position, deer->position);
                if (d < hd) {
                    hd = d;
                    hunter = v;
                }
            }
            if (hunter && (!sim.v11_guard || sim.node_reachable_from(hunter->position, *deer))) sim.assign_gather(hunter->id, deer->id);  // v11
            return;
        }
        KnownNode* target = boars[0];
        double bd = dist(target->position(), tc);
        for (auto* k : boars) {
            double d = dist(k->position(), tc);
            if (d < bd) {
                target = k;
                bd = d;
            }
        }
        std::vector<Villager*> cands;
        for (Villager* v : vils(sim)) {
            bool returning = lure_include_returning && v->mode == VMode::Return;
            bool mode_ok = v->mode == VMode::Gather || v->mode == VMode::WalkResource || v->mode == VMode::Idle || returning;
            if (mode_ok && v->carried_amount < lure_max_carry && !is_lurer(v->id))
                cands.push_back(v);
        }
        if (cands.empty()) return;
        Villager* lurer = cands[0];
        double ld = dist(lurer->position, target->position());
        for (auto* v : cands) {
            double d = dist(v->position, target->position());
            if (d < ld) {
                lurer = v;
                ld = d;
            }
        }
        if (sim.attack(lurer->id, target->id)) {
            lure_on = true;
            lure_boar = target->id;
            lure_lurer = lurer->id;
            lure_t0 = sim.time;
            lure_phase = "shoot";
            lure_tries = 1;
        }
        return;
    }
    ResourceNode* boar = sim.world.resources.get(lure_boar);
    Villager* lurer = sim.villagers.get(lure_lurer);
    if (!boar || !lurer) {
        lure_on = false;
        if (!boar || !boar->alive) ++lures_done;
        return;
    }
    if (!boar->alive) {
        if (lurer->mode == VMode::Garrison) sim.ungarrison(lurer->id);
        ++lures_done;
        lure_on = false;
        return;
    }
    double d = dist(boar->position, lurer->position);
    if (lure_phase == "shoot") {
        if (boar->mode == "chase" && boar->target_id == lurer->id && d <= boar_retreat_distance) {
            if (tc_shoot_boar_allowed) sim.retreat(lurer->id, false, {});
            else sim.retreat(lurer->id, true, outside_tc(sim, *boar));
            lure_phase = "run";
            send_hunters(sim, *boar);
        } else if (lurer->mode == VMode::Idle) {
            if ((boar->mode == "idle" || boar->mode == "wander" || boar->mode == "return") && lure_tries < 4) {
                sim.attack(lurer->id, boar->id);
                ++lure_tries;
            } else if (boar->mode == "chase") {
                if (tc_shoot_boar_allowed) sim.retreat(lurer->id, false, {});
                else sim.retreat(lurer->id, true, outside_tc(sim, *boar));
                lure_phase = "run";
            }
        }
    } else if (lure_phase == "run") {
        bool lmode = lurer->mode == VMode::Idle || lurer->mode == VMode::Garrison || lurer->mode == VMode::Flee;
        if ((boar->mode == "return" || boar->mode == "idle" || boar->mode == "wander") && lmode) {
            if (sim.time - lure_t0 > 90 || lure_tries >= 4) {
                if (lurer->mode == VMode::Garrison) sim.ungarrison(lurer->id);
                lure_on = false;
                ++lures_done;
            } else {
                if (lurer->mode == VMode::Garrison) sim.ungarrison(lurer->id);
                sim.attack(lurer->id, boar->id);
                ++lure_tries;
                lure_phase = "shoot";
            }
        } else if (sim.time - lure_t0 > 120) {
            if (lurer->mode == VMode::Garrison) sim.ungarrison(lurer->id);
            lure_on = false;
            ++lures_done;
        }
    }
}

static bool distant_deer(Policy& pol, Simulation& sim) {
    if (pol.scout_then != "push_deer" || !pol.deer_push) return false;
    Point tc = sim.tc_center(pol.player);
    for (int id : sim.players[pol.player].known.order) {
        KnownNode* k = sim.players[pol.player].known.get(id);
        if (k && k->kind == "deer" && k->alive && k->amount > 0 && dist(k->position(), tc) > pol.deer_push_distance) return true;
    }
    return false;
}

static void push_distant_deer(Policy& pol, Simulation& sim, Unit* unit) {
    Point tc = sim.tc_center(pol.player);
    std::vector<KnownNode*> deer;
    for (int id : sim.players[pol.player].known.order) {
        KnownNode* k = sim.players[pol.player].known.get(id);
        if (!k || k->kind != "deer" || !k->alive || !(k->amount > 0)) continue;
        if (dist(k->position(), tc) > pol.deer_push_distance) deer.push_back(k);
    }
    if (deer.empty()) return;
    KnownNode* target = deer[0];
    double bd = dist(target->position(), tc);
    for (auto* k : deer) {
        double d = dist(k->position(), tc);
        if (d < bd) {
            target = k;
            bd = d;
        }
    }
    ResourceNode* node = sim.world.resources.get(target->id);
    if (!node || !node->alive) return;
    Point pos = sim.players[pol.player].fog.is_visible(node->position) ? node->position : target->position();
    Point away{pos.x - tc.x, pos.y - tc.y};
    double norm = std::max(py_hypot(away.x, away.y), 1e-6);
    Point behind{pos.x + away.x / norm * 1.3, pos.y + away.y / norm * 1.3};
    if (dist(unit->position, behind) > 0.3 && sim.tick % 2 == 0 && (!sim.v12_assist || sim.reachable(unit->position, behind)))
        sim.unit_goto(unit->id, behind, "hunt");  // v12: skip a push spot the scout cannot reach
}

static bool imperial_ordered(Simulation& sim, int player) {
    const Player& p = sim.players[player];
    if (p.techs.count("imperial_age")) return true;
    for (auto& item : p.queue)
        if (item.kind == "imperial_age") return true;
    for (auto& item : p.side_queue)
        if (item.kind == "imperial_age") return true;
    return false;
}

static std::vector<uint8_t> deer_buffer(Policy& pol, Simulation& sim) {
    std::vector<uint8_t> tiles(sim.world.width * sim.world.height, 0);
    double trigger = sim.mechanics["animal_ai_assumed"]["deer_flee_trigger"].n;
    int radius = static_cast<int>(trigger + 1.0);
    for (int id : sim.players[pol.player].known.order) {
        KnownNode* node = sim.players[pol.player].known.get(id);
        if (!node || node->kind != "deer" || !node->alive || !(node->amount > 0)) continue;
        double cx = node->x, cy = node->y;
        int x0 = static_cast<int>(std::floor(cx)) - radius;
        int y0 = static_cast<int>(std::floor(cy)) - radius;
        for (int y = y0; y <= y0 + 2 * radius; ++y) {
            for (int x = x0; x <= x0 + 2 * radius; ++x) {
                if (!sim.world.in_bounds_xy(x, y)) continue;
                if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= trigger * trigger) tiles[y * sim.world.width + x] = 1;
            }
        }
    }
    return tiles;
}

static bool order_safe_unexplored(Policy& pol, Simulation& sim, Unit* unit) {
    const FogMap& fog = sim.players[pol.player].fog;
    if (!sim.fog_enabled || fog.explored.empty()) return false;
    std::vector<uint8_t> buffer = deer_buffer(pol, sim);
    if (pol.exploring_scout != unit->id) {
        pol.exploring_scout = unit->id;
        pol.attempted_scout_tiles.clear();
    }
    int selected = -1;
    double best_distance = std::numeric_limits<double>::infinity();
    for (int y = 0; y < fog.height; ++y) {
        for (int x = 0; x < fog.width; ++x) {
            const int tile = y * fog.width + x;
            if (fog.explored[tile] || buffer[tile] || pol.attempted_scout_tiles.count(tile)) continue;
            const double dx = x - unit->position.x;
            const double dy = y - unit->position.y;
            const double distance = dx * dx + dy * dy;
            if (distance < best_distance) {
                best_distance = distance;
                selected = tile;
            }
        }
    }
    if (selected >= 0) {
        pol.attempted_scout_tiles.insert(selected);
        sim.scout_explore(unit->id, {Point{double(selected % fog.width), double(selected / fog.width)}});
        return true;
    }
    if (!sim.legacy_gather_reach) return false;
    KnownNode* nearest = nullptr;
    double bd = 1e300;
    for (int id : sim.players[pol.player].known.order) {
        KnownNode* k = sim.players[pol.player].known.get(id);
        if (!k || k->kind != "deer" || !k->alive || !(k->amount > 0)) continue;
        double d = dist(k->position(), unit->position);
        if (d < bd) {
            bd = d;
            nearest = k;
        }
    }
    if (!nearest) return false;
    Point away{unit->position.x - nearest->x, unit->position.y - nearest->y};
    double norm = std::max(py_hypot(away.x, away.y), 1e-6);
    Point goal{unit->position.x + away.x / norm * 3.5, unit->position.y + away.y / norm * 3.5};
    // v12: the step away from the deer must be walkable and reachable (into water or a forest it was refused, ~1% of orders).
    if (sim.v12_assist && (!sim.world.walkable(sim.world.clamp(goal)) || !sim.reachable(unit->position, sim.world.clamp(goal)))) return false;
    return sim.unit_goto(unit->id, sim.world.clamp(goal), "explore");
}

static Unit* ship_carrying(Simulation& sim, int player, int unit_id) {
    for (int id : sim.units.order) {
        Unit* ship = sim.units.get(id);
        if (!ship || ship->kind != "transport_ship" || ship->owner != player) continue;
        for (int pid : ship->passengers)
            if (pid == unit_id) return ship;
    }
    return nullptr;
}

static bool board_to_explore(Simulation& sim, Unit* unit) {
    if (unit->mode == "boarding") return true;
    Unit* ship = nullptr;
    double best = 1e300;
    int cap = sim.transport_capacity();
    for (int id : sim.units.order) {
        Unit* cand = sim.units.get(id);
        if (!cand || cand->kind != "transport_ship" || cand->owner != unit->owner || cand->hp <= 0) continue;
        if (static_cast<int>(cand->passengers.size()) >= cap) continue;
        double d = dist(cand->position, unit->position);
        if (d < best) {
            best = d;
            ship = cand;
        }
    }
    if (!ship) return false;
    return sim.approach_transport_unit(ship->id, unit->id);
}

static bool explore_chosen(Policy& pol, Simulation& sim, Unit* unit) {
    Unit* carried = ship_carrying(sim, pol.player, unit->id);
    if (unit->mode == "aboard" || carried) {
        pol.attempted_scout_tiles.clear();
        if (!carried || carried->mode == "sail_unload") return carried != nullptr;
        return sim.order_unload(carried->id);
    }
    if (!sim.legacy_gather_reach) {
        if (!sim.fog_enabled) return false;
        if (unit->mode == "boarding") return true;
        if (pol.scout_job == "explore" && unit->mode == "explore" &&
            (!unit->path.empty() || !unit->waypoints.empty())) return true;
        if (order_safe_unexplored(pol, sim, unit)) return true;
        return board_to_explore(sim, unit);
    }
    if (order_safe_unexplored(pol, sim, unit)) return true;
    return board_to_explore(sim, unit);
}

static bool missing_known_resource(const Player& player) {
    bool food = false, wood = false, gold = false, stone = false;
    for (int id : player.known.order) {
        const KnownNode* node = player.known.get(id);
        if (!node || node->amount <= 0) continue;
        const auto& kind = node->kind;
        food |= kind == "berries" || kind == "boar" || kind == "deer" ||
                (kind == "farm" && node->owner == player.id) ||
                kind == "fish" || (kind == "sheep" && (node->owner == 0 || node->owner == player.id));
        wood |= kind == "wood";
        gold |= kind == "gold";
        stone |= kind == "stone";
        if (food && wood && gold && stone) return false;
    }
    return true;
}

void Policy::micro(Simulation& sim) {
    Unit* unit = scout_unit(sim);
    if (scout_job == "push_deer") {
        if (unit) push_distant_deer(*this, sim, unit);
        lure_step(sim);
        return;
    }
    if (scout_job == "explore") {
        if (unit && (unit->mode == "idle" || unit->mode == "aboard")) explore_chosen(*this, sim, unit);
        lure_step(sim);
        return;
    }
    if (unit) {
        bool opening = scout_phase == "explore" && unit->mode != "idle" && sim.time - scout_started < scout_duration;
        if (!opening && scout_phase == "explore") {
            scout_phase = "second";
            sim.unit_goto(unit->id, sim.tc_center(player), "idle");
        }
        if (scout_phase != "explore") {
            bool ordered = imperial_ordered(sim, player);
            if (ordered && scout_phase != "roam") {
                unit->waypoints.clear();
                unit->path.clear();
                unit->target = -1;
                unit->mode = "idle";
            }
            bool pushing = !ordered && distant_deer(*this, sim);
            if (pushing) {
                scout_phase = "second";
                push_distant_deer(*this, sim, unit);
            } else if (unit->mode == "idle" && unit->path.empty() && sim.fog_enabled) {
                // Resume before Imperial when a known checklist item is still missing.
                // Legacy gather reach used to wait for the Imperial click.
                const bool missing = missing_known_resource(pl(sim));
                const bool still_unexplored = pl(sim).fog.explored_fraction() < 1.0;
                if ((ordered || missing) && still_unexplored && order_safe_unexplored(*this, sim, unit))
                    scout_phase = "roam";
            }
        }
    }
    lure_step(sim);
}

void Policy::production(Simulation& sim) {
    Player& p = pl(sim);
    if (!auto_macro && !age_pending.empty()) {
        if (research_if_ready(sim,age_pending, player) || sim.time - age_pending_since > 200.0) age_pending.clear();
        else return;
    }
    int n = static_cast<int>(vils(sim).size());
    int queued = 0;
    for (auto& it : p.queue)
        if (it.kind == "villager") ++queued;
    if (auto_macro && loom_at >= 0 && n >= loom_at && !p.techs.count("loom") && !hold_villagers_for_age(sim)) {
        bool q = false;
        for (auto& it : p.queue)
            if (it.kind == "loom") q = true;
        if (!q) research_if_ready(sim,"loom", player);
    }
    bool click = should_click_age(sim);
    if (click && sim.population(player) >= sim.pop_cap(player)) {
        // Fishing ships and a zero cap keep population >= pop cap, so a queued
        // villager never leaves the front of the Town Center queue. Drop those
        // items and refund the food, or the age sits behind them until 3600.
        double vil_food = sim.mechanics["villager"]["cost"].num("food");
        for (auto it = p.queue.begin(); it != p.queue.end();) {
            if (it->kind == "villager") {
                p.stock[(int)Resource::Food] += vil_food;
                it = p.queue.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (click) {
        const char* name = p.age == "dark" ? "feudal_age" : p.age == "feudal" ? "castle_age" : "imperial_age";
        research_if_ready(sim,name, player);
    }
    // Housing can make the villager quota unreachable. The age still clicks when
    // the buildings are done and the cost is in hand. A villager already in the
    // Town Center queue is allowed to finish, and another is not added behind it,
    // or the age would wait on that queue for the rest of the game.
    int goal = villager_goal(sim);
    int room = sim.pop_cap(player) - sim.population(player) - queued;
    if (!click && !hold_villagers_for_age(sim) && (int)p.queue.size() < 2 && n + queued < goal && room > 0)
        train_villager_if_ready(sim,player);
}

bool Policy::should_click_age(Simulation& sim) {
    Player& p = pl(sim);
    const char* name = nullptr;
    int quota = 0;
    if (p.age == "dark") {
        name = "feudal_age";
        quota = feudal_trigger();
    } else if (p.age == "feudal") {
        name = "castle_age";
        quota = castle_villager_count;
    } else if (p.age == "castle") {
        name = "imperial_age";
        quota = imperial_villager_count;
    } else {
        return false;
    }
    if (p.techs.count(name)) return false;
    for (auto& it : p.queue)
        if (it.kind == name) return false;
    for (auto& it : p.side_queue)
        if (it.kind == name) return false;
    if (!have(sim, "town_center", true)) return false;
    if (!sim.age_requirements_met(name, player)) return false;
    if (!sim.mechanics["research"].has(name)) return false;
    if (!sim.can_afford(sim.research_cost(name, player), player)) return false;
    (void)quota;
    // The click does not wait for feudal/castle/imperial villager targets.
    // A full house count does not block it: the age cost is the only payment.
    return true;
}

void Policy::place_blocking_age_buildings(Simulation& sim) {
    if (!have(sim, "town_center", true)) return;
    Player& p = pl(sim);
    std::string next;
    if (p.age == "dark") next = "feudal_age";
    else if (p.age == "feudal") next = "castle_age";
    else if (p.age == "castle") next = "imperial_age";
    else return;
    if (sim.age_requirements_met(next, player)) return;
    const Json& req = sim.mechanics["age_requirements"][next];
    std::vector<std::string> pool;
    auto take = [&](const char* key) {
        if (!req.has(key)) return;
        for (const Json& item : req[key].a) pool.push_back(item.s);
    };
    take("any_two_of");
    take("or_any_of");
    const char* prefer[] = {"barracks", "mill", "market", "blacksmith", "university", "monastery",
                            "lumber_camp", "mining_camp", "dock", "stable", "archery_range"};
    std::vector<std::string> order;
    for (const char* kind : prefer) {
        for (const std::string& have_kind : pool)
            if (have_kind == kind) order.push_back(kind);
    }
    for (const std::string& kind : pool) {
        bool seen = false;
        for (const std::string& have_kind : order)
            if (have_kind == kind) seen = true;
        if (!seen) order.push_back(kind);
    }
    Point near = sim.tc_center(player);
    for (const std::string& kind : order) {
        if (have(sim, kind)) continue;
        if (!sim.mechanics["buildings"].has(kind)) continue;
        // 18 tiles matches the site probe used on these buildings. Houses stay at 10.
        if (build(sim, kind, near, 0, 18) >= 0) return;
        if (place_over_resources(sim, kind, near, 18)) return;
    }
}

static bool house_site(Simulation& sim, int player) {
    Point site;
    if (sim.find_build_site(sim.tc_center(player), "house", 10, player, 1, site)) return true;
    if (!sim.site_needs_builder_region) return false;
    // v11: sites are now only accepted where a villager can walk. Before, a house "site" across a strait
    // within 10 tiles counted, so this test passed; now it fails on crowded islands and the policy
    // shipped villagers away (Migration, Shipwreck). Look farther, and without the margin, first.
    for (int r : {20, 32})
        if (sim.find_build_site(sim.tc_center(player), "house", r, player, 1, site)) return true;
    for (int r : {10, 20, 32})
        if (sim.find_build_site(sim.tc_center(player), "house", r, player, 0, site)) return true;
    return false;
}

static bool site_open(Simulation& sim, int player, const std::string& kind, Point near, int radius, int margin) {
    Point site;
    return sim.find_build_site(near, kind, radius, player, margin, site);
}

// Delete one finished building, farms first, when that is what opens a tile for `kind`.
// A completed building refunds nothing (mechanics.json build_refund). The building is
// removed only when the real site search then succeeds. This is not limited to houses,
// and it does not wait for the population cap.
static bool delete_to_place(Simulation& sim, int player, const std::string& kind, Point near, int radius, int margin) {
    if (site_open(sim, player, kind, near, radius, margin)) return false;
    std::vector<int> ids;
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (!b || b->owner != player || !b->complete()) continue;
        if (b->kind == "town_center" || b->kind == "wonder") continue;
        // v13 (17 Nov 2026): never delete a drop-off building or the market to make room. On Crater Lake and Mired the Mill
        // was deleted to fit another building, never rebuilt, and 40+ farmers stood idle for the last 10 minutes.
        if (sim.v13_keep_dropoffs && (b->kind == "market" || !building_mechanics(sim.mechanics, b->kind)["dropoff"].a.empty())) continue;
        ids.push_back(id);
    }
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
        bool fa = sim.world.buildings.get(a)->kind == "farm";
        bool fb = sim.world.buildings.get(b)->kind == "farm";
        if (fa != fb) return fa > fb;
        return a < b;
    });
    for (int id : ids) {
        Building saved = *sim.world.buildings.get(id);
        sim.world.buildings.erase(id);
        sim.world.invalidate();
        bool opens = site_open(sim, player, kind, near, radius, margin);
        sim.world.buildings.set(id, saved);
        sim.world.invalidate();
        if (!opens) continue;
        ++sim.probes["delete_for_site:" + saved.kind + "->" + kind];  // v13: deleted kind -> kind placed (diagnostic only)
        return sim.delete_building(id);
    }
    return false;
}

struct WonderClearance {
    Point site;
    std::vector<int> buildings;
    int cost;
    double distance;
};

static std::vector<WonderClearance> wonder_clearances(Simulation& sim, int player, Point center,
                                                     const std::vector<Villager*>& builders) {
    auto& world = sim.world;
    const auto& spec = sim.mechanics["buildings"]["wonder"];
    const int width = static_cast<int>(spec["footprint"][0].n);
    const int height = static_cast<int>(spec["footprint"][1].n);
    std::unordered_set<int> builder_regions;
    for (const auto* builder : builders) {
        int regions[5];
        const int count = sim.regions_at(builder->position, regions);
        builder_regions.insert(regions, regions + count);
    }

    // Track which tiles would become free if an owned farm or house were removed.
    std::vector<int> cover(world.width * world.height, -1);
    for (int id : world.buildings.order) {
        const auto* building = world.buildings.get(id);
        if (!building) continue;
        const bool removable = building->owner == player && (building->kind == "farm" || building->kind == "house");
        for (Point tile : building_tiles(*building)) {
            const int x = static_cast<int>(tile.x);
            const int y = static_cast<int>(tile.y);
            if (world.in_bounds_xy(x, y)) cover[y * world.width + x] = removable ? id : -2;
        }
    }

    const auto& fog = sim.players[player].fog;
    std::vector<WonderClearance> candidates;
    for (int x = 0; x <= world.width - width; ++x) {
        for (int y = 0; y <= world.height - height; ++y) {
            std::vector<int> buildings;
            bool clearable = true;
            for (int xx = x; xx < x + width && clearable; ++xx) {
                for (int yy = y; yy < y + height && clearable; ++yy) {
                    const int tile = yy * world.width + xx;
                    if (!fog.is_explored({double(xx), double(yy)}) ||
                        (!world.unbuildable.empty() && world.unbuildable[tile]) ||
                        (!world.water.empty() && world.water[tile]) || cover[tile] == -2 ||
                        (cover[tile] < 0 && world.blocked[tile])) {
                        clearable = false;
                    } else if (cover[tile] >= 0 && std::find(buildings.begin(), buildings.end(), cover[tile]) == buildings.end()) {
                        buildings.push_back(cover[tile]);
                    }
                }
            }
            if (!clearable || buildings.empty()) continue;

            // Keep sites with a standing position that a builder can reach. The
            // construction preview below checks the exact path around the foundation.
            bool accessible = false;
            for (int xx = x - 1; xx <= x + width && !accessible; ++xx) {
                for (int yy = y - 1; yy <= y + height && !accessible; ++yy) {
                    if ((xx >= x && xx < x + width && yy >= y && yy < y + height) ||
                        !world.in_bounds_xy(xx, yy))
                        continue;
                    accessible = builder_regions.count(world.region[yy * world.width + xx]) != 0;
                }
            }
            if (!accessible) continue;

            int cost = 0;
            for (int id : buildings) cost += world.buildings.get(id)->kind == "house" ? 3 : 1;
            const Point site{double(x), double(y)};
            const Point midpoint{site.x + (width - 1) / 2.0, site.y + (height - 1) / 2.0};
            candidates.push_back({site, std::move(buildings), cost, dist(midpoint, center)});
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        return std::tie(a.cost, a.distance) < std::tie(b.cost, b.distance);
    });
    return candidates;
}

static bool wonder_site(Simulation& sim, int player, Point tc, Point& site) {
    if (sim.find_build_site(tc, "wonder", 18, player, 2, site)) return true;
    if (!sim.v13_wonder_site)
        return delete_to_place(sim, player, "wonder", tc, 18, 2) &&
               sim.find_build_site(tc, "wonder", 18, player, 2, site);
    if (sim.find_build_site(tc, "wonder", 18, player, 1, site)) return true;
    if (sim.find_build_site(tc, "wonder", 18, player, 0, site)) return true;

    const bool explored_only = sim.site_explored_only;
    const bool town_center_regions = sim.site_tc_regions_only;
    sim.site_explored_only = true;
    sim.site_tc_regions_only = true;
    const bool found = sim.find_build_site(tc, "wonder", std::max(sim.world.width, sim.world.height), player, 0, site);
    sim.site_explored_only = explored_only;
    sim.site_tc_regions_only = town_center_regions;
    return found;
}

namespace {
struct Land {
    int w = 0, h = 0;
    std::vector<int> id;
};

Land label_land(const WorldMap& world) {
    Land land;
    land.w = world.width;
    land.h = world.height;
    land.id.assign(land.w * land.h, -1);
    if (land.w <= 0 || (int)world.water.size() != land.w * land.h) return land;
    int next = 0;
    for (int y = 0; y < land.h; ++y) {
        for (int x = 0; x < land.w; ++x) {
            int start = y * land.w + x;
            if (world.water[start] || land.id[start] >= 0) continue;
            std::vector<int> stack{start};
            while (!stack.empty()) {
                int t = stack.back();
                stack.pop_back();
                if (t < 0 || t >= land.w * land.h || land.id[t] >= 0 || world.water[t]) continue;
                land.id[t] = next;
                int tx = t % land.w, ty = t / land.w;
                if (tx + 1 < land.w) stack.push_back(t + 1);
                if (tx > 0) stack.push_back(t - 1);
                if (ty + 1 < land.h) stack.push_back(t + land.w);
                if (ty > 0) stack.push_back(t - land.w);
            }
            ++next;
        }
    }
    return land;
}

// Explored or currently visible. The player's own transport counts as seen
// even when the mainland has not been seen. Unexplored tiles are not land here.
bool tile_known(const Simulation& sim, int player, int x, int y) {
    if (x < 0 || y < 0 || x >= sim.world.width || y >= sim.world.height) return false;
    if (!sim.fog_enabled) return true;
    const FogMap& fog = sim.players[player].fog;
    if (fog.explored.empty()) return true;
    Point p{static_cast<double>(x), static_cast<double>(y)};
    if (fog.is_explored(p) || fog.is_visible(p)) return true;
    for (int id : sim.units.order) {
        const Unit* u = sim.units.get(id);
        if (!u || u->owner != player || u->kind != "transport_ship") continue;
        int sx = static_cast<int>(std::floor(u->position.x));
        int sy = static_cast<int>(std::floor(u->position.y));
        if (sx == x && sy == y) return true;
    }
    return false;
}

Land label_land_seen(Simulation& sim, int player) {
    Land land;
    land.w = sim.world.width;
    land.h = sim.world.height;
    land.id.assign(land.w * land.h, -1);
    if (land.w <= 0 || (int)sim.world.water.size() != land.w * land.h) return land;
    int next = 0;
    for (int y = 0; y < land.h; ++y) {
        for (int x = 0; x < land.w; ++x) {
            int start = y * land.w + x;
            if (sim.world.water[start] || land.id[start] >= 0 || !tile_known(sim, player, x, y)) continue;
            std::vector<int> stack{start};
            while (!stack.empty()) {
                int t = stack.back();
                stack.pop_back();
                if (t < 0 || t >= land.w * land.h || land.id[t] >= 0 || sim.world.water[t]) continue;
                int tx = t % land.w, ty = t / land.w;
                if (!tile_known(sim, player, tx, ty)) continue;
                land.id[t] = next;
                if (tx + 1 < land.w) stack.push_back(t + 1);
                if (tx > 0) stack.push_back(t - 1);
                if (ty + 1 < land.h) stack.push_back(t + land.w);
                if (ty > 0) stack.push_back(t - land.w);
            }
            ++next;
        }
    }
    return land;
}

int comp_at(const Land& land, Point p) {
    // v5: tile centres are at integer coordinates (tile_coord rounds). floor() put a villager
    // standing at x = 43.8 on tile 43, which on Graupel's shore is water, so no site was found.
    int x = tile_coord(p.x);
    int y = tile_coord(p.y);
    if (x < 0 || y < 0 || x >= land.w || y >= land.h) return -1;
    return land.id[y * land.w + x];
}

bool same_square(const Land& land, int x, int y, int comp) {
    for (int dx = 0; dx < 4; ++dx)
        for (int dy = 0; dy < 4; ++dy) {
            int xx = x + dx, yy = y + dy;
            if (xx < 0 || yy < 0 || xx >= land.w || yy >= land.h) return false;
            if (land.id[yy * land.w + xx] != comp) return false;
        }
    return true;
}

bool wood_on_component(Simulation& sim, int player, int comp, const Land& land) {
    if (comp < 0) return false;
    for (int id : sim.world.resources.order) {
        ResourceNode* node = sim.world.resources.get(id);
        if (!node || node->kind != "wood" || !(node->amount > 0)) continue;
        int wx = static_cast<int>(std::floor(node->position.x));
        int wy = static_cast<int>(std::floor(node->position.y));
        if (!tile_known(sim, player, wx, wy)) continue;
        int x = static_cast<int>(std::floor(node->position.x));
        int y = static_cast<int>(std::floor(node->position.y));
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy) {
                int xx = x + dx, yy = y + dy;
                if (xx < 0 || yy < 0 || xx >= land.w || yy >= land.h) continue;
                if (land.id[yy * land.w + xx] == comp && sim.world.walkable(Point{double(xx), double(yy)})) return true;
            }
    }
    return false;
}

bool tile_open(const Simulation& sim, const Land& land, int x, int y) {
    if (x < 0 || y < 0 || x >= land.w || y >= land.h) return false;
    if (land.id[y * land.w + x] < 0) return false;
    if (!sim.world.walkable(Point{double(x), double(y)})) return false;
    int i = y * land.w + x;
    if (!sim.world.unbuildable.empty() && i < static_cast<int>(sim.world.unbuildable.size()) && sim.world.unbuildable[i])
        return false;
    return true;
}

bool square_open(const Simulation& sim, const Land& land, int x, int y, int span, int comp) {
    for (int dy = 0; dy < span; ++dy)
        for (int dx = 0; dx < span; ++dx) {
            int xx = x + dx, yy = y + dy;
            if (!tile_open(sim, land, xx, yy)) return false;
            if (land.id[yy * land.w + xx] != comp) return false;
        }
    return true;
}

int anchor_component(Simulation& sim, int player, const Land& land) {
    if (sim.v11_ferry) {
        // v11: home is the landmass where most of the player's (not aboard) villagers stand; ties and a
        // party with nobody ashore fall back to the Town Center's landmass. v10 used the first villager in
        // creation order, which on Shipwreck stood on a different landmass from everyone else.
        std::map<int, int> count;
        for (int id : sim.villagers.order) {
            Villager* v = sim.villagers.get(id);
            if (!v || v->owner != player || v->mode == VMode::Aboard || v->mode == VMode::Boarding) continue;
            int c = comp_at(land, v->position);
            if (c >= 0) ++count[c];
        }
        int tc_comp = -1;
        for (int id : sim.world.buildings.order) {
            Building* b = sim.world.buildings.get(id);
            if (!b || b->owner != player || b->kind != "town_center") continue;
            for (Point pt : adjacent_tiles(building_tiles(*b))) {
                int c = comp_at(land, pt);
                if (c >= 0 && (tc_comp < 0 || count[c] > count[tc_comp])) tc_comp = c;
            }
        }
        int best = tc_comp, best_n = tc_comp >= 0 ? count[tc_comp] : -1;
        for (auto& kv : count)
            if (kv.second > best_n) {
                best = kv.first;
                best_n = kv.second;
            }
        if (best >= 0) return best;
    }
    Point anchor = sim.tc_center(player);
    for (int id : sim.villagers.order) {
        Villager* v = sim.villagers.get(id);
        if (!v || v->owner != player) continue;
        if (v->mode == VMode::Aboard || v->mode == VMode::Boarding) continue;
        anchor = v->position;
        break;
    }
    return comp_at(land, anchor);
}

// The seen part of this landmass is too small when a larger seen landmass holds
// wood, gold, stone, or an open build square. Unexplored tiles are not read.
// A Town Center on the only land the player has seen does not sail.
bool island_should_sail(Simulation& sim, int player) {
    Land land = label_land_seen(sim, player);
    int mine = anchor_component(sim, player, land);
    if (mine < 0) return false;
    int ncomp = 0;
    for (int id : land.id)
        if (id + 1 > ncomp) ncomp = id + 1;
    if (ncomp <= 1) return false;
    const FogMap& fog = sim.players[player].fog;
    auto seen = [&](int x, int y) {
        if (!sim.fog_enabled || fog.explored.empty()) return true;
        Point p{static_cast<double>(x), static_cast<double>(y)};
        return fog.is_explored(p) || fog.is_visible(p);
    };
    std::vector<int> area(ncomp), wood(ncomp), gold(ncomp), stone(ncomp), open2(ncomp), open4(ncomp);
    for (int i = 0; i < land.w * land.h; ++i)
        if (land.id[i] >= 0 && seen(i % land.w, i / land.w)) ++area[land.id[i]];
    for (int y = 0; y < land.h; ++y) {
        for (int x = 0; x < land.w; ++x) {
            if (!seen(x, y)) continue;
            int c = land.id[y * land.w + x];
            if (c < 0) continue;
            if (!open2[c] && square_open(sim, land, x, y, 2, c)) open2[c] = 1;
            if (!open4[c] && square_open(sim, land, x, y, 4, c)) open4[c] = 1;
        }
    }
    for (int id : sim.players[player].known.order) {
        KnownNode* node = sim.players[player].known.get(id);
        if (!node || !(node->amount > 0)) continue;
        int tx = static_cast<int>(std::floor(node->x));
        int ty = static_cast<int>(std::floor(node->y));
        if (!seen(tx, ty)) continue;
        int c = comp_at(land, node->position());
        if (c < 0) continue;
        if (node->kind == "wood") wood[c] = 1;
        else if (node->kind == "gold") gold[c] = 1;
        else if (node->kind == "stone") stone[c] = 1;
    }
    bool have_tc = false;
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (b && b->owner == player && b->kind == "town_center" && b->complete()) have_tc = true;
    }
    bool larger_useful = false;
    bool useful_other = false;
    for (int c = 0; c < ncomp; ++c) {
        if (c == mine || area[c] == 0) continue;
        bool useful = wood[c] || gold[c] || stone[c] || open2[c];
        if (!useful) continue;
        useful_other = true;
        if (area[c] > area[mine]) larger_useful = true;
    }
    if (!useful_other) return false;
    // v11: a home with a Town Center and known wood, gold and stone plus room to build stays home, even if
    // a larger useful landmass is in sight. v10's docks were mostly unbuildable (sites across water), which
    // hid how often this rule shipped a working base away (Migration).
    if (sim.v11_stay && have_tc && wood[mine] && gold[mine] && stone[mine] && open2[mine]) return false;
    // v16 stay (18 Nov 2026, AOE_V16_STAY): with the need-based market on, missing stone can be bought, so a home with a Town Center,
    // wood, gold and room to build stays. Found on Shipwreck: this test was true on every call in Castle and Imperial, and
    // Policy::buildings returned before houses and the market (population capped at 50, stone never bought).
    if (sim.v16_stay && sim.v16_market && have_tc && wood[mine] && gold[mine] && open2[mine]) return false;
    if (larger_useful) return true;
    if (!open2[mine]) return true;
    if (!have_tc && !open4[mine]) return true;
    return false;
}

// Fog uses the same known-node list as villager gathering. An unseen tree is not a destination.
bool revealed_resource(const Simulation& sim, int player, const ResourceNode& node) {
    if (!sim.fog_enabled || sim.players[player].fog.explored.empty()) return true;
    const KnownNode* known = sim.players[player].known.get(node.id);
    return known && known->kind == node.kind && known->amount > 0;
}

void gather_island_wood(Simulation& sim, int player) {
    Land land = label_land(sim.world);
    int comp = anchor_component(sim, player, land);
    if (comp < 0) return;
    for (int id : sim.villagers.order) {
        Villager* v = sim.villagers.get(id);
        if (!v || v->owner != player) continue;
        if (v->mode == VMode::Build || v->mode == VMode::WalkBuild || v->mode == VMode::Aboard ||
            v->mode == VMode::Boarding || v->mode == VMode::Garrison)
            continue;
        ResourceNode* current = v->target_id >= 0 ? sim.world.resources.get(v->target_id) : nullptr;
        const bool dropping = v->mode == VMode::Return && v->has_carried && v->carried_amount > 1e-9;
        if (current && current->kind == "wood" &&
            (v->mode == VMode::Gather || v->mode == VMode::WalkResource || v->mode == VMode::Return) &&
            comp_at(land, current->position) == comp &&
            (dropping || revealed_resource(sim, player, *current)))
            continue;
        ResourceNode* best = nullptr;
        double bd = 1e300;
        for (int nid : sim.world.resources.order) {
            ResourceNode* node = sim.world.resources.get(nid);
            if (!node || node->kind != "wood" || !(node->amount > 0) || !revealed_resource(sim, player, *node)) continue;
            if (comp_at(land, node->position) != comp) continue;
            double d = dist(v->position, node->position);
            if (d < bd) {
                bd = d;
                best = node;
            }
        }
        if (best && (!sim.v11_guard || sim.node_reachable_from(v->position, *best))) sim.assign_gather(v->id, best->id);  // v11
        else if (current && current->kind == "wood" && !revealed_resource(sim, player, *current) &&
                 (v->mode == VMode::Gather || v->mode == VMode::WalkResource)) {
            v->mode = VMode::Idle;
            v->target_id = -1;
            v->resume_resource_id = -1;
            v->path.clear();
        }
    }
}
}  // namespace

bool Policy::place_over_resources(Simulation& sim, const std::string& kind, Point near, int radius) {
    // First lumber camp and first Town Center only. Margin 0. A footprint that currently
    // holds gold, stone, or wood is chopped or mined clear, then the building is placed.
    // The Town Center is never deleted.
    bool first_drop = kind == "lumber_camp" || kind == "town_center";
    if (first_drop && have(sim, "town_center")) return false;
    if (!first_drop && kind != "market" && kind != "blacksmith" && kind != "university" && kind != "monastery" &&
        kind != "barracks" && kind != "mill")
        return false;
    if (!sim.mechanics["buildings"].has(kind)) return false;
    const Json& spec = sim.mechanics["buildings"][kind];
    if (!sim.can_afford(spec["cost"], player)) return false;
    int fw = static_cast<int>(spec["footprint"][0].n);
    int fh = static_cast<int>(spec["footprint"][1].n);
    Point clear;
    if (sim.find_build_site(near, kind, radius, player, 0, clear)) {
        Villager* builder = pick_builder(sim, clear);
        if (builder && sim.construct(kind, clear, {builder->id}, player) >= 0) return true;
    }
    int ax = static_cast<int>(std::floor(near.x));
    int ay = static_cast<int>(std::floor(near.y));
    int x_lo = std::max(0, ax - radius);
    int y_lo = std::max(0, ay - radius);
    int x_hi = std::min(sim.world.width - fw, ax + radius);
    int y_hi = std::min(sim.world.height - fh, ay + radius);
    int best_n = 1000000;
    double best_d = 1e18;
    int bx = 0, by = 0, sx = 0, sy = 0;
    bool found = false;
    auto building_at = [&](int x, int y) {
        for (int id : sim.world.buildings.order) {
            Building* b = sim.world.buildings.get(id);
            if (b && b->kind != "farm" && b->covers(x, y)) return true;
        }
        return false;
    };
    // v11 (17 Nov 2026): one pass over the resources into a tile grid (counts, and wood counts) instead of a
    // pass over every resource for every candidate site (this routine was 78% of a game's CPU on forest maps).
    // Under fog, a node counts only when the player knows it or the tile has been explored. An unseen
    // node must not move the site. With fog off, every resource on the map still counts.
    const int GW = sim.world.width, GH = sim.world.height;
    std::vector<int> res_n(static_cast<size_t>(GW) * GH, 0), wood_n(static_cast<size_t>(GW) * GH, 0);
    const FogMap* fog = nullptr;
    if (sim.fog_enabled && player >= 0 && player < static_cast<int>(sim.players.size()) &&
        !sim.players[player].fog.explored.empty())
        fog = &sim.players[player].fog;
    // A mill cleared onto a footprint under fog still requires every footprint tile to
    // have been seen. The water test is true ground; do not read it on an unseen tile.
    // An unseen spacing-ring tile is not a block and does not count as a way onto the
    // site. Other buildings still read true water. Fog off is unchanged.
    const bool fog_mill = kind == "mill" && fog != nullptr;
    auto mill_seen = [&](int x, int y) {
        if (!fog_mill) return true;
        Point tile{static_cast<double>(x), static_cast<double>(y)};
        return fog->is_explored(tile) || fog->is_visible(tile);
    };
    auto scored = [&](const ResourceNode& node, int tx, int ty) {
        if (!fog) return true;
        Point tile{static_cast<double>(tx), static_cast<double>(ty)};
        if (fog->is_explored(tile) || fog->is_visible(tile)) return true;
        const KnownNode* known = sim.players[player].known.get(node.id);
        return known && known->amount > 0;
    };
    int counted = 0;
    for (int id : sim.world.resources.order) {
        ResourceNode* node = sim.world.resources.get(id);
        if (!node || !(node->amount > 0)) continue;
        int tx = tile_coord(node->position.x), ty = tile_coord(node->position.y);
        if (tx < 0 || ty < 0 || tx >= GW || ty >= GH) continue;
        if (!scored(*node, tx, ty)) continue;
        ++res_n[ty * GW + tx];
        ++counted;
        if (node->kind == "wood") ++wood_n[ty * GW + tx];
    }
    sim.probes["site_resources_counted"] = counted;
    for (int y = y_lo; y <= y_hi; ++y) {
        for (int x = x_lo; x <= x_hi; ++x) {
            bool bad = false;
            for (int dx = 0; dx < fw && !bad; ++dx)
                for (int dy = 0; dy < fh && !bad; ++dy) {
                    int xx = x + dx, yy = y + dy;
                    if (!sim.world.in_bounds_xy(xx, yy)) bad = true;
                    else if (fog_mill && !mill_seen(xx, yy)) bad = true;
                    else if (sim.world.water[yy * sim.world.width + xx]) bad = true;
                    else if (!sim.world.unbuildable.empty() && sim.world.unbuildable[yy * sim.world.width + xx]) bad = true;
                    else if (building_at(xx, yy)) bad = true;
                }
            if (bad) continue;
            if (kind == "lumber_camp") {
                bool covers_wood = false;
                for (int dx = 0; dx < fw && !covers_wood; ++dx)
                    for (int dy = 0; dy < fh && !covers_wood; ++dy) covers_wood = wood_n[(y + dy) * GW + x + dx] > 0;
                if (covers_wood) continue;
            }
            bool stood = false;
            int stand_x = x, stand_y = y;
            for (int dx = -1; dx <= fw && !stood; ++dx)
                for (int dy = -1; dy <= fh && !stood; ++dy) {
                    bool inside = dx >= 0 && dx < fw && dy >= 0 && dy < fh;
                    if (inside) continue;
                    int xx = x + dx, yy = y + dy;
                    if (!sim.world.in_bounds_xy(xx, yy)) continue;
                    if (fog_mill && !mill_seen(xx, yy)) continue;
                    if (sim.world.water[yy * sim.world.width + xx]) continue;
                    if (building_at(xx, yy)) continue;
                    stand_x = xx;
                    stand_y = yy;
                    stood = true;
                }
            if (!stood) continue;
            int nres = res_n[stand_y * GW + stand_x];
            for (int dx = 0; dx < fw; ++dx)
                for (int dy = 0; dy < fh; ++dy) nres += res_n[(y + dy) * GW + x + dx];
            double d = (x - ax) * (x - ax) + (y - ay) * (y - ay);
            if (!found || nres < best_n || (nres == best_n && d < best_d)) {
                found = true;
                best_n = nres;
                best_d = d;
                bx = x;
                by = y;
                sx = stand_x;
                sy = stand_y;
            }
        }
    }
    if (!found) return false;
    // v11: find the builder before clearing anything (resources were erased even when nobody could build,
    // then again on the next decision).
    if (sim.site_needs_builder_region && !pick_builder(sim, Point{static_cast<double>(sx), static_cast<double>(sy)})) return false;
    std::vector<int> drop;
    for (int id : sim.world.resources.order) {
        ResourceNode* node = sim.world.resources.get(id);
        if (!node || !(node->amount > 0)) continue;
        int tx = tile_coord(node->position.x), ty = tile_coord(node->position.y);
        bool on_fp = tx >= bx && tx < bx + fw && ty >= by && ty < by + fh;
        if (on_fp || (tx == sx && ty == sy)) drop.push_back(id);
    }
    for (int id : drop) sim.world.resources.erase(id);
    if (!drop.empty()) sim.world.invalidate();
    Point origin{static_cast<double>(bx), static_cast<double>(by)};
    Villager* builder = pick_builder(sim, Point{static_cast<double>(sx), static_cast<double>(sy)});
    if (!builder) return false;
    return sim.construct(kind, origin, {builder->id}, player) >= 0;
}

// v5 landing rule (15 Nov 2026), see policy.hpp. Reachable means the same test as
// node_reachable_from: a tile next to the node lies in the landing tile's 4-connected walkable
// region, so water or a forest wall between the landing and a node makes it unreachable.
struct LandRC { int trees = 0, gold = 0, stone = 0, food = 0; };

// Resource nodes reachable on foot from each walkable region (node_reachable_from's rule).
// Under fog, gold, stone, wood, berries, sheep, deer, and boar count only when the player
// knows the node or its tile has been explored. An unseen node must not change which shore
// passes, or the score used when none pass. With fog off, every node still counts.
static std::unordered_map<int, LandRC> reachable_counts(Simulation& sim, int player) {
    WorldMap& w = sim.world;
    if (!w.blocked_valid) w.recompute_blocked();
    if (!w.region_valid) w.recompute_regions();
    const int W = w.width;
    auto reg = [&](int x, int y) { return w.in_bounds_xy(x, y) ? w.region[y * W + x] : -1; };
    const FogMap* fog = nullptr;
    if (sim.fog_enabled && player >= 0 && player < static_cast<int>(sim.players.size()) &&
        !sim.players[player].fog.explored.empty())
        fog = &sim.players[player].fog;
    auto player_sees = [&](const ResourceNode& node) {
        if (!fog) return true;
        if (fog->is_explored(node.position) || fog->is_visible(node.position)) return true;
        const KnownNode* known = sim.players[player].known.get(node.id);
        return known && known->kind == node.kind && known->amount > 0;
    };
    std::unordered_map<int, LandRC> rc;
    for (int id : w.resources.order) {
        ResourceNode* n = w.resources.get(id);
        if (!n || !(n->amount > 0) || !player_sees(*n)) continue;
        const std::string& k = n->kind;
        int kind = k == "wood" ? 0 : k == "gold" ? 1 : k == "stone" ? 2 : (k == "berries" || k == "sheep" || k == "deer" || k == "boar") ? 3 : -1;
        if (kind < 0) continue;
        Point nt = tile_of(n->position);
        int seen[9], ns = 0;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy) {
                int r = reg(static_cast<int>(nt.x) + dx, static_cast<int>(nt.y) + dy);
                if (r < 0) continue;
                bool dup = false;
                for (int i = 0; i < ns; ++i) dup = dup || seen[i] == r;
                if (!dup) seen[ns++] = r;
            }
        for (int i = 0; i < ns; ++i) {
            LandRC& c = rc[seen[i]];
            (kind == 0 ? c.trees : kind == 1 ? c.gold : kind == 2 ? c.stone : c.food) += 1;
        }
    }
    return rc;
}

bool Policy::land_passes(Simulation& sim, Point p) {
    WorldMap& w = sim.world;
    auto rc = reachable_counts(sim, player);
    Point t = tile_of(p);
    int x = static_cast<int>(t.x), y = static_cast<int>(t.y);
    int r = w.in_bounds_xy(x, y) ? w.region[y * w.width + x] : -1;
    if (r < 0) return false;
    LandRC n = rc.count(r) ? rc[r] : LandRC{};
    Point site;
    bool has_site = sim.find_build_site(p, "town_center", 16, player, 0, site, &p) &&
                    w.region[static_cast<int>(site.y) * w.width + static_cast<int>(site.x)] == r;
    return n.trees >= landing_min_trees && n.gold >= landing_min_gold && n.stone >= landing_min_stone && has_site;
}

bool Policy::unload_vetted(Simulation& sim, Unit& ship) {
    // A later trip of the same move (villagers left behind, the scout) goes where the first
    // checked trip went, so the party is not split between two landings.
    if (landing_rule == 1 && first_target_set) {
        if (sim.order_unload_at(ship.id, first_target)) {
            last_landing_vetted = true;
            return true;
        }
        first_target_set = false;
    }
    last_landing_vetted = false;
    if (landing_rule == 0) return sim.order_unload(ship.id);
    Point wt;
    LandingLog lg;
    int res = choose_landing(sim, ship, wt, lg);
    landing_log.push_back(lg);
    if (res < 0) return sim.order_unload(ship.id);
    if (sim.order_unload_at(ship.id, wt)) {
        last_landing_vetted = res > 0;
        if (res > 0) {
            first_target = wt;
            first_target_set = true;
        }
        return true;
    }
    return sim.order_unload(ship.id);
}

// Mid-game ferry (v5): only to a drop-off point that passes the check; otherwise nobody is
// ferried (Crater Lake's ferry used to leave villagers on the 7x7 islet in the lake for good).
bool Policy::ferry_destination_ok(Simulation& sim, Unit& ship) {
    if (landing_rule == 0) return true;
    if (ferry_checked_at >= 0 && sim.time - ferry_checked_at < 120) return ferry_ok_cached;
    Point wt;
    LandingLog lg;
    choose_for_ferry = true;
    ferry_ok_cached = choose_landing(sim, ship, wt, lg) > 0;
    choose_for_ferry = false;
    lg.kind = 1;
    landing_log.push_back(lg);
    ferry_checked_at = sim.time;
    return ferry_ok_cached;
}

bool Policy::ferry_unload(Simulation& sim, Unit& ship) {
    if (landing_rule == 0) return sim.order_unload(ship.id);
    // Every trip goes to the first checked destination (otherwise the island just landed on
    // counts as home for the next trip and the ferry shuttles between two islands).
    if (ferry_target_set) {
        if (sim.order_unload_at(ship.id, ferry_target)) return true;
        ferry_target_set = false;
    }
    Point wt;
    LandingLog lg;
    choose_for_ferry = true;
    int res = choose_landing(sim, ship, wt, lg);
    choose_for_ferry = false;
    lg.t = sim.time;
    lg.kind = 2;
    landing_log.push_back(lg);
    if (res > 0 && sim.order_unload_at(ship.id, wt)) {
        ferry_target = wt;
        ferry_target_set = true;
        return true;
    }
    // Nowhere worth going: bring the passengers back to the base and stop boarding for a while.
    ferry_ok_cached = false;
    ferry_checked_at = sim.time;
    return unload_home(sim, ship);
}

// Unload at the shore of the Town Center's land, nearest to the ship.
bool Policy::unload_home(Simulation& sim, Unit& ship, const Building* foundation) {
    WorldMap& w = sim.world;
    if (!w.blocked_valid) w.recompute_blocked();
    if (!w.region_valid) w.recompute_regions();
    const auto fallback = [&]() { return !foundation && sim.order_unload(ship.id); };
    const Building* tcb = foundation ? foundation : sim.tc(player);
    if (!tcb) return fallback();
    int home = -1;
    for (Point p : adjacent_tiles(building_tiles(*tcb))) {
        int x = static_cast<int>(p.x), y = static_cast<int>(p.y);
        if (w.in_bounds_xy(x, y) && w.region[y * w.width + x] >= 0) {
            home = w.region[y * w.width + x];
            break;
        }
    }
    if (home < 0) return fallback();
    const int W = w.width, H = w.height;
    Point st = tile_of(ship.position);
    int sx = static_cast<int>(st.x), sy = static_cast<int>(st.y);
    std::vector<int> prev(static_cast<size_t>(W) * H, -2), q;
    if (!w.in_bounds_xy(sx, sy)) return fallback();
    prev[sy * W + sx] = -1;
    q.push_back(sy * W + sx);
    const int dx8[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dy8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    for (size_t h = 0; h < q.size(); ++h) {
        int c = q[h], cx = c % W, cy = c / W;
        for (int k = 0; k < 4; ++k) {
            int lx = cx + dx8[k], ly = cy + dy8[k];
            if (w.in_bounds_xy(lx, ly) && w.region[ly * W + lx] == home)
                return sim.order_unload_at(ship.id, Point{static_cast<double>(cx), static_cast<double>(cy)});
        }
        for (int k = 0; k < 8; ++k) {
            int nx = cx + dx8[k], ny = cy + dy8[k];
            if (!w.in_bounds_xy(nx, ny) || prev[ny * W + nx] != -2 || !w.sail_at(nx, ny)) continue;
            if (k >= 4 && (!w.sail_at(cx + dx8[k], cy) || !w.sail_at(cx, cy + dy8[k]))) continue;
            prev[ny * W + nx] = c;
            q.push_back(ny * W + nx);
        }
    }
    return fallback();
}

// Samples landing_samples random drop-off points the ship can sail to and counts the resource
// nodes reachable on foot from each. Returns 1 with the nearest passing point, 0 with the
// best-scoring point when none passes, -1 when there is no candidate at all.
int Policy::choose_landing(Simulation& sim, Unit& ship, Point& water_tile, LandingLog& lg) {
    WorldMap& w = sim.world;
    if (!w.blocked_valid) w.recompute_blocked();
    if (!w.region_valid) w.recompute_regions();
    const int W = w.width, H = w.height;
    auto reg = [&](int x, int y) { return w.in_bounds_xy(x, y) ? w.region[y * W + x] : -1; };
    // Land the party is leaving: where villagers stand, and the land touching the ship.
    std::set<int> home;
    for (Villager* v : vils(sim)) {
        if (v->mode == VMode::Aboard || v->mode == VMode::Boarding) continue;
        Point t = tile_of(v->position);
        int r = reg(static_cast<int>(t.x), static_cast<int>(t.y));
        if (r >= 0) home.insert(r);
    }
    Point st = tile_of(ship.position);
    const int sx = static_cast<int>(st.x), sy = static_cast<int>(st.y);
    for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy) {
            int r = reg(sx + dx, sy + dy);
            if (r >= 0) home.insert(r);
        }
    // Resource nodes reachable from each region.
    using RC = LandRC;
    std::unordered_map<int, RC> rc = reachable_counts(sim, player);
    // Water the ship can reach (8-neighbour, no corner cutting, as the engine's water_path).
    std::vector<char> wet(static_cast<size_t>(W) * H, 0);
    std::vector<int> q;
    if (w.in_bounds_xy(sx, sy)) {
        wet[sy * W + sx] = 1;
        q.push_back(sy * W + sx);
    }
    const int dx8[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dy8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    for (size_t h = 0; h < q.size(); ++h) {
        int c = q[h], cx = c % W, cy = c / W;
        for (int k = 0; k < 8; ++k) {
            int nx = cx + dx8[k], ny = cy + dy8[k];
            if (!w.in_bounds_xy(nx, ny) || wet[ny * W + nx] || !w.sail_at(nx, ny)) continue;
            if (k >= 4 && (!w.sail_at(cx + dx8[k], cy) || !w.sail_at(cx, cy + dy8[k]))) continue;
            wet[ny * W + nx] = 1;
            q.push_back(ny * W + nx);
        }
    }
    // Drop-off candidates: reachable water next to open land that is not the land being left.
    struct Cand { int wx, wy, lx, ly, r; };
    std::vector<Cand> cands;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            if (!wet[y * W + x]) continue;
            const int nb[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            for (auto& d : nb) {
                int lx = x + d[0], ly = y + d[1], r = reg(lx, ly);
                if (r < 0 || home.count(r)) continue;
                cands.push_back({x, y, lx, ly, r});
                break;
            }
        }
    lg.t = sim.time;
    lg.candidates = static_cast<int>(cands.size());
    if (cands.empty()) return -1;
    std::mt19937 rng(static_cast<uint32_t>(sim.seed) * 2654435761u + 7919u * static_cast<uint32_t>(first_tc_landings + 1) +
                     104729u * static_cast<uint32_t>(ferry_landings + 1) + 31u * static_cast<uint32_t>(landing_log.size()) +
                     static_cast<uint32_t>(player));
    int k = std::min<int>(landing_samples, static_cast<int>(cands.size()));
    for (int i = 0; i < k; ++i) {
        int j = i + static_cast<int>(rng() % static_cast<uint32_t>(cands.size() - i));
        std::swap(cands[i], cands[j]);
    }
    int best = -1, best_pass = -1;
    double best_score = -1, best_d = 1e300, pass_d = 1e300;
    bool best_site = false;
    for (int i = 0; i < k; ++i) {
        const Cand& c = cands[i];
        RC n = rc.count(c.r) ? rc[c.r] : RC{};
        Point site;
        Point land_pt{static_cast<double>(c.lx), static_cast<double>(c.ly)};
        bool has_site = sim.find_build_site(land_pt, "town_center", 12, player, 0, site, &land_pt) &&
                        reg(static_cast<int>(site.x), static_cast<int>(site.y)) == c.r;
        double d = dist(ship.position, Point{static_cast<double>(c.wx), static_cast<double>(c.wy)});
        // Settling (first Town Center) needs everything; a ferry trip from an existing base only
        // needs land with a useful amount of some resource (not a bare islet).
        bool pass = choose_for_ferry
                        ? (n.trees >= landing_min_trees || n.gold >= landing_min_gold || n.stone >= landing_min_stone)
                        : (n.trees >= landing_min_trees && n.gold >= landing_min_gold && n.stone >= landing_min_stone && has_site);
        if (pass) {
            ++lg.passed;
            if (d < pass_d) {
                pass_d = d;
                best_pass = i;
            }
        }
        // Fallback ranking when nothing passes: a Town Center site and wood first (a start needs
        // both at once), then gold and stone.
        double score = (has_site ? 4.0 : 0.0) + 4.0 * std::min(1.0, n.trees / double(std::max(1, landing_min_trees))) +
                       std::min(1.0, n.gold / double(std::max(1, landing_min_gold))) + std::min(1.0, n.stone / double(std::max(1, landing_min_stone))) +
                       0.25 * std::min(1.0, n.food / 8.0);
        if (score > best_score + 1e-12 || (std::abs(score - best_score) <= 1e-12 && d < best_d)) {
            best_score = score;
            best_d = d;
            best = i;
            best_site = has_site;
        }
    }
    lg.sampled = k;
    int pick = best_pass >= 0 ? best_pass : best;
    const Cand& c = cands[pick];
    RC n = rc.count(c.r) ? rc[c.r] : RC{};
    lg.trees = n.trees;
    lg.gold = n.gold;
    lg.stone = n.stone;
    lg.food = n.food;
    lg.site = best_pass >= 0 ? true : best_site;
    lg.dist = dist(ship.position, Point{static_cast<double>(c.wx), static_cast<double>(c.wy)});
    water_tile = Point{static_cast<double>(c.wx), static_cast<double>(c.wy)};
    return best_pass >= 0 ? 1 : 0;
}

static int transport_seats_reserved(const Simulation& sim, const Unit& ship) {
    int reserved = ship.passenger_count();
    for (int vid : sim.villagers.order) {
        const Villager* v = sim.villagers.get(vid);
        if (v && v->mode == VMode::Boarding && v->target_id == ship.id) ++reserved;
    }
    for (int uid : sim.units.order) {
        const Unit* u = sim.units.get(uid);
        if (u && u->kind == "scout" && u->mode == "boarding" && u->target == ship.id) ++reserved;
    }
    for (int nid : sim.world.resources.order) {
        const ResourceNode* n = sim.world.resources.get(nid);
        if (n && n->kind == "sheep" && n->alive && n->mode == "boarding" && n->target_id == ship.id) ++reserved;
    }
    return reserved;
}

static bool any_sheep_boarding(const Simulation& sim, int player) {
    for (int nid : sim.world.resources.order) {
        const ResourceNode* n = sim.world.resources.get(nid);
        if (n && n->kind == "sheep" && n->alive && n->owner == player && n->mode == "boarding") return true;
    }
    return false;
}

static bool board_owned_herdables(Simulation& sim, Unit& ship, int player, int cap) {
    int seats_left = cap - transport_seats_reserved(sim, ship);
    if (seats_left <= 0) return false;
    std::vector<ResourceNode*> herd;
    for (int sid : sim.owned_sheep(player)) {
        ResourceNode* s = sim.world.resources.get(sid);
        if (!s || !s->alive || s->mode == "aboard" || s->mode == "boarding") continue;
        herd.push_back(s);
    }
    std::stable_sort(herd.begin(), herd.end(), [&](const ResourceNode* a, const ResourceNode* b) {
        double da = dist(a->position, ship.position), db = dist(b->position, ship.position);
        if (da != db) return da < db;
        return a->id < b->id;
    });
    bool ordered = false;
    for (ResourceNode* sheep : herd) {
        if (seats_left <= 0) break;
        if (sim.approach_transport_sheep(ship.id, sheep->id)) {
            ordered = true;
            --seats_left;
        }
    }
    return ordered;
}

bool Policy::ensure_first_tc(Simulation& sim) {
    // No Town Center means pop cap 0. Pilgrims, Nomad, Graupel, and Water Nomad start that way.
    // The Town Center cost is mechanics.json buildings.town_center. Graupel's ice has no wood,
    // so the starting transport takes the villagers to the mainland. Water Nomad is already on
    // a dry patch whose 4x4 is covered by resources; those are gathered, then the Town Center
    // is placed. A component with no 4x4 uses a dock and a transport the same way.
    // A foundation is not a Town Center yet. Returning here left it without a builder,
    // so the wood was spent and pop_cap stayed 0.
    if (have(sim, "town_center", true)) return false;
    std::vector<Villager*> people = vils(sim);
    const Building* abandoned_site = nullptr;
    // Finish the first foundation before considering another voyage. A
    // landing retry can otherwise board its builder and abandon the site.
    for (int id : sim.world.buildings.order) {
        Building* foundation = sim.world.buildings.get(id);
        if (!foundation || foundation->owner != player ||
            foundation->kind != "town_center" || foundation->complete())
            continue;
        for (Villager* v : people)
            if (v->target_id == id && (v->mode == VMode::Build || v->mode == VMode::WalkBuild))
                return true;
        for (Villager* v : people) {
            if (v->mode == VMode::Aboard || v->mode == VMode::Boarding || v->mode == VMode::Garrison) continue;
            if (sim.can_reach_building(v->position, *foundation) && sim.assign_build(v->id, id))
                return true;
        }
        if (!abandoned_site) abandoned_site = foundation;
    }
    Land land = label_land(sim.world);
    Point anchor = sim.tc_center(player);
    for (Villager* v : people) {
        if (v->mode == VMode::Aboard || v->mode == VMode::Boarding) continue;
        anchor = v->position;
        break;
    }
    int comp = comp_at(land, anchor);
    Point open_site;
    bool site_here = comp >= 0 && sim.find_build_site(anchor, "town_center", 16, player, 0, open_site, &anchor) &&
                     comp_at(land, open_site) == comp;
    const Json& tc_cost = sim.building_cost("town_center", player);
    bool afford = sim.can_afford(tc_cost, player);
    bool known_mine = false;
    for (int id : pl(sim).known.order) {
        KnownNode* k = pl(sim).known.get(id);
        if (k && (k->kind == "gold" || k->kind == "stone") && k->amount > 0) known_mine = true;
    }
    bool owns_ship = false;
    for (int id : sim.units.order) {
        Unit* u = sim.units.get(id);
        if (u && u->owner == player && u->kind == "transport_ship") owns_ship = true;
    }
    // The transport is already theirs. Boarding does not read an unseen mainland
    // and does not wait for ferry_wait_villagers.
    // After the first landing, settle: before 15 Nov 2026 this branch re-boarded everyone
    // whenever no gold/stone was known yet, so Graupel and Shipwreck ferried forever.
    bool anyone_aboard = false;
    for (Villager* v : people)
        if (v->mode == VMode::Aboard || v->mode == VMode::Boarding) anyone_aboard = true;
    // Settle only where the landing can support a start: at least 20 reachable trees and a
    // Town Center site. Otherwise sail on, up to 4 landings (then settle anyway).
    // v5: the drop-off point was checked before sailing (unload_vetted), so the party settles
    // where it landed and is never ferried back.
    // Before the first boarding the land underfoot gets the same test; a start that passes stays.
    if (!abandoned_site && landing_rule == 1 && first_tc_landings == 0 && !anyone_aboard && owns_ship) {
        if (land_passes(sim, anchor)) {
            owns_ship = false;
        } else if (known_mine) {
            // Seeing a mine alone is insufficient to found a transport-start
            // economy. Require enough known, reachable wood on its shore.
            const auto counts = reachable_counts(sim, player);
            int regions[5];
            const int region_count = sim.regions_at(anchor, regions);
            known_mine = false;
            for (int i = 0; i < region_count; ++i) {
                const auto it = counts.find(regions[i]);
                if (it != counts.end() && it->second.trees >= landing_min_trees) {
                    known_mine = true;
                    break;
                }
            }
        }
    }
    if (!abandoned_site && first_tc_landings > 0 && !anyone_aboard &&
        landing_rule == 1 && (last_landing_vetted || landing_explore_s > 0)) {
        if (landing_explore_s <= 0 || landing_settled) {
            owns_ship = false;
        } else {
            // v7 explore-then-retry: look around for explore_s * backoff^(landing - 1) seconds, then
            // settle if enough trees were seen (reachable on foot), else sail to another random point.
            if (landed_at < 0) landed_at = sim.time;
            double wait = landing_explore_s * std::pow(std::max(1.0, landing_backoff), first_tc_landings - 1);
            if (sim.time - landed_at < wait) {
                const FogMap& fog = pl(sim).fog;
                for (Villager* v : people) {
                    if (v->mode != VMode::Idle || fog.explored.empty()) continue;
                    Point best = nearest_unexplored(*this, sim, v->position);
                    if (best.x >= 0) sim.villager_explore(v->id, best);
                }
                return true;
            }
            int seen_trees = 0;
            for (int id : pl(sim).known.order) {
                KnownNode* k = pl(sim).known.get(id);
                if (!k || k->kind != "wood" || !(k->amount > 0)) continue;
                ResourceNode* n = sim.world.resources.get(k->id);
                if (n && sim.node_reachable_from(anchor, *n)) ++seen_trees;
            }
            if (seen_trees >= landing_min_trees || first_tc_landings >= 4) {
                landing_settled = true;
                owns_ship = false;
            } else {
                landed_at = -1;
                first_target_set = false;
                known_mine = false;  // board again and try another random drop-off point
            }
        }
    }
    if (!abandoned_site && first_tc_landings > 0 && !anyone_aboard &&
        (landing_rule == 0 || (!last_landing_vetted && landing_explore_s <= 0))) {
        int trees = 0;
        Point here = anchor;
        for (int id : sim.world.resources.order) {
            ResourceNode* n = sim.world.resources.get(id);
            if (n && n->kind == "wood" && n->amount > 0 && sim.node_reachable_from(here, *n) && ++trees >= 20) break;
        }
        Point site_probe;
        bool can_site = sim.find_build_site(here, "town_center", 16, player, 0, site_probe);
        if ((trees >= 20 && can_site) || first_tc_landings >= 4) owns_ship = false;
        else known_mine = false;  // keep exploring by ship
    }
    // v16 (17 Nov 2026, AOE_V16_LANDING): never settle on land too small for an economy while the transport can still look
    // elsewhere: at least 400 walkable tiles (a Town Center, about 15 houses and 15 farms, camps and paths), for up to 4
    // landings. Pilgrims settled at 54 s on a 219-tile landing island (48 trees, no gold or stone) because some mine was
    // already known somewhere, could never fit enough houses, and stayed at 10 villagers for the whole hour.
    // Applies only before any Town Center foundation exists (this function keeps running until the Town Center is complete),
    // and also while part of the party is still aboard: the foundation went down at 54 s with two villagers still on the ship.
    if (sim.v16_landing && first_tc_landings < 4 && !have(sim, "town_center", false)) {
        bool have_ship = false;
        for (int id : sim.units.order)
            if (Unit* u = sim.units.get(id); u && u->owner == player && u->kind == "transport_ship") have_ship = true;
        if (have_ship && land_tiles(sim, anchor) < 400) {
            owns_ship = true;
            known_mine = false;
        }
    }
    auto board_first_tc_ship = [&]() {
        Unit* ship = nullptr;
        for (int id : sim.units.order) {
            Unit* u = sim.units.get(id);
            if (!u || u->owner != player || u->kind != "transport_ship") continue;
            if (!ship || u->mode == "idle") ship = u;
        }
        if (ship && ship->mode != "sail_unload") {
            for (Villager* v : people) {
                if (v->mode == VMode::Aboard) continue;
                sim.approach_transport(ship->id, v->id);
            }
            if (Unit* scout = scout_unit(sim)) {
                if (scout->hp > 0 && scout->mode != "aboard" && scout->mode != "boarding" &&
                    ship->passenger_count() < sim.transport_capacity())
                    sim.approach_transport_unit(ship->id, scout->id);
            }
            if (!sim.legacy_gather_reach) board_owned_herdables(sim, *ship, player, sim.transport_capacity());
            bool walking = false;
            for (Villager* v : people)
                if (v->mode == VMode::Boarding) walking = true;
            if (Unit* scout = scout_unit(sim))
                if (scout->mode == "boarding") walking = true;
            if (!sim.legacy_gather_reach && any_sheep_boarding(sim, player)) walking = true;
            if (!walking && ship->has_passengers()) {
                if ((abandoned_site && unload_home(sim, *ship, abandoned_site)) || unload_vetted(sim, *ship))
                    ++first_tc_landings;
            } else if (abandoned_site && !walking && ship->mode == "idle" && !people.empty()) {
                sim.ship_meet(ship->id, anchor);
            }
        }
    };
    if (owns_ship && (!known_mine || anyone_aboard || abandoned_site)) {
        board_first_tc_ship();
        return true;
    }
    // A dry patch that can hold the Town Center is built on, including one with no trees.
    // Water Nomad's other islands are that case. Sailing away again would drop the building.
    if (site_here && afford) {
        Villager* b = pick_builder(sim, open_site);
        if (b && sim.construct("town_center", open_site, {b->id}, player) >= 0) return true;
    }
    // Graupel: the ice has a 4x4 and no walkable tree. Wood is on the mainland, and water
    // blocks walking. The transport that already exists is boarded now. ferry_wait_villagers
    // is not consulted. other_shore is the unload that already lands on the mainland.
    // Sail from seen land only. The owned transport is known without a seen mainland.
    Land seen_land = label_land_seen(sim, player);
    if ((first_tc_landings == 0 || anyone_aboard) && !wood_on_component(sim, player, comp_at(seen_land, anchor), seen_land)) {
        board_first_tc_ship();
        return true;
    }
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (!b || b->owner != player || b->complete()) continue;
        if (b->kind != "lumber_camp") continue;
        bool busy = false;
        for (Villager* v : people)
            if (v->target_id == b->id && (v->mode == VMode::Build || v->mode == VMode::WalkBuild)) busy = true;
        if (busy) return true;
        Villager* bldr = pick_builder(sim, b->position);
        if (bldr && (!sim.v12_assist || sim.can_reach_building(bldr->position, *b))) sim.assign_build(bldr->id, b->id);
        return true;
    }
    // Wood is on this land. Water Nomad is this case: villagers already stand on the
    // start disk, and fishing ships do not carry them. Gold and stone cover every 4x4,
    // so the first lumber camp and the first Town Center may sit on those resources.
    // Do not sail to another island.
    if (!have(sim, "lumber_camp")) {
        if (!place_over_resources(sim, "lumber_camp", anchor, 16)) build(sim, "lumber_camp", anchor, 0, 16);
    }
    if (!afford) {
        // Same weights as pick_builder, against the nearest wood on this land.
        // Under fog that tree is one the player has seen. The best no_tc_wood_fraction
        // go to wood. The rest try food, then wood.
        std::vector<Villager*> eligible;
        for (Villager* v : people) {
            if (is_lurer(v->id)) continue;
            if (v->mode == VMode::Garrison || v->mode == VMode::Build || v->mode == VMode::WalkBuild ||
                v->mode == VMode::Aboard || v->mode == VMode::Boarding || v->mode == VMode::Flee ||
                v->mode == VMode::Attack)
                continue;
            eligible.push_back(v);
        }
        auto nearest_wood = [&](Villager* v) -> ResourceNode* {
            ResourceNode* best = nullptr;
            double bd = 1e300;
            for (int nid : sim.world.resources.order) {
                ResourceNode* node = sim.world.resources.get(nid);
                if (!node || node->kind != "wood" || !(node->amount > 0) || !revealed_resource(sim, player, *node)) continue;
                if (comp >= 0 && comp_at(land, node->position) != comp) continue;
                if (max_villagers_per_node > 0 && sim.slots_used(node->id, v->id) >= max_villagers_per_node) continue;
                double d = dist(v->position, node->position);
                if (d < bd) {
                    bd = d;
                    best = node;
                }
            }
            return best;
        };
        std::stable_sort(eligible.begin(), eligible.end(), [&](Villager* a, Villager* b) {
            ResourceNode* wa = nearest_wood(a);
            ResourceNode* wb = nearest_wood(b);
            double sa = task_score(*a, wa ? wa->position : anchor);
            double sb = task_score(*b, wb ? wb->position : anchor);
            if (sa != sb) return sa < sb;
            return a->id < b->id;
        });
        int wood_n = 0;
        if (no_tc_wood_fraction > 0 && !eligible.empty())
            wood_n = std::max(1, static_cast<int>(std::ceil(eligible.size() * no_tc_wood_fraction - 1e-12)));
        for (int i = 0; i < static_cast<int>(eligible.size()); ++i) {
            Villager* v = eligible[i];
            if (i < wood_n) {
                if (ResourceNode* node = nearest_wood(v)) {
                    if ((!sim.v11_guard || sim.node_reachable_from(v->position, *node)) && sim.assign_gather(v->id, node->id)) continue;  // v11
                }
                ResourceNode* current = v->target_id >= 0 ? sim.world.resources.get(v->target_id) : nullptr;
                if (current && current->kind == "wood" && !revealed_resource(sim, player, *current) &&
                    (v->mode == VMode::Gather || v->mode == VMode::WalkResource)) {
                    v->mode = VMode::Idle;
                    v->target_id = -1;
                    v->resume_resource_id = -1;
                    v->path.clear();
                }
            }
            if (!assign_kind(sim, *v, {"sheep", "berries", "deer", "boar"})) assign_kind(sim, *v, {"wood"});
        }
        return true;
    }
    if (site_here) {
        Villager* b = pick_builder(sim, open_site);
        if (b && sim.construct("town_center", open_site, {b->id}, player) >= 0) return true;
    }
    place_over_resources(sim, "town_center", anchor, 16);
    return true;
}

const char* Policy::next_age_name(Simulation& sim) {
    const std::string& age = pl(sim).age;
    if (age == "dark") return "feudal_age";
    if (age == "feudal") return "castle_age";
    if (age == "castle") return "imperial_age";
    return nullptr;
}

double Policy::age_building_wood(Simulation& sim) {
    const char* next = next_age_name(sim);
    if (!next || !sim.mechanics["age_requirements"].has(next)) return 0;
    if (sim.age_requirements_met(next, player)) return 0;
    const Json& req = sim.mechanics["age_requirements"][next];
    std::vector<std::string> pool;
    if (req.has("any_two_of"))
        for (const Json& item : req["any_two_of"].a) pool.push_back(item.s);
    if (req.has("or_any_of"))
        for (const Json& item : req["or_any_of"].a) pool.push_back(item.s);
    const char* prefer[] = {"barracks", "mill", "market", "blacksmith", "university", "monastery",
                            "lumber_camp", "mining_camp", "dock", "stable", "archery_range"};
    std::vector<std::string> order;
    for (const char* kind : prefer)
        for (const std::string& have_kind : pool)
            if (have_kind == kind) order.push_back(kind);
    for (const std::string& kind : pool) {
        bool seen = false;
        for (const std::string& have_kind : order)
            if (have_kind == kind) seen = true;
        if (!seen) order.push_back(kind);
    }
    std::unordered_set<std::string> owned;
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (b && b->owner == player && b->kind.size()) owned.insert(b->kind);
    }
    double best = 0;
    bool any = false;
    for (const std::string& kind : order) {
        if (owned.count(kind) || !sim.mechanics["buildings"].has(kind)) continue;
        const Json& spec = sim.mechanics["buildings"][kind];
        if (spec.has("requires")) {
            bool ok = true;
            for (const Json& r : spec["requires"].a)
                if (!owned.count(r.s)) ok = false;
            if (!ok) continue;
        }
        double wood = spec["cost"].num("wood");
        if (!any || wood < best) {
            best = wood;
            any = true;
        }
    }
    return any ? best : 0;
}

bool Policy::age_food_needs_hunt(Simulation& sim) {
    const char* name = next_age_name(sim);
    if (!name || !sim.mechanics["research"].has(name)) return false;
    if (!sim.age_requirements_met(name, player)) return false;
    double need = sim.research_cost(name, player).num("food");
    if (!(need > 0) || pl(sim).stock[(int)Resource::Food] + 1e-9 >= need) return false;
    int farms = 0, open = 0;
    for (int id : sim.world.resources.order) {
        ResourceNode* node = sim.world.resources.get(id);
        if (!node || node->kind != "farm" || node->owner != player) continue;
        ++farms;
        if (node->amount > 0 && sim.slots_used(node->id, -1) < 1) ++open;
    }
    // Every existing farm is busy. age_farm_cap is how many the age-food path will build.
    // 0 keeps the old trigger: any busy set of farms. A missing farm site also hunts,
    // because another farm cannot be placed.
    if (farms <= 0 || open != 0) return false;
    if (age_farm_cap <= 0 || farms >= age_farm_cap) return true;
    if (!have(sim, "mill", true)) return false;
    Point site;
    return !sim.find_build_site(sim.tc_center(player), "farm", 12, player, 0, site);
}

bool Policy::hold_villagers_for_age(Simulation& sim) {
    const char* name = next_age_name(sim);
    if (!name) return false;
    Player& p = pl(sim);
    if (p.techs.count(name)) return false;
    for (auto& it : p.queue)
        if (it.kind == name) return false;
    for (auto& it : p.side_queue)
        if (it.kind == name) return false;
    if (!have(sim, "town_center", true)) return false;
    if (!sim.age_requirements_met(name, player)) return false;
    if (!sim.mechanics["research"].has(name)) return false;
    const Json& cost = sim.research_cost(name, player);
    // The click is about to happen: the age cost is already in the stockpile.
    if (sim.can_afford(cost, player)) return true;
    // A villager would spend food that already covers the age. Being short of
    // the age is not a hold: that is when more villagers have to be trained.
    double food_need = cost.num("food");
    double food = p.stock[(int)Resource::Food];
    double vil_food = sim.mechanics["villager"]["cost"].num("food");
    return food_need > 0 && food + 1e-9 >= food_need && food - vil_food + 1e-9 < food_need;
}

void Policy::gather_for_next_age(Simulation& sim) {
    if (!have(sim, "town_center", true)) return;
    const char* name = next_age_name(sim);
    if (!name || !sim.mechanics["research"].has(name)) return;
    const Json& cost = sim.research_cost(name, player);
    Player& p = pl(sim);
    int n = static_cast<int>(vils(sim).size());
    if (n <= 0) return;
    bool requirements = sim.age_requirements_met(name, player);
    auto pull = [&](const std::vector<std::string>& kinds, int want) {
        int on = sim.workers_on(player, kinds);
        if (on >= want) return;
        std::unordered_set<std::string> want_kind(kinds.begin(), kinds.end());
        for (Villager* v : vils(sim)) {
            if (on >= want) break;
            if (is_lurer(v->id)) continue;
            if (v->mode != VMode::Gather && v->mode != VMode::WalkResource && v->mode != VMode::Return && v->mode != VMode::Idle)
                continue;
            ResourceNode* node = v->target_id >= 0 ? sim.world.resources.get(v->target_id) : nullptr;
            bool already = node && want_kind.count(node->kind);
            bool walking_home = v->mode == VMode::Return && want_kind.count(v->gather_kind);
            if (already || walking_home) continue;
            // Leave meat gatherers alone until food_before_wood of them exist.
            if (want_kind.count("wood") && node &&
                (node->kind == "sheep" || node->kind == "boar" || node->kind == "deer") &&
                sim.workers_on(player, {"sheep", "boar", "deer"}) < food_before_wood)
                continue;
            if (v->has_carried && v->carried_amount > 1e-9) {
                sim.send_to_dropoff(*v, !v->gather_kind.empty() ? v->gather_kind : "wood");
                continue;
            }
            if (assign_kind(sim, *v, kinds)) ++on;
        }
    };
    if (!requirements) {
        // Crater Lake and Pacific Islands: the next age buildings need wood, searched at 18 tiles.
        double need_wood = age_building_wood(sim);
        if (p.stock[(int)Resource::Wood] + 1e-9 < need_wood) {
            if (pull_builders_when_wood_short) {
                for (Villager* v : vils(sim)) {
                    if (v->mode != VMode::WalkBuild && v->mode != VMode::Build) continue;
                    Building* b = sim.world.buildings.get(v->target_id);
                    if (!b) continue;
                    if (b->kind == "market" || b->kind == "blacksmith" || b->kind == "university" ||
                        b->kind == "monastery" || b->kind == "barracks" || b->kind == "lumber_camp" || b->kind == "mill" ||
                        b->kind == "mining_camp" || b->kind == "town_center" || b->kind == "house" || b->kind == "dock")
                        continue;
                    v->mode = VMode::Idle;
                    v->target_id = -1;
                    v->path.clear();
                }
            }
            pull({"wood"}, staff_target(n, age_wood_min, age_wood_fraction));
        }
        return;
    }
    // Graupel after landing, and Bog Islands after Feudal: the age cost is food (and gold).
    if (p.stock[(int)Resource::Food] + 1e-9 < cost.num("food")) {
        Point tc = sim.tc_center(player);
        if (!have(sim, "mill") && sim.can_afford(sim.mechanics["buildings"]["mill"]["cost"], player)) {
            KnownNode* berries = nearest_known(sim, "berries", tc);
            build(sim, "mill", berries ? berries->position() : tc, 0, 18);
        }
        if (have(sim, "mill", true) && age_farm_cap > 0 && count_b(sim, "farm") < age_farm_cap &&
            p.stock[(int)Resource::Wood] >= 60.0)
            place_one_farm(sim, tc, 12);
        int on = sim.workers_on(player, {"sheep", "boar", "deer", "berries", "farm"});
        int want = staff_target(n, age_food_min, age_food_fraction);
        for (Villager* v : vils(sim)) {
            if (on >= want) break;
            if (is_lurer(v->id)) continue;
            if (v->mode != VMode::Gather && v->mode != VMode::WalkResource && v->mode != VMode::Return && v->mode != VMode::Idle)
                continue;
            ResourceNode* node = v->target_id >= 0 ? sim.world.resources.get(v->target_id) : nullptr;
            auto food_kind = [](const std::string& k) {
                return k == "sheep" || k == "boar" || k == "deer" || k == "berries" || k == "farm";
            };
            bool already = node && food_kind(node->kind);
            bool walking_home = v->mode == VMode::Return && food_kind(v->gather_kind);
            if (already || walking_home) continue;
            if (v->has_carried && v->carried_amount > 1e-9) {
                sim.send_to_dropoff(*v, !v->gather_kind.empty() ? v->gather_kind : "food");
                continue;
            }
            if (try_group(sim, *v, "meat") || try_group(sim, *v, "berries") || try_group(sim, *v, "farm")) ++on;
        }
    }
    if (p.stock[(int)Resource::Gold] + 1e-9 < cost.num("gold")) {
        if (!have(sim, "mining_camp")) {
            Point tc = sim.tc_center(player);
            KnownNode* gold = nearest_known(sim, "gold", tc);
            if (gold) build(sim, "mining_camp", gold->position(), 0, 18);
        }
        pull({"gold"}, staff_target(n, age_gold_min, age_gold_fraction));
    }
    if (p.stock[(int)Resource::Wood] + 1e-9 < cost.num("wood"))
        pull({"wood"}, staff_target(n, age_research_wood_min, age_research_wood_fraction));
}

void Policy::buildings(Simulation& sim) {
    // After an opening landing, let first-Town-Center logic finish exploring
    // and decide whether to retry before the emergency ferry can reboard.
    if (landing_rule == 1 && !have(sim, "town_center", true)) {
        for (int id : sim.units.order) {
            const Unit* ship = sim.units.get(id);
            if (ship && ship->owner == player && ship->kind == "transport_ship") {
                ensure_first_tc(sim);
                return;
            }
        }
    }
    if (island_should_sail(sim, player)) {
        ferry(sim, -1, 0, true);
        return;
    }
    if (ensure_first_tc(sim)) return;
    int free = sim.pop_cap(player) - sim.pop_reserved(player);
    int unfinished = 0;
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (b && b->kind == "house" && !b->complete() && b->owner == player) ++unfinished;
    }
    // Keep housing until there is room to work. After Feudal, boom still wants
    // villagers, so another house goes down once the cap is within one house
    // (5 population) of being full. Wood below the next age building's cost is
    // chopped instead of spent on another house only after the cap is already 25.
    bool packed = sim.population(player) >= sim.pop_cap(player);
    int housed_vils = 0;
    for (auto& it : pl(sim).queue)
        if (it.kind == "villager") ++housed_vils;
    int n_now = static_cast<int>(vils(sim).size());
    int room = sim.pop_cap(player) - sim.population(player);
    bool growing = auto_macro && pl(sim).age != "dark" && n_now + housed_vils < 200;
    bool save_wood = sim.pop_cap(player) >= 25 && pl(sim).stock[(int)Resource::Wood] + 1e-9 < age_building_wood(sim);
    if (!save_wood && unfinished < house_lead && (packed || free <= house_margin || (growing && room <= 5))) {
        if (build(sim, "house", sim.tc_center(player), 1) < 0 && sim.site_needs_builder_region) {
            // v11: the same wider search as house_site.
            if (build(sim, "house", sim.tc_center(player), 1, 20) < 0 && build(sim, "house", sim.tc_center(player), 1, 32) < 0)
                build(sim, "house", sim.tc_center(player), 0, 32);
        }
        // A missing house tile is not what allows a dock. Ferry still runs at the end of this function.
        if (!house_site(sim, player)) ferry(sim, std::max(ferry_passengers, 1), 1);
    }
    if (!auto_macro) return;

    int n = static_cast<int>(vils(sim).size());
    Point tc = sim.tc_center(player);
    auto first = [&](const std::string& kind, bool has_near, Point near, int trigger, const std::string& key) {
        if (requested.count(key) || n < trigger || !has_near) return;
        if (have(sim, kind)) {
            requested.insert(key);
            return;
        }
        if (build(sim, kind, near) >= 0) requested.insert(key);
    };
    KnownNode* wood = nearest_known(sim, "wood", tc);
    KnownNode* berries = nearest_known(sim, "berries", tc);
    for (int step = 0; step < 2; ++step) {
        bool lumber = mill_first ? step == 1 : step == 0;
        if (lumber) first("lumber_camp", wood != nullptr, wood ? wood->position() : Point{}, lumber_at, "lumber");
        else first("mill", berries != nullptr, berries ? berries->position() : Point{}, mill_at, "mill");
    }
    first("barracks", true, tc, barracks_at, "barracks");
    if (!save_wood) extend_camps(sim);
    if (dock_at > 0 && n >= dock_at && !have(sim, "dock") && !requested.count("dock")) {
        KnownNode* fish = nearest_known(sim, "fish", tc);
        if (fish && build(sim, "dock", fish->position(), 0) >= 0) requested.insert("dock");
    }
    if (fishing_ships > 0 && have(sim, "dock", true)) {
        int ships = 0;
        for (int id : sim.units.order) {
            Unit* u = sim.units.get(id);
            if (u && u->owner == player && u->hp > 0 && u->kind == "fishing_ship") ++ships;
        }
        for (auto& item : pl(sim).dock_queue)
            if (item.kind == "fishing_ship") ++ships;
        if (ships < fishing_ships) sim.queue_dock_unit("fishing_ship", player);
    }
    // v6 farm_when_no_food: no natural food known, so farm now (a Mill by the Town Center first).
    bool no_food_known = false;
    if (farm_when_no_food) {
        no_food_known = true;
        for (int id : pl(sim).known.order) {
            KnownNode* k = pl(sim).known.get(id);
            if (k && k->amount > 0 && (k->kind == "berries" || k->kind == "sheep" || k->kind == "deer" || k->kind == "boar")) no_food_known = false;
        }
        if (no_food_known && have(sim, "town_center", true) && !have(sim, "mill")) build(sim, "mill", tc);
    }
        if (!save_wood && farm_count > 0 && (n >= farm_at || no_food_known)) {
        int have_farms = count_b(sim, "farm");
        int staffed = sim.workers_on(player, {"farm"});
        Building* mill = nullptr;
        int unfinished_farms = 0;
        for (int id : sim.world.buildings.order) {
            Building* b = sim.world.buildings.get(id);
            if (!b || b->owner != player || b->kind != "farm" || b->complete()) continue;
            ++unfinished_farms;
        }
        for (int id : sim.world.buildings.order) {
            Building* b = sim.world.buildings.get(id);
            if (b && b->kind == "mill" && b->owner == player && b->complete()) {
                mill = b;
                break;
            }
        }
        int idle_now = 0;
        for (Villager* v : sim.idle_villagers(player))
            if (v && !is_lurer(v->id)) ++idle_now;
        int want = std::max(farm_count, staffed + idle_now);
        if (mill && have_farms < want && unfinished_farms < 2) {
            Point center = have_farms % 2 == 0 ? mill->center() : tc;
            place_one_farm(sim, center, 10);
        }
    }
    market_desk(sim);
    ferry(sim);
}

// ------------------------------------------------------------------------------------------------ v16 unstick
// See Simulation::v16_unstick. Checked every 5 s; a villager's idle streak resets when it stops being idle.
void Policy::unstick(Simulation& sim) {
    if (sim.time < unstick_next) return;
    unstick_next = sim.time + 5.0;
    std::unordered_map<int, double> streak;
    for (Villager* v : vils(sim))
        if (v->mode == VMode::Idle && !is_lurer(v->id)) {
            auto it = idle_since_.find(v->id);
            streak[v->id] = it == idle_since_.end() ? sim.time : it->second;
        }
    idle_since_.swap(streak);
    std::vector<Villager*> cand;
    for (Villager* v : vils(sim)) {
        auto it = idle_since_.find(v->id);
        if (it != idle_since_.end() && sim.time - it->second >= 20.0) cand.push_back(v);
    }
    if (cand.empty()) return;
    Building* tcb = sim.tc(player);
    if (!tcb || !tcb->complete()) return;
    WorldMap& w = sim.world;
    int a[5];
    sim.regions_at(tcb->center(), a);  // refreshes the regions (at most once per tick)
    if (w.region.empty()) return;
    std::unordered_map<int, int> size;
    for (int r : w.region)
        if (r >= 0) ++size[r];
    int main_r = -1, main_n = 0;
    for (Point t : adjacent_tiles(building_tiles(*tcb))) {
        int x = static_cast<int>(t.x), y = static_cast<int>(t.y);
        if (!w.in_bounds_xy(x, y)) continue;
        int r = w.region[y * w.width + x];
        if (r >= 0 && size[r] > main_n) {
            main_n = size[r];
            main_r = r;
        }
    }
    if (main_r < 0 || main_n < 200) return;
    for (Villager* v : cand) {
        int n = sim.regions_at(v->position, a);
        if (n == 0) continue;
        bool pocket = true;
        for (int k = 0; k < n; ++k)
            if (a[k] == main_r || size[a[k]] >= 40) pocket = false;
        if (!pocket || dist(v->position, tcb->center()) > 7.5) continue;
        if (sim.garrison(v->id) && sim.ungarrison_to_region(v->id, main_r)) {
            idle_since_.erase(v->id);
            ++sim.probes["v16_unstuck"];
        }
    }
}

// ------------------------------------------------------------------------------------------------ v16 satellite camps
// See Simulation::v16_camps. Checked every 10 s.
void Policy::satellite_camps(Simulation& sim) {
    if (sim.time < camps_next) return;
    camps_next = sim.time + 10.0;
    if (!have(sim, "town_center", true)) return;
    WorldMap& w = sim.world;
    int a[5];
    sim.regions_at(sim.tc_center(player), a);  // refreshes the regions (at most once per tick)
    if (w.region.empty()) return;
    std::unordered_map<int, std::unordered_set<std::string>> served;
    for (int id : w.buildings.order) {
        const Building* b = w.buildings.get(id);
        if (!b || b->owner != player) continue;
        // Include foundations so a camp already ordered for this resource is not placed again.
        const auto& accepted = building_mechanics(sim.mechanics, b->kind)["dropoff"].a;
        if (accepted.empty()) continue;
        for (Point t : adjacent_tiles(building_tiles(*b))) {
            int x = static_cast<int>(t.x), y = static_cast<int>(t.y);
            if (!w.in_bounds_xy(x, y)) continue;
            int region = w.region[y * w.width + x];
            if (region < 0) continue;
            for (const auto& resource : accepted) served[region].insert(resource.s);
        }
    }
    std::map<int, std::vector<Villager*>> by_region;
    for (Villager* v : vils(sim)) {
        if (v->mode == VMode::Aboard || v->mode == VMode::Boarding || v->mode == VMode::Build || v->mode == VMode::WalkBuild) continue;
        int n = sim.regions_at(v->position, a);
        if (n == 0) continue;
        by_region[a[0]].push_back(v);
    }
    const Player& p = pl(sim);
    bool late = p.age == "castle" || p.age == "imperial";
    for (auto& [r, vs] : by_region) {
        if (vs.size() < 2) continue;
        Point from = vs[0]->position;
        const auto& accepted = served[r];
        auto nearest_in = [&](std::initializer_list<const char*> kinds, Point& out) {
            if (std::all_of(kinds.begin(), kinds.end(), [&](const char* kind) { return accepted.count(kind); }))
                return false;
            double bd = 1e18;
            bool found = false;
            for (int id : p.known.order) {
                const KnownNode* k = p.known.get(id);
                if (!k) continue;
                const ResourceNode* node = sim.world.resources.get(k->id);
                if (!node || !(node->amount > 0)) continue;
                bool want = false;
                for (const char* kd : kinds)
                    if (node->kind == kd) want = true;
                if (!want || accepted.count(node->kind) || !sim.node_reachable_from(from, *node)) continue;
                double d = dist(node->position, from);
                if (d < bd) {
                    bd = d;
                    out = node->position;
                    found = true;
                }
            }
            return found;
        };
        std::string kind;
        Point near;
        if (late && p.stock[3] < 1000 && nearest_in({"stone"}, near)) kind = "mining_camp";
        else if (late && p.stock[2] < 1000 && nearest_in({"gold"}, near)) kind = "mining_camp";
        else if (nearest_in({"wood"}, near)) kind = "lumber_camp";
        else if (nearest_in({"gold", "stone"}, near)) kind = "mining_camp";
        else if (nearest_in({"berries", "sheep", "deer", "boar"}, near)) kind = "mill";
        else continue;
        const Json& cost = sim.building_cost(kind, player);
        // Isolated villagers may need a camp to earn the resources still missing for the Wonder.
        const bool funding_wonder = p.age == "imperial" && go_wonder && !wonder_started &&
                                    !sim.can_afford(sim.building_cost("wonder", player), player);
        if (!sim.can_afford(cost, player) || (!funding_wonder && !above_floor(sim, cost, player))) continue;
        Point site;
        if (!sim.find_build_site(near, kind, 8, player, 1, site, &from)) continue;
        Villager* b = nullptr;
        double bd = 1e18;
        for (Villager* v : vs)
            if (dist(v->position, site) < bd) {
                bd = dist(v->position, site);
                b = v;
            }
        if (b && sim.construct(kind, site, {b->id}, player) >= 0) ++sim.probes["v16_satellite:" + kind];
    }
}

// ------------------------------------------------------------------------------------------------ v16 market
// v16 market (17 Nov 2026, AOE_V16_MARKET). Reachability: a resource is unreachable when no known node of it with
// something left has a neighbouring tile in a walkable region beside one of the player's Town Centers (the base the
// economy drops off at; a villager scouting another island does not make that island's stone gatherable). Without a
// Town Center, the regions of the villagers on land. Known nodes include ones seen across water (Shipwreck's stone).
// Rechecked every 30 s; with no region found the last answer stays.
void Policy::update_reach(Simulation& sim) {
    if (sim.time < reach_next) return;
    reach_next = sim.time + 30.0;
    std::unordered_set<int> regs;
    WorldMap& w = sim.world;
    int a[5];
    sim.regions_at(sim.tc_center(player), a);  // refreshes the regions (at most once per tick)
    for (int id : w.buildings.order) {
        const Building* b = w.buildings.get(id);
        if (!b || b->owner != player || b->kind != "town_center") continue;
        for (Point t : adjacent_tiles(building_tiles(*b))) {
            int x = static_cast<int>(t.x), y = static_cast<int>(t.y);
            if (w.in_bounds_xy(x, y) && w.region[y * w.width + x] >= 0) regs.insert(w.region[y * w.width + x]);
        }
    }
    if (regs.empty())
        for (Villager* v : vils(sim)) {
            if (v->mode == VMode::Aboard || v->mode == VMode::Boarding) continue;
            int n = sim.regions_at(v->position, a);
            for (int k = 0; k < n; ++k) regs.insert(a[k]);
        }
    if (regs.empty()) return;
    bool found[4] = {false, false, false, false};
    const Player& p = pl(sim);
    for (int id : p.known.order) {
        const KnownNode* k = p.known.get(id);
        if (!k) continue;
        const ResourceNode* node = sim.world.resources.get(k->id);
        if (!node || !(node->amount > 0)) continue;
        int g = node->kind == "wood" ? 1 : node->kind == "gold" ? 2 : node->kind == "stone" ? 3 : -1;
        if (g < 0 || found[g]) continue;
        Point nt = tile_of(node->position);
        for (Point t : adjacent_tiles({nt})) {
            int x = static_cast<int>(t.x), y = static_cast<int>(t.y);
            if (!w.in_bounds_xy(x, y)) continue;
            int r = w.region[y * w.width + x];
            if (r >= 0 && regs.count(r)) {
                found[g] = true;
                break;
            }
        }
    }
    static const char* tags[4] = {"", "v16_unreachable:wood", "v16_unreachable:gold", "v16_unreachable:stone"};
    for (int g = 1; g < 4; ++g) {
        unreachable_[g] = !found[g];
        if (unreachable_[g]) ++sim.probes[tags[g]];  // count of 30 s checks that found it unreachable
    }
    unreachable_[0] = false;  // food: farms need only wood
}

// The goal's cost: the next age's research, or the Wonder's in Imperial before it is placed.
void Policy::goal_need(Simulation& sim, double need[4]) {
    for (int r = 0; r < 4; ++r) need[r] = 0;
    const Player& p = pl(sim);
    const Json& research = sim.mechanics["research"];
    const char* next = p.age == "dark" ? "feudal_age" : p.age == "feudal" ? "castle_age" : p.age == "castle" ? "imperial_age" : nullptr;
    if (next && research.has(next)) {
        for (auto& kv : research[next]["cost"].o) need[(int)resource_from(kv.first)] = kv.second.n;
    } else if (p.age == "imperial" && !wonder_started) {
        for (auto& kv : sim.mechanics["buildings"]["wonder"]["cost"].o) need[(int)resource_from(kv.first)] = kv.second.n;
    }
}

// Gold needed to buy, at the market's current rates (1.3 x rate per lot of 100, the rate rising by the step per lot),
// the lots still missing of each unreachable resource up to target.
double Policy::missing_buy_cost(Simulation& sim, const double target[4]) {
    const Json& spec = sim.mechanics["extensions"]["market_trade"];
    const Player& p = pl(sim);
    static const char* names[4] = {"food", "wood", "gold", "stone"};
    double gold = 0;
    for (int r : {1, 3}) {
        if (!unreachable_[r] || p.stock[r] >= target[r]) continue;
        auto it = sim.market_price.find(names[r]);
        if (it == sim.market_price.end()) continue;
        int lots = static_cast<int>(std::ceil((target[r] - p.stock[r]) / spec["lot"].n - 1e-9));
        for (int k = 0; k < lots; ++k) gold += spec["buy_multiplier"].n * std::min(spec["ceiling"].n, it->second + k * spec["step"].n);
    }
    return gold;
}

void Policy::need_market(Simulation& sim) {
    Player& p = pl(sim);
    if (p.age == "dark") return;
    update_reach(sim);
    double need[4];
    goal_need(sim, need);
    double target[4] = {need[0], need[1], need[2], need[3]};
    const double building_wood = unreachable_[1] ? age_building_wood(sim) : 0;
    const bool short_on_building_wood = p.stock[1] + 1e-9 < building_wood;
    target[1] = std::max(target[1], building_wood);
    // In Castle, spare gold already buys the Wonder's stone when no stone can be reached (the Imperial gold is kept).
    if (p.age == "castle" && unreachable_[3]) target[3] = sim.mechanics["buildings"]["wonder"]["cost"].num("stone");
    bool want_buy = (unreachable_[1] && p.stock[1] < target[1]) || (unreachable_[3] && p.stock[3] < target[3]);
    bool gold_missing = unreachable_[2] && p.stock[2] < need[2];
    if (!want_buy && !gold_missing) return;
    if (!have(sim, "market")) {
        if (build(sim, "market", sim.tc_center(player), 1, 18) >= 0) requested.insert("market_need");
        return;
    }
    if (!have(sim, "market", true) || sim.time < need_market_next) return;
    need_market_next = sim.time + 2.0;
    const Json& spec = sim.mechanics["extensions"]["market_trade"];
    static const char* names[4] = {"food", "wood", "gold", "stone"};
    // 1. Buy one lot of a missing resource with gold the goal does not need.
    // When the age research is blocked by a building, its wood comes first.
    const int buy_order[] = {short_on_building_wood ? 1 : 3, short_on_building_wood ? 3 : 1};
    for (int r : buy_order) {
        if (!unreachable_[r] || p.stock[r] >= target[r]) continue;
        double price = spec["buy_multiplier"].n * sim.market_price[names[r]];
        const double research_gold = r == 1 && short_on_building_wood ? 0 : need[2];
        if (p.stock[2] - price >= research_gold - 1e-9 && sim.market_exchange(player, names[r], "buy", 1)) {
            ++v16_buys;
            return;
        }
    }
    // 2. Gold short of the goal plus the purchases: sell one lot of the largest surplus over the target (keeping 200
    //    wood for farms and houses and 200 food for villagers, and never going below the vector's own buy thresholds,
    //    which would buy the lot straight back), never a resource that is being bought.
    double gold_goal = need[2] + missing_buy_cost(sim, target);
    if (p.stock[2] >= gold_goal) return;
    const double buffer[4] = {std::max(200.0, (double)buy_food_below), std::max(200.0, (double)buy_wood_below), 0,
                              std::max(0.0, (double)buy_stone_below)};
    int best = -1;
    double best_surplus = spec["lot"].n - 1e-9;
    for (int s : {1, 0, 3}) {
        if (unreachable_[s] && p.stock[s] < target[s] + spec["lot"].n) continue;
        double surplus = p.stock[s] - target[s] - buffer[s];
        if (surplus > best_surplus) {
            best_surplus = surplus;
            best = s;
        }
    }
    if (best >= 0 && sim.market_exchange(player, names[best], "sell", 1)) ++v16_sells;
}

void Policy::market_desk(Simulation& sim) {
    Player& p = pl(sim);
    if (sim.v16_market) need_market(sim);
    int n = static_cast<int>(vils(sim).size());
    if (market_at > 0 && p.age != "dark" && n >= market_at && !have(sim, "market") && !requested.count("market_early")) {
        if (build(sim, "market", sim.tc_center(player), 1, 18) >= 0) requested.insert("market_early");
    }
    if (p.age == "dark" || !have(sim, "market", true)) return;
    auto below = [&](int threshold, Resource kind) {
        return threshold > 0 && p.stock[(int)kind] < threshold;
    };
    bool short_res = below(buy_food_below, Resource::Food) || below(buy_wood_below, Resource::Wood) ||
                     below(buy_stone_below, Resource::Stone);
    if (short_res) {
        struct Sale {
            const char* name;
            int above;
            Resource kind;
        };
        Sale sales[] = {{"wood", sell_wood_above, Resource::Wood},
                        {"food", sell_food_above, Resource::Food},
                        {"stone", sell_stone_above, Resource::Stone}};
        for (Sale& sale : sales) {
            if (sim.v16_market && unreachable_[(int)sale.kind]) continue;  // v16 market: never sell what it is buying
            if (sale.above > 0 && p.stock[(int)sale.kind] + 1e-9 >= sale.above) {
                market_if_ready(sim, player,sale.name, "sell", 1);
                break;
            }
        }
    }
    // Food was not sold when sell_food_above was 0, even with thousands of food
    // and not enough gold for the next age. Sell one lot in that case.
    if (sell_food_for_age_gold && p.stock[(int)Resource::Gold] < 200.0 && p.stock[(int)Resource::Food] >= 200.0)
        market_if_ready(sim, player,"food", "sell", 1);
    auto buy = [&](const char* name, int threshold, Resource kind) {
        if (below(threshold, kind)) market_if_ready(sim, player,name, "buy", 1);
    };
    buy("food", buy_food_below, Resource::Food);
    buy("wood", buy_wood_below, Resource::Wood);
    buy("stone", buy_stone_below, Resource::Stone);
}

void Policy::ferry(Simulation& sim, int passengers, int wait, bool escape) {
    int seats = passengers < 0 ? ferry_passengers : passengers;
    int trip_cap = ferry_landings == 0 ? villagers_to_new_island : villagers_per_other_island;
    if (!escape && trip_cap > 0) seats = std::min(seats, trip_cap);
    int keep = escape ? 0 : std::max(0, villagers_kept_at_main);
    int need = escape ? 0 : (wait < 0 ? ferry_wait_villagers : wait);
    if (escape) seats = std::max(seats, sim.transport_capacity());
    // A dock is allowed when a site exists. An empty water bitmap is not a separate closed fail.
    if (seats <= 0) return;
    if (!escape && landing_rule == 1 && sim.v11_ferry && have(sim, "town_center", true)) {
        // v11: "better" land must be better than home. Before, any destination that passed the landing
        // check was worth a trip, so on Migration (home passes) 20 villagers ended up on the ship.
        // Re-checked every 60 s.
        if (sim.time >= home_checked_at + 60) {
            home_checked_at = sim.time;
            home_ok_cached = false;
            if (Building* tcb = sim.completed_kind(player, "town_center"))
                for (Point pt : adjacent_tiles(building_tiles(*tcb)))
                    if (sim.world.walkable(pt)) {
                        home_ok_cached = land_passes(sim, pt);
                        break;
                    }
        }
        if (home_ok_cached) return;
    }
    Player& p = pl(sim);
    int n = static_cast<int>(vils(sim).size());
    const Json& dock_cost = sim.mechanics["buildings"]["dock"]["cost"];
    const Json& ship_cost = sim.mechanics["extensions"]["transport_ship"]["cost"];
    auto someone_boarding = [&]() {
        for (Villager* v : vils(sim))
            if (v->mode == VMode::Boarding) return true;
        if (Unit* scout = scout_unit(sim))
            if (scout->mode == "boarding") return true;
        if (!sim.legacy_gather_reach && any_sheep_boarding(sim, player)) return true;
        return false;
    };
    auto board_scout = [&](Unit* ship) {
        Unit* scout = scout_unit(sim);
        if (!scout || !(scout->hp > 0)) return;
        if (scout->mode == "aboard" || scout->mode == "boarding") return;
        if (ship->passenger_count() >= sim.transport_capacity()) return;
        sim.approach_transport_unit(ship->id, scout->id);
    };
    // v11: a villager is only told to board when it can walk to a tile beside the ship; if nobody can, the empty
    // ship sails to them first (ship_meet). Before, unreachable boarding orders repeated every tick.
    Villager* stranded = nullptr;
    auto can_reach_ship = [&](Unit* ship, Villager* v) {
        if (!sim.v11_guard) return true;
        for (Point t : sim.boarding_tiles_public(*ship))
            if (sim.reachable(v->position, t)) return true;
        return false;
    };
    auto board_people = [&](Unit* ship, bool idle_only) {
        int seated = ship->passenger_count();
        auto consider = [&](Villager* v) {
            if (seated >= seats || seated >= sim.transport_capacity()) return;
            if (keep > 0 && n - seated <= keep) return;
            if (v->mode == VMode::Aboard || v->mode == VMode::Boarding) return;
            if (v->mode == VMode::Build || v->mode == VMode::WalkBuild) return;
            if (!can_reach_ship(ship, v)) {
                if (!stranded) stranded = v;
                return;
            }
            if (sim.approach_transport(ship->id, v->id)) ++seated;
        };
        if (idle_only) {
            for (Villager* v : sim.idle_villagers(player)) consider(v);
        } else {
            for (Villager* v : vils(sim)) consider(v);
        }
        board_scout(ship);
    };
    // Small-island leave: nearest villagers, not creation order. Builders stay
    // unless fewer than `seats` can board and ferry_take_builders is on.
    auto board_small_island = [&](Unit* ship) {
        struct Cand {
            Villager* v;
            double d;
            bool builder;
        };
        std::vector<Cand> cands;
        int non_builders = 0;
        for (Villager* v : vils(sim)) {
            if (v->mode == VMode::Aboard || v->mode == VMode::Boarding) continue;
            bool builder = v->mode == VMode::Build || v->mode == VMode::WalkBuild;
            if (!builder) ++non_builders;
            cands.push_back({v, dist(v->position, ship->position), builder});
        }
        bool take_builders = ferry_take_builders && non_builders < seats;
        if (sim.v11_guard) {
            std::vector<Cand> ok;
            for (const Cand& c : cands) {
                if (can_reach_ship(ship, c.v)) ok.push_back(c);
                else if (!stranded) stranded = c.v;
            }
            cands.swap(ok);
        }
        std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.builder != b.builder) return a.builder < b.builder;
            if (a.d != b.d) return a.d < b.d;
            return a.v->id < b.v->id;
        });
        int seated = ship->passenger_count();
        for (const Cand& c : cands) {
            if (seated >= seats || seated >= sim.transport_capacity()) break;
            if (keep > 0 && n - seated <= keep) break;
            if (c.builder && !take_builders) continue;
            if (sim.approach_transport(ship->id, c.v->id)) ++seated;
        }
        board_scout(ship);
        if (!sim.legacy_gather_reach) board_owned_herdables(sim, *ship, player, sim.transport_capacity());
    };
    auto board_trip = [&](Unit* ship) {
        stranded = nullptr;
        if (escape) board_small_island(ship);
        else board_people(ship, true);
        if (sim.v11_guard && stranded && !ship->has_passengers() && ship->mode == "idle")
            sim.ship_meet(ship->id, stranded->position);
    };
    std::vector<Unit*> owned_ships;
    for (int id : sim.units.order) {
        Unit* u = sim.units.get(id);
        if (u && u->owner == player && u->kind == "transport_ship") owned_ships.push_back(u);
    }
    // A transport the player already owns is boarded now. Do not wait for ferry_wait_villagers,
    // and do not require a new dock before that ship may move. Bog Islands already has a Town
    // Center, so the old test skipped this branch; escape uses the ship anyway.
    // v5: before the first Town Center, ensure_first_tc alone moves the party (a checked landing,
    // then settle). This branch used to board idle villagers again after that landing.
    if (!owned_ships.empty() && !escape && landing_rule == 1 && !have(sim, "town_center", true)) return;
    if (!owned_ships.empty() && (escape || !have(sim, "town_center", true))) {
        Unit* ship = owned_ships[0];
        if (ship->mode == "sail_unload") return;
        if (someone_boarding()) return;
        board_trip(ship);
        if (someone_boarding()) return;
        if (ship->has_passengers()) {
            if (landing_rule == 1) unload_vetted(sim, *ship);
            else sim.order_unload(ship->id);
            ++ferry_landings;
        }
        return;
    }
    if (!have(sim, "dock")) {
        if (requested.count("ferry_dock")) return;
        if (!escape && n < std::max(need, 1)) return;
        if (!sim.can_afford(dock_cost, player)) {
            if (escape) gather_island_wood(sim, player);
            return;
        }
        Point site;
        if (!sim.find_dock_site(player, site)) return;
        Villager* b = pick_builder(sim, site);
        if (b && sim.construct("dock", site, {b->id}, player) >= 0) requested.insert("ferry_dock");
        return;
    }
    std::vector<Unit*> ships;
    for (int id : sim.units.order) {
        Unit* u = sim.units.get(id);
        if (u && u->owner == player && u->kind == "transport_ship") ships.push_back(u);
    }
    bool queued = false;
    for (auto& item : p.dock_queue)
        if (item.kind == "transport_ship") queued = true;
    if (ships.empty() && !queued) {
        if (!sim.can_afford(ship_cost, player)) {
            if (escape) gather_island_wood(sim, player);
            return;
        }
        sim.queue_dock_unit("transport_ship", player, escape);
        return;
    }
    if (ships.empty()) return;
    Unit* ship = ships[0];
    if (ship->mode == "sail_unload") return;
    if (!escape && n < need) return;
    if (someone_boarding()) return;
    if (!escape && ship->has_passengers()) {
        board_scout(ship);
        if (someone_boarding()) return;
        if (landing_rule == 1) ferry_unload(sim, *ship);
        else sim.order_unload(ship->id);
        return;
    }
    // v5: no ferry trip unless some drop-off point passes the landing check.
    if (!escape && landing_rule == 1 && !ferry_destination_ok(sim, *ship)) return;
    board_trip(ship);
    if (someone_boarding()) return;
    if (ship->has_passengers()) {
        if (landing_rule == 1) {
            if (escape) unload_vetted(sim, *ship);
            else ferry_unload(sim, *ship);
        } else {
            sim.order_unload(ship->id);
        }
    }
}

void Policy::resource_targets(Simulation& sim, int& wood_t, int& gold_t, int& stone_t) {
    int ai = 0;
    std::string age = pl(sim).age;
    if (age == "feudal") ai = 1;
    else if (age == "castle") ai = 2;
    else if (age == "imperial") ai = 3;
    wood_t = wood_stage[ai];
    gold_t = gold_at[ai];
    stone_t = stone_at[ai];
    if (go_wonder && !wonder_started && (age == "castle" || age == "imperial")) {
        double gold_need = 1000.0 + (age == "castle" ? 800.0 : 0.0);
        if (pl(sim).stock[(int)Resource::Gold] < gold_need) gold_t = std::max(gold_t, wonder_gold_miners);
        if (pl(sim).stock[(int)Resource::Stone] < 1000.0) stone_t = std::max(stone_t, wonder_stone_miners);
    }
}

void Policy::extend_camps(Simulation& sim) {
    int wood_t = 0, gold_t = 0, stone_t = 0;
    resource_targets(sim, wood_t, gold_t, stone_t);
    std::unordered_set<std::string> pending;
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (b && b->owner == player && !b->complete()) pending.insert(b->kind);
    }
    struct Spec {
        const char* kind;
        const char* camp;
        bool wanted;
    };
    Spec specs[3] = {
        {"wood", "lumber_camp", sim.workers_on(player, {"wood"}) >= 3 || wood_t > 6},
        {"gold", "mining_camp", gold_t > 0},
        {"stone", "mining_camp", stone_t > 0},
    };
    for (auto& spec : specs) {
        if (!spec.wanted || pending.count(spec.camp)) continue;
        if (std::string(spec.camp) == "lumber_camp" && !requested.count("lumber")) continue;
        if (count_b(sim, spec.camp) >= max_camps) continue;
        Point where;
        if (camp_site(sim, spec.kind, true, where) && build(sim, spec.camp, where) >= 0) return;
    }
}

void Policy::research_eco_techs(Simulation& sim) {
    if (!eco_techs) return;
    if (hold_villagers_for_age(sim)) return;
    if (pl(sim).stock[(int)Resource::Wood] + 1e-9 < age_building_wood(sim)) return;
    Player& p = pl(sim);
    if (p.age == "dark") return;
    if (sim.workers_on(player, {"wood"}) >= dba_at) research_if_ready(sim,"double_bit_axe", player);
    if (static_cast<int>(vils(sim).size()) >= 20) research_if_ready(sim,"wheelbarrow", player);
}

void Policy::place_extra_town_centers(Simulation& sim) {
    if (extra_town_centers <= 0) return;
    Player& p = pl(sim);
    if (p.age != "castle" && p.age != "imperial") return;
    if (count_b(sim, "town_center") >= 1 + extra_town_centers) return;
    Point tc = sim.tc_center(player);
    build(sim, "town_center", Point{tc.x + 8, tc.y}, 1);
}

void Policy::macro_plan(Simulation& sim) {
    if (!auto_macro) return;
    Player& p = pl(sim);
    int n = static_cast<int>(vils(sim).size());
    Point tc = sim.tc_center(player);
    place_extra_town_centers(sim);
    if (p.age == "feudal") {
        for (const std::string& kind : castle_buildings) {
            if (kind == "stable" && !have(sim, "barracks")) continue;
            std::string key = "b_" + kind;
            if (!have(sim, kind) && !requested.count(key) && build(sim, kind, tc, 1, 18) >= 0) requested.insert(key);
        }
    }
    if (p.age == "castle") {
        for (const std::string& kind : imperial_buildings) {
            std::string key = "b_" + kind;
            if (!have(sim, kind) && !requested.count(key) && build(sim, kind, tc, 1, 18) >= 0) requested.insert(key);
        }
    }
    if (should_click_age(sim) && p.queue.empty()) {
        const char* name = p.age == "feudal" ? "castle_age" : p.age == "castle" ? "imperial_age" : nullptr;
        if (name) research_if_ready(sim,name, player);
    }
    if (p.age == "imperial" && go_wonder) place_wonder(sim);
    relic_monks(sim);
}

void Policy::relic_monks(Simulation& sim) {
    Building* monastery = nullptr;
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (b && b->owner == player && b->kind == "monastery" && b->complete()) monastery = b;
    }
    if (!monastery) return;
    // Fog uses the same known-node list as villager gathering. An unseen relic
    // is not a destination, and it does not justify training a monk.
    auto seen_relic = [&](const ResourceNode& node) {
        if (!sim.fog_enabled || pl(sim).fog.explored.empty()) return true;
        const KnownNode* known = pl(sim).known.get(node.id);
        return known && known->kind == "relic" && known->amount > 0;
    };
    auto stop_unseen_fetch = [&](Unit& monk) {
        if (monk.mode != "fetch") return;
        ResourceNode* target = monk.target >= 0 ? sim.world.resources.get(monk.target) : nullptr;
        if (!target || target->kind != "relic" || target->mode == "carried" || seen_relic(*target)) return;
        if (target->mode == "claimed" && target->target_id == monk.id) {
            target->mode = "idle";
            target->target_id = -1;
        }
        monk.mode = "idle";
        monk.target = -1;
        monk.path.clear();
    };
    std::vector<ResourceNode*> idle;
    bool any_free = false;
    for (int id : sim.world.resources.order) {
        ResourceNode* n = sim.world.resources.get(id);
        if (!n || n->kind != "relic" || n->mode == "garrisoned" || !seen_relic(*n)) continue;
        any_free = true;
        if (n->mode == "idle") idle.push_back(n);
    }
    if (!any_free) {
        for (int id : sim.units.order) {
            Unit* u = sim.units.get(id);
            if (u && u->kind == "monk" && u->owner == player && u->hp > 0) stop_unseen_fetch(*u);
        }
        return;
    }
    std::vector<Unit*> monks;
    for (int id : sim.units.order) {
        Unit* u = sim.units.get(id);
        if (u && u->kind == "monk" && u->owner == player && u->hp > 0) monks.push_back(u);
    }
    bool queued = false;
    for (auto& it : pl(sim).side_queue)
        if (it.kind == "monk") queued = true;
    if (!idle.empty() && monks.empty() && !queued) {
        const int capacity = sim.pop_cap(player);
        if (sim.population(player) < capacity) {
            sim.queue_monk(player);
        } else if (pl(sim).age == "castle" && capacity < sim.mechanics.inum("population_ceiling", 200) &&
                   sim.can_afford(sim.mechanics["monk"]["cost"], player) &&
                   count_b(sim, "house") == count_b(sim, "house", true) &&
                   std::any_of(idle.begin(), idle.end(), [&](const ResourceNode* relic) {
                       const auto* known = pl(sim).known.get(relic->id);
                       return known && sim.can_reach_building(known->position(), *monastery);
                   })) {
            // Age-up wood savings can otherwise prevent the first monk from earning relic gold.
            build(sim, "house", sim.tc_center(player), 0, 32);
        }
    }
    for (Unit* monk : monks) {
        stop_unseen_fetch(*monk);
        if (monk->mode == "fetch" || monk->mode == "return") continue;
        ResourceNode* carried = nullptr;
        ResourceNode* claimed = nullptr;
        for (int id : sim.world.resources.order) {
            ResourceNode* n = sim.world.resources.get(id);
            if (!n || n->kind != "relic" || n->target_id != monk->id) continue;
            if (n->mode == "carried") carried = n;
            if (n->mode == "claimed") claimed = n;
        }
        if (carried) {
            monk->mode = "return";
            monk->target = carried->id;
            continue;
        }
        if (claimed && !seen_relic(*claimed)) {
            claimed->mode = "idle";
            claimed->target_id = -1;
            claimed = nullptr;
        }
        if (claimed) {
            monk->mode = "fetch";
            monk->target = claimed->id;
            continue;
        }
        if (idle.empty()) continue;
        ResourceNode* relic = idle.front();
        double best = 1e9;
        for (ResourceNode* n : idle) {
            double d = dist(n->position, monk->position);
            if (d < best) {
                best = d;
                relic = n;
            }
        }
        relic->mode = "claimed";
        relic->target_id = monk->id;
        monk->mode = "fetch";
        monk->target = relic->id;
        monk->path.clear();
        idle.erase(std::remove(idle.begin(), idle.end(), relic), idle.end());
    }
}

void Policy::stone_camp_for_wonder(Simulation& sim) {
    if (!go_wonder || wonder_started) return;
    std::string age = pl(sim).age;
    if (age != "castle" && age != "imperial") return;
    if (sim.time < stone_camp_next) return;
    stone_camp_next = sim.time + 30.0;
    if (pl(sim).stock[(int)Resource::Stone] >= 1000.0) return;
    if (count_b(sim, "mining_camp") >= max_camps) return;
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (b && b->kind == "mining_camp" && !b->complete() && b->owner == player) return;
    }
    Point where;
    if (camp_site(sim, "stone", false, where)) build(sim, "mining_camp", where);
}

bool Policy::start_wonder(Simulation& sim) {
    if (wonder_started || !sim.can_afford(sim.building_cost("wonder", player), player)) return false;
    if (sim.v13_wonder_site && sim.time < wonder_site_next) return false;

    auto builders = vils(sim);
    builders.erase(std::remove_if(builders.begin(), builders.end(), [&](const Villager* builder) {
        return builder->mode == VMode::Garrison || builder->mode == VMode::Flee ||
               builder->mode == VMode::Attack || builder->mode == VMode::Aboard ||
               builder->mode == VMode::Boarding || is_lurer(builder->id);
    }), builders.end());
    if (builders.empty() || wonder_builders <= 0) return false;

    auto builders_for = [&](Point site, Simulation* preview) {
        std::stable_sort(builders.begin(), builders.end(), [&](const Villager* a, const Villager* b) {
            return dist(a->position, site) < dist(b->position, site);
        });
        const auto& size = sim.mechanics["buildings"]["wonder"]["footprint"];
        Building foundation;
        foundation.position = site;
        foundation.width = static_cast<int>(size[0].n);
        foundation.height = static_cast<int>(size[1].n);
        std::vector<int> ids;
        for (const Villager* builder : builders) {
            if (static_cast<int>(ids.size()) == wonder_builders) break;
            if (!preview || preview->can_reach_building(builder->position, foundation)) ids.push_back(builder->id);
        }
        return ids;
    };

    const Point tc = sim.tc_center(player);
    Point site;
    if (wonder_site(sim, player, tc, site)) {
        wonder_started = sim.construct("wonder", site, builders_for(site, nullptr), player) >= 0;
        if (wonder_started) return true;
    }

    if (sim.v13_wonder_site) {
        for (const auto& candidate : wonder_clearances(sim, player, tc, builders)) {
            // Validate the clearance and placement together before changing the live game.
            Simulation preview = sim;
            for (int id : candidate.buildings) preview.delete_building(id);
            preview.region_tick_ = -1;
            const auto ids = builders_for(candidate.site, &preview);
            if (preview.construct("wonder", candidate.site, ids, player) < 0) continue;
            for (int id : candidate.buildings) {
                ++sim.probes["delete_for_wonder:" + sim.world.buildings.get(id)->kind];
                sim.delete_building(id);
            }
            wonder_started = sim.construct("wonder", candidate.site, ids, player) >= 0;
            return wonder_started;
        }
        ++sim.probes["build:wonder|no_site"];
    }
    wonder_site_next = sim.time + 20.0;
    return false;
}

void Policy::place_wonder(Simulation& sim) {
    if (!wonder_started) {
        start_wonder(sim);
        return;
    }
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (!b || b->kind != "wonder" || b->owner != player || b->complete()) continue;
        int active = 0;
        for (Villager* v : vils(sim))
            if (v->target_id == b->id && (v->mode == VMode::Build || v->mode == VMode::WalkBuild)) ++active;
        if (sim.v15_promisory && sim.v15_allbuild) {
            // v15 (Promisory): once the Wonder is placed nothing else matters, so every villager who can reach it builds it.
            // n builders build (n + 2)/3 times as fast as one, so 70 instead of 25 cut a 3,500 s Wonder from 389 s to 145 s.
            // v17: only one ring of builders fits around the footprint (44 for the 5x5 Wonder on open ground); the rest keep working.
            int room = sim.v17_walk ? sim.build_spots(*b) - active : 1 << 30;
            for (Villager* v : vils(sim)) {
                if (room <= 0) break;
                if (v->target_id == b->id && (v->mode == VMode::Build || v->mode == VMode::WalkBuild)) continue;
                if (v->mode == VMode::Garrison || v->mode == VMode::Flee || v->mode == VMode::Attack || v->mode == VMode::Aboard ||
                    v->mode == VMode::Boarding || is_lurer(v->id))
                    continue;
                if (sim.v12_assist && !sim.can_reach_building(v->position, *b)) continue;
                if (sim.assign_build(v->id, b->id)) --room;
            }
            continue;
        }
        if (active >= wonder_builders) continue;
        int need = wonder_builders - active;
        for (Villager* v : sim.idle_villagers(player)) {
            if (need <= 0) break;
            if (sim.v12_assist && !sim.can_reach_building(v->position, *b)) continue;  // v12
            if (sim.assign_build(v->id, b->id)) --need;
        }
    }
}

// v16: walkable tiles in the land region(s) under point p (0 if p is on no land).
int Policy::land_tiles(Simulation& sim, Point p) {
    WorldMap& w = sim.world;
    if (!w.blocked_valid) w.recompute_blocked();
    if (!w.region_valid) w.recompute_regions();
    int rr[5], nr = sim.regions_at(p, rr);
    if (nr <= 0) return 0;
    int n = 0;
    for (int r : w.region)
        for (int k = 0; k < nr; ++k)
            if (r == rr[k]) {
                ++n;
                break;
            }
    return n;
}

// v15 (Promisory): Imperial, saving for the Wonder, and food stock at or above `reserve`.
bool Policy::promisory_saving(Simulation& sim, double reserve) {
    return sim.v15_promisory && sim.v15_nofood && go_wonder && !wonder_started && pl(sim).age == "imperial" &&
           pl(sim).stock[(int)Resource::Food] >= reserve;
}

// v15 (Promisory): move up to k food gatherers off food (they get wood, gold or stone on the next decision).
void Policy::release_food_gatherers(Simulation& sim, int k) {
    int n = 0;
    for (Villager* v : vils(sim)) {
        if (n >= k) break;
        if (v->mode != VMode::Gather && v->mode != VMode::WalkResource) continue;
        if (is_lurer(v->id) || v->carried_amount >= rebalance_carry_limit) continue;
        ResourceNode* node = v->target_id >= 0 ? sim.world.resources.get(v->target_id) : nullptr;
        if (!node) continue;
        const std::string& kd = node->kind;
        if (kd != "farm" && kd != "sheep" && kd != "deer" && kd != "boar" && kd != "berries" && kd != "fish") continue;
        v->mode = VMode::Idle;
        v->target_id = -1;
        v->path.clear();
        v->resume_resource_id = -1;
        ++n;
    }
}

void Policy::fight(Simulation& sim) {
    Point tc = sim.tc_center(player);
    for (Villager* v : vils(sim)) {
        if (is_lurer(v->id)) continue;
        if (sim.time - v->last_hit_time <= recent_hit_seconds && v->mode != VMode::Flee && v->mode != VMode::Garrison &&
            v->mode != VMode::Attack) {
            double att_speed = 0;
            if (v->last_attacker >= 0) {
                if (Unit* u = sim.units.get(v->last_attacker)) {
                    if (u->kind == "wolf") att_speed = sim.mechanics["wolf"]["speed_run"].n;
                    else att_speed = sim.scout_stats(u->owner).at("speed");
                }
            }
            bool low = v->hp < flee_hp_fraction * v->max_hp;
            bool faster = flee_if_faster && att_speed > sim.villager_speed(*v);
            if (low || faster || !fight_back) sim.retreat(v->id, false, {});
            else if (v->last_attacker >= 0) sim.attack(v->id, v->last_attacker);
        }
    }
    bool hostile = false;
    for (auto& e : sim.observation_units(player)) {
        if (e.owner == player || (e.kind != "wolf" && e.kind != "scout" && e.kind != "villager")) continue;
        if (dist(e.pos, tc) < 16 && (e.owner != 0 || [&] {
                Unit* u = sim.units.get(e.id);
                return u && u->mode == "chase";
            }()))
            hostile = true;
    }
    std::vector<Villager*> garrisoned;
    for (Villager* v : vils(sim))
        if (v->mode == VMode::Garrison && !is_lurer(v->id)) garrisoned.push_back(v);
    if (hostile) threat_set = false;
    else if (!garrisoned.empty()) {
        if (!threat_set) {
            threat_set = true;
            threat_since = sim.time;
        } else if (sim.time - threat_since >= 5.0) {
            for (Villager* v : garrisoned) sim.ungarrison(v->id);
            threat_set = false;
        }
    }
}

void Policy::manage_sheep(Simulation& sim) {
    auto owned = sim.owned_sheep(player);
    bool any_idle = false;
    for (int id : owned) {
        ResourceNode* s = sim.world.resources.get(id);
        if (s && (s->mode == "idle" || s->mode == "parked")) any_idle = true;
    }
    if (!any_idle) return;
    Point tc = sim.tc_center(player);
    std::vector<ResourceNode*> all;
    for (int id : owned)
        if (ResourceNode* s = sim.world.resources.get(id); s && s->mode != "aboard" && s->mode != "boarding")
            all.push_back(s);
    std::stable_sort(all.begin(), all.end(), [&](ResourceNode* a, ResourceNode* b) {
        return dist(a->position, tc) < dist(b->position, tc);
    });
    std::unordered_set<int> keep;
    for (size_t i = 0; i < all.size() && (int)i < sheep_at_tc_count; ++i) keep.insert(all[i]->id);
    auto villagers = vils(sim);
    int moved = 0;
    for (auto* s : all) {
        if (!keep.count(s->id) || s->mode != "idle" || moved >= 2) continue;
        bool clear = true;
        for (Villager* v : villagers)
            if (!(dist(v->position, s->position) >= sheep_min_distance)) clear = false;
        if (dist(s->position, tc) <= sheep_herd_distance + 0.6 && clear) continue;
        Point best{};
        double best_score = -1e9;
        bool found = false;
        std::vector<Point> taken;
        for (int id2 : sim.owned_sheep(player)) {
            ResourceNode* o = sim.world.resources.get(id2);
            if (!o || o->mode == "aboard") continue;
            taken.push_back(o->has_goal ? tile_of(o->goal) : tile_of(o->position));
        }
        for (int k = 0; k < 16; ++k) {
            double a = 2 * py_pi() * k / 16.0;
            double r = sheep_herd_distance;
            Point p{py_round_half_even(tc.x + std::cos(a) * r), py_round_half_even(tc.y + std::sin(a) * r)};
            if (!sim.world.walkable(p)) continue;
            if (sim.v11_guard && !sim.reachable(s->position, p)) continue;  // v11
            Point tp = tile_of(p);
            bool occ = false;
            for (auto& t : taken)
                if (t.x == tp.x && t.y == tp.y) occ = true;
            if (occ) continue;
            double clear_d = 9;
            bool anyv = false;
            for (Villager* v : villagers) {
                double d = dist(v->position, p);
                if (!anyv || d < clear_d) {
                    clear_d = d;
                    anyv = true;
                }
            }
            if (!anyv) clear_d = 9;
            double score = std::min(clear_d, sheep_min_distance + 3.0);
            if (clear_d < sheep_min_distance) score -= 5;
            if (score > best_score) {
                best = p;
                best_score = score;
                found = true;
            }
        }
        if (found && sim.move_sheep(s->id, best, player)) {
            s->mode = "move";
            ++moved;
        }
    }
}

std::vector<std::string> Policy::group_order(Simulation& sim) {
    // Fixed order, with no cited source: meat, wood, berries, fish, gold, stone, then farms,
    // and meat, berries, wood, gold again as a fallback. Thresholds can skip a step.
    // This pass does not reorder it.
    int meat = sim.workers_on(player, MEAT);
    int berries = sim.workers_on(player, {"berries"});
    int wood = sim.workers_on(player, {"wood"});
    int gold = sim.workers_on(player, {"gold"});
    int stone = sim.workers_on(player, {"stone"});
    int fish = sim.workers_on(player, {"fish"});
    int wood_t = 0, gold_t = 0, stone_t = 0;
    resource_targets(sim, wood_t, gold_t, stone_t);
    if (promisory_saving(sim, 300.0)) {
        // v15 (Promisory): spare villagers to wood, gold or stone, in the order of the fewest workers among those still short
        // of 1,000 (which keeps the split near even, as Promisory's 34/33/33); food only as a fallback.
        const Player& p = pl(sim);
        // v16 market: a resource nobody can reach is never short (its gatherers would only be refused), and gold stays
        // short until it also covers buying the missing lots of that resource.
        double gold_need = 1000.0;
        bool no_w = false, no_g = false, no_s = false;
        if (sim.v16_market) {
            update_reach(sim);
            no_w = unreachable_[1];
            no_g = unreachable_[2];
            no_s = unreachable_[3];
            const double target[4] = {0, 1000.0, 1000.0, 1000.0};
            gold_need += missing_buy_cost(sim, target);
        }
        struct R {
            const char* g;
            int workers;
            bool short_;
        } rs[3] = {{"wood", wood, !no_w && p.stock[(int)Resource::Wood] < 1000.0},
                   {"gold", gold, !no_g && p.stock[(int)Resource::Gold] < gold_need},
                   {"stone", stone, !no_s && p.stock[(int)Resource::Stone] < 1000.0}};
        std::stable_sort(std::begin(rs), std::end(rs), [](const R& a, const R& b) {
            if (a.short_ != b.short_) return a.short_ > b.short_;
            return a.workers < b.workers;
        });
        return {rs[0].g, rs[1].g, rs[2].g, "farm", "meat", "berries"};
    }
    std::vector<std::string> order;
    bool food_first = idle_rule == "food_first";
    bool wood_first = idle_rule == "wood_first";
    if (meat < food_before_wood && !wood_first) order.push_back("meat");
    if (wood < wood_t) order.push_back("wood");
    if (food_first) {
        bool has = false;
        for (auto& g : order)
            if (g == "meat") has = true;
        if (!has) order.insert(order.begin(), "meat");
    }
    if (have(sim, "mill") && berries < berry_villagers) {
        if (hunt_vs_berry > 0.5 && meat < food_before_wood + 2) order.push_back("meat");
        order.push_back("berries");
    }
    if (fish_villagers > fish && have(sim, "dock", true)) order.push_back("fish");
    if (gold < gold_t) order.push_back("gold");
    if (stone < stone_t) order.push_back("stone");
    order.push_back("farm");
    order.push_back("meat");
    order.push_back("berries");
    order.push_back("wood");
    order.push_back("gold");
    if (priority != "balanced") {
        std::string first = priority;
        if (priority == "food" || priority == "hunt") first = "meat";
        else if (priority == "boar") first = "boar";
        order.insert(order.begin(), first);
        if (priority == "food") {
            order.insert(order.begin() + 1, "farm");
            order.insert(order.begin() + 1, "berries");
        } else if (priority == "hunt") {
            order.insert(order.begin() + 1, "berries");
        }
    }
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;
    for (auto& g : order)
        if (!seen.count(g)) {
            seen.insert(g);
            out.push_back(g);
        }
    return out;
}

bool Policy::assign_meat(Simulation& sim, Villager& v, const std::string& only) {
    Point tc = sim.tc_center(player);
    struct C {
        double d;
        int id;
    };
    std::vector<C> cands;
    for (int id : pl(sim).known.order) {
        KnownNode* k = pl(sim).known.get(id);
        if (!k || !in_set(k->kind, MEAT) || !(k->amount > 0)) continue;
        if (!only.empty() && k->kind != only) continue;
        ResourceNode* node = sim.world.resources.get(k->id);
        if (!node) continue;
        if (node->kind == "sheep" && node->mode == "aboard") continue;
        if (node->kind == "sheep" && node->owner != 0 && node->owner != player) continue;
        if (node->kind == "boar" && node->alive) continue;
        // v5: the same reachability test as assign_kind; unreachable sheep across a lake were
        // tried (and refused, no path) for every idle villager every tick on City of Lakes.
        if (!sim.node_reachable_from(v.position, *node)) continue;
        if (node->kind == "deer" && node->alive && deer_push && dist(node->position, tc) > 6) continue;
        if (node->kind == "deer" && node->alive && dist(node->position, tc) > 16) continue;
        int cap = node->kind == "sheep" ? per_sheep : node->kind == "deer" ? per_deer : per_boar;
        int slots = sim.node_capacity(*node);
        int used = sim.slots_used(node->id, v.id);
        if (used >= std::min(cap, slots)) continue;
        if (max_villagers_per_node > 0 && used >= max_villagers_per_node) continue;
        double d = dist(v.position, node->position) + (node->alive ? 2.0 : 0.0);
        cands.push_back({d, node->id});
    }
    std::sort(cands.begin(), cands.end(), [](const C& a, const C& b) {
        if (a.d != b.d) return a.d < b.d;
        return a.id < b.id;
    });
    int n = 0;
    for (auto& c : cands) {
        if (n >= 4) break;
        ++n;
        if (ResourceNode* cn = sim.world.resources.get(c.id); cn && sim.v11_guard && !sim.node_reachable_from(v.position, *cn)) continue;  // v11
        if (sim.assign_gather(v.id, c.id)) return true;
    }
    return false;
}

bool Policy::try_group(Simulation& sim, Villager& v, const std::string& group) {
    if (group == "boar") return assign_meat(sim, v, "boar");
    if (group == "meat") return assign_meat(sim, v);
    if (group == "berries") {
        if (!have(sim, "mill")) return false;
        return assign_kind(sim, v, {"berries"});
    }
    if (group == "wood") return assign_resource(sim, v, "wood");
    if (group == "gold") {
        if (!have(sim, "mining_camp", true) && nearest_known(sim, "gold", v.position) && requested.count("mining")) return false;
        return assign_resource(sim, v, "gold");
    }
    if (group == "stone") return assign_resource(sim, v, "stone");
    if (group == "fish") return assign_kind(sim, v, {"fish"});
    if (group == "farm") {
        std::vector<ResourceNode*> farms;
        for (int id : sim.world.resources.order) {
            ResourceNode* n = sim.world.resources.get(id);
            if (n && n->kind == "farm" && n->owner == player && n->amount > 0 && sim.slots_used(n->id, v.id) < 1) farms.push_back(n);
        }
        if (farms.empty()) {
            for (int id : sim.world.resources.order) {
                ResourceNode* n = sim.world.resources.get(id);
                if (n && n->kind == "farm" && n->owner == player && n->amount <= 0 && sim.can_afford(sim.mechanics["resources"]["farm"]["reseed_cost"], player) &&
                    above_floor(sim, sim.mechanics["resources"]["farm"]["reseed_cost"], player)) {
                    if (sim.v11_guard && !sim.node_reachable_from(v.position, *n)) continue;  // v11
                    if (sim.reseed_farm(n->id, player)) return sim.assign_gather(v.id, n->id);
                }
            }
            return false;
        }
        std::stable_sort(farms.begin(), farms.end(), [&](ResourceNode* a, ResourceNode* b) {
            return dist(v.position, a->position) < dist(v.position, b->position);
        });
        int n = 0;
        for (auto* f : farms) {
            if (n >= 3) break;
            ++n;
            if (sim.v11_guard && !sim.node_reachable_from(v.position, *f)) continue;  // v11
            if (sim.assign_gather(v.id, f->id)) return true;
        }
        return false;
    }
    return false;
}

void Policy::assign(Simulation& sim) {
    std::vector<Villager*> idle;
    for (Villager* v : sim.idle_villagers(player))
        if (!is_lurer(v->id)) idle.push_back(v);
    if (idle.empty()) return;
    // v5: this is a fallback chain (meat, then berries, then gold, ...). A refused try is a
    // feasibility probe, not an order the player gives; the accepted try is the order.
    std::vector<Villager*> unplaced;
    for (Villager* v : idle) {
        ++sim.probe_depth;
        bool placed = false;
        for (auto& g : group_order(sim)) {
            if (try_group(sim, *v, g)) {
                placed = true;
                break;
            }
        }
        --sim.probe_depth;
        if (!placed) unplaced.push_back(v);
    }
    // Nobody else is out looking, so one idle villager walks toward the nearest unexplored tile.
    if (!unplaced.empty() && prospect_rule && sim.time >= next_prospect) {
        Villager* cur = prospector >= 0 ? sim.villagers.get(prospector) : nullptr;
        if (!cur || cur->mode != VMode::Flee) {
            for (Villager* stuck : unplaced) {
                Point best = nearest_unexplored(*this, sim, stuck->position);
                if (best.x >= 0 && sim.villager_explore(stuck->id, best)) {
                    prospector = stuck->id;
                    ++prospect_orders;
                    break;
                }
            }
            next_prospect = sim.time + prospect_every;
        }
    }
}

void Policy::resume(Simulation& sim) {
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (!b || b->complete() || b->owner != player) continue;
        bool busy = false;
        for (int vid : sim.villagers.order) {
            Villager* v = sim.villagers.get(vid);
            if (v && v->target_id == b->id && (v->mode == VMode::WalkBuild || v->mode == VMode::Build)) busy = true;
        }
        if (busy) continue;
        // Same score as pick_builder. Not the first villager in creation order.
        Villager* chosen = pick_builder(sim, b->position);
        if (!chosen) continue;
        if (sim.v12_assist && !sim.can_reach_building(chosen->position, *b)) continue;  // v12
        sim.assign_build(chosen->id, b->id);
    }
}

void Policy::set_floors(Simulation& sim) {
    for (double& f : t_floor) f = 0;
    t_market_gold = 0;
    Player& p = pl(sim);
    // v7: gather-order options live on the Player so the engine's assign_nearest can read them.
    p.node_choice = node_choice;
    p.node_pool = node_pool;
    p.ts_tau = ts_tau;
    p.max_drop_distance = max_drop_distance;
    p.fish_radius = fish_radius;
    const Json& research = sim.mechanics["research"];
    const char* next = p.age == "dark" ? "feudal_age" : p.age == "feudal" ? "castle_age" : p.age == "castle" ? "imperial_age" : nullptr;
    if (wonder_reserve && p.age == "imperial" && !wonder_started)
        for (auto& kv : sim.mechanics["buildings"]["wonder"]["cost"].o) t_floor[(int)resource_from(kv.first)] = kv.second.n;
    if (age_bank > 0 && next && research.has(next)) {
        int rank = p.age == "dark" ? 1 : p.age == "feudal" ? 2 : 3;  // 1 Feudal, 2 Castle, 3 Imperial
        int quota = rank == 1 ? feudal_trigger() : rank == 2 ? castle_villager_count : imperial_villager_count;
        bool queued = false;
        for (auto& it : p.queue)
            if (it.kind == next) queued = true;
        if (rank > 3 - age_bank && !queued && static_cast<int>(vils(sim).size()) >= quota && sim.age_requirements_met(next, player))
            for (auto& kv : research[next]["cost"].o) {
                int r = (int)resource_from(kv.first);
                t_floor[r] = std::max(t_floor[r], kv.second.n);
            }
    }
    if (market_gold_floor) {
        if (next && research.has(next)) t_market_gold = research[next]["cost"].num("gold");
        else if (p.age == "imperial" && !wonder_started) t_market_gold = sim.mechanics["buildings"]["wonder"]["cost"].num("gold");
    }
}

void Policy::update(Simulation& sim) {
    if (!initialized) {
        // 17 Nov 2026 (N24, batch nondeterminism): the spending floors are thread-local and init() trains the first villager
        // before set_floors() runs, so that order was checked against the floors the previous game on the same thread ended
        // with. Shipwreck 7000 (all fixes) scored 0.806 alone and 0.633 after a game that ended with the age-bank floor set
        // (Pacific Islands or Chaos Pit, one thread), and which game ran before depended on thread timing. Each game now
        // starts from zero floors, which is what a game played alone, or first on its thread, always had.
        for (double& f : t_floor) f = 0;
        t_market_gold = 0;
        init(sim);
    }
    set_floors(sim);
    micro(sim);
    if (sim.tick % 4 != 0 && sim.tick != last_decision_tick) return;
    last_decision_tick = sim.tick;
    if (sim.v16_unstick) unstick(sim);
    if (sim.v16_camps) satellite_camps(sim);
    if (promisory_saving(sim, 600.0)) release_food_gatherers(sim, 4);  // v15 (Promisory): off food while saving for the Wonder
    // v12 (17 Nov 2026): a start with no scout (Nomad) explored 19% of its own land in an hour. As players do there,
    // one villager scouts for the first 8 minutes once a Town Center is placed: it walks toward the nearest
    // unexplored tile and picks a new one when it arrives or stops.
    if (sim.v12_vscout && !scout_unit(sim) && sim.time < 480 && have(sim, "town_center")) {
        Villager* vs = villager_scout >= 0 ? sim.villagers.get(villager_scout) : nullptr;
        if (!vs || (vs->mode != VMode::Flee && vs->mode != VMode::Idle)) {
            vs = nullptr;
            for (Villager* v : vils(sim))
                if (v->mode == VMode::Idle || v->mode == VMode::Gather) { vs = v; break; }
            villager_scout = vs ? vs->id : -1;
        }
        if (vs && (vs->mode == VMode::Idle || vs->path.empty())) {
            Point t = nearest_unexplored(*this, sim, vs->position);
            if (t.x >= 0) sim.villager_explore(vs->id, t);
        }
    } else if (villager_scout >= 0 && sim.time >= 480) {
        villager_scout = -1;  // back to normal tasking (it is idle and gets a job on the next decision)
    }
    // v6: when the next stage needs gold or stone and none is known, send one villager to look.
    if (prospect_needed && sim.time >= next_need_prospect && have(sim, "town_center", true)) {
        next_need_prospect = sim.time + prospect_every;
        Player& p = pl(sim);
        std::vector<std::string> want;
        if (p.age != "dark") want.push_back("gold");
        if (p.age == "castle" || p.age == "imperial") want.push_back("stone");
        bool missing = false;
        for (auto& k : want) {
            bool known = false;
            for (int id : p.known.order) {
                KnownNode* kn = p.known.get(id);
                if (kn && kn->kind == k && kn->amount > 0) known = true;
            }
            if (!known) missing = true;
        }
        Villager* cur = prospector >= 0 ? sim.villagers.get(prospector) : nullptr;
        if (missing && (!cur || cur->mode != VMode::Flee)) {
            const FogMap& fog = p.fog;
            for (Villager* v : vils(sim)) {
                if (v->mode == VMode::Build || v->mode == VMode::WalkBuild || v->mode == VMode::Aboard || v->mode == VMode::Boarding ||
                    v->mode == VMode::Garrison || is_lurer(v->id) || fog.explored.empty())
                    continue;
                Point best = nearest_unexplored(*this, sim, v->position);
                if (best.x >= 0 && sim.villager_explore(v->id, best)) {
                    prospector = v->id;
                    ++prospect_orders;
                }
                break;
            }
        }
    }
    production(sim);
    buildings(sim);
    if (auto_macro) research_eco_techs(sim);
    fight(sim);
    manage_sheep(sim);
    assign(sim);
    resume(sim);
    // Python order: _macro (auto_macro) runs before _place_age_buildings; the ActionEco path places first.
    if (!auto_macro) place_blocking_age_buildings(sim);
    if (auto_macro) macro_plan(sim);
    else {
        if (go_wonder && (pl(sim).age == "castle" || pl(sim).age == "imperial")) stone_camp_for_wonder(sim);
        if (go_wonder && pl(sim).age == "imperial") place_wonder(sim);
        place_extra_town_centers(sim);
    }
    if (!have(sim, "town_center")) ensure_first_tc(sim);
    if (auto_macro) place_blocking_age_buildings(sim);
    gather_for_next_age(sim);
}

bool Policy::legal(Simulation& sim, const std::string& action) {
    Player& p = pl(sim);
    // Let the settlement controller land and finish the first Town Center
    // before macro orders can spend its wood or divert builders.
    if (!sim.legacy_gather_reach && sim.world.start_transports > 0 && !have(sim, "town_center", true))
        return action == "noop";
    double wood = p.stock[(int)Resource::Wood];
    if (action == "noop" || action == "priority_balanced" || action.rfind("priority_", 0) == 0) return true;
    auto any_kind = [&](const std::string& k) {
        for (int id : p.known.order) {
            KnownNode* n = p.known.get(id);
            if (n && n->kind == k) return true;
        }
        return false;
    };
    auto queued = [&](const std::string& name) {
        if (p.techs.count(name)) return true;
        for (auto& it : p.queue)
            if (it.kind == name) return true;
        for (auto& it : p.side_queue)
            if (it.kind == name) return true;
        return false;
    };
    if (action == "lumber_camp") {
        bool inc = false;
        for (int id : sim.world.buildings.order) {
            Building* b = sim.world.buildings.get(id);
            if (b && b->kind == "lumber_camp" && !b->complete() && b->owner == player) inc = true;
        }
        return wood >= 100 && count_b(sim, "lumber_camp") < max_camps && !inc && any_kind("wood");
    }
    if (action == "mill") {
        bool berries = any_kind("berries");
        int mills = count_b(sim, "mill");
        return (wood >= 100 && berries) || (wood >= 100 && mills == 0 && p.age != "dark");
    }
    if (action == "mining_camp") {
        bool ore = false;
        for (int id : p.known.order) {
            KnownNode* n = p.known.get(id);
            if (n && (n->kind == "gold" || n->kind == "stone")) ore = true;
        }
        return wood >= 100 && ore;
    }
    if (action == "barracks") return wood >= 175 && !have(sim, "barracks");
    if (action == "farm") {
        bool inc = false;
        for (int id : sim.world.buildings.order) {
            Building* b = sim.world.buildings.get(id);
            if (b && b->kind == "farm" && !b->complete() && b->owner == player) inc = true;
        }
        return wood >= 60 && have(sim, "mill", true) && !inc;
    }
    if (action == "loom") return p.stock[(int)Resource::Gold] >= 50 && !queued("loom");
    if (action == "eco_tech") {
        if (p.age == "dark") return false;
        for (const char* t : {"double_bit_axe", "wheelbarrow"}) {
            const Json& spec = sim.mechanics["research"][t];
            std::string bld = spec.has("building") ? spec["building"].s : "town_center";
            bool bld_ok = bld == "town_center" || have(sim, "lumber_camp", true);
            if (!queued(t) && sim.can_afford(spec["cost"], player) && bld_ok) return true;
        }
        return false;
    }
    if (action == "research_double_bit_axe" || action == "research_wheelbarrow") {
        std::string t = action.substr(9);
        const Json& spec = sim.mechanics["research"][t];
        std::string bld = spec.has("building") ? spec["building"].s : "town_center";
        return p.age != "dark" && !queued(t) && sim.can_afford(spec["cost"], player) && (bld == "town_center" || have(sim, bld, true));
    }
    if (action.rfind("build_", 0) == 0) {
        std::string kind = action.substr(6);
        const Json& spec = sim.mechanics["buildings"][kind];
        std::string need_age = spec.has("age") ? spec["age"].s : "dark";
        auto rank = [](const std::string& a) { return a == "dark" ? 0 : a == "feudal" ? 1 : a == "castle" ? 2 : 3; };
        if (rank(p.age) < rank(need_age)) return false;
        if (spec.has("requires"))
            for (const Json& r : spec["requires"].a)
                if (!have(sim, r.s, true)) return false;
        if (!sim.can_afford(spec["cost"], player)) return false;
        for (int id : sim.world.buildings.order) {
            Building* b = sim.world.buildings.get(id);
            if (b && b->kind == kind && !b->complete() && b->owner == player) return false;
        }
        return true;
    }
    if (action == "age_building") return !next_age_building(*this, sim).empty();
    if (action == "age_up") {
        std::string name;
        if (p.age == "dark") name = "feudal_age";
        else if (p.age == "feudal") name = "castle_age";
        else if (p.age == "castle") name = "imperial_age";
        else return false;
        return age_pending.empty() && sim.age_requirements_met(name, player) && !queued(name);
    }
    if (action == "train_villager")
        return sim.can_afford(sim.mechanics["villager"]["cost"], player) && sim.pop_reserved(player) < sim.pop_cap(player);
    if (action == "house") return wood >= 25;
    if (action == "dock") {
        Point site;
        // Afford the dock, and fail only when no dock tile exists. No separate water-bitmap check.
        return sim.can_afford(sim.mechanics["buildings"]["dock"]["cost"], player) && sim.find_dock_site(player, site);
    }
    if (action == "scout") {
        Unit* scout = scout_unit(sim);
        if (!scout || !(scout->hp > 0) || !sim.fog_enabled) return false;
        return pl(sim).fog.explored_fraction() < 1.0;
    }
    if (action == "water_scout") {
        for (int id : sim.units.order) {
            Unit* u = sim.units.get(id);
            if (u && u->owner == player && u->hp > 0 && (u->kind == "fishing_ship" || u->kind == "transport_ship"))
                return true;
        }
        return false;
    }
    if (action == "push_deer") {
        if (!deer_push) return false;
        Unit* scout = scout_unit(sim);
        if (!scout || !(scout->hp > 0)) return false;
        Point tc = sim.tc_center(player);
        for (int id : pl(sim).known.order) {
            KnownNode* k = pl(sim).known.get(id);
            if (k && k->kind == "deer" && k->alive && k->amount > 0 && dist(k->position(), tc) > deer_push_distance) return true;
        }
        return false;
    }
    if (action == "sheep_scout" || action == "sheep_to_tc" || action == "sheep_away") {
        for (int id : sim.owned_sheep(player)) {
            ResourceNode* s = sim.world.resources.get(id);
            if (s && s->alive && s->mode != "aboard") return true;
        }
        return false;
    }
    if (action == "garrison") {
        for (Villager* v : vils(sim))
            if (v->mode != VMode::Garrison) return true;
        return false;
    }
    if (action == "ungarrison") {
        Building* tc = sim.world.buildings.get(p.tc_id);
        return tc && tc->garrison.size() > 0;
    }
    if (action == "attack_animal") {
        for (int id : p.known.order) {
            KnownNode* n = p.known.get(id);
            if (n && (n->kind == "boar" || n->kind == "deer" || n->kind == "wolf")) return true;
        }
        for (int id : sim.units.order) {
            Unit* u = sim.units.get(id);
            if (u && u->kind == "wolf") return true;
        }
        return false;
    }
    if (action == "extra_tc")
        return (p.age == "castle" || p.age == "imperial") && sim.can_afford(sim.building_cost("town_center", player), player);
    if (action == "delete_building") {
        for (int id : sim.world.buildings.order) {
            Building* b = sim.world.buildings.get(id);
            if (b && b->owner == player && b->complete() && b->kind != "town_center") return true;
        }
        return false;
    }
    if (action == "fishing_ship") {
        if (!sim.completed_kind(player, "dock")) return false;
        if (!sim.can_afford(sim.mechanics["extensions"][action]["cost"], player)) return false;
        return sim.population(player) + static_cast<int>(p.dock_queue.size()) < sim.pop_cap(player);
    }
    if (action == "transport_ship") {
        // Legal when the ship can be paid for and a dock site exists. A missing house tile is not required.
        Point site;
        if (!sim.find_dock_site(player, site)) return false;
        if (sim.completed_kind(player, "dock"))
            return sim.can_afford(sim.mechanics["extensions"]["transport_ship"]["cost"], player);
        return sim.can_afford(sim.mechanics["extensions"]["transport_ship"]["cost"], player) &&
               sim.can_afford(sim.mechanics["buildings"]["dock"]["cost"], player);
    }
    if (action == "trade_cart") {
        return sim.completed_kind(player, "market") &&
               sim.can_afford(sim.mechanics["extensions"]["trade_cart"]["cost"], player);
    }
    if (action == "board_transport") {
        // An owned transport does not use ferry_wait_villagers. The seat count is ferry_passengers.
        if (have(sim, "town_center") &&
            (ferry_passengers <= 0 || static_cast<int>(vils(sim).size()) < ferry_wait_villagers))
            return false;
        int cap = sim.transport_capacity();
        int limit = std::min(ferry_passengers, cap);
        bool room = false;
        for (int id : sim.units.order) {
            Unit* u = sim.units.get(id);
            if (u && u->owner == player && u->kind == "transport_ship" && u->passenger_count() < limit) room = true;
        }
        if (!room) return false;
        for (Villager* v : vils(sim))
            if (v->mode != VMode::Aboard) return true;
        for (int sid : sim.owned_sheep(player)) {
            ResourceNode* s = sim.world.resources.get(sid);
            if (s && s->alive && s->mode != "aboard") return true;
        }
        return false;
    }
    if (action == "unload_transport") {
        for (int id : sim.units.order) {
            Unit* u = sim.units.get(id);
            if (u && u->owner == player && u->kind == "transport_ship" && u->has_passengers()) return true;
        }
        return false;
    }
    if (action == "stone_wall")
        return p.stock[(int)Resource::Stone] + 1e-9 >= sim.mechanics["buildings"]["stone_wall"]["cost"].num("stone");
    if (action.rfind("market_", 0) == 0) {
        std::string side, resource;
        int clicks = 1;
        if (!market_order(action, side, resource, clicks)) return false;
        return sim.completed_kind(player, "market") && sim.market_price.count(resource) > 0;
    }
    if (action == "closer_dropoff") {
        double best = -1;
        for (int id : p.known.order) {
            KnownNode* node = p.known.get(id);
            if (!node || node->amount <= 0) continue;
            std::string camp;
            if (node->kind == "wood") camp = "lumber_camp";
            else if (node->kind == "berries") camp = "mill";
            else if (node->kind == "gold" || node->kind == "stone") camp = "mining_camp";
            else if (node->kind == "fish") camp = "dock";
            else continue;
            if (wood < sim.mechanics["buildings"][camp]["cost"].num("wood")) continue;
            double d = dropoff_distance(sim, node->kind, node->position());
            if (d >= 8.0 && d > best) best = d;
        }
        return best >= 8.0;
    }
    if (action == "wonder")
        return p.age == "imperial" && !wonder_started && sim.can_afford(sim.mechanics["buildings"]["wonder"]["cost"], player);
    return false;
}

static std::string next_age_building(Policy& pol, Simulation& sim) {
    Player& p = sim.players[pol.player];
    if (civ_table().at(p.civ).no_age_buildings) return "";  // Khmer: no age building needed (v6)
    const Json& req = sim.mechanics["age_requirements"];
    double wood = p.stock[(int)Resource::Wood];
    std::unordered_set<std::string> pending, have;
    for (int id : sim.world.buildings.order) {
        Building* b = sim.world.buildings.get(id);
        if (!b || b->owner != pol.player) continue;
        have.insert(b->kind);
        if (!b->complete()) pending.insert(b->kind);
    }
    const Json* pool = nullptr;
    std::vector<std::string> choices;
    if (p.age == "dark") {
        pool = &req["feudal_age"]["any_two_of"];
        choices = {"lumber_camp", "mill", "mining_camp", "barracks"};
    } else if (p.age == "feudal") {
        pool = &req["castle_age"]["any_two_of"];
        choices = {"market", "blacksmith", "stable", "archery_range"};
    } else if (p.age == "castle") {
        pool = &req["imperial_age"]["any_two_of"];
        choices = {"university", "monastery"};
    } else return "";
    int n = 0;
    for (auto& x : pool->a)
        if (have.count(x.s)) ++n;
    if (n >= 2) return "";
    for (auto& kind : choices) {
        if (have.count(kind) || pending.count(kind)) continue;
        const Json& spec = sim.mechanics["buildings"][kind];
        if (spec.has("requires")) {
            bool ok = true;
            for (auto& r : spec["requires"].a)
                if (!have.count(r.s)) ok = false;
            if (!ok) continue;
        }
        if (wood >= spec["cost"]["wood"].n) return kind;
    }
    return "";
}


bool Policy::execute(Simulation& sim, const std::string& action) {
    if (action == "age_building") {
        if (next_age_building(*this, sim).empty()) return false;
    } else if (!legal(sim, action)) {
        return false;
    }
    if (action == "noop") return true;
    if (action.rfind("priority_", 0) == 0) {
        priority = action.substr(std::string("priority_").size());
        rebalance(sim, rebalance_count);
        return true;
    }
    Point tc = sim.tc_center(player);
    Player& p = pl(sim);
    if (action == "lumber_camp") {
        std::vector<KnownNode*> wood;
        for (int id : p.known.order) {
            KnownNode* k = p.known.get(id);
            if (k && k->kind == "wood" && k->amount > 0) wood.push_back(k);
        }
        std::stable_sort(wood.begin(), wood.end(), [&](KnownNode* a, KnownNode* b) {
            bool fa = dropoff_distance(sim, "wood", a->position()) < 6.0;
            bool fb = dropoff_distance(sim, "wood", b->position()) < 6.0;
            if (fa != fb) return fa < fb;
            return dist(a->position(), tc) < dist(b->position(), tc);
        });
        return !wood.empty() && build(sim, "lumber_camp", wood[0]->position(), 1) >= 0;
    }
    if (action == "mill") {
        KnownNode* berries = nearest_known(sim, "berries", tc);
        Point near = berries ? berries->position() : tc;
        return build(sim, "mill", near, 1) >= 0;
    }
    if (action == "mining_camp") {
        KnownNode* gold = nearest_known(sim, "gold", tc);
        if (!gold) gold = nearest_known(sim, "stone", tc);
        return gold && build(sim, "mining_camp", gold->position(), 1) >= 0;
    }
    if (action == "barracks") return build(sim, "barracks", tc, 1) >= 0;
    if (action == "farm") {
        Building* mill = nullptr;
        for (int id : sim.world.buildings.order) {
            Building* b = sim.world.buildings.get(id);
            if (b && b->kind == "mill" && b->owner == player && b->complete()) {
                mill = b;
                break;
            }
        }
        int have_n = count_b(sim, "farm");
        Point center = (mill && have_n % 2 == 0) ? mill->center() : tc;
        return place_one_farm(sim, center, 10);
    }
    if (action == "loom") return research_if_ready(sim,"loom", player);
    if (action == "eco_tech") return research_if_ready(sim,"double_bit_axe", player) || research_if_ready(sim,"wheelbarrow", player);
    if (action == "research_double_bit_axe" || action == "research_wheelbarrow") return research_if_ready(sim,action.substr(9), player);
    if (action.rfind("build_", 0) == 0) return build(sim, action.substr(6), tc, 1) >= 0;
    if (action == "age_building") {
        std::string kind = next_age_building(*this, sim);
        if (kind.empty()) return false;
        Point near = tc;
        if (kind == "lumber_camp" || kind == "mill" || kind == "mining_camp") {
            std::string res = kind == "lumber_camp" ? "wood" : kind == "mill" ? "berries" : "gold";
            KnownNode* node = nearest_known(sim, res, tc);
            if (!node) return false;
            near = node->position();
        }
        return build(sim, kind, near, 1) >= 0;
    }
    if (action == "age_up") {
        std::string name = p.age == "dark" ? "feudal_age" : p.age == "feudal" ? "castle_age" : "imperial_age";
        if (research_if_ready(sim,name, player)) return true;
        age_pending = name;
        age_pending_since = sim.time;
        return true;
    }
    if (action == "train_villager") return train_villager_if_ready(sim,player);
    if (action == "house") return build(sim, "house", tc, 1) >= 0;
    if (action == "scout") {
        Unit* unit = scout_unit(sim);
        if (!unit || !explore_chosen(*this, sim, unit)) return false;
        scout_job = "explore";
        return true;
    }
    if (action == "water_scout") {
        Unit* ship = nullptr;
        for (int id : sim.units.order) {
            Unit* u = sim.units.get(id);
            if (!u || u->owner != player || !(u->hp > 0)) continue;
            if (u->kind != "fishing_ship" && u->kind != "transport_ship") continue;
            if (!ship || (u->kind == "fishing_ship" && ship->kind != "fishing_ship") ||
                (u->kind == ship->kind && u->id < ship->id))
                ship = u;
        }
        return ship && sim.order_water_scout(ship->id);
    }
    if (action == "push_deer") {
        Unit* unit = scout_unit(sim);
        if (!unit) return false;
        Point tc = sim.tc_center(player);
        bool any = false;
        for (int id : p.known.order) {
            KnownNode* k = p.known.get(id);
            if (k && k->kind == "deer" && k->alive && k->amount > 0 && dist(k->position(), tc) > deer_push_distance) any = true;
        }
        if (!any) return false;
        push_distant_deer(*this, sim, unit);
        scout_job = "push_deer";
        scout_phase = "second";
        return true;
    }
    if (action == "sheep_scout" || action == "sheep_to_tc" || action == "sheep_away") {
        ResourceNode* sheep = nullptr;
        for (int id : sim.owned_sheep(player)) {
            ResourceNode* s = sim.world.resources.get(id);
            if (s && s->alive && s->mode != "aboard") {
                sheep = s;
                break;
            }
        }
        if (!sheep) return false;
        if (action == "sheep_to_tc") {
            // v11: the TC's centre tile is inside the building, so this order was always refused; aim at a
            // walkable tile next to the Town Center that the sheep can reach.
            if (sim.v11_guard)
                if (Building* tcb = sim.completed_kind(player, "town_center"))
                    for (Point pt : adjacent_tiles(building_tiles(*tcb)))
                        if (sim.world.walkable(pt) && sim.reachable(sheep->position, pt)) return sim.move_sheep(sheep->id, pt, player);
            return sim.move_sheep(sheep->id, tc, player);
        }
        if (action == "sheep_away") return sim.move_sheep(sheep->id, Point{tc.x + 8, tc.y}, player);
        Point tgt = nearest_unexplored(*this, sim, sheep->position);
        return tgt.x >= 0 && sim.move_sheep(sheep->id, tgt, player);
    }
    if (action == "garrison") {
        Villager* v = pick_garrison(sim);
        return v && sim.garrison(v->id);
    }
    if (action == "ungarrison") {
        Building* town = sim.world.buildings.get(p.tc_id);
        if (!town || town->garrison.size() == 0) return false;
        return sim.ungarrison(town->garrison.order.front());
    }
    if (action == "attack_animal") {
        // First villager in creation order who is not garrisoned. villagers.order
        // is that order. This action does not use the builder score or the
        // small-island nearest sort.
        Villager* v = nullptr;
        for (Villager* cand : vils(sim))
            if (cand->mode != VMode::Garrison) {
                v = cand;
                break;
            }
        if (!v) return false;
        for (int id : p.known.order) {
            KnownNode* n = p.known.get(id);
            if (n && n->kind == "boar") return sim.attack(v->id, n->id);
        }
        for (int id : sim.units.order) {
            Unit* u = sim.units.get(id);
            if (u && u->kind == "wolf") return sim.attack(v->id, u->id);
        }
        return false;
    }
    if (action == "delete_building") {
        int chosen = -1;
        for (int id : sim.world.buildings.order) {
            Building* b = sim.world.buildings.get(id);
            if (!b || b->owner != player || !b->complete() || b->kind == "town_center") continue;
            if (chosen < 0 || (b->kind == "farm" && sim.world.buildings.get(chosen)->kind != "farm") ||
                (b->kind == sim.world.buildings.get(chosen)->kind && id < chosen))
                chosen = id;
        }
        return chosen >= 0 && sim.delete_building(chosen);
    }
    if (action == "extra_tc") {
        // An extra Town Center is one beyond the first. The builder is pick_builder.
        Point site{tc.x + 6, tc.y};
        Villager* v = pick_builder(sim, site);
        return v && sim.construct("town_center", site, {v->id}, player) >= 0;
    }
    if (action == "dock") {
        Point site;
        if (!sim.find_dock_site(player, site)) return false;
        Villager* b = pick_builder(sim, site);
        return b && sim.construct("dock", site, {b->id}, player) >= 0;
    }
    if (action == "transport_ship") {
        if (!sim.completed_kind(player, "dock")) {
            Point site;
            if (!sim.find_dock_site(player, site)) return false;
            Villager* b = pick_builder(sim, site);
            return b && sim.construct("dock", site, {b->id}, player) >= 0;
        }
        return sim.queue_dock_unit(action, player);
    }
    if (action == "fishing_ship" || action == "trade_cart")
        return sim.queue_dock_unit(action, player);
    if (action == "board_transport") {
        int cap = sim.transport_capacity();
        int seats = std::min(ferry_passengers, cap);
        Unit* ship = nullptr;
        int fewest = seats;
        double nearest = 1e300;
        Point tc = sim.tc_center(player);
        for (int id : sim.units.order) {
            Unit* u = sim.units.get(id);
            if (!u || u->owner != player || u->kind != "transport_ship") continue;
            int n = u->passenger_count();
            if (n >= seats) continue;
            double d = dist(u->position, tc);
            if (!ship || n < fewest || (n == fewest && d < nearest)) {
                ship = u;
                fewest = n;
                nearest = d;
            }
        }
        if (!ship) return false;
        std::vector<Villager*> waiting;
        for (Villager* v : vils(sim))
            if (v->mode != VMode::Aboard && v->mode != VMode::Boarding) waiting.push_back(v);
        std::sort(waiting.begin(), waiting.end(), [&](Villager* a, Villager* b) {
            return dist(a->position, ship->position) < dist(b->position, ship->position);
        });
        int ordered = transport_seats_reserved(sim, *ship);
        bool moved = false;
        for (Villager* villager : waiting) {
            if (ordered >= seats) break;
            if (sim.approach_transport(ship->id, villager->id)) {
                moved = true;
                ++ordered;
            }
        }
        Unit* scout = nullptr;
        for (int id : sim.units.order) {
            Unit* u = sim.units.get(id);
            if (u && u->owner == player && u->kind == "scout" && u->hp > 0 && u->mode != "aboard" &&
                u->mode != "boarding")
                scout = u;
        }
        if (scout && transport_seats_reserved(sim, *ship) < cap) {
            if (sim.approach_transport_unit(ship->id, scout->id)) moved = true;
        }
        if (board_owned_herdables(sim, *ship, player, cap)) moved = true;
        return moved;
    }
    if (action == "unload_transport") {
        for (int id : sim.units.order) {
            Unit* u = sim.units.get(id);
            if (u && u->owner == player && u->kind == "transport_ship" && u->has_passengers())
                return sim.order_unload(u->id);
        }
        return false;
    }
    if (action == "stone_wall") return build(sim, "stone_wall", tc, 1) >= 0;
    if (action.rfind("market_", 0) == 0) {
        std::string side, resource;
        int clicks = 1;
        if (!market_order(action, side, resource, clicks)) return false;
        return market_if_ready(sim, player,resource, side, clicks);
    }
    if (action == "closer_dropoff") {
        KnownNode* best = nullptr;
        double best_d = -1;
        std::string best_camp;
        for (int id : p.known.order) {
            KnownNode* node = p.known.get(id);
            if (!node || node->amount <= 0) continue;
            std::string camp;
            if (node->kind == "wood") camp = "lumber_camp";
            else if (node->kind == "berries") camp = "mill";
            else if (node->kind == "gold" || node->kind == "stone") camp = "mining_camp";
            else if (node->kind == "fish") camp = "dock";
            else continue;
            if (p.stock[(int)Resource::Wood] < sim.mechanics["buildings"][camp]["cost"].num("wood")) continue;
            double d = dropoff_distance(sim, node->kind, node->position());
            if (d >= 8.0 && d > best_d) {
                best_d = d;
                best = node;
                best_camp = camp;
            }
        }
        return best && build(sim, best_camp, best->position(), 0) >= 0;
    }
    if (action == "wonder") return start_wonder(sim);
    return false;
}

void Policy::rebalance(Simulation& sim, int k) {
    // Clears the gather task on up to k villagers. "Idle" here is that clear:
    // mode Idle, no target, no path. There is no timer. assign() in update()
    // gives the new resource on the next decision. The villagers are the first
    // matches in creation order (villagers.order), not the nearest and not a draw.
    std::vector<std::string> groups;
    if (priority == "food") groups = {"meat", "berries", "farm"};
    else if (priority == "wood") groups = {"wood"};
    else if (priority == "gold") groups = {"gold"};
    else if (priority == "hunt") groups = {"meat"};
    else if (priority == "boar") groups = {"boar"};
    else if (priority == "berries") groups = {"berries"};
    else if (priority == "farm") groups = {"farm"};
    else if (priority == "fish") groups = {"fish"};
    else return;
    std::unordered_set<std::string> wanted;
    for (auto& g : groups) {
        if (g == "meat") {
            wanted.insert("sheep");
            wanted.insert("boar");
            wanted.insert("deer");
        } else if (g == "boar") {
            wanted.insert("boar");
        } else {
            wanted.insert(g);
        }
    }
    std::vector<Villager*> movable;
    for (Villager* v : vils(sim)) {
        if (v->mode != VMode::Gather || v->carried_amount >= rebalance_carry_limit || is_lurer(v->id)) continue;
        ResourceNode* node = v->target_id >= 0 ? sim.world.resources.get(v->target_id) : nullptr;
        if (node && !wanted.count(node->kind)) movable.push_back(v);
    }
    int n = std::min(k, static_cast<int>(movable.size()));
    for (int i = 0; i < n; ++i) {
        movable[i]->mode = VMode::Idle;
        movable[i]->target_id = -1;
        movable[i]->path.clear();
        movable[i]->resume_resource_id = -1;
    }
}

std::vector<double> macro_features(MacroEnv& env) {
    Simulation& sim = env.sim;
    const Policy& pol = env.pol;
    const int pid = pol.player;
    const Player& pl = sim.players[pid];
    int n = 0;
    for (int id : sim.villagers.order)
        if (const Villager* v = sim.villagers.get(id); v && v->owner == pid) ++n;
    int age = pl.age == "feudal" ? 1 : pl.age == "castle" ? 2 : pl.age == "imperial" ? 3 : 0;
    auto workers = [&](const std::vector<std::string>& kinds) { return sim.workers_on(pid, kinds); };
    int farms = 0;
    bool lumber = false, mill = false, mine = false, barracks = false;
    for (int id : sim.world.buildings.order) {
        const Building* b = sim.world.buildings.get(id);
        if (!b || b->owner != pid) continue;
        if (b->kind == "farm") ++farms;
        if (!b->complete()) continue;
        if (b->kind == "lumber_camp") lumber = true;
        if (b->kind == "mill") mill = true;
        if (b->kind == "mining_camp") mine = true;
        if (b->kind == "barracks") barracks = true;
    }
    double priority = 0;
    if (pol.priority == "food") priority = 0.25;
    else if (pol.priority == "wood") priority = 0.5;
    else if (pol.priority == "gold") priority = 0.75;
    bool queued = !pl.queue.empty();
    bool age_q = queued && pl.queue.front().kind.size() >= 4 && pl.queue.front().kind.rfind("_age") == pl.queue.front().kind.size() - 4;
    return {
        1.0,
        pl.stock[0] / 500.0, pl.stock[1] / 500.0, pl.stock[2] / 500.0, pl.stock[3] / 500.0,
        n / 60.0,
        (sim.pop_cap(pid) - sim.pop_reserved(pid)) / 10.0,
        (age == 0) ? 1.0 : 0.0, (age == 1) ? 1.0 : 0.0, (age == 2) ? 1.0 : 0.0, (age == 3) ? 1.0 : 0.0,
        sim.time / env.horizon,
        workers({"sheep", "boar", "deer"}) / 10.0,
        workers({"berries"}) / 8.0,
        workers({"wood"}) / 20.0,
        workers({"gold"}) / 10.0,
        workers({"farm"}) / 15.0,
        farms / 10.0,
        lumber ? 1.0 : 0.0, mill ? 1.0 : 0.0, mine ? 1.0 : 0.0, barracks ? 1.0 : 0.0,
        pl.techs.count("loom") ? 1.0 : 0.0,
        queued ? 1.0 : 0.0,
        age_q ? 1.0 : 0.0,
        sim.idle_villagers(pid).size() / 10.0,
        priority,
    };
}

bool valid_macro_observation_version(const std::string& version) {
    return version == "v1" || version == "v2" || version == "v2_priority" ||
           version == "v3" || version == "v3_priority";
}

std::vector<const char*> macro_observation_names(const std::string& version) {
    if (!valid_macro_observation_version(version))
        throw std::runtime_error("Unknown observation version: " + version);
    std::vector<const char*> names = {
        "intercept", "food_stock_over_500", "wood_stock_over_500", "gold_stock_over_500", "stone_stock_over_500",
        "villagers_over_60", "free_pop_over_10", "dark", "feudal", "castle", "imperial", "elapsed_fraction",
        "hunt_workers_over_10", "berry_workers_over_8", "wood_workers_over_20", "gold_workers_over_10",
        "farm_workers_over_15", "farms_over_10", "has_lumber_camp", "has_mill", "has_mining_camp",
        "has_barracks", "loom", "tc_queue_nonempty", "tc_queued_age", "idle_villagers_over_10", "economy_priority"
    };
    if (version == "v1") return names;
    names[12] = "sheep_workers";
    names[18] = "completed_lumber_camps";
    names[19] = "completed_mills";
    names[20] = "completed_mining_camps";
    names[21] = "completed_barracks";
    names[23] = "busy_town_centers";
    names.pop_back();  // remove ordinal economy_priority
    for (const char* name : {"boar_workers", "deer_workers", "stone_workers", "shore_fish_workers",
                             "active_fishing_ships", "completed_town_centers"})
        names.push_back(name);
    if (version == "v3" || version == "v3_priority") {
        for (const char* name : dropoff_access_feature_names()) names.push_back(name);
    }
    if (version == "v2_priority" || version == "v3_priority") {
        for (const char* name : {"priority_balanced", "priority_food", "priority_wood", "priority_gold"})
            names.push_back(name);
    }
    return names;
}

std::vector<double> macro_observation_scales(const std::string& version) {
    if (!valid_macro_observation_version(version))
        throw std::runtime_error("Unknown observation version: " + version);
    std::vector<double> scales = {
        1.0, 500.0, 500.0, 500.0, 500.0,
        60.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        10.0, 8.0, 20.0, 10.0,
        15.0, 10.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 10.0, 1.0
    };
    if (version == "v1") return scales;
    scales[12] = 1.0;  // sheep_workers raw count
    scales.pop_back(); // remove ordinal economy_priority
    for (int i = 0; i < 6; ++i) scales.push_back(1.0);
    if (version == "v3" || version == "v3_priority") {
        scales.insert(scales.end(), dropoff_access_feature_names().size(), 1.0);
    }
    if (version == "v2_priority" || version == "v3_priority") {
        scales.insert(scales.end(), 4, 1.0);
    }
    return scales;
}

std::vector<double> macro_observation(MacroEnv& env, const std::string& version) {
    if (!valid_macro_observation_version(version))
        throw std::runtime_error("Unknown observation version: " + version);
    auto values = macro_features(env);
    if (version == "v1") return values;
    Simulation& sim = env.sim;
    const int pid = env.pol.player;
    std::fill(values.begin() + 18, values.begin() + 22, 0.0);
    int active_ships = 0;
    for (int id : sim.world.buildings.order) {
        const auto* b = sim.world.buildings.get(id);
        if (!b || b->owner != pid || !b->complete()) continue;
        if (b->kind == "lumber_camp") ++values[18];
        else if (b->kind == "mill") ++values[19];
        else if (b->kind == "mining_camp") ++values[20];
        else if (b->kind == "barracks") ++values[21];
    }
    for (int id : sim.units.order) {
        const auto* u = sim.units.get(id);
        if (u && u->owner == pid && u->hp > 0 && u->kind == "fishing_ship" && u->mode == "fish")
            ++active_ships;
    }
    values[12] = sim.workers_on(pid, {"sheep"});
    sim.tc(pid);
    values[23] = sim.busy_town_centers(pid);
    bool any_age_q = false;
    const Player& pl = sim.players[pid];
    auto has_age_front = [](const std::vector<ProdItem>& q) {
        return !q.empty() && q.front().kind.size() >= 4 && q.front().kind.rfind("_age") == q.front().kind.size() - 4;
    };
    if (values[23] > 0) {
        if (const Building* primary = sim.world.buildings.get(pl.tc_id);
            primary && primary->owner == pid && primary->kind == "town_center" && primary->complete()) {
            any_age_q = any_age_q || has_age_front(pl.queue);
        }
        for (const auto& kv : pl.town_queues) {
            if (kv.first == pl.tc_id) continue;
            const Building* center = sim.world.buildings.get(kv.first);
            if (center && center->owner == pid && center->kind == "town_center" && center->complete())
                any_age_q = any_age_q || has_age_front(kv.second);
        }
    }
    values[24] = any_age_q ? 1.0 : 0.0;
    values.pop_back();  // remove ordinal economy_priority
    values.push_back(sim.workers_on(pid, {"boar"}));
    values.push_back(sim.workers_on(pid, {"deer"}));
    values.push_back(sim.workers_on(pid, {"stone"}));
    values.push_back(sim.workers_on(pid, {"fish"}));
    values.push_back(active_ships);
    values.push_back(sim.completed_town_centers(pid));
    if (version == "v3" || version == "v3_priority") {
        for (double distance : dropoff_access_features(sim, pid)) values.push_back(distance);
    }
    if (version == "v2_priority" || version == "v3_priority") {
        const std::string& pr = env.pol.priority;
        const bool is_food = (pr == "food");
        const bool is_wood = (pr == "wood");
        const bool is_gold = (pr == "gold");
        const bool is_bal  = (!is_food && !is_wood && !is_gold);
        values.push_back(is_bal ? 1.0 : 0.0);
        values.push_back(is_food ? 1.0 : 0.0);
        values.push_back(is_wood ? 1.0 : 0.0);
        values.push_back(is_gold ? 1.0 : 0.0);
    }
    return values;
}

const std::vector<const char*>& dropoff_access_feature_names() {
    static const std::vector<const char*> names = {
        "food_workers", "food_unreachable", "food_dropoff_mean", "food_dropoff_median", "food_dropoff_p90",
        "wood_workers", "wood_unreachable", "wood_dropoff_mean", "wood_dropoff_median", "wood_dropoff_p90",
        "gold_workers", "gold_unreachable", "gold_dropoff_mean", "gold_dropoff_median", "gold_dropoff_p90",
        "stone_workers", "stone_unreachable", "stone_dropoff_mean", "stone_dropoff_median", "stone_dropoff_p90",
    };
    return names;
}

static int access_group(const std::string& kind) {
    if (kind == "wood") return 1;
    if (kind == "gold") return 2;
    if (kind == "stone") return 3;
    if (kind == "sheep" || kind == "boar" || kind == "deer" || kind == "berries" || kind == "farm" || kind == "fish")
        return 0;
    return -1;
}

static bool building_drops(const Simulation& sim, const std::string& building, const std::string& resource) {
    const Json& spec = sim.mechanics["buildings"][building];
    if (!spec.has("dropoff")) return false;
    for (const Json& item : spec["dropoff"].a)
        if (item.s == resource) return true;
    return false;
}

// Shortest deposit walk. Fog uses explored tiles only, so an unseen shortcut
// cannot change the distance when its hidden terrain changes.
static std::optional<double> dropoff_walk(Simulation& sim, const Villager& villager, const std::string& resource,
                                          const std::vector<uint8_t>* unseen) {
    double best = 1e300;
    for (int id : sim.world.buildings.order) {
        const Building* building = sim.world.buildings.get(id);
        if (!building || building->owner != villager.owner || !building->complete()) continue;
        if (!building_drops(sim, building->kind, resource)) continue;
        const double x0 = building->position.x, y0 = building->position.y;
        const double x1 = x0 + building->width - 1, y1 = y0 + building->height - 1;
        const Point edge = closest_on_tiles(villager.position, x0, y0, x1, y1);
        if (sim.drop_edge >= 0) {
            if (dist(villager.position, edge) <= sim.drop_edge + 1e-9) return 0.0;
        } else {
            for (Point tile : building_tiles(*building))
                if (dist(villager.position, tile) <= 1.5) return 0.0;
        }
        std::vector<Point> path = find_path(sim.world, villager.position, adjacent_tiles(building_tiles(*building)), -1, unseen);
        if (path.empty()) continue;
        if (sim.drop_edge >= 0) {
            const Point stand = path.back();
            const Point fin = approach_point(stand, closest_on_tiles(stand, x0, y0, x1, y1), sim.drop_edge * 0.5);
            if (fin.x != stand.x || fin.y != stand.y) path.push_back(fin);
        }
        double distance = 0;
        Point previous = villager.position;
        for (Point next : path) {
            distance += dist(previous, next);
            previous = next;
        }
        best = std::min(best, distance);
    }
    if (!(best < 1e299)) return std::nullopt;
    return best;
}

static double access_median(std::vector<double> values) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    const int n = static_cast<int>(values.size());
    if (n % 2) return values[n / 2];
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

static double access_p90(std::vector<double> values) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    const int n = static_cast<int>(values.size());
    const int rank = std::max(1, static_cast<int>(std::ceil(0.9 * n)));
    return values[std::min(rank, n) - 1];
}

std::vector<double> dropoff_access_features(Simulation& sim, int player) {
    const std::vector<const char*>& names = dropoff_access_feature_names();
    std::vector<double> out(names.size(), 0);
    if (player <= 0 || player >= static_cast<int>(sim.players.size())) return out;
    const Player& owner = sim.players[player];
    std::vector<uint8_t> unseen_tiles;
    const std::vector<uint8_t>* unseen = nullptr;
    if (sim.fog_enabled && !owner.fog.explored.empty()) {
        unseen_tiles.assign(static_cast<size_t>(sim.world.width * sim.world.height), 1);
        const int n = std::min(static_cast<int>(unseen_tiles.size()), static_cast<int>(owner.fog.explored.size()));
        for (int i = 0; i < n; ++i)
            if (owner.fog.explored[i]) unseen_tiles[i] = 0;
        unseen = &unseen_tiles;
    }
    struct Group {
        int workers = 0;
        int unreachable = 0;
        std::vector<double> reachable;
    };
    Group groups[4];
    for (int id : sim.villagers.order) {
        const Villager* villager = sim.villagers.get(id);
        if (!villager || villager->owner != player) continue;
        const ResourceNode* target = nullptr;
        if ((villager->mode == VMode::WalkResource || villager->mode == VMode::Gather || villager->mode == VMode::Return) &&
            villager->target_id >= 0)
            target = sim.world.resources.get(villager->target_id);
        const ResourceNode* resume =
            villager->resume_resource_id >= 0 ? sim.world.resources.get(villager->resume_resource_id) : nullptr;
        bool counted[4] = {};
        for (const ResourceNode* node : {target, resume}) {
            if (!node) continue;
            const int group = access_group(node->kind);
            if (group < 0 || counted[group]) continue;
            counted[group] = true;
            Group& stats = groups[group];
            ++stats.workers;
            if (const std::optional<double> distance = dropoff_walk(sim, *villager, node->kind, unseen))
                stats.reachable.push_back(*distance);
            else
                ++stats.unreachable;
        }
    }
    for (int group = 0; group < 4; ++group) {
        const Group& stats = groups[group];
        const int base = group * 5;
        out[base] = stats.workers;
        out[base + 1] = stats.unreachable;
        if (stats.reachable.empty()) continue;
        double sum = 0;
        for (double distance : stats.reachable) sum += distance;
        out[base + 2] = sum / static_cast<double>(stats.reachable.size());
        out[base + 3] = access_median(stats.reachable);
        out[base + 4] = access_p90(stats.reachable);
    }
    return out;
}

std::string Policy::prior_action(Simulation& sim) {
    int n = static_cast<int>(vils(sim).size());
    Player& p = pl(sim);
    struct R {
        const char* name;
        bool cond;
    };
    int age_n = 1000000000;
    int bld_n = 1000000000;
    if (p.age == "dark") {
        age_n = feudal_trigger();
        bld_n = feudal_trigger() - 2;
    } else if (p.age == "feudal") {
        age_n = castle_villager_count;
        bld_n = castle_villager_count - 6;
    } else if (p.age == "castle") {
        age_n = imperial_villager_count;
        bld_n = imperial_villager_count - 6;
    }
    // Housing that cannot reach the click count is not a reason to wait.
    bool age_count_ok = n >= age_n || sim.pop_cap(player) < age_n;
    bool bld_count_ok = n >= bld_n || sim.pop_cap(player) < age_n;
    int gold_t = 0;
    int ai = p.age == "feudal" ? 1 : p.age == "castle" ? 2 : p.age == "imperial" ? 3 : 0;
    gold_t = gold_at[ai];
    R rules[] = {
        {"wonder", p.age == "imperial"},
        {"loom", loom_at >= 0 && n >= loom_at && p.age == "dark"},
        {"lumber_camp", n >= lumber_at && !have(sim, "lumber_camp")},
        {"mill", n >= mill_at && !have(sim, "mill")},
        {"age_up", should_click_age(sim)},
        {"barracks", n >= barracks_at && !have(sim, "barracks") && p.age == "dark"},
        {"age_building", bld_count_ok},
        {"farm", n >= farm_at && count_b(sim, "farm") < farm_count},
        {"mining_camp", gold_t > 0 && !have(sim, "mining_camp")},
        {"eco_tech", p.age != "dark"},
        {"dock", !have(sim, "dock")},
        {"fishing_ship", have(sim, "dock", true) && [&] {
             for (int id : sim.units.order) {
                 Unit* u = sim.units.get(id);
                 if (u && u->owner == player && u->kind == "fishing_ship") return false;
             }
             for (auto& item : p.dock_queue)
                 if (item.kind == "fishing_ship") return false;
             return true;
         }()},
    };
    for (auto& r : rules)
        if (r.cond && legal(sim, r.name)) return r.name;
    return "noop";
}

MacroEnv::MacroEnv(int seed, double seconds, double tick, bool legacy, const std::string& mechanics,
                   const std::string& named_map, int player_count)
    : sim(seed, tick, named_map.empty() ? MacroEnv::gen_map_size : 120, player_count, "none", -1, true, legacy, mechanics, named_map),
      pol(Policy::prior_rule()),
      horizon(std::max(1800.0, seconds)),
      interval(20),
      n_players(player_count),
      opponent(Policy::prior_rule()) {
    opponent.player = 2;
    pol.update(sim);
    if (n_players >= 2) opponent.update(sim);
}

const std::vector<std::string>& macro_action_names() {
    static const std::vector<std::string> names = [] {
        Json doc = load_json_file(AOE2_REVISED_DIR "/data/macro_actions.json");
        std::vector<std::string> out;
        for (auto& item : doc.a) out.push_back(item.s);
        if (out.empty()) throw std::runtime_error("macro_actions.json is empty");
        return out;
    }();
    return names;
}

static const std::vector<std::string>& macro_actions() { return macro_action_names(); }

static bool has_water(const Simulation& sim) {
    for (uint8_t cell : sim.world.water)
        if (cell) return true;
    return false;
}

static Point nearest_unexplored(Policy& pol, Simulation& sim, Point origin) {
    const FogMap& fog = sim.players[pol.player].fog;
    Point best{-1, -1};
    double best_d = 1e300;
    if (!sim.fog_enabled || fog.explored.empty()) return best;
    // Rank unseen tiles from the explored mask. Walkability and region of those tiles are hidden;
    // a refused step is recorded so the next order tries a different tile, and movement stops at the shore.
    int best_index = -1;
    for (int y = 0; y < fog.height; ++y) {
        for (int x = 0; x < fog.width; ++x) {
            const int index = y * fog.width + x;
            if (fog.explored[index] || pol.attempted_explore_tiles.count(index)) continue;
            const double dx = x - origin.x, dy = y - origin.y;
            const double d = dx * dx + dy * dy;
            if (d < best_d) {
                best_d = d;
                best = {double(x), double(y)};
                best_index = index;
            }
        }
    }
    if (best_index >= 0) pol.attempted_explore_tiles.insert(best_index);
    return best;
}

int MacroEnv::gen_map_size = 96;

int MacroEnv::prior_index() {
    if (prior_fn) return (*prior_fn)(*this);
    std::string name = pol.prior_action(sim);
    const auto& names = macro_actions();
    for (int i = 0; i < static_cast<int>(names.size()); ++i)
        if (names[i] == name) return i;
    return 0;
}

std::vector<int> MacroEnv::legal_indices() {
    std::vector<int> out;
    const auto& names = macro_actions();
    for (int i = 0; i < static_cast<int>(names.size()); ++i) {
        if (pol.legal(sim, names[i])) out.push_back(i);
    }
    if (out.empty()) out.push_back(0);
    return out;
}

void MacroEnv::set_seat(int side) {
    if (n_players >= 2 && side == 2) {
        pol.player = 2;
        opponent.player = 1;
    } else {
        pol.player = 1;
        opponent.player = 2;
    }
}

void MacroEnv::apply_action(int action) {
    const auto& names = macro_actions();
    if (action < 0 || action >= static_cast<int>(names.size())) action = 0;
    std::string name = names[action];
    if (!pol.legal(sim, name)) name = "noop";
    pol.execute(sim, name);
    if (play_to_wonder && n_players == 2 && opponent_uses_prior)
        opponent.execute(sim, opponent.prior_action(sim));
}

static double age_return(const Player& player, double horizon, bool include_wonder) {
    if (horizon <= 0) return 0;
    auto bonus = [horizon](double t) {
        return t < 0 ? 0.0 : std::max(0.0, (horizon - t) / horizon);
    };
    double value = include_wonder ? bonus(player.wonder_done_at) : 0;
    for (double t : player.age_completed_at) value += bonus(t);
    return value;
}

TrainingUtility training_utility(const Simulation& sim, double horizon, bool include_wonder, int player) {
    const Player& p = sim.players.at(player);
    const Json& buildings = sim.mechanics["buildings"];
    const double reference = 0.2 * score_resource_cost(buildings.find("wonder"));
    if (reference <= 0) throw std::runtime_error("training utility needs positive Wonder cost");

    double stock = 0, assets = 0, monuments = 0, research = 0;
    for (double amount : p.stock) stock += amount;
    const double villager_cost = score_resource_cost(sim.mechanics.find("villager"));
    for (const auto& item : sim.villagers.data) {
        if (item.second.owner == player) assets += villager_cost;
    }
    for (const auto& item : sim.units.data) {
        const Unit& unit = item.second;
        if (unit.owner == player && unit.kind != "scout")
            assets += score_resource_cost(sim.mechanics["extensions"].find(unit.kind));
    }
    for (const auto& item : sim.world.buildings.data) {
        const Building& building = item.second;
        if (building.owner != player || !building.complete()) continue;
        const Json* bspec = buildings.find(building.kind);
        if (!bspec && (building.kind == "fortified_wall" || building.kind == "stone_gate" ||
                       building.kind == "fortified_palisade_wall" || building.kind == "palisade_gate"))
            bspec = &building_mechanics(sim.mechanics, building.kind);
        double cost = score_resource_cost(bspec);
        if (building.kind == "wonder" || building.kind == "castle") monuments += cost;
        else assets += cost;
    }
    for (const std::string& tech : p.techs)
        research += score_resource_cost(sim.mechanics["research"].find(tech));

    TrainingUtility result;
    result.age = age_return(p, horizon, include_wonder) / 3;
    result.exploration = sim.fog_enabled ? p.fog.explored_fraction() : 1;
    result.military = 0.2 * p.destroyed_enemy_unit_cost / reference;
    result.economy = (0.1 * stock + 0.2 * assets) / reference;
    result.technology = 0.2 * research / reference;
    result.society = 0.2 * monuments / reference;
    return result;
}

// Equal completion times and games unfinished at the deadline are draws.
static double race_return(const Simulation& sim, int pid = 1) {
    int other_pid = (pid == 1) ? 2 : 1;
    double own = sim.players[pid].wonder_done_at, other = sim.players[other_pid].wonder_done_at;
    if (own == other) return 0;
    if (own < 0) return -1;
    if (other < 0) return 1;
    return own < other ? 1 : -1;
}

double MacroEnv::step(int action) {
    if (done) return 0;
    apply_action(action);
    double t_end = std::min(sim.time + interval, horizon);
    while (sim.time + 1e-9 < t_end) {
        pol.update(sim);
        if (n_players >= 2) opponent.update(sim);
        sim.step();
        if (play_to_wonder && sim.winner >= 0) break;
    }
    const int pid = pol.player;
    const Player& p = sim.players[pid];
    done = sim.time + 1e-9 >= horizon ||
           (play_to_wonder ? sim.winner >= 0 : p.techs.count("imperial_age") != 0);
    double cumulative;
    if (play_to_wonder && n_players == 2) {
        cumulative = done ? race_return(sim, pid) : 0;
    } else if (done) {
        cumulative = training_utility(sim, horizon, play_to_wonder, pid).total();
    } else {
        cumulative = age_return(p, horizon, false);
    }
    const double reward = cumulative - ret;
    ret = cumulative;
    return reward;
}

void MacroEnv::enable_wonder(double horizon_s) {
    play_to_wonder = true;
    horizon = horizon_s;
    sim.victory_mode = "wonder_race";
    pol.go_wonder = true;
    opponent.go_wonder = true;
}

double MacroEnv::run_prior(double until) {
    until = std::min(until, horizon);
    double gained = 0;
    while (!done && sim.time + 1e-9 < until) gained += step(prior_index());
    return gained;
}

struct MctsNode {
    int n = 0;
    double total = 0;
    std::vector<int> untried;
    std::vector<std::pair<int, std::unique_ptr<MctsNode>>> children;
    MctsNode();
    ~MctsNode();
    MctsNode* child(int action);
    const MctsNode* child(int action) const;
};
MctsNode::MctsNode() = default;
MctsNode::~MctsNode() = default;
MctsNode* MctsNode::child(int action) {
    for (auto& kv : children)
        if (kv.first == action) return kv.second.get();
    return nullptr;
}
const MctsNode* MctsNode::child(int action) const {
    for (auto& kv : children)
        if (kv.first == action) return kv.second.get();
    return nullptr;
}

static int ucb_pick(const MctsNode& node, double c) {
    int total_n = 0;
    for (auto& kv : node.children) total_n += kv.second->n;
    int best = node.children.front().first;
    double best_v = -1e300;
    for (auto& kv : node.children) {
        double mean = kv.second->total / std::max(kv.second->n, 1);
        double u = mean + c * std::sqrt(std::log(std::max(total_n, 1) + 1) / std::max(kv.second->n, 1));
        if (u > best_v) {
            best_v = u;
            best = kv.first;
        }
    }
    return best;
}

struct MctsEdge {
    MctsNode* node;
    int action;
    double reward;
};

// Credit the child reached by each edge once. Also incrementing the parent
// gives an intermediate node a second visit for the same traversal, while its
// return is stored only once, so the mean and the UCB bonus shrink with depth.
static void backup_mcts(const std::vector<MctsEdge>& path, double tail) {
    double running = tail;
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        running += it->reward;
        MctsNode* child = it->node->child(it->action);
        child->n += 1;
        child->total += running;
    }
}

static void simulate(Mcts& search, MacroEnv& env, MctsNode& root, double t_root) {
    std::vector<MctsEdge> path;
    MctsNode* node = &root;
    int depth = 0;
    double ret = 0;
    const bool use_pw = (search.variant == "pw" || search.variant == "dpw");
    while (true) {
        int action = 0;
        bool expanded = false;
        int total_n = 0;
        for (auto& kv : node->children) total_n += kv.second->n;
        bool allow_expand = !node->untried.empty();
        if (allow_expand && use_pw && !node->children.empty()) {
            int max_actions = std::max(1, static_cast<int>(std::floor(search.pw_k * std::pow(static_cast<double>(std::max(1, total_n)), search.pw_alpha))));
            if (static_cast<int>(node->children.size()) >= max_actions) allow_expand = false;
        }
        if (allow_expand) {
            action = node->untried.front();
            node->untried.erase(node->untried.begin());
            expanded = true;
        } else if (!node->children.empty()) {
            action = ucb_pick(*node, search.c);
        } else {
            break;
        }
        double reward = env.step(action);
        path.push_back({node, action, reward});
        ret += reward;
        ++depth;
        if (expanded) {
            auto child = std::make_unique<MctsNode>();
            if (!env.done) {
                child->untried = env.legal_indices();
                search.rng.shuffle(child->untried);
                int prior = env.prior_index();
                auto it = std::find(child->untried.begin(), child->untried.end(), prior);
                if (it != child->untried.end()) {
                    child->untried.erase(it);
                    child->untried.insert(child->untried.begin(), prior);
                }
            }
            node->children.emplace_back(action, std::move(child));
            break;
        }
        node = node->child(action);
        if (env.done || depth >= search.max_depth) break;
    }
    double tail = 0;
    if (!env.done) tail = env.run_prior(t_root + search.lookahead);
    backup_mcts(path, tail);
    (void)ret;
}

// --------------------------------------------------------------------- Double Progressive Widening MCTS (Ch. 9.6)
struct DpwStateNode;
struct DpwActionEdge {
    int action = 0;
    int n = 0;
    double total = 0.0;
    std::vector<std::unique_ptr<DpwStateNode>> outcomes;
    std::vector<double> outcome_rewards;
};
struct DpwStateNode {
    int n = 0;
    std::vector<int> untried;
    std::vector<std::unique_ptr<DpwActionEdge>> actions;
    DpwActionEdge* find_action(int a) {
        for (auto& e : actions) if (e->action == a) return e.get();
        return nullptr;
    }
};

static void init_dpw_node(DpwStateNode& node, MacroEnv& env, PyRandom& rng) {
    if (env.done) return;
    node.untried = env.legal_indices();
    rng.shuffle(node.untried);
    int prior = env.prior_index();
    auto it = std::find(node.untried.begin(), node.untried.end(), prior);
    if (it != node.untried.end()) {
        node.untried.erase(it);
        node.untried.insert(node.untried.begin(), prior);
    }
}

static double simulate_dpw(Mcts& search, MacroEnv& env, DpwStateNode& node, double t_root, int depth, std::mt19937& prng) {
    if (env.done || depth >= search.max_depth) {
        return env.done ? 0.0 : env.run_prior(t_root + search.lookahead);
    }
    node.n += 1;
    int max_a = std::max(1, static_cast<int>(std::floor(search.pw_k * std::pow(static_cast<double>(std::max(1, node.n)), search.pw_alpha))));
    DpwActionEdge* edge = nullptr;
    if (!node.untried.empty() && static_cast<int>(node.actions.size()) < max_a) {
        int a = node.untried.front();
        node.untried.erase(node.untried.begin());
        auto e = std::make_unique<DpwActionEdge>();
        e->action = a;
        edge = e.get();
        node.actions.push_back(std::move(e));
    } else if (!node.actions.empty()) {
        int total_n = 0;
        for (auto& e : node.actions) total_n += e->n;
        double best_u = -1e300;
        for (auto& e : node.actions) {
            double mean = e->total / std::max(1, e->n);
            double u = mean + search.c * std::sqrt(std::log(static_cast<double>(std::max(1, total_n)) + 1.0) / std::max(1, e->n));
            if (u > best_u) { best_u = u; edge = e.get(); }
        }
    } else {
        return env.run_prior(t_root + search.lookahead);
    }

    int max_s = std::max(1, static_cast<int>(std::floor(search.dpw_k * std::pow(static_cast<double>(std::max(1, edge->n + 1)), search.dpw_alpha))));
    double ret = 0.0;
    if (static_cast<int>(edge->outcomes.size()) < max_s) {
        // Sample a fresh stochastic outcome by re-seeding simulation RNG for this branch
        env.sim.rng = PyRandom(static_cast<long long>(prng() & 0x7fffffffu));
        double r = env.step(edge->action);
        auto next_node = std::make_unique<DpwStateNode>();
        init_dpw_node(*next_node, env, search.rng);
        double tail = env.done ? 0.0 : env.run_prior(t_root + search.lookahead);
        ret = r + tail;
        edge->outcomes.push_back(std::move(next_node));
        edge->outcome_rewards.push_back(r);
    } else {
        // Descend into an existing outcome state subtree
        size_t idx = static_cast<size_t>(prng() % edge->outcomes.size());
        double r = env.step(edge->action);
        ret = r + simulate_dpw(search, env, *edge->outcomes[idx], t_root, depth + 1, prng);
    }
    edge->n += 1;
    edge->total += ret;
    return ret;
}

// --------------------------------------------------------------------- Fog-Safe Hidden-Map Belief Particles & Observation Key
// Strict fog safety: explored tiles & known resources remain untouched; ONLY resources on
// unexplored tiles are randomized across unexplored land tiles so the planner never sees true hidden layout.
static MacroEnv make_fog_particle(const MacroEnv& env, uint32_t particle_seed) {
    MacroEnv p = env;
    std::mt19937 prng(particle_seed);
    p.sim.rng = PyRandom(static_cast<long long>(prng() & 0x7fffffffu));
    p.sim.ts_rng.seed(prng());
    const FogMap& fog = p.sim.players[p.pol.player].fog;
    WorldMap& world = p.sim.world;
    if (fog.width == world.width && fog.height == world.height && world.width > 0 && world.height > 0) {
        std::vector<Point> unseen_land;
        unseen_land.reserve(512);
        // Subsample every 2 tiles for fast <0.3ms particle synthesis on 120x120 maps
        for (int y = 2; y < world.height - 2; y += 2) {
            for (int x = 2; x < world.width - 2; x += 2) {
                Point pt{static_cast<double>(x), static_cast<double>(y)};
                if (fog.is_explored(pt)) continue;
                int idx = y * world.width + x;
                if (!world.water.empty() && world.water[static_cast<size_t>(idx)] != 0) continue;
                unseen_land.push_back(pt);
            }
        }
        if (!unseen_land.empty()) {
            std::uniform_int_distribution<size_t> pick(0, unseen_land.size() - 1);
            bool moved_any = false;
            for (int id : world.resources.order) {
                ResourceNode* node = world.resources.get(id);
                if (!node || !node->alive || !(node->amount > 0)) continue;
                if (fog.is_explored(node->position)) continue;
                // Relocate hidden unexplored node to a random unexplored land tile
                Point np = unseen_land[pick(prng)];
                node->position = np;
                if (node->has_home) node->home = np;
                node->path.clear();
                moved_any = true;
            }
            if (moved_any) world.invalidate();
        }
    }
    return p;
}

// Compact player-observable fog-safe observation hash (for POMCP & DESPOT history branching)
static uint64_t macro_obs_key(MacroEnv& env) {
    auto phi = macro_features(env);
    int age = 0;
    for (int i = 0; i < 4; ++i) if (7 + i < static_cast<int>(phi.size()) && phi[7 + i] > 0.5) age = i;
    int vil_b = std::min(15, std::max(0, static_cast<int>(phi.size() > 5 ? phi[5] * 60.0 / 5.0 : 0.0)));
    int food_b = std::min(7, std::max(0, static_cast<int>(phi.size() > 1 ? phi[1] * 2.0 : 0.0)));
    int wood_b = std::min(7, std::max(0, static_cast<int>(phi.size() > 2 ? phi[2] * 2.0 : 0.0)));
    int gold_b = std::min(7, std::max(0, static_cast<int>(phi.size() > 3 ? phi[3] * 2.0 : 0.0)));
    int exp_b = std::min(7, static_cast<int>(env.sim.players[env.pol.player].known.size() / 25));
    uint64_t h = static_cast<uint64_t>(age);
    h = (h << 4) | static_cast<uint64_t>(vil_b);
    h = (h << 3) | static_cast<uint64_t>(food_b);
    h = (h << 3) | static_cast<uint64_t>(wood_b);
    h = (h << 3) | static_cast<uint64_t>(gold_b);
    h = (h << 3) | static_cast<uint64_t>(exp_b);
    return h;
}

// --------------------------------------------------------------------- POMCP (Ch. 22.5, Silver & Veness)
struct PomcpNode;
struct PomcpActionNode {
    int action = 0;
    int n = 0;
    double total = 0.0;
    std::unordered_map<uint64_t, std::unique_ptr<PomcpNode>> obs_children;
};
struct PomcpNode {
    int n = 0;
    std::vector<int> untried;
    std::vector<std::unique_ptr<PomcpActionNode>> actions;
    bool initialized = false;
};

static double simulate_pomcp(Mcts& search, MacroEnv& env_p, PomcpNode& node, double t_root, int depth) {
    if (env_p.done || depth >= search.max_depth) {
        return env_p.done ? 0.0 : env_p.run_prior(t_root + search.lookahead);
    }
    if (!node.initialized) {
        node.initialized = true;
        node.untried = env_p.legal_indices();
        search.rng.shuffle(node.untried);
        int prior = env_p.prior_index();
        auto it = std::find(node.untried.begin(), node.untried.end(), prior);
        if (it != node.untried.end()) {
            node.untried.erase(it);
            node.untried.insert(node.untried.begin(), prior);
        }
        return env_p.run_prior(t_root + search.lookahead);
    }
    node.n += 1;
    int max_a = std::max(1, static_cast<int>(std::floor(search.pw_k * std::pow(static_cast<double>(std::max(1, node.n)), search.pw_alpha))));
    PomcpActionNode* a_node = nullptr;
    if (!node.untried.empty() && static_cast<int>(node.actions.size()) < max_a) {
        int a = node.untried.front();
        node.untried.erase(node.untried.begin());
        auto an = std::make_unique<PomcpActionNode>();
        an->action = a;
        a_node = an.get();
        node.actions.push_back(std::move(an));
    } else if (!node.actions.empty()) {
        int total_n = 0;
        for (auto& an : node.actions) total_n += an->n;
        double best_u = -1e300;
        for (auto& an : node.actions) {
            double mean = an->total / std::max(1, an->n);
            double u = mean + search.c * std::sqrt(std::log(static_cast<double>(std::max(1, total_n)) + 1.0) / std::max(1, an->n));
            if (u > best_u) { best_u = u; a_node = an.get(); }
        }
    } else {
        return env_p.run_prior(t_root + search.lookahead);
    }

    double r = env_p.step(a_node->action);
    uint64_t obs = macro_obs_key(env_p);
    auto& child = a_node->obs_children[obs];
    if (!child) child = std::make_unique<PomcpNode>();
    double ret = r + simulate_pomcp(search, env_p, *child, t_root, depth + 1);
    a_node->n += 1;
    a_node->total += ret;
    return ret;
}

// --------------------------------------------------------------------- DESPOT (Ch. 22.6, Ye et al.)
static double despot_default_lb(const std::vector<MacroEnv>& scenarios, double t_limit) {
    if (scenarios.empty()) return 0.0;
    double sum = 0.0;
    for (const auto& sc : scenarios) {
        MacroEnv c = sc;
        sum += c.done ? 0.0 : c.run_prior(t_limit);
    }
    return sum / static_cast<double>(scenarios.size());
}

static double despot_search(Mcts& search, const std::vector<MacroEnv>& belief, double t_limit, int depth, int max_branch) {
    if (belief.empty()) return 0.0;
    double lb = despot_default_lb(belief, t_limit);
    if (depth >= search.max_depth) return lb;
    // Candidate actions from representative scenario (prior first, plus up to max_branch-1 legal actions)
    MacroEnv rep = belief.front();
    if (rep.done) return 0.0;
    std::vector<int> legal = rep.legal_indices();
    if (legal.empty()) return lb;
    search.rng.shuffle(legal);
    int prior = rep.prior_index();
    auto it = std::find(legal.begin(), legal.end(), prior);
    if (it != legal.end()) { legal.erase(it); legal.insert(legal.begin(), prior); }
    int n_try = std::min(max_branch, static_cast<int>(legal.size()));

    double best_val = lb;
    for (int ai = 0; ai < n_try; ++ai) {
        int act = legal[ai];
        double r_sum = 0.0;
        std::unordered_map<uint64_t, std::vector<MacroEnv>> obs_groups;
        for (const auto& sc : belief) {
            MacroEnv c = sc;
            if (c.done) continue;
            r_sum += c.step(act);
            uint64_t obs = macro_obs_key(c);
            obs_groups[obs].push_back(std::move(c));
        }
        double q_val = r_sum / static_cast<double>(belief.size());
        for (auto& kv : obs_groups) {
            double w = static_cast<double>(kv.second.size()) / static_cast<double>(belief.size());
            q_val += w * despot_search(search, kv.second, t_limit, depth + 1, std::max(2, max_branch / 2));
        }
        // DESPOT regularization penalty lambda * |branch|
        double reg_val = q_val - search.despot_lambda;
        if (reg_val > best_val) best_val = reg_val;
    }
    return best_val;
}

int test_mcts_edge_visits() {
    // One root→A→B traversal. A pays 0, B pays 3, and the rollout adds 7.
    // Each node stores one visit and the return from its own action onward.
    // The root is not an edge destination, so its counter stays at zero.
    MctsNode root;
    auto a_node = std::make_unique<MctsNode>();
    auto b_node = std::make_unique<MctsNode>();
    MctsNode* a = a_node.get();
    MctsNode* b = b_node.get();
    root.children.emplace_back(0, std::move(a_node));
    a->children.emplace_back(1, std::move(b_node));
    const std::vector<MctsEdge> path{{&root, 0, 0.0}, {a, 1, 3.0}};
    backup_mcts(path, 7.0);
    if (root.n != 0 || a->n != 1 || b->n != 1 || a->total != 10.0 || b->total != 10.0) {
        std::cerr << "one traversal counted an edge twice\n";
        return 1;
    }
    backup_mcts(path, 7.0);
    if (root.n != 0 || a->n != 2 || b->n != 2 || a->total != 20.0 || b->total != 20.0 ||
        a->total / a->n != 10.0) {
        std::cerr << "a second traversal changed the mean\n";
        return 1;
    }
    std::cout << "mcts backup counts each edge once\n";
    return 0;
}

Mcts::Mcts(int sims, uint32_t seed) : n_sims(sims), rng(static_cast<long long>(seed)) {}

int Mcts::choose(MacroEnv& env) { return choose_pick(env).action; }

MctsPick Mcts::choose_pick(MacroEnv& env) {
    MctsPick pick;
    if (n_sims <= 0) {
        pick.action = env.prior_index();
        return pick;
    }
    int prior = env.prior_index();
    std::vector<int> legal_root = env.legal_indices();
    if (legal_root.size() == 1) {
        pick.action = legal_root[0];
        return pick;
    }
    double t_root = env.sim.time;

    if (variant == "dpw") {
        DpwStateNode root;
        init_dpw_node(root, env, rng);
        std::mt19937 prng(static_cast<uint32_t>(rng.randint(1, 2000000000)));
        for (int i = 0; i < n_sims; ++i) {
            MacroEnv copy = env;
            simulate_dpw(*this, copy, root, t_root, 0, prng);
        }
        int best = prior, best_n = -1;
        double best_mean = -1e300;
        for (auto& e : root.actions) {
            double mean = e->total / std::max(e->n, 1);
            if (e->n > best_n || (e->n == best_n && mean > best_mean)) {
                best_n = e->n; best_mean = mean; best = e->action;
            }
        }
        pick.action = best; pick.visits = std::max(0, best_n); pick.mean = best_mean; pick.searched = true;
        return pick;
    }

    if (variant == "pomcp") {
        PomcpNode root;
        root.initialized = true;
        root.untried = legal_root;
        rng.shuffle(root.untried);
        auto it = std::find(root.untried.begin(), root.untried.end(), prior);
        if (it != root.untried.end()) { root.untried.erase(it); root.untried.insert(root.untried.begin(), prior); }
        uint32_t base_seed = static_cast<uint32_t>(rng.randint(1, 2000000000));
        // Build a reusable root particle pool of size max(n_particles, 2) so belief draws stay fast
        int np = std::max(2, n_particles);
        std::vector<MacroEnv> pool;
        pool.reserve(static_cast<size_t>(np));
        for (int pi = 0; pi < np; ++pi) pool.push_back(make_fog_particle(env, base_seed + static_cast<uint32_t>(pi * 7919 + 17)));
        for (int i = 0; i < n_sims; ++i) {
            MacroEnv env_p = pool[static_cast<size_t>(i % np)];
            simulate_pomcp(*this, env_p, root, t_root, 0);
        }
        int best = prior, best_n = -1;
        double best_mean = -1e300;
        for (auto& an : root.actions) {
            double mean = an->total / std::max(an->n, 1);
            if (an->n > best_n || (an->n == best_n && mean > best_mean)) {
                best_n = an->n; best_mean = mean; best = an->action;
            }
        }
        pick.action = best; pick.visits = std::max(0, best_n); pick.mean = best_mean; pick.searched = true;
        return pick;
    }

    if (variant == "despot") {
        // Determinized Sparse Partially Observable Tree over K common-random-number fog-safe scenarios
        uint32_t base_seed = static_cast<uint32_t>(rng.randint(1, 2000000000));
        int K = std::max(2, n_particles);
        std::vector<MacroEnv> scenarios;
        scenarios.reserve(static_cast<size_t>(K));
        for (int pi = 0; pi < K; ++pi) scenarios.push_back(make_fog_particle(env, base_seed + static_cast<uint32_t>(pi * 7919 + 31)));

        std::vector<int> cands = legal_root;
        rng.shuffle(cands);
        auto it = std::find(cands.begin(), cands.end(), prior);
        if (it != cands.end()) { cands.erase(it); cands.insert(cands.begin(), prior); }
        int max_root_branch = std::min(static_cast<int>(cands.size()), std::max(2, n_sims));
        double t_limit = t_root + lookahead;

        int best = prior;
        double best_val = despot_default_lb(scenarios, t_limit);
        for (int ai = 0; ai < max_root_branch; ++ai) {
            int act = cands[ai];
            double r_sum = 0.0;
            std::unordered_map<uint64_t, std::vector<MacroEnv>> obs_groups;
            for (const auto& sc : scenarios) {
                MacroEnv c = sc;
                if (c.done) continue;
                r_sum += c.step(act);
                obs_groups[macro_obs_key(c)].push_back(std::move(c));
            }
            double q_val = r_sum / static_cast<double>(scenarios.size());
            for (auto& kv : obs_groups) {
                double w = static_cast<double>(kv.second.size()) / static_cast<double>(scenarios.size());
                q_val += w * despot_search(*this, kv.second, t_limit, 1, std::max(2, max_root_branch / 2));
            }
            double reg_val = (act == prior) ? q_val : (q_val - despot_lambda);
            if (reg_val > best_val) { best_val = reg_val; best = act; }
        }
        pick.action = best; pick.visits = K; pick.mean = best_val; pick.searched = true;
        return pick;
    }

    MctsNode root;
    root.untried = legal_root;
    rng.shuffle(root.untried);
    auto it = std::find(root.untried.begin(), root.untried.end(), prior);
    if (it != root.untried.end()) {
        root.untried.erase(it);
        root.untried.insert(root.untried.begin(), prior);
    }
    for (int i = 0; i < n_sims; ++i) {
        MacroEnv copy = env;
        simulate(*this, copy, root, t_root);
    }
    int best = prior;
    int best_n = -1;
    double best_mean = -1e300;
    for (auto& kv : root.children) {
        double mean = kv.second->total / std::max(kv.second->n, 1);
        if (kv.second->n > best_n || (kv.second->n == best_n && mean > best_mean)) {
            best_n = kv.second->n;
            best_mean = mean;
            best = kv.first;
        }
    }
    pick.action = best;
    pick.visits = best_n < 0 ? 0 : best_n;
    pick.mean = best_mean;
    pick.searched = true;
    return pick;
}

}  // namespace aoe
