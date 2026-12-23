#include "sim.hpp"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace aoe {
namespace {
constexpr double EPS = 1e-9;
constexpr double GATHER_REACH = 1.8;
std::string sid(const char* prefix, int id) { return std::string(prefix) + ":" + std::to_string(id); }
Resource kind_resource(const std::string& k) {
    if (k == "wood") return Resource::Wood;
    if (k == "gold") return Resource::Gold;
    if (k == "stone") return Resource::Stone;
    return Resource::Food;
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
bool tile_in(Point t, const std::vector<Point>& pts) {
    for (auto& p : pts)
        if (p.x == t.x && p.y == t.y) return true;
    return false;
}
}  // namespace

void Simulation::villager_attack(Villager& villager, double dt) {
    Point storage;
    Point* pos = entity_pos(villager.target_id, storage);
    ResourceNode* node = villager.target_id >= 0 ? world.resources.get(villager.target_id) : nullptr;
    if (!pos || (node && !node->alive) || attacks_own(villager.owner, villager.target_id) ||
        race_protects_target(villager.owner, villager.target_id)) {
        villager.mode = VMode::Idle;
        villager.target_id = -1;
        villager.path.clear();
        return;
    }
    bool animal = node != nullptr;
    double rng = animal ? hunt_range() : mechanics["villager"]["melee_reach_assumed"].n;
    double d = dist(villager.position, *pos);
    if (d > rng) {
        if (villager.path.empty() || tick % 4 == 0) {
            auto goals = adjacent_tiles({tile_of(*pos)});
            villager.path = find_path(world, villager.position, goals);
        }
        villager.walking_seconds += dt;
        move_path(villager.position, villager.path, villager_speed(villager), dt);
        return;
    }
    villager.path.clear();
    if (villager.attack_cd > 0) return;
    double base = mechanics["villager"]["attack"].n;
    villager.attack_cd = mechanics["villager"]["reload"].n;
    villager.active_seconds += dt;
    if (animal) {
        hit_animal(*node, base, villager.id, true, villager.position);
        if (!node->alive) {
            villager.mode = VMode::Idle;
            villager.target_id = -1;
        }
    } else {
        if (Villager* tv = villagers.get(villager.target_id)) {
            if (deal_villager(villager.id, tv ? *tv : villager, base, "melee", "unit_hit")) {
                if (Villager* self = villagers.get(villager.id)) {
                    self->mode = VMode::Idle;
                    self->target_id = -1;
                }
            }
        } else if (Unit* tu = units.get(villager.target_id)) {
            if (deal_unit(villager.id, *tu, base, "melee", "unit_hit")) {
                if (Villager* self = villagers.get(villager.id)) {
                    self->mode = VMode::Idle;
                    self->target_id = -1;
                }
            }
        } else {
            villager.mode = VMode::Idle;
        }
    }
}

void Simulation::gather(Villager& villager, double dt) {
    ResourceNode* node = villager.target_id >= 0 ? world.resources.get(villager.target_id) : nullptr;
    if (!node || !(node->amount > EPS)) {
        if (node) {
            node->amount = 0;
            world.invalidate();
        }
        villager.mode = VMode::Idle;
        villager.target_id = -1;
        record("resource_depleted", sid("villager", villager.id));
        return;
    }
    if (node->alive) {
        if (node->kind == "sheep" && node->mode == "aboard") {
            villager.mode = VMode::Idle;
            villager.target_id = -1;
            return;
        }
        if (node->kind == "sheep" && node->owner != 0 && node->owner != villager.owner) {
            villager.mode = VMode::Idle;
            villager.target_id = -1;
            return;
        }
        if (node->kind == "sheep" && node->owner == 0) {
            node->owner = villager.owner;
            record("sheep_converted", sid("node", node->id));
        }
        if (dist(villager.position, node->position) > hunt_range() + 0.2) {
            if (!assign_gather(villager.id, node->id)) {
                villager.mode = VMode::Idle;
                villager.target_id = -1;
            }
            return;
        }
        if (villager.attack_cd <= 0) {
            villager.attack_cd = mechanics["villager"]["reload"].n;
            hit_animal(*node, mechanics["villager"]["attack"].n, villager.id, true, villager.position);
        }
        villager.active_seconds += dt;
        return;
    }
    if (!within_gather_reach(villager.position, *node)) {
        if (!assign_gather(villager.id, node->id)) {
            villager.mode = VMode::Idle;
            villager.target_id = -1;
        }
        return;
    }
    Resource resource = kind_resource(node->kind);
    Player& player = players[villager.owner];
    if (villager.carried_amount > EPS && (!villager.has_carried || villager.carried_kind != resource)) {
        villager.resume_resource_id = node->id;
        std::string drop_kind = !villager.gather_kind.empty() ? villager.gather_kind : sample_kind(villager.carried_kind);
        send_to_dropoff(villager, drop_kind);
        return;
    }
    const CivInfo& civ = civ_info(villager.owner);
    bool hunt = node->kind == "boar" || node->kind == "deer";
    double base_carry = mechanics["villager"]["carry"][node->kind].n;
    // v10: as in the game data, civ carry bonuses are added to the unit first and Wheelbarrow then
    // multiplies (Aztecs 10+3 -> 16.5). v9: base x Wheelbarrow, then + bonus (15.5).
    double carry = civ_v10 ? (base_carry + player.carry_bonus + (hunt ? civ.hunt_carry_add : 0)) * player.carry_multiplier
                           : base_carry * player.carry_multiplier + player.carry_bonus;
    double rate = mechanics["villager"]["work_rate"][node->kind].n;
    auto it = player.rate_multiplier.find(node->kind);
    rate *= it == player.rate_multiplier.end() ? 1.0 : it->second;
    if (node->kind == "wood") rate *= player.wood_rate_multiplier;
    villager.gather_kind = node->kind;
    double yield = hunt ? civ.hunt_yield_mul : 1.0;  // v10 Goths: food credited per unit taken from the animal
    double available = carry - villager.carried_amount;
    double taken = std::min(rate * dt, std::min(available / yield, node->amount));
    if (measure_gathering && taken > 0) {
        auto& stats = gathering_stats[villager.owner];
        if (node->kind == "deer") stats.deer_taken[node->id] += taken;
        if (node->kind == "boar") stats.boar_taken[node->id] += taken;
        if (node->kind == "sheep") stats.sheep_taken[node->id] += taken;
        if (node->kind == "berries") stats.berry_food_taken += taken;
        if (node->kind == "farm") stats.farm_food_taken += taken;
        if (node->kind == "fish") stats.villager_shore_fish_food_taken += taken;
    }
    node->amount -= taken;
    double gathered = taken * yield;
    if (node->amount <= EPS) {
        node->amount = 0;
        if (!node->passable) world.invalidate();
    }
    if (node->kind == "farm" && civ_table().at(player.civ).farm_drop_in_place) {
        // Khmer: food goes straight to the stockpile; the farmer never walks to a drop-off.
        player.stock[(int)Resource::Food] += gathered;
        player.gathered[(int)Resource::Food] += gathered;
        villager.active_seconds += dt;
        if (node->amount <= EPS) {
            villager.mode = VMode::Idle;
            villager.target_id = -1;
            record("resource_depleted", sid("villager", villager.id));
        }
        return;
    }
    villager.carried_kind = resource;
    villager.has_carried = true;
    villager.carried_amount += gathered;
    villager.active_seconds += dt;
    if (villager.carried_amount + EPS >= carry || node->amount <= EPS) {
        villager.resume_resource_id = node->amount > EPS ? node->id : -1;
        send_to_dropoff(villager, node->kind);
    }
}

void Simulation::send_to_dropoff(Villager& villager, const std::string& node_kind) {
    if (measure_gathering && villager.mode != VMode::Return) villager.loaded_return_tiles = 0;
    std::vector<Building*> candidates;
    for (int id : world.buildings.order) {
        Building* b = world.buildings.get(id);
        if (!b || b->owner != villager.owner || !b->complete()) continue;
        if (drops(mechanics, b->kind, node_kind)) candidates.push_back(b);
    }
    // Preserve the reference movement rules for legacy parity runs.
    if (legacy_gather_reach) {
        std::stable_sort(candidates.begin(), candidates.end(), [&](Building* a, Building* b) {
            return dist(villager.position, a->center()) < dist(villager.position, b->center());
        });
    }
    Building* chosen = nullptr;
    std::vector<Point> best_path;
    double best_distance = std::numeric_limits<double>::infinity();
    for (Building* building : candidates) {
        // v9 drop_edge >= 0: deposit only within drop_edge tiles of the footprint's edge; the walk ends
        // half that gap from the edge. v8: within 1.5 tiles of any footprint tile's centre.
        const double x0 = building->position.x, y0 = building->position.y;
        const double x1 = x0 + building->width - 1, y1 = y0 + building->height - 1;
        auto edge_gap = [&](Point p) { return dist(p, closest_on_tiles(p, x0, y0, x1, y1)); };
        bool beside = false;
        if (drop_edge >= 0) beside = edge_gap(villager.position) <= drop_edge + 1e-9;
        else
            for (Point tile : building_tiles(*building)) {
                if (dist(villager.position, tile) <= 1.5) beside = true;
            }
        if (!legacy_gather_reach && drop_edge >= 0 && edge_gap(villager.position) - drop_edge >= best_distance)
            continue;
        if (beside) {
            chosen = building;
            best_path.clear();
            break;
        }
        auto goals = adjacent_tiles(building_tiles(*building));
        auto path = find_path(world, villager.position, goals);
        if (!path.empty() || tile_in(tile_of(villager.position), goals)) {
            if (drop_edge >= 0) {
                Point stand = path.empty() ? villager.position : path.back();
                Point fin = approach_point(stand, closest_on_tiles(stand, x0, y0, x1, y1), drop_edge * 0.5);
                if (fin.x != stand.x || fin.y != stand.y) path.push_back(fin);
            }
            double distance = 0;
            Point previous = villager.position;
            for (Point next : path) {
                distance += dist(previous, next);
                previous = next;
            }
            if (distance < best_distance) {
                chosen = building;
                best_distance = distance;
                best_path = std::move(path);
                if (legacy_gather_reach || distance == 0) break;
            }
        }
    }
    if (chosen) {
        villager.mode = VMode::Return;
        villager.target_id = chosen->id;
        villager.path = std::move(best_path);
        return;
    }
    villager.mode = VMode::Idle;
    record("no_dropoff", sid("villager", villager.id));
}

void Simulation::deposit(Villager& villager) {
    if (villager.has_carried) {
        double amount = villager.carried_amount;
        if (trace_landings && amount > 0) {
            if (villager.carried_kind == Resource::Wood && first_wood_delivery[villager.owner] < 0)
                first_wood_delivery[villager.owner] = time;
            const auto landing = pending_landing_deposits.find(villager.id);
            if (landing != pending_landing_deposits.end()) {
                landing_trace[landing->second].first_deposit = time;
                pending_landing_deposits.erase(landing);
            }
        }
        if (measure_gathering && amount > 0) {
            auto& stats = gathering_stats[villager.owner];
            const int resource = static_cast<int>(villager.carried_kind);
            ++stats.deposits[resource];
            stats.delivered_return_tiles[resource] += villager.loaded_return_tiles;
        }
        players[villager.owner].stock[(int)villager.carried_kind] += amount;
        players[villager.owner].gathered[(int)villager.carried_kind] += amount;
        record("deposit", sid("villager", villager.id));
    }
    int resume = villager.resume_resource_id;
    if (resume >= 0 && players[villager.owner].node_choice == 1) players[villager.owner].ts_ab[resume].first += 1;  // v7 TS credit
    villager.has_carried = false;
    villager.carried_amount = 0;
    villager.loaded_return_tiles = 0;
    villager.resume_resource_id = -1;
    villager.mode = VMode::Idle;
    villager.target_id = -1;
    if (resume >= 0) assign_gather(villager.id, resume);
}

void Simulation::advance_unit(Unit& unit, double dt) {
    unit.attack_cd = std::max(0.0, unit.attack_cd - dt);
    if (unit.kind == "fishing_ship" || unit.kind == "transport_ship" || unit.kind == "trade_cart") {
        advance_ship(unit, dt);
        return;
    }
    if (unit.kind == "scout") scout_ai(unit, dt);
    else if (unit.kind == "monk") monk_ai(unit, dt);
    else if (unit.kind == "wolf") wolf_ai(unit, dt);
}

void Simulation::scout_ai(Unit& unit, double dt) {
    auto st = scout_stats(unit.owner);
    double speed = st["speed"];
    if (unit.mode == "aboard") return;
    if (unit.mode == "boarding") {
        Unit* ship = unit.target >= 0 ? units.get(unit.target) : nullptr;
        if (!ship || ship->kind != "transport_ship") {
            unit.mode = "idle";
            unit.target = -1;
            unit.path.clear();
            return;
        }
        if (embark_unit(ship->id, unit.id)) return;
        bool full = ship->passenger_count() >= transport_capacity();
        if (v11_ship && (ship->mode == "sail_unload" || full)) {
            // v11: the ship left or filled up; stop waiting. A scout stuck in "boarding" made the policy
            // wait forever, so 20 villagers sat aboard an idle ship on Migration from 1,750 s on.
            unit.mode = "idle";
            unit.target = -1;
            unit.path.clear();
            return;
        }
        if (unit.path.empty()) {
            std::vector<Point> tiles = boarding_tiles(*ship);
            if (!tiles.empty()) unit.path = find_path(world, unit.position, tiles);
            if (v11_ship && unit.path.empty() && !tile_in(tile_of(unit.position), tiles)) {
                unit.mode = "idle";  // v11: no way to the ship
                unit.target = -1;
                return;
            }
        }
        if (!unit.path.empty()) move_path(unit.position, unit.path, speed, dt);
        return;
    }
    if (unit.mode == "attack") {
        Point storage;
        Point* pos = entity_pos(unit.target, storage);
        ResourceNode* node = unit.target >= 0 ? world.resources.get(unit.target) : nullptr;
        if (!pos || (node && !node->alive) || attacks_own(unit.owner, unit.target) ||
            race_protects_target(unit.owner, unit.target)) {
            unit.mode = "idle";
            unit.target = -1;
            return;
        }
        double d = dist(unit.position, *pos);
        double reach = mechanics["scout"]["melee_reach_assumed"].n;
        if (d > reach) {
            auto stepped = step_free(unit.position, *pos, speed, dt);
            unit.position = stepped.first;
            return;
        }
        if (unit.attack_cd <= 0) {
            unit.attack_cd = mechanics["scout"]["reload"].n;
            double base = st["attack"];
            if (node) {
                hit_animal(*node, base, unit.id, true, unit.position);
                record("unit_hit", sid("node", node->id));
            } else if (Villager* tv = villagers.get(unit.target)) {
                if (deal_villager(unit.id, *tv, base, "melee", "unit_hit")) {
                    if (Unit* self = units.get(unit.id)) {
                        self->mode = "idle";
                        self->target = -1;
                    }
                }
            } else if (Unit* tu = units.get(unit.target)) {
                if (deal_unit(unit.id, *tu, base, "melee", "unit_hit")) {
                    if (Unit* self = units.get(unit.id)) {
                        self->mode = "idle";
                        self->target = -1;
                    }
                }
            }
        }
        return;
    }
    if (unit.mode == "explore" && unit.path.empty() && !unit.waypoints.empty()) {
        Point goal = unit.waypoints.front();
        unit.waypoints.erase(unit.waypoints.begin());
        std::vector<Point> goals{tile_of(goal)};
        int gx = tile_coord(goal.x), gy = tile_coord(goal.y);
        if (world.in_bounds_xy(gx, gy) && world.blocked_at(gx, gy)) goals = adjacent_tiles(goals);
        unit.path = find_path(world, unit.position, goals);
        if (measure_gathering && unit.kind == "scout" && unit.owner > 0) {
            auto& stats = gathering_stats[unit.owner];
            ++stats.scout_waypoints_checked;
            if (!unit.path.empty()) ++stats.scout_waypoints_with_path;
        }
    }
    if (!unit.path.empty()) move_path(unit.position, unit.path, speed, dt);
    else if (unit.mode == "explore" && unit.waypoints.empty()) unit.mode = "idle";
}

void Simulation::wolf_ai(Unit& unit, double dt) {
    const Json& spec = mechanics["wolf"];
    if (unit.mode == "chase") {
        Point storage;
        Point* pos = entity_pos(unit.target, storage);
        bool target_ok = pos && (villagers.contains(unit.target) || units.contains(unit.target));
        if (target_ok && dist(unit.position, *pos) > spec["aggro_radius_assumed"].n * 1.25) target_ok = false;
        if (!target_ok) {
            unit.mode = "return";
            unit.target = -1;
            return;
        }
        double d = dist(unit.position, *pos);
        if (d <= mechanics["animal_ai_assumed"]["melee_reach"].n) {
            if (unit.attack_cd <= 0) {
                unit.attack_cd = spec["reload"].n;
                if (Villager* tv = villagers.get(unit.target)) deal_villager(unit.id, *tv, spec["attack"].n, "melee", "wolf_hit");
                else if (Unit* tu = units.get(unit.target)) deal_unit(unit.id, *tu, spec["attack"].n, "melee", "wolf_hit");
            }
            return;
        }
        auto stepped = step_free(unit.position, *pos, spec["speed_run"].n, dt);
        unit.position = stepped.first;
        return;
    }
    const NearEnt* best = nullptr;
    auto near = nearby(unit.position.x, unit.position.y, spec["aggro_radius_assumed"].n);
    for (auto& e : near) {
        if (e.owner == 0 || e.kind == "scout" || e.kind == "monk" || e.kind == "trade_cart" || e.kind == "sheep") continue;
        if (e.kind == "ram" || e.kind == "mangonel" || e.kind == "scorpion" || e.kind == "trebuchet") continue;
        if (!best || e.d < best->d) best = &e;
    }
    if (best) {
        unit.mode = "chase";
        unit.target = best->id;
        record("wolf_aggro", sid("unit", unit.id));
        return;
    }
    if (unit.mode == "return") {
        Point home = unit.has_home ? unit.home : unit.position;
        if (dist(unit.position, home) < 0.3) unit.mode = "idle";
        else {
            auto stepped = step_free(unit.position, home, spec["speed_walk"].n, dt);
            unit.position = stepped.first;
        }
        return;
    }
    Point home = unit.has_home ? unit.home : unit.position;
    roam(unit.position, unit.mode, unit.goal, unit.has_goal, unit.timer, home, spec["speed_walk"].n, dt);
}

void Simulation::advance_tc_arrows(double dt) {
    const Json& spec = mechanics["tc"];
    for (int id : world.buildings.ids()) {
        Building* building = world.buildings.get(id);
        if (!building || building->kind != "town_center" || !building->complete()) continue;
        building->arrow_cd = std::max(0.0, building->arrow_cd - dt);
        if (building->arrow_cd > 0) continue;
        Point center = building->center();
        double reach = spec["range"].n + building->width / 2.0;
        int best_kind = 0;
        int best_id = -1;
        double best_d = 1e18;
        for (auto& e : nearby(center.x, center.y, reach)) {
            if (e.owner == building->owner || (victory_mode == "wonder_race" && e.owner > 0)) continue;
            Villager* v = villagers.get(e.id);
            Unit* u = v ? nullptr : units.get(e.id);
            if (!v && !u) continue;
            if (e.kind == "wolf") {
                if (!u || u->mode != "chase") continue;
            }
            if (e.d < best_d) {
                best_d = e.d;
                best_id = e.id;
                best_kind = v ? 1 : 2;
            }
        }
        for (int nid : world.resources.order) {
            ResourceNode* node = world.resources.get(nid);
            if (!node || !node->alive) continue;
            bool hostile = (node->kind == "boar" && node->mode == "chase") ||
                           (node->kind == "sheep" && node->owner != 0 && node->owner != building->owner &&
                            node->mode != "aboard");
            if (!hostile || race_protects_target(building->owner, nid)) continue;
            double d = dist(node->position, center);
            if (d <= reach && d < best_d) {
                best_d = d;
                best_id = node->id;
                best_kind = 3;
            }
        }
        if (best_kind == 0) continue;
        int arrows = static_cast<int>(spec["base_arrows_assumed"].n) + static_cast<int>(building->garrison.size());
        building->arrow_cd = spec["reload"].n;
        for (int i = 0; i < arrows; ++i) {
            if (best_kind == 3) {
                ResourceNode* node = world.resources.get(best_id);
                if (!node || !node->alive) break;
                hit_animal(*node, spec["arrow_attack"].n, -1, false, {});
            } else if (best_kind == 1) {
                Villager* v = villagers.get(best_id);
                if (!v) break;
                if (deal_villager(building->id, *v, spec["arrow_attack"].n, "pierce", "tc_hit")) break;
            } else {
                Unit* u = units.get(best_id);
                if (!u) break;
                if (deal_unit(building->id, *u, spec["arrow_attack"].n, "pierce", "tc_hit")) break;
            }
        }
    }
}

void Simulation::separate_units() {
    double sep = mechanics["animal_ai_assumed"]["unit_separation"].n;
    struct E {
        int id;
        bool villager;
    };
    std::vector<E> ents;
    for (int id : villagers.order) {
        Villager* v = villagers.get(id);
        if (v && v->mode != VMode::Garrison) ents.push_back({id, true});
    }
    for (int id : units.order)
        if (units.get(id)) ents.push_back({id, false});
    if (ents.size() < 2) return;
    struct CK {
        int x, y;
        bool operator==(const CK& o) const { return x == o.x && y == o.y; }
    };
    struct CH {
        size_t operator()(const CK& k) const {
            return std::hash<long long>{}((static_cast<long long>(k.x) << 32) ^ static_cast<unsigned int>(k.y));
        }
    };
    std::vector<CK> cell_order;
    std::unordered_map<CK, std::vector<E>, CH> cells;
    auto pos_of = [&](E e) { return e.villager ? villagers.get(e.id)->position : units.get(e.id)->position; };
    auto set_pos = [&](E e, Point p) {
        if (e.villager) villagers.get(e.id)->position = p;
        else units.get(e.id)->position = p;
    };
    for (auto e : ents) {
        Point p = pos_of(e);
        CK k{py_cell(p.x, 2), py_cell(p.y, 2)};
        if (!cells.count(k)) cell_order.push_back(k);
        cells[k].push_back(e);
    }
    for (auto ck : cell_order) {
        std::vector<E> neigh;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy) {
                auto it = cells.find(CK{ck.x + dx, ck.y + dy});
                if (it != cells.end()) neigh.insert(neigh.end(), it->second.begin(), it->second.end());
            }
        std::vector<E> group = cells[ck];
        for (auto a : group) {
            for (auto b : neigh) {
                if (b.id <= a.id) continue;
                Point pa = pos_of(a), pb = pos_of(b);
                double dx = pb.x - pa.x, dy = pb.y - pa.y;
                double d = py_hypot(dx, dy);
                if (d >= sep) continue;
                double ux, uy;
                if (d < 1e-6) {
                    double ang = py_mod(a.id * 2.399963 + b.id, 2 * py_pi());
                    ux = std::cos(ang);
                    uy = std::sin(ang);
                    d = 0;
                } else {
                    ux = dx / d;
                    uy = dy / d;
                }
                double push = (sep - d) / 2.0;
                E pair[2] = {a, b};
                double sign[2] = {-1, 1};
                for (int i = 0; i < 2; ++i) {
                    Point p = pos_of(pair[i]);
                    double nx = std::min(std::max(p.x + sign[i] * ux * push, 0.0), world.width - 1.0);
                    double ny = std::min(std::max(p.y + sign[i] * uy * push, 0.0), world.height - 1.0);
                    if (!world.blocked_at(tile_coord(nx), tile_coord(ny))) set_pos(pair[i], {nx, ny});
                }
            }
        }
    }
}

void Simulation::clear_footprint(Building& building) {
    auto tiles = building_tiles(building);
    auto adj = adjacent_tiles(tiles);
    std::vector<Point> ring;
    for (auto t : adj) {
        int x = static_cast<int>(t.x), y = static_cast<int>(t.y);
        if (world.in_bounds_xy(x, y) && !world.blocked_at(x, y)) ring.push_back(t);
    }
    std::sort(ring.begin(), ring.end(), [](Point a, Point b) {
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    });
    if (ring.empty()) return;
    auto on_tiles = [&](Point p) {
        Point t = tile_of(p);
        for (auto& q : tiles)
            if (q.x == t.x && q.y == t.y) return true;
        return false;
    };
    struct M {
        int kind;
        int id;
    };
    std::vector<M> movers;
    for (int id : villagers.order) {
        Villager* v = villagers.get(id);
        if (v && !building.builders.contains(v->id) && v->mode != VMode::Garrison && on_tiles(v->position))
            movers.push_back({0, id});
    }
    for (int id : units.order) {
        Unit* u = units.get(id);
        if (u && on_tiles(u->position)) movers.push_back({1, id});
    }
    for (int id : world.resources.order) {
        ResourceNode* n = world.resources.get(id);
        if (n && n->alive && n->mode != "aboard" && on_tiles(n->position)) movers.push_back({2, id});
    }
    for (auto m : movers) {
        Point pos = m.kind == 0 ? villagers.get(m.id)->position
                                : m.kind == 1 ? units.get(m.id)->position
                                              : world.resources.get(m.id)->position;
        Point best = ring[0];
        double best_d = dist(best, pos);
        for (auto& t : ring) {
            double d = dist(t, pos);
            if (d < best_d || (d == best_d && (t.y < best.y || (t.y == best.y && t.x < best.x)))) {
                best = t;
                best_d = d;
            }
        }
        Point np{best.x, best.y};
        if (m.kind == 0) villagers.get(m.id)->position = np;
        else if (m.kind == 1) units.get(m.id)->position = np;
        else world.resources.get(m.id)->position = np;
    }
}

void Simulation::advance_construction(double dt) {
    auto ids = world.buildings.ids();
    for (int id : ids) {
        Building* building = world.buildings.get(id);
        if (!building || building->complete()) continue;
        std::vector<Villager*> active;
        for (int vid : building->builders.order) {
            Villager* v = villagers.get(vid);
            if (v && v->mode == VMode::Build && v->target_id == building->id) active.push_back(v);
        }
        if (active.empty()) continue;
        if (building->progress <= 0) clear_footprint(*building);
        double build_time = building_mechanics(mechanics, building->kind)["build_time"].n;
        double n_build = static_cast<double>(active.size());
        if (v17_walk) n_build = std::min(n_build, static_cast<double>(build_spots(*building)));  // v17: one ring of builders
        double work_rate = (n_build + 2) / (3 * build_time);
        if (civ_v10 && building->owner > 0) {
            const CivInfo& ci = civ_info(building->owner);
            work_rate *= (building->kind == "wonder" ? ci.wonder_build_speed_mul : ci.build_speed_mul);
        }
        building->progress = std::min(1.0, building->progress + work_rate * dt);
        if (!building->complete()) continue;
        building->hp = building_mechanics(mechanics, building->kind)["hp"].n;
        for (Villager* v : active) {
            v->mode = VMode::Idle;
            v->target_id = -1;
        }
        record("construction_completed", sid("building", building->id));
        if (building->kind == "farm") spawn_farm_node(*building);
        if (building->kind == "town_center" && civ_info(building->owner).nomad_scout) {
            // v10 Huns: the first Town Center of a nomad start spawns a scouting horse (modelled as a scout).
            int tcs = 0;
            for (int bid : world.buildings.order)
                if (const Building* o = world.buildings.get(bid); o && o->owner == building->owner && o->kind == "town_center" && o->complete()) ++tcs;
            if (tcs == 1) {
                auto adj = adjacent_tiles(building_tiles(*building));
                for (Point pt : adj)
                    if (world.walkable(pt)) {
                        spawn_unit("scout", pt, building->owner);
                        break;
                    }
            }
        }
        if (building->kind == "dock") record("dock_built", sid("building", building->id));
        if (building->kind == "wonder") {
            Player& p = players[building->owner];
            if (p.wonder_done_at < 0) p.wonder_done_at = time;
            record("wonder_completed", sid("building", building->id));
        }
    }
}

void Simulation::spawn_farm_node(Building& building) {
    const Json& spec = mechanics["resources"]["farm"];
    ResourceNode node;
    node.id = next_entity_id++;
    node.kind = "farm";
    node.position = {building.position.x + 1, building.position.y + 1};
    node.amount = spec["amount"].n * civ_info(building.owner).farm_food_mul;  // v10 Chinese x1.1
    node.passable = true;
    node.owner = building.owner;
    int nid = node.id;
    world.resources.set(nid, std::move(node));
    record("farm_placed", sid("building", building.id));
}

void Simulation::rot_resources(double dt) {
    for (int id : world.resources.order) {
        ResourceNode* node = world.resources.get(id);
        if (!node) continue;
        if (node->rot_per_s > 0 && node->amount > 0 && !node->alive) {
            double lost = std::min(node->amount, node->rot_per_s * dt);
            node->amount -= lost;
            rotted_food += lost;
        }
    }
}

std::vector<std::tuple<double, double, double>> Simulation::los_sources(int pid) const {
    std::vector<std::tuple<double, double, double>> src;
    double vlos = mechanics["villager"]["los"].n;
    for (int id : villagers.order) {
        const Villager* v = villagers.get(id);
        if (v && v->owner == pid && v->mode != VMode::Garrison) src.emplace_back(v->position.x, v->position.y, vlos);
    }
    double sc = 4;
    if (pid >= 1 && pid < (int)players.size()) {
        // const method can't call scout_stats easily if non-const; duplicate
        const Json& spec = mechanics["scout"];
        const std::string& age = players[pid].age;
        sc = spec["los"][age].n;
    }
    for (int id : units.order) {
        const Unit* u = units.get(id);
        if (u && u->owner == pid && u->kind == "scout") src.emplace_back(u->position.x, u->position.y, sc);
        if (u && u->owner == pid && (u->kind == "fishing_ship" || u->kind == "transport_ship")) {
            const Json& ext = mechanics["extensions"][u->kind];
            double los = ext.has("los") ? ext["los"].n : 5.0;
            src.emplace_back(u->position.x, u->position.y, los);
        }
    }
    for (int id : world.buildings.order) {
        const Building* b = world.buildings.get(id);
        if (b && b->owner == pid && b->complete()) {
            Point c = b->center();
            double los = building_mechanics(mechanics, b->kind)["los"].n;
            if (b->kind == "town_center") los += civ_info(pid).tc_los_add;  // v10 Chinese +7
            src.emplace_back(c.x, c.y, los);
        }
    }
    double slos = mechanics["resources"]["sheep"]["los_owned"].n;
    for (int id : world.resources.order) {
        const ResourceNode* n = world.resources.get(id);
        if (n && n->kind == "sheep" && n->alive && n->owner == pid && n->mode != "aboard")
            src.emplace_back(n->position.x, n->position.y, slos);
    }
    return src;
}

namespace {
bool footprint_set(int x0, int y0, int w, int h, const std::vector<uint8_t>& mask, int width, int height) {
    if (width <= 0 || height <= 0 || static_cast<int>(mask.size()) < width * height) return false;
    for (int y = y0; y < y0 + h; ++y) {
        for (int x = x0; x < x0 + w; ++x) {
            if (x < 0 || y < 0 || x >= width || y >= height) continue;
            if (mask[y * width + x]) return true;
        }
    }
    return false;
}
}  // namespace

void Simulation::remember_sight(int pid) {
    if (pid <= 0 || pid >= static_cast<int>(players.size())) return;
    Player& player = players[pid];
    const int width = player.fog.width;
    const int height = player.fog.height;
    const bool grid = width > 0 && height > 0 && static_cast<int>(player.fog.visible.size()) == width * height &&
                      static_cast<int>(player.fog.explored.size()) == width * height;
    for (int id : world.buildings.order) {
        const Building* building = world.buildings.get(id);
        if (!building) continue;
        const int x = static_cast<int>(building->position.x);
        const int y = static_cast<int>(building->position.y);
        const bool vis = !grid || footprint_set(x, y, building->width, building->height, player.fog.visible, width, height);
        const bool explored = vis || !grid || footprint_set(x, y, building->width, building->height, player.fog.explored, width, height);
        if (vis) {
            KnownBuilding seen;
            seen.id = building->id;
            seen.kind = building->kind;
            seen.x = x;
            seen.y = y;
            seen.w = building->width;
            seen.h = building->height;
            seen.owner = building->owner;
            seen.progress = building->progress;
            seen.hp = building->hp;
            seen.garrison = static_cast<int>(building->garrison.size());
            seen.visible = true;
            player.known_buildings.set(building->id, seen);
        } else if (explored) {
            if (KnownBuilding* seen = player.known_buildings.get(building->id)) seen->visible = false;
        } else {
            player.known_buildings.erase(building->id);
        }
    }
    std::vector<int> gone;
    for (int id : player.known_buildings.order) {
        if (world.buildings.contains(id)) continue;
        const KnownBuilding* seen = player.known_buildings.get(id);
        if (!seen) continue;
        const bool vis = !grid || footprint_set(seen->x, seen->y, seen->w, seen->h, player.fog.visible, width, height);
        if (vis) gone.push_back(id);
    }
    for (int id : gone) player.known_buildings.erase(id);
}

bool Simulation::player_observes_event(int player, const Event& ev) const {
    if (player <= 0 || !fog_enabled) return true;
    if (player >= static_cast<int>(players.size())) return false;
    const auto colon = ev.actor.rfind(':');
    if (colon == std::string::npos) return true;
    const int id = std::atoi(ev.actor.c_str() + colon + 1);
    const std::string kind = ev.actor.substr(0, colon);
    const Player& self = players[player];
    auto see = [&](int owner, Point pos) { return owner == player || self.fog.is_visible(pos); };
    if (kind == "villager") {
        const Villager* v = villagers.get(id);
        return v && see(v->owner, v->position);
    }
    if (kind == "unit") {
        const Unit* u = units.get(id);
        return u && see(u->owner, u->position);
    }
    if (kind == "node") {
        if (self.known.contains(id)) return true;
        const ResourceNode* n = world.resources.get(id);
        return n && self.fog.is_visible(n->position);
    }
    if (kind == "building" || kind == "town_center") {
        if (self.known_buildings.contains(id)) return true;
        const Building* b = world.buildings.get(id);
        return b && see(b->owner, b->center());
    }
    return true;
}

void Simulation::update_fog() {
    for (int pid = 1; pid <= n_players; ++pid) {
        Player& player = players[pid];
        if (!fog_enabled) {
            for (int id : world.resources.order) {
                ResourceNode* node = world.resources.get(id);
                if (!node) continue;
                bool keep = node->amount > EPS || (node->alive && (node->kind == "sheep" || node->kind == "boar" || node->kind == "deer"));
                if (keep) {
                    KnownNode kn;
                    kn.id = node->id;
                    kn.kind = node->kind;
                    kn.x = node->position.x;
                    kn.y = node->position.y;
                    kn.amount = node->amount;
                    kn.visible = true;
                    kn.last_seen = time;
                    kn.owner = node->owner;
                    kn.alive = node->alive;
                    player.known.set(node->id, kn);
                } else {
                    player.known.erase(node->id);
                }
            }
            std::vector<int> drop;
            for (int id : player.known.order)
                if (!world.resources.contains(id)) drop.push_back(id);
            for (int id : drop) player.known.erase(id);
            std::fill(player.fog.explored.begin(), player.fog.explored.end(), 1);
            std::fill(player.fog.visible.begin(), player.fog.visible.end(), 1);
            remember_sight(pid);
            continue;
        }
        player.fog.update(los_sources(pid));
        int w = player.fog.width, h = player.fog.height;
        for (int id : world.resources.order) {
            ResourceNode* node = world.resources.get(id);
            if (!node) continue;
            int tx = tile_coord(node->position.x), ty = tile_coord(node->position.y);
            if (tx < 0 || ty < 0 || tx >= w || ty >= h) continue;
            if (player.fog.visible[ty * w + tx]) {
                bool keep = node->amount > EPS || (node->alive && (node->kind == "sheep" || node->kind == "boar" || node->kind == "deer"));
                if (keep) {
                    KnownNode kn;
                    kn.id = node->id;
                    kn.kind = node->kind;
                    kn.x = node->position.x;
                    kn.y = node->position.y;
                    kn.amount = node->amount;
                    kn.visible = true;
                    kn.last_seen = time;
                    kn.owner = node->owner;
                    kn.alive = node->alive;
                    player.known.set(node->id, kn);
                } else {
                    player.known.erase(node->id);
                }
            } else if (node->kind == "deer" && node->alive) {
                // A live deer is a Gaia unit, not a pile. Explored ground may
                // stay, but the deer itself leaves no last-seen ghost.
                player.known.erase(node->id);
            } else if (KnownNode* k = player.known.get(node->id)) {
                if (k->visible) k->visible = false;
            }
        }
        std::vector<int> drop;
        for (int id : player.known.order)
            if (!world.resources.contains(id)) drop.push_back(id);
        for (int id : drop) player.known.erase(id);
        remember_sight(pid);
    }
}

}  // namespace aoe
