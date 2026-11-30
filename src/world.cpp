#include "sim.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <queue>
#include <unordered_map>

namespace aoe {
namespace {

const double SQRT2 = std::sqrt(2.0);
const int DDX[8] = {1, -1, 0, 0, 1, 1, -1, -1};
const int DDY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
const double DCOST[8] = {1, 1, 1, 1, SQRT2, SQRT2, SQRT2, SQRT2};

const std::vector<uint8_t>& disk_mask(int r) {
    thread_local std::unordered_map<int, std::vector<uint8_t>> cache;  // thread_local: games run in parallel
    auto it = cache.find(r);
    if (it != cache.end()) return it->second;
    int n = 2 * r + 1;
    std::vector<uint8_t> m(n * n, 0);
    double lim = double(r) * double(r) + 0.5;
    for (int y = -r; y <= r; ++y) {
        for (int x = -r; x <= r; ++x) {
            double s = double(x) * double(x) + double(y) * double(y);
            if (s <= lim) m[(y + r) * n + (x + r)] = 1;
        }
    }
    auto [ins, ok] = cache.emplace(r, std::move(m));
    return ins->second;
}

Point point_in_band(PyRandom& rng, Point center, double mn, double mx) {
    double angle = rng.uniform(0, 2 * py_pi());
    double radius = rng.uniform(mn, mx);
    return {py_round_half_even(center.x + std::cos(angle) * radius),
            py_round_half_even(center.y + std::sin(angle) * radius)};
}

ResourceNode make_node(const Json& mechanics, int node_id, const std::string& kind, Point point) {
    const Json& spec = mechanics["resources"][kind];
    ResourceNode node;
    node.id = node_id;
    node.kind = kind;
    node.position = point;
    node.amount = spec["amount"].n;
    node.passable = spec["passable"].b;
    if (kind == "sheep" || kind == "boar" || kind == "deer") {
        node.hp = node.max_hp = spec["hp"].n;
        node.alive = true;
        node.home = point;
        node.has_home = true;
        if (kind == "sheep") node.mobile = "herd";
        else if (kind == "boar") node.mobile = "lure";
        else node.mobile = "flee";
    }
    return node;
}

}  // namespace

std::vector<Point> building_tiles(const Building& b) {
    std::vector<Point> t;
    int x0 = static_cast<int>(b.position.x), y0 = static_cast<int>(b.position.y);
    for (int x = x0; x < x0 + b.width; ++x)
        for (int y = y0; y < y0 + b.height; ++y) t.push_back({double(x), double(y)});
    return t;
}

std::vector<Point> adjacent_tiles(const std::vector<Point>& pts) {
    std::vector<Point> occ;
    auto in_occ = [&](Point p) {
        for (auto& q : occ)
            if (q.x == p.x && q.y == p.y) return true;
        return false;
    };
    for (auto p : pts) {
        Point t = tile_of(p);
        if (!in_occ(t)) occ.push_back(t);
    }
    std::vector<Point> out;
    auto in_out = [&](Point p) {
        for (auto& q : out)
            if (q.x == p.x && q.y == p.y) return true;
        return false;
    };
    for (auto p : occ) {
        for (int k = 0; k < 8; ++k) {
            Point c{p.x + DDX[k], p.y + DDY[k]};
            if (!in_occ(c) && !in_out(c)) out.push_back(c);
        }
    }
    return out;
}

void WorldMap::recompute_blocked() {
    region_valid = false;
    blocked.assign(width * height, 0);
    if ((int)water.size() != width * height) water.assign(width * height, 0);
    for (int i = 0; i < width * height; ++i)
        if (water[i]) blocked[i] = 1;
    for (int id : resources.order) {
        ResourceNode* n = resources.get(id);
        if (!n || n->passable || !(n->amount > 0)) continue;
        int x = tile_coord(n->position.x), y = tile_coord(n->position.y);
        if (in_bounds_xy(x, y)) blocked[y * width + x] = 1;
    }
    for (int id : buildings.order) {
        Building* b = buildings.get(id);
        if (!b || b->kind == "farm" || !b->blocks_movement) continue;
        int x0 = static_cast<int>(b->position.x), y0 = static_cast<int>(b->position.y);
        for (int x = x0; x < x0 + b->width; ++x)
            for (int y = y0; y < y0 + b->height; ++y)
                if (in_bounds_xy(x, y)) blocked[y * width + x] = 1;
    }
    blocked_valid = true;
}

void WorldMap::recompute_regions() {
    if (!blocked_valid) recompute_blocked();
    region.assign(width * height, -1);
    std::vector<int> q;
    int next = 0;
    for (int i = 0; i < width * height; ++i) {
        if (blocked[i] || region[i] >= 0) continue;
        region[i] = next;
        q.assign(1, i);
        for (size_t h = 0; h < q.size(); ++h) {
            int c = q[h], cx = c % width, cy = c / width;
            const int nb[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            for (auto& d : nb) {
                int nx = cx + d[0], ny = cy + d[1];
                if (!in_bounds_xy(nx, ny)) continue;
                int n = ny * width + nx;
                if (blocked[n] || region[n] >= 0) continue;
                region[n] = next;
                q.push_back(n);
            }
        }
        ++next;
    }
    region_valid = true;
}

// A transport needs a coast the starting villagers can walk to and a route
// to another coast. A nearby inland pond is a fine water tile, but cannot
// serve as a crossing.
std::vector<uint8_t> WorldMap::transport_crossing_water(Point start) {
    std::vector<uint8_t> eligible(width * height), visited(width * height);
    if (!blocked_valid) recompute_blocked();
    if (!region_valid) recompute_regions();
    const int sx = tile_coord(start.x), sy = tile_coord(start.y);
    if (!in_bounds_xy(sx, sy) || region[sy * width + sx] < 0) return eligible;
    const int home = region[sy * width + sx];
    constexpr int dx[] = {1, -1, 0, 0};
    constexpr int dy[] = {0, 0, 1, -1};
    std::vector<uint8_t> home_island(width * height);
    std::vector<int> island{sy * width + sx};
    home_island[island.front()] = 1;
    for (size_t i = 0; i < island.size(); ++i) {
        const int lx = island[i] % width, ly = island[i] / width;
        for (int d = 0; d < 4; ++d) {
            const int nx = lx + dx[d], ny = ly + dy[d];
            if (!in_bounds_xy(nx, ny)) continue;
            const int next = ny * width + nx;
            if ((!water.empty() && water[next]) || home_island[next]) continue;
            home_island[next] = 1;
            island.push_back(next);
        }
    }

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int seed = y * width + x;
            if (visited[seed] || !sail_at(x, y)) continue;
            visited[seed] = 1;
            std::vector<int> component{seed};
            bool home_coast = false;
            bool other_land = false;
            for (size_t i = 0; i < component.size(); ++i) {
                const int from = component[i];
                const int fx = from % width, fy = from / width;
                for (int d = 0; d < 4; ++d) {
                    const int nx = fx + dx[d], ny = fy + dy[d];
                    if (!in_bounds_xy(nx, ny)) continue;
                    const int next = ny * width + nx;
                    const int land = region[next];
                    home_coast |= land == home;
                    other_land |= land >= 0 && !home_island[next];
                    if (!visited[next] && sail_at(nx, ny)) {
                        visited[next] = 1;
                        component.push_back(next);
                    }
                }
            }
            if (home_coast && other_land)
                for (int tile : component) eligible[tile] = 1;
        }
    }
    return eligible;
}

bool WorldMap::blocked_at(int x, int y, int ignore_building) const {
    if (!in_bounds_xy(x, y)) return true;
    if (!blocked_valid) const_cast<WorldMap*>(this)->recompute_blocked();
    if (!blocked[y * width + x]) return false;
    if (ignore_building < 0) return true;
    const Building* b = buildings.get(ignore_building);
    if (!b) return true;
    if (b->covers(x, y)) {
        if (water[y * width + x]) return true;
        return false;
    }
    return true;
}

bool WorldMap::walkable(Point p) const {
    int x = tile_coord(p.x), y = tile_coord(p.y);
    return in_bounds_xy(x, y) && !blocked_at(x, y);
}

bool WorldMap::sail_at(int x, int y) const {
    if (!in_bounds_xy(x, y)) return false;
    int i = y * width + x;
    if (i < static_cast<int>(water.size()) && water[i]) return true;
    return i < static_cast<int>(amphibious.size()) && amphibious[i];
}

bool WorldMap::footprint_free(Point origin, int w, int h, bool on_water, bool farm) const {
    if (!blocked_valid) const_cast<WorldMap*>(this)->recompute_blocked();
    int x0 = static_cast<int>(origin.x), y0 = static_cast<int>(origin.y);
    std::vector<std::pair<int, int>> fp;
    for (int x = x0; x < x0 + w; ++x)
        for (int y = y0; y < y0 + h; ++y) {
            if (!in_bounds_xy(x, y)) return false;
            fp.push_back({x, y});
        }
    auto in_fp = [&](int x, int y) {
        for (auto& t : fp)
            if (t.first == x && t.second == y) return true;
        return false;
    };
    if (on_water) {
        // Navigable ice is sailable and unbuildable. Ships cross it. A dock does not,
        // and neither does any other footprint. Rock stays unbuildable on land only.
        if (!unbuildable.empty()) {
            for (auto& t : fp)
                if (unbuildable[t.second * width + t.first]) return false;
        }
        bool amp_only = true;
        for (auto& t : fp) {
            int i = t.second * width + t.first;
            bool amp = i < static_cast<int>(amphibious.size()) && amphibious[i];
            bool wet = i < static_cast<int>(water.size()) && water[i];
            if (!amp && !wet) return false;
            if (!amp) amp_only = false;
        }
        for (int id : resources.order) {
            const ResourceNode* n = resources.get(id);
            if (!n || !(n->amount > 0)) continue;
            int x = tile_coord(n->position.x), y = tile_coord(n->position.y);
            if (in_fp(x, y)) return false;
        }
        for (int id : buildings.order) {
            const Building* b = buildings.get(id);
            if (!b) continue;
            for (auto& t : fp)
                if (b->covers(t.first, t.second)) return false;
        }
        // Mangrove shallows take a dock, mill, or farm with no dry neighbor.
        if (amp_only) return true;
        for (auto& t : fp) {
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy) {
                    int nx = t.first + dx, ny = t.second + dy;
                    if (in_bounds_xy(nx, ny) && !water[ny * width + nx] && !in_fp(nx, ny)) return true;
                }
        }
        return false;
    }
    for (auto& t : fp)
        if (blocked[t.second * width + t.first]) return false;
    if (!unbuildable.empty()) {
        for (auto& t : fp)
            if (unbuildable[t.second * width + t.first]) return false;
    }
    if (farm && !nofarm.empty()) {
        for (auto& t : fp)
            if (nofarm[t.second * width + t.first]) return false;
    }
    for (int id : buildings.order) {
        const Building* b = buildings.get(id);
        if (!b || b->kind != "farm") continue;
        for (auto& t : fp)
            if (b->covers(t.first, t.second)) return false;
    }
    // Open gates are absent from the blocked grid so villagers can walk through. The gate still
    // occupies the tile, so another building cannot be placed on it.
    for (int id : buildings.order) {
        const Building* b = buildings.get(id);
        if (!b || b->blocks_movement || b->kind == "farm") continue;
        for (auto& t : fp)
            if (b->covers(t.first, t.second)) return false;
    }
    return true;
}

std::vector<Point> find_path(WorldMap& world, Point start, const std::vector<Point>& goals_in, int ignore_building,
                            const std::vector<uint8_t>* extra_blocked) {
    if (!world.blocked_valid) world.recompute_blocked();
    Point start_tile = tile_of(start);
    int sx = static_cast<int>(start_tile.x), sy = static_cast<int>(start_tile.y);
    std::vector<uint8_t> goal(world.width * world.height, 0);
    std::vector<std::pair<int, int>> goal_list;
    auto consider = [&](int x, int y, bool check_block) {
        if (!world.in_bounds_xy(x, y)) return;
        if (check_block && world.blocked_at(x, y, ignore_building)) return;
        int i = y * world.width + x;
        if (!goal[i]) {
            goal[i] = 1;
            goal_list.push_back({x, y});
        }
    };
    for (auto g : goals_in) {
        Point t = tile_of(g);
        int x = static_cast<int>(t.x), y = static_cast<int>(t.y);
        if (world.in_bounds_xy(x, y)) consider(x, y, false);
    }
    if (world.in_bounds_xy(sx, sy) && goal[sy * world.width + sx]) return {};
    goal.assign(world.width * world.height, 0);
    goal_list.clear();
    for (auto g : goals_in) {
        Point t = tile_of(g);
        int x = static_cast<int>(t.x), y = static_cast<int>(t.y);
        if (!world.in_bounds_xy(x, y)) continue;
        if (world.blocked_at(x, y, ignore_building)) continue;
        if (extra_blocked && y * world.width + x < static_cast<int>(extra_blocked->size()) && (*extra_blocked)[y * world.width + x]) continue;
        consider(x, y, false);
    }
    if (goal_list.empty()) return {};
    // Exact early exit (15 Nov 2026): A* moves diagonally only when both side tiles are free, so
    // reachability is 4-connectivity of unblocked tiles. If no goal shares a region with the
    // start, A* would flood the whole region and fail; skip that. Found paths are unchanged.
    if (ignore_building < 0 && !extra_blocked && world.in_bounds_xy(sx, sy)) {
        if (!world.region_valid) world.recompute_regions();
        int starts[5], ns = 0;
        if (world.region[sy * world.width + sx] >= 0) starts[ns++] = world.region[sy * world.width + sx];
        else {
            const int nb[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            for (auto& d : nb) {
                int nx = sx + d[0], ny = sy + d[1];
                if (world.in_bounds_xy(nx, ny) && world.region[ny * world.width + nx] >= 0) starts[ns++] = world.region[ny * world.width + nx];
            }
        }
        bool reachable = false;
        for (auto& g : goal_list) {
            int r = world.region[g.second * world.width + g.first];
            for (int k = 0; k < ns && !reachable; ++k) reachable = r == starts[k];
            if (reachable) break;
        }
        if (!reachable) return {};
    }
    const bool single = goal_list.size() == 1;
    auto heuristic = [&](int x, int y) {
        if (single) {
            double dx = double(x) - goal_list[0].first;
            double dy = double(y) - goal_list[0].second;
            return py_sqrt_sumsq(dx, dy);
        }
        double best = 1e300;
        for (auto& g : goal_list) {
            double dx = double(x) - g.first;
            double dy = double(y) - g.second;
            double h = py_sqrt_sumsq(dx, dy);
            if (h < best) best = h;
        }
        return best;
    };
    struct HN {
        double f;
        uint64_t serial;
        int x, y;
    };
    struct Cmp {
        bool operator()(const HN& a, const HN& b) const {
            if (a.f != b.f) return a.f > b.f;
            return a.serial > b.serial;
        }
    };
    std::priority_queue<HN, std::vector<HN>, Cmp> heap;
    std::vector<double> cost(world.width * world.height, std::numeric_limits<double>::infinity());
    std::vector<int> previous(world.width * world.height, -1);
    if (!world.in_bounds_xy(sx, sy)) return {};
    int sidx = sy * world.width + sx;
    cost[sidx] = 0;
    previous[sidx] = -2;
    uint64_t serial = 0;
    heap.push({0.0, serial++, sx, sy});
    int expansions = 0;
    while (!heap.empty()) {
        HN cur = heap.top();
        heap.pop();
        int idx = cur.y * world.width + cur.x;
        if (goal[idx]) {
            std::vector<Point> path;
            int c = idx;
            while (c != sidx) {
                int cx = c % world.width, cy = c / world.width;
                path.push_back({double(cx), double(cy)});
                c = previous[c];
                if (c < 0) break;
            }
            std::reverse(path.begin(), path.end());
            return path;
        }
        ++expansions;
        if (expansions > 20000) return {};
        double base = cost[idx];
        for (int k = 0; k < 8; ++k) {
            int nx = cur.x + DDX[k], ny = cur.y + DDY[k];
            if (!world.in_bounds_xy(nx, ny)) continue;
            if (world.blocked_at(nx, ny, ignore_building)) continue;
            auto extra_hit = [&](int x, int y) {
                if (!extra_blocked || !world.in_bounds_xy(x, y)) return false;
                size_t i = static_cast<size_t>(y * world.width + x);
                return i < extra_blocked->size() && (*extra_blocked)[i];
            };
            if (extra_hit(nx, ny)) continue;
            if (DDX[k] && DDY[k]) {
                if (world.blocked_at(cur.x + DDX[k], cur.y, ignore_building) ||
                    world.blocked_at(cur.x, cur.y + DDY[k], ignore_building))
                    continue;
                if (extra_hit(cur.x + DDX[k], cur.y) || extra_hit(cur.x, cur.y + DDY[k])) continue;
            }
            double new_cost = base + DCOST[k];
            int nidx = ny * world.width + nx;
            if (new_cost >= cost[nidx]) continue;
            cost[nidx] = new_cost;
            previous[nidx] = idx;
            heap.push({new_cost + heuristic(nx, ny), serial++, nx, ny});
        }
    }
    return {};
}

void FogMap::update(const std::vector<std::tuple<double, double, double>>& sources) {
    std::fill(visible.begin(), visible.end(), 0);
    for (auto& s : sources) {
        double x = std::get<0>(s), y = std::get<1>(s), los = std::get<2>(s);
        int r = static_cast<int>(los + 0.5);
        if (r <= 0) r = 1;
        int cx = static_cast<int>(py_round_half_even(x));
        int cy = static_cast<int>(py_round_half_even(y));
        int x0 = std::max(0, cx - r), x1 = std::min(width, cx + r + 1);
        int y0 = std::max(0, cy - r), y1 = std::min(height, cy + r + 1);
        if (x0 >= x1 || y0 >= y1) continue;
        const auto& mask = disk_mask(r);
        int n = 2 * r + 1;
        for (int yy = y0; yy < y1; ++yy) {
            int my = yy - (cy - r);
            for (int xx = x0; xx < x1; ++xx) {
                int mx = xx - (cx - r);
                if (mask[my * n + mx]) visible[yy * width + xx] = 1;
            }
        }
    }
    for (size_t i = 0; i < explored.size(); ++i) explored[i] = explored[i] || visible[i];
}

bool FogMap::is_visible(Point p) const {
    int tx = tile_coord(p.x), ty = tile_coord(p.y);
    if (tx < 0 || ty < 0 || tx >= width || ty >= height) return false;
    return visible[ty * width + tx] != 0;
}

bool FogMap::is_explored(Point p) const {
    int tx = tile_coord(p.x), ty = tile_coord(p.y);
    if (tx < 0 || ty < 0 || tx >= width || ty >= height) return false;
    return explored[ty * width + tx] != 0;
}

double FogMap::explored_fraction() const {
    if (explored.empty()) return 0;
    int c = 0;
    for (auto v : explored) c += v ? 1 : 0;
    return double(c) / double(explored.size());
}

WorldMap generate_map(int seed, int size, int n_players, const std::string& water, int wolves_or_neg, const Json& mechanics) {
    if (size < 64) throw std::runtime_error("size");
    if (n_players < 1 || n_players > 8) throw std::runtime_error("n_players");
    PyRandom rng(seed);
    WorldMap world;
    world.width = size;
    world.height = size;
    world.option = water;
    world.water.assign(size * size, 0);

    if (n_players > 2) {
        // Multi-player radial Free-For-All generator (up to 8 players on tiny/compact maps)
        const double cx = size * 0.5;
        const double cy = size * 0.5;
        const double radius = size * 0.34;
        const double phase = rng.uniform(0.0, 6.283185307179586);
        std::vector<Point> tc_centers;
        for (int pid = 1; pid <= n_players; ++pid) {
            double ang = phase + (2.0 * 3.141592653589793 * (pid - 1)) / n_players;
            int tx = std::max(5, std::min(size - 9, static_cast<int>(py_round_half_even(cx + radius * std::cos(ang))) - 2));
            int ty = std::max(5, std::min(size - 9, static_cast<int>(py_round_half_even(cy + radius * std::sin(ang))) - 2));
            Building tc;
            tc.id = pid;
            tc.kind = "town_center";
            tc.position = {double(tx), double(ty)};
            tc.width = 4;
            tc.height = 4;
            tc.owner = pid;
            tc.hp = mechanics["buildings"]["town_center"]["hp"].n;
            tc.progress = 1;
            world.buildings.set(pid, tc);
            if (pid == 1) world.start1 = tc.position;
            if (pid == 2) { world.start2 = tc.position; world.has_start2 = true; }
            tc_centers.push_back({tx + 1.5, ty + 1.5});
        }
        world.next_id = n_players + 1;
        auto add_node = [&](const std::string& kind, Point point) {
            ResourceNode node = make_node(mechanics, world.next_id, kind, point);
            world.next_id += 1;
            world.resources.set(node.id, node);
            if (!node.passable) world.invalidate();
        };
        auto spot_ok = [&](Point point) {
            if (!(world.in_bounds_pt(point) && point.x >= 1 && point.x <= size - 2 && point.y >= 1 && point.y <= size - 2))
                return false;
            int x = static_cast<int>(point.x), y = static_cast<int>(point.y);
            if (world.blocked_at(x, y)) return false;
            for (int id : world.resources.order) {
                ResourceNode* n = world.resources.get(id);
                if (dist(point, n->position) < 1.0) return false;
            }
            for (int id : world.buildings.order) {
                Building* b = world.buildings.get(id);
                if (b->covers(x, y)) return false;
            }
            return true;
        };
        auto place_near = [&](Point c_pt, const std::string& kind, int count, double b0, double b1) {
            for (int i = 0; i < count; ++i) {
                for (int attempt = 0; attempt < 250; ++attempt) {
                    Point pt = point_in_band(rng, c_pt, b0, b1);
                    if (spot_ok(pt)) { add_node(kind, pt); break; }
                }
            }
        };
        auto place_cluster_near = [&](Point c_pt, const std::string& kind, int count, double b0, double b1, int spread) {
            std::vector<Point> offsets;
            for (int dx = -spread; dx <= spread; ++dx)
                for (int dy = -spread; dy <= spread; ++dy)
                    if (std::abs(dx) + std::abs(dy) <= spread) offsets.push_back({double(dx), double(dy)});
            for (int attempt = 0; attempt < 250; ++attempt) {
                Point cc = point_in_band(rng, c_pt, b0, b1);
                rng.shuffle(offsets);
                std::vector<Point> pts;
                for (int i = 0; i < count && i < static_cast<int>(offsets.size()); ++i)
                    pts.push_back({cc.x + offsets[i].x, cc.y + offsets[i].y});
                bool ok = (static_cast<int>(pts.size()) == count);
                for (auto& p : pts) if (!spot_ok(p)) ok = false;
                if (ok) {
                    for (auto& p : pts) add_node(kind, p);
                    return;
                }
            }
            // Fallback individual placement on crowded tiny maps
            place_near(c_pt, kind, count, b0, b1);
        };
        // Compact personal starter resources around each player's TC (scarce so players MUST contest neutral resources!)
        for (const Point& c_pt : tc_centers) {
            place_cluster_near(c_pt, "sheep", 4, 3.5, 6.0, 2);
            place_near(c_pt, "boar", 1, 7.0, 11.0);
            place_cluster_near(c_pt, "berries", 4, 6.0, 9.5, 2);
            place_cluster_near(c_pt, "gold", 4, 6.5, 10.5, 2);
            place_cluster_near(c_pt, "stone", 3, 7.5, 11.5, 2);
            for (int patch = 0; patch < 2; ++patch) {
                Point pc = point_in_band(rng, c_pt, 8.0, 13.0);
                for (int t = 0; t < 12; ++t) {
                    Point pt{pc.x + rng.randint(-3, 3), pc.y + rng.randint(-3, 3)};
                    if (spot_ok(pt) && dist(pt, c_pt) > 5.5) add_node("wood", pt);
                }
            }
        }
        // Contested neutral central treasure ring (shared gold, stone, wood, deer, boars!)
        Point mid{double(size / 2), double(size / 2)};
        for (int g = 0; g < 3; ++g) place_cluster_near(mid, "gold", 6, 1.5, size * 0.16, 2);
        for (int s = 0; s < 3; ++s) place_cluster_near(mid, "stone", 5, 1.5, size * 0.17, 2);
        for (int d = 0; d < 2; ++d) place_cluster_near(mid, "deer", 4, 2.0, size * 0.18, 2);
        place_near(mid, "boar", 4, 2.0, size * 0.18);
        place_near(mid, "berries", 8, 2.0, size * 0.18);
        for (int patch = 0; patch < 5; ++patch) {
            Point pc = point_in_band(rng, mid, 2.0, size * 0.22);
            for (int t = 0; t < 14; ++t) {
                Point pt{pc.x + rng.randint(-3, 3), pc.y + rng.randint(-3, 3)};
                bool far_tcs = true;
                for (const Point& tc_p : tc_centers) if (dist(pt, tc_p) < 5.5) far_tcs = false;
                if (far_tcs && spot_ok(pt)) add_node("wood", pt);
            }
        }
        world.invalidate();
        return world;
    }

    auto rot = [&](Point p) { return Point{size - 1 - p.x, size - 1 - p.y}; };
    Point top_left;
    if (n_players == 1) {
        top_left = {double(size / 2 - 2), double(size / 2 - 2)};
    } else {
        int dy = static_cast<int>(rng.randint(-size / 8, size / 8));
        top_left = {double(static_cast<int>(size * 0.22)), double(size / 2 - 2 + dy)};
    }
    Building tc;
    tc.id = 1;
    tc.kind = "town_center";
    tc.position = top_left;
    tc.width = 4;
    tc.height = 4;
    tc.owner = 1;
    tc.hp = mechanics["buildings"]["town_center"]["hp"].n;
    tc.progress = 1;
    world.buildings.set(1, tc);
    world.start1 = top_left;
    if (n_players == 2) {
        Point p2 = rot(Point{top_left.x + 3, top_left.y + 3});
        Building tc2 = tc;
        tc2.id = 2;
        tc2.position = p2;
        tc2.owner = 2;
        world.buildings.set(2, tc2);
        world.start2 = p2;
        world.has_start2 = true;
    }
    world.next_id = n_players + 1;
    Point tc_center{top_left.x + 1.5, top_left.y + 1.5};
    Point tc_center_i{py_round_half_even(tc_center.x), py_round_half_even(tc_center.y)};

    auto add_node = [&](const std::string& kind, Point point) {
        ResourceNode node = make_node(mechanics, world.next_id, kind, point);
        world.next_id += 1;
        world.resources.set(node.id, node);
        if (!node.passable) world.invalidate();
        return node.id;
    };
    std::vector<std::pair<std::string, Point>> mirror_log;
    auto record = [&](const std::string& kind, Point point) {
        add_node(kind, point);
        mirror_log.push_back({kind, point});
    };
    auto spot_ok = [&](Point point) {
        if (!(world.in_bounds_pt(point) && point.x >= 1 && point.x <= size - 2 && point.y >= 1 && point.y <= size - 2))
            return false;
        int x = static_cast<int>(point.x), y = static_cast<int>(point.y);
        if (world.blocked_at(x, y)) return false;
        for (int id : world.resources.order) {
            ResourceNode* n = world.resources.get(id);
            if (dist(point, n->position) < 1) return false;
        }
        for (int id : world.buildings.order) {
            Building* b = world.buildings.get(id);
            if (b->covers(x, y)) return false;
        }
        return true;
    };
    auto place = [&](const std::string& kind, int count, double b0, double b1) {
        for (int i = 0; i < count; ++i) {
            bool placed = false;
            for (int attempt = 0; attempt < 800; ++attempt) {
                Point point = point_in_band(rng, tc_center_i, b0, b1);
                if (spot_ok(point) && (n_players == 1 || spot_ok(rot(point)))) {
                    record(kind, point);
                    placed = true;
                    break;
                }
            }
            if (!placed) throw std::runtime_error("could not place " + kind);
        }
    };
    auto place_cluster = [&](const std::string& kind, int count, double b0, double b1, int spread) {
        std::vector<Point> offsets;
        for (int dx = -spread; dx <= spread; ++dx)
            for (int dy = -spread; dy <= spread; ++dy)
                if (std::abs(dx) + std::abs(dy) <= spread) offsets.push_back({double(dx), double(dy)});
        for (int attempt = 0; attempt < 800; ++attempt) {
            Point cluster_center = point_in_band(rng, tc_center_i, b0, b1);
            rng.shuffle(offsets);
            std::vector<Point> points;
            for (int i = 0; i < count; ++i)
                points.push_back({cluster_center.x + offsets[i].x, cluster_center.y + offsets[i].y});
            bool distinct = true;
            for (int i = 0; i < count && distinct; ++i)
                for (int j = i + 1; j < count; ++j)
                    if (points[i].x == points[j].x && points[i].y == points[j].y) distinct = false;
            bool ok = distinct;
            if (ok) {
                for (auto& p : points)
                    if (!spot_ok(p) || (n_players == 2 && !spot_ok(rot(p)))) ok = false;
            }
            if (ok) {
                for (auto& p : points) record(kind, p);
                return;
            }
        }
        throw std::runtime_error("could not place cluster " + kind);
    };

    if (water != "none") {
        // Water placement is ported for completeness. Validated games use water=none.
        std::vector<uint8_t> tiles(size * size, 0);
        if (water == "lake") {
            double angle = std::atan2(size / 2.0 - tc_center.y, size / 2.0 - tc_center.x) + rng.uniform(-0.5, 0.5);
            double distance = n_players == 2 ? rng.uniform(15.0, 19.0) : rng.uniform(16.0, 20.0);
            double cx = tc_center.x + std::cos(angle) * distance;
            double cy = tc_center.y + std::sin(angle) * distance;
            double radius = rng.uniform(4.0, 5.5);
            for (int x = 0; x < size; ++x)
                for (int y = 0; y < size; ++y)
                    if (py_hypot(x - cx, y - cy) <= radius && x >= 2 && x <= size - 3 && y >= 2 && y <= size - 3)
                        tiles[y * size + x] = 1;
        } else {
            double phase = rng.uniform(0, 6.28);
            int edge = static_cast<int>(py_round_half_even(tc_center.x - 22));
            if (edge < 6) edge = 6;
            for (int y = 0; y < size; ++y) {
                double boundary = edge + 2.0 * std::sin(y / 5.0 + phase);
                for (int x = 0; x < size; ++x)
                    if (x < boundary) tiles[y * size + x] = 1;
            }
        }
        if (n_players == 2) {
            std::vector<uint8_t> copy = tiles;
            for (int x = 0; x < size; ++x)
                for (int y = 0; y < size; ++y)
                    if (copy[y * size + x]) {
                        Point r = rot(Point{double(x), double(y)});
                        tiles[static_cast<int>(r.y) * size + static_cast<int>(r.x)] = 1;
                    }
        }
        std::vector<Point> protect{tc_center};
        if (n_players == 2) protect.push_back(rot(tc_center));
        for (int x = 0; x < size; ++x)
            for (int y = 0; y < size; ++y) {
                if (!tiles[y * size + x]) continue;
                bool keep = true;
                for (auto& p : protect)
                    if (!(dist(Point{double(x), double(y)}, p) > 10)) keep = false;
                world.water[y * size + x] = keep ? 1 : 0;
            }
        world.invalidate();
    }

    place_cluster("sheep", 4, 4.0, 7.0, 2);
    place_cluster("sheep", 2, 10.0, 18.0, 1);
    place_cluster("sheep", 2, 10.0, 18.0, 1);
    place("boar", 2, 13.0, 22.0);
    place_cluster("deer", 4, 14.0, 24.0, 2);
    place_cluster("berries", 6, 9.0, 14.0, 2);
    place_cluster("gold", 7, 8.0, 12.0, 2);
    place_cluster("gold", 4, 14.0, 22.0, 2);
    place_cluster("gold", 4, 14.0, 22.0, 2);
    place_cluster("stone", 5, 12.0, 18.0, 2);
    place_cluster("stone", 4, 16.0, 24.0, 2);

    for (int patch = 0; patch < 4; ++patch) {
        Point patch_center = point_in_band(rng, tc_center_i, 12.0, 28.0);
        for (int tree = 0; tree < 22; ++tree) {
            Point point{patch_center.x + rng.randint(-4, 4), patch_center.y + rng.randint(-4, 4)};
            if (spot_ok(point) && dist(point, tc_center_i) > 7) {
                if (n_players == 2 && !spot_ok(rot(point))) continue;
                record("wood", point);
            }
        }
    }
    if (n_players == 2) {
        Point mid{double(size / 2), double(size / 2)};
        for (int patch = 0; patch < 3; ++patch) {
            Point patch_center{py_round_half_even(mid.x + rng.uniform(-14, 14)),
                               py_round_half_even(mid.y + rng.uniform(-24, 24))};
            for (int tree = 0; tree < 18; ++tree) {
                Point point{patch_center.x + rng.randint(-4, 4), patch_center.y + rng.randint(-4, 4)};
                if (spot_ok(point) && spot_ok(rot(point)) && !(point.x == rot(point).x && point.y == rot(point).y))
                    record("wood", point);
            }
        }
        for (auto spec : {std::pair<const char*, int>{"boar", 2}, {"deer", 3}}) {
            for (int i = 0; i < spec.second; ++i) {
                for (int attempt = 0; attempt < 400; ++attempt) {
                    Point point{py_round_half_even(mid.x + rng.uniform(-16, 16)),
                                py_round_half_even(mid.y + rng.uniform(-28, 28))};
                    if (spot_ok(point) && spot_ok(rot(point)) && !(point.x == rot(point).x && point.y == rot(point).y)) {
                        record(spec.first, point);
                        break;
                    }
                }
            }
        }
    }
    auto scatter_far = [&](const std::string& kind, int count, double min_from_tc) {
        for (int i = 0; i < count; ++i) {
            for (int attempt = 0; attempt < 40; ++attempt) {
                Point point{double(rng.randint(2, size - 3)), double(rng.randint(2, size - 3))};
                if (dist(point, tc_center_i) < min_from_tc || !spot_ok(point)) continue;
                if (n_players == 2 && !spot_ok(rot(point))) continue;
                record(kind, point);
                break;
            }
        }
    };
    for (int patch = 0; patch < 8; ++patch) {
        Point center{double(rng.randint(8, size - 9)), double(rng.randint(8, size - 9))};
        if (dist(center, tc_center_i) < 22) continue;
        for (int tree = 0; tree < 16; ++tree) {
            Point point{center.x + rng.randint(-5, 5), center.y + rng.randint(-5, 5)};
            if (spot_ok(point) && (n_players == 1 || spot_ok(rot(point)))) record("wood", point);
        }
    }
    scatter_far("gold", 12, 22);
    scatter_far("stone", 8, 22);
    scatter_far("berries", 12, 18);
    scatter_far("deer", 6, 20);
    scatter_far("relic", 5, 15);

    if (water != "none") {
        std::vector<Point> shore;
        std::vector<std::pair<int, int>> water_tiles;
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x)
                if (world.water[y * size + x]) water_tiles.push_back({x, y});
        std::sort(water_tiles.begin(), water_tiles.end());
        const int sd[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
        for (auto& t : water_tiles) {
            for (auto& d : sd) {
                int nx = t.first + d[0], ny = t.second + d[1];
                if (world.in_bounds_xy(nx, ny) && !world.water[ny * size + nx]) {
                    shore.push_back({double(t.first), double(t.second)});
                    break;
                }
            }
        }
        auto round3 = [](double x) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.3f", x);
            return std::strtod(buf, nullptr);
        };
        std::sort(shore.begin(), shore.end(), [&](Point a, Point b) {
            double ka = round3(dist(a, tc_center_i)), kb = round3(dist(b, tc_center_i));
            if (ka != kb) return ka < kb;
            if (a.x != b.x) return a.x < b.x;
            return a.y < b.y;
        });
        std::vector<Point> chosen;
        for (auto tile : shore) {
            bool ok = true;
            for (auto& c : chosen)
                if (!(dist(tile, c) >= 2.0)) ok = false;
            if (ok) chosen.push_back(tile);
            if ((int)chosen.size() >= 14) break;
        }
        Point rotc = rot(tc_center_i);
        for (auto c : chosen) {
            if (!(std::min(dist(c, tc_center_i), dist(c, rotc)) <= 32)) continue;
            bool exists = false;
            for (auto& m : mirror_log)
                if (m.second.x == c.x && m.second.y == c.y) exists = true;
            if (!exists) {
                add_node("fish", c);
                mirror_log.push_back({"fish", c});
            }
        }
    }
    if (n_players == 2) {
        for (auto& item : std::vector<std::pair<std::string, Point>>(mirror_log)) {
            Point mirrored = rot(item.second);
            if ((mirrored.x == item.second.x && mirrored.y == item.second.y) || !world.in_bounds_pt(mirrored)) continue;
            bool exists = false;
            for (int id : world.resources.order) {
                ResourceNode* n = world.resources.get(id);
                Point t = tile_of(n->position);
                if (t.x == mirrored.x && t.y == mirrored.y && n->kind == item.first) exists = true;
            }
            if (!exists) add_node(item.first, mirrored);
        }
    }
    const Json& wspec = mechanics["wolf"];
    int per_player = (wolves_or_neg < 0 && n_players == 2) ? static_cast<int>(wspec["per_player_assumed"].n)
                                                           : (wolves_or_neg < 0 ? 0 : wolves_or_neg);
    double band0 = wspec["spawn_band_assumed"][0].n;
    double band1 = wspec["spawn_band_assumed"][1].n;
    std::vector<Point> centers{tc_center_i};
    if (n_players == 2) centers.push_back(rot(tc_center_i));
    for (auto center : centers) {
        for (int i = 0; i < per_player; ++i) {
            for (int attempt = 0; attempt < 400; ++attempt) {
                Point point = point_in_band(rng, center, band0, band1);
                bool seen = false;
                for (auto& w : world.wolf_spawns)
                    if (w.x == point.x && w.y == point.y) seen = true;
                if (spot_ok(point) && !seen) {
                    world.wolf_spawns.push_back(point);
                    break;
                }
            }
        }
    }
    world.invalidate();
    return world;
}

}  // namespace aoe
