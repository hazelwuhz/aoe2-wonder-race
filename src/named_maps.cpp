#include <cstdlib>
#include "paths.hpp"
#include "sim.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace aoe {
namespace {

uint32_t crc32_bytes(const std::string& s) {
    uint32_t c = 0xffffffffu;
    for (unsigned char ch : s) {
        c ^= ch;
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
    }
    return c ^ 0xffffffffu;
}

int placement_seed(const std::string& key) { return static_cast<int>(crc32_bytes(key) % 100000u); }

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

int idx(int size, int x, int y) { return y * size + x; }

void fill_disk(std::vector<uint8_t>& out, double cx, double cy, double radius, int size) {
    out.assign(size * size, 0);
    double r2 = radius * radius;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            double dx = x + 0.5 - cx;
            double dy = y + 0.5 - cy;
            if (dx * dx + dy * dy <= r2) out[idx(size, x, y)] = 1;
        }
    }
}

int mask_count(const std::vector<uint8_t>& m) {
    int n = 0;
    for (uint8_t v : m) n += v ? 1 : 0;
    return n;
}

double radius_for_fraction(double fraction, int size) {
    return std::sqrt(fraction * size * size / py_pi());
}

std::pair<double, double> clamp_center(double cx, double cy, double radius, int size) {
    double margin = std::max(radius + 1.0, 2.0);
    double hi = size - 1 - margin;
    return {std::min(std::max(cx, margin), hi), std::min(std::max(cy, margin), hi)};
}

std::vector<uint8_t> border_box(int size, int left, int right, int top, int bottom) {
    std::vector<uint8_t> box(size * size, 0);
    int x1 = size - right;
    int y1 = size - bottom;
    for (int x = left; x < x1; ++x) {
        for (int y = top; y < y1; ++y) {
            if (x >= 0 && y >= 0 && x < size && y < size) box[idx(size, x, y)] = 1;
        }
    }
    return box;
}

std::vector<uint8_t> disk_capped(double cx, double cy, int target, const std::vector<uint8_t>& allowed, int size) {
    std::vector<uint8_t> empty(size * size, 0);
    if (target <= 0 || mask_count(allowed) == 0) return empty;
    if (mask_count(allowed) <= target) return allowed;
    double lo = 0.0, hi = static_cast<double>(size);
    std::vector<uint8_t> chosen(size * size, 0);
    bool any = false;
    std::vector<uint8_t> disk;
    for (int step = 0; step < 40; ++step) {
        double mid = (lo + hi) / 2.0;
        fill_disk(disk, cx, cy, mid, size);
        int n = 0;
        for (int i = 0; i < size * size; ++i) n += (disk[i] && allowed[i]) ? 1 : 0;
        if (n >= target) {
            chosen.assign(size * size, 0);
            for (int i = 0; i < size * size; ++i) chosen[i] = (disk[i] && allowed[i]) ? 1 : 0;
            any = true;
            hi = mid;
        } else {
            lo = mid;
        }
    }
    if (!any) return empty;
    struct Tile {
        int x, y;
        double key;
    };
    std::vector<Tile> ordered;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            if (!chosen[idx(size, x, y)]) continue;
            double dx = x + 0.5 - cx;
            double dy = y + 0.5 - cy;
            ordered.push_back({x, y, dx * dx + dy * dy});
        }
    }
    std::sort(ordered.begin(), ordered.end(), [](const Tile& a, const Tile& b) {
        if (a.key != b.key) return a.key < b.key;
        if (a.x != b.x) return a.x < b.x;
        return a.y < b.y;
    });
    std::vector<uint8_t> out(size * size, 0);
    int keep = std::min(target, static_cast<int>(ordered.size()));
    for (int i = 0; i < keep; ++i) out[idx(size, ordered[i].x, ordered[i].y)] = 1;
    return out;
}

void subtract_mask(std::vector<uint8_t>& water, const std::vector<uint8_t>& land) {
    for (size_t i = 0; i < water.size(); ++i)
        if (land[i]) water[i] = 0;
}

struct Geo {
    std::vector<uint8_t> water;
    std::vector<uint8_t> unbuildable;
    std::vector<Point> starts;
    bool nomad = false;
};

Geo geography(const std::string& key, int size, int n_players) {
    Geo geo;
    geo.water.assign(size * size, 0);
    double mid = size / 2.0;
    std::vector<uint8_t> all(size * size, 1);
    std::vector<uint8_t> disk;
    auto full_disk = [&](double cx, double cy, double radius) {
        fill_disk(disk, cx, cy, radius, size);
        return disk;
    };
    if (key == "pilgrims") {
        // Northern islets and a southern mainland split by a channel.
        // Radii are assumed. The wiki does not give them.
        geo.water = all;
        std::vector<uint8_t> land(size * size, 0);
        auto paint = [&](double cx, double cy, double radius) {
            fill_disk(disk, cx, cy, radius, size);
            for (int i = 0; i < size * size; ++i) land[i] = land[i] || disk[i];
        };
        paint(30, 28, 26);
        paint(66, 28, 26);
        for (int y = 0; y < 55 && y < size; ++y)
            for (int x = 0; x < size; ++x)
                if (std::fabs(x - mid) <= 3) land[idx(size, x, y)] = 0;
        double islets[6][2] = {{16, 78}, {28, 86}, {40, 76}, {52, 86}, {64, 76}, {78, 84}};
        for (auto& islet : islets) paint(islet[0], islet[1], 3);
        subtract_mask(geo.water, land);
        for (int i = 0; i < n_players; ++i) geo.starts.push_back({islets[i][0], islets[i][1]});
        geo.nomad = true;
        return geo;
    }
    if (key == "migration") {
        geo.water = all;
        fill_disk(disk, mid, mid, radius_for_fraction(0.40, size), size);
        std::vector<uint8_t> continent(size * size, 0);
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x)
                if (disk[idx(size, x, y)] && x >= 12 && x < size - 12 && y >= 12 && y < size - 12)
                    continent[idx(size, x, y)] = 1;
        subtract_mask(geo.water, continent);
        subtract_mask(geo.water, full_disk(16, mid, 14));
        geo.starts.push_back({16, static_cast<double>(static_cast<int>(mid))});
        if (n_players == 2) {
            subtract_mask(geo.water, full_disk(size - 17, mid, 14));
            geo.starts.push_back({static_cast<double>(size - 17), static_cast<double>(static_cast<int>(mid))});
        }
        return geo;
    }
    if (key == "pacific_islands") {
        geo.water = all;
        double share = 0.08 / n_players;
        double radius = radius_for_fraction(share, size);
        int target = static_cast<int>(share * size * size);
        for (int i = 0; i < n_players; ++i) {
            double angle = py_pi() * i;
            auto [cx, cy] = clamp_center(mid + std::cos(angle) * 60.0, mid + std::sin(angle) * 60.0, radius, size);
            subtract_mask(geo.water, disk_capped(cx, cy, target, all, size));
            geo.starts.push_back({static_cast<double>(static_cast<int>(cx)), static_cast<double>(static_cast<int>(cy))});
        }
        int boxes[2][4] = {{16, 38, 16, 38}, {38, 16, 38, 16}};
        for (auto& box : boxes) {
            std::vector<uint8_t> region = border_box(size, box[0], box[1], box[2], box[3]);
            int n = mask_count(region);
            if (!n) continue;
            double sx = 0, sy = 0;
            for (int y = 0; y < size; ++y)
                for (int x = 0; x < size; ++x)
                    if (region[idx(size, x, y)]) {
                        sx += x;
                        sy += y;
                    }
            subtract_mask(geo.water, disk_capped(sx / n, sy / n, static_cast<int>(0.40 * size * size), region, size));
        }
        return geo;
    }
    if (key == "bog_islands") {
        geo.water = all;
        double share = 0.05 / n_players;
        int centers[2][2] = {{24, static_cast<int>(mid)}, {72, static_cast<int>(mid)}};
        int target = static_cast<int>(share * size * size);
        for (int i = 0; i < n_players; ++i) {
            subtract_mask(geo.water, disk_capped(centers[i][0], centers[i][1], target, all, size));
            geo.starts.push_back({static_cast<double>(centers[i][0]), static_cast<double>(centers[i][1])});
        }
        return geo;
    }
    if (key == "salt_marsh") {
        fill_disk(disk, mid, mid, radius_for_fraction(0.65, size), size);
        geo.water = all;
        subtract_mask(geo.water, disk);
        geo.starts.push_back({static_cast<double>(static_cast<int>(mid)), static_cast<double>(static_cast<int>(mid))});
        if (n_players == 2)
            geo.starts.push_back({static_cast<double>(static_cast<int>(mid) + 18), static_cast<double>(static_cast<int>(mid) - 12)});
        return geo;
    }
    if (key == "nomad") {
        geo.water = disk_capped(70, 30, static_cast<int>(0.04 * size * size), all, size);
        geo.starts.push_back({30, static_cast<double>(static_cast<int>(mid))});
        if (n_players == 2) geo.starts.push_back({70, static_cast<double>(static_cast<int>(mid) + 20)});
        geo.nomad = true;
        return geo;
    }
    if (key == "city_of_lakes") {
        double fractions[4] = {0.08, 0.09, 0.08, 0.06};
        int spots[4][2] = {{22, 22}, {74, 24}, {24, 74}, {74, 72}};
        for (int i = 0; i < 4; ++i) {
            fill_disk(disk, spots[i][0], spots[i][1], radius_for_fraction(fractions[i], size), size);
            for (int k = 0; k < size * size; ++k)
                if (disk[k]) geo.water[k] = 1;
        }
        geo.starts.push_back({static_cast<double>(static_cast<int>(mid)), static_cast<double>(static_cast<int>(mid))});
        if (n_players == 2)
            geo.starts.push_back(
                {static_cast<double>(static_cast<int>(mid) - 16), static_cast<double>(static_cast<int>(mid) + 14)});
        return geo;
    }
    if (key == "alpine_lakes") {
        double radius = std::sqrt(42.0 / py_pi());
        int spots[4][2] = {{30, 30}, {66, 28}, {28, 66}, {68, 68}};
        for (auto& spot : spots) {
            fill_disk(disk, spot[0], spot[1], radius, size);
            for (int k = 0; k < size * size; ++k)
                if (disk[k]) geo.water[k] = 1;
        }
        geo.starts.push_back({static_cast<double>(static_cast<int>(mid)), static_cast<double>(static_cast<int>(mid))});
        if (n_players == 2)
            geo.starts.push_back(
                {static_cast<double>(static_cast<int>(mid) + 14), static_cast<double>(static_cast<int>(mid) - 16)});
        return geo;
    }
    if (key == "crater_lake") {
        double outer = size / 2.0 - 10.0;
        fill_disk(disk, mid, mid, outer, size);
        geo.water = disk;
        fill_disk(disk, mid, mid, radius_for_fraction(0.05, size), size);
        subtract_mask(geo.water, disk);
        double rim = outer + 5.0;
        for (int i = 0; i < n_players; ++i) {
            double angle = py_pi() * i;
            geo.starts.push_back({static_cast<double>(static_cast<int>(mid + std::cos(angle) * rim)),
                                  static_cast<double>(static_cast<int>(mid + std::sin(angle) * rim * 0.72))});
        }
        return geo;
    }
    // Bounded approximations of the fandom page for each map. Not an RMS run.
    // 1v1 start separation: socotra, border_dispute, chaos_pit, mired, enclosed,
    // shipwreck, dorothea_quarry, crater, volcanic_island, graupel. water_nomad
    // is outside that ranking. Crater is not crater_lake.
    if (key == "socotra") {
        // Fandom AoE2 section: small island, cliffs, ocean beyond, players extremely close.
        // Assumed radius 18 and town centers whose centers are 5 tiles apart.
        geo.water = all;
        fill_disk(disk, mid, mid, 18, size);
        subtract_mask(geo.water, disk);
        geo.starts.push_back({44, 46});
        if (n_players == 2) geo.starts.push_back({49, 46});
        return geo;
    }
    if (key == "border_dispute") {
        // Fandom: close circle around a small walkable pond of boars.
        // Assumed: radius 2.5 water, because water here is not walkable.
        fill_disk(disk, mid, mid, 2.5, size);
        geo.water = disk;
        geo.starts.push_back({40, 46});
        if (n_players == 2) geo.starts.push_back({52, 46});
        return geo;
    }
    if (key == "chaos_pit") {
        // Fandom: inside a 3-tile forest ring, no water named. Assumed land, starts 18 apart.
        geo.starts.push_back({38, 46});
        if (n_players == 2) geo.starts.push_back({56, 46});
        return geo;
    }
    if (key == "mired") {
        // Fandom: villagers side-by-side on the mud, TCs just outside. No horse unit exists.
        // Starts are adjacent land tiles on the east edge of the radius-9 pond.
        fill_disk(disk, mid, mid, 9, size);
        geo.water = disk;
        geo.starts.push_back({57, 48});
        if (n_players == 2) geo.starts.push_back({57, 49});
        geo.nomad = true;
        return geo;
    }
    if (key == "enclosed") {
        // Fandom: unbuildable circle, wood and animals inside, berries/gold/stone outside.
        // The band is walkable and refuses building footprints. It is not water.
        geo.unbuildable.assign(size * size, 0);
        double r0 = 22.0 * 22.0, r1 = 24.0 * 24.0;
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                double d2 = (x + 0.5 - mid) * (x + 0.5 - mid) + (y + 0.5 - mid) * (y + 0.5 - mid);
                if (d2 > r0 && d2 <= r1) geo.unbuildable[idx(size, x, y)] = 1;
            }
        }
        geo.starts.push_back({29, 46});
        if (n_players == 2) geo.starts.push_back({63, 46});
        return geo;
    }
    if (key == "shipwreck") {
        // Fandom: one central island, shallows to an outer land ring.
        // Assumed land radius 26, water to 36, axis bridges.
        fill_disk(disk, mid, mid, 36, size);
        geo.water = disk;
        fill_disk(disk, mid, mid, 26, size);
        subtract_mask(geo.water, disk);
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x)
                if (std::fabs(x + 0.5 - mid) <= 1 || std::fabs(y + 0.5 - mid) <= 1)
                    geo.water[idx(size, x, y)] = 0;
        geo.starts.push_back({26, 46});
        if (n_players == 2) geo.starts.push_back({68, 46});
        return geo;
    }
    if (key == "dorothea_quarry") {
        // Fandom stub: central water basin, heights around it. Assumed radius 11, starts opposite.
        fill_disk(disk, mid, mid, 11, size);
        geo.water = disk;
        geo.starts.push_back({20, 46});
        if (n_players == 2) geo.starts.push_back({72, 46});
        return geo;
    }
    if (key == "crater") {
        // Fandom: open gold center, players on the outer wood ring. Not crater_lake. No water.
        geo.starts.push_back({16, 46});
        if (n_players == 2) geo.starts.push_back({76, 46});
        return geo;
    }
    if (key == "volcanic_island") {
        // AoE2 fandom sentence only: shared central forest, small outer ponds.
        double ponds[6][3] = {{12, 12, 4}, {84, 12, 4}, {12, 84, 4}, {84, 84, 4}, {48, 8, 3}, {48, 88, 3}};
        for (auto& pond : ponds) {
            fill_disk(disk, pond[0], pond[1], pond[2], size);
            for (int i = 0; i < size * size; ++i)
                if (disk[i]) geo.water[i] = 1;
        }
        geo.starts.push_back({10, 46});
        if (n_players == 2) geo.starts.push_back({80, 46});
        return geo;
    }
    if (key == "graupel") {
        // Fandom: both players on the barren center ice, each with a transport.
        // Mainland (outside the water ring) keeps the resources.
        fill_disk(disk, mid, mid, 16, size);
        geo.water = disk;
        fill_disk(disk, mid, mid, 5, size);
        subtract_mask(geo.water, disk);
        geo.starts.push_back({47, 48});
        if (n_players == 2) geo.starts.push_back({49, 48});
        geo.nomad = true;
        return geo;
    }
    if (key == "water_nomad") {
        // Fandom: 7 villagers and 6 fishing ships. Shallows stay unwalkable water.
        geo.water = all;
        double lands[5][3] = {{18, 18, 6}, {78, 78, 6}, {18, 78, 5}, {78, 18, 5}, {48, 48, 4}};
        for (auto& land : lands) {
            fill_disk(disk, land[0], land[1], land[2], size);
            subtract_mask(geo.water, disk);
        }
        geo.starts.push_back({18, 18});
        if (n_players == 2) geo.starts.push_back({78, 78});
        geo.nomad = true;
        return geo;
    }
    throw std::runtime_error("unknown named map " + key);
}

Point land_footprint(WorldMap& world, Point prefer, int span) {
    Point best{0, 0};
    bool found = false;
    double best_d = 1e18;
    int limit = span - 1;
    for (int y = 0; y < world.height - limit; ++y) {
        for (int x = 0; x < world.width - limit; ++x) {
            bool wet = false;
            for (int dy = 0; dy < span && !wet; ++dy)
                for (int dx = 0; dx < span; ++dx)
                    if (world.water[idx(world.width, x + dx, y + dy)]) wet = true;
            if (wet) continue;
            double d = (x - prefer.x) * (x - prefer.x) + (y - prefer.y) * (y - prefer.y);
            if (d < best_d) {
                best_d = d;
                best = {static_cast<double>(x), static_cast<double>(y)};
                found = true;
            }
        }
    }
    if (!found) throw std::runtime_error("no land footprint");
    return best;
}

bool spot_ok(WorldMap& world, Point point) {
    if (!world.in_bounds_pt(point)) return false;
    if (point.x < 1 || point.y < 1 || point.x >= world.width - 1 || point.y >= world.height - 1) return false;
    int x = static_cast<int>(point.x), y = static_cast<int>(point.y);
    if (world.blocked_at(x, y)) return false;
    for (int id : world.resources.order) {
        ResourceNode* n = world.resources.get(id);
        if (n && dist(point, n->position) < 1) return false;
    }
    for (int id : world.buildings.order) {
        Building* b = world.buildings.get(id);
        if (b && b->covers(x, y)) return false;
    }
    return true;
}

int place_kind(WorldMap& world, const std::string& kind, int count, Point center, PyRandom& rng, const Json& mechanics,
               double radius) {
    int made = 0;
    for (int i = 0; i < count; ++i) {
        for (int attempt = 0; attempt < 80; ++attempt) {
            double angle = rng.uniform(0, 2 * py_pi());
            double reach = rng.uniform(2.0, radius);
            Point point{static_cast<double>(py_round_int(center.x + std::cos(angle) * reach)),
                        static_cast<double>(py_round_int(center.y + std::sin(angle) * reach))};
            if (!spot_ok(world, point)) continue;
            ResourceNode node = make_node(mechanics, world.next_id, kind, point);
            world.next_id += 1;
            world.resources.set(node.id, node);
            if (!node.passable) world.invalidate();
            ++made;
            break;
        }
    }
    return made;
}

void place_arabia(WorldMap& world, const std::vector<Point>& centers, PyRandom& rng, const Json& mechanics, double radius) {
    const char* kinds[] = {"sheep", "boar", "deer", "berries", "gold", "stone"};
    const int counts[] = {8, 2, 4, 6, 15, 9};
    for (Point center : centers) {
        for (int k = 0; k < 6; ++k) place_kind(world, kinds[k], counts[k], center, rng, mechanics, radius);
        for (int patch = 0; patch < 4; ++patch) {
            double angle = rng.uniform(0, 2 * py_pi());
            double reach = rng.uniform(radius * 0.45, radius);
            Point at{static_cast<double>(py_trunc(center.x + std::cos(angle) * reach)),
                     static_cast<double>(py_trunc(center.y + std::sin(angle) * reach))};
            place_kind(world, "wood", 22, at, rng, mechanics, 4);
        }
    }
}

bool far_from(Point point, const std::vector<Point>& centers) {
    for (Point center : centers)
        if (!(dist(point, center) >= 8)) return false;
    return true;
}

void scatter_fill(WorldMap& world, PyRandom& rng, const Json& mechanics, const std::vector<Point>& centers) {
    for (int patch = 0; patch < 10; ++patch) {
        bool found = false;
        Point center;
        for (int attempt = 0; attempt < 40; ++attempt) {
            Point point{static_cast<double>(rng.randint(6, world.width - 7)),
                        static_cast<double>(rng.randint(6, world.height - 7))};
            int x = static_cast<int>(point.x), y = static_cast<int>(point.y);
            if (world.water[idx(world.width, x, y)] || !far_from(point, centers)) continue;
            center = point;
            found = true;
            break;
        }
        if (!found) continue;
        place_kind(world, "wood", 14, center, rng, mechanics, 5);
    }
    const char* kinds[] = {"gold", "stone", "berries", "deer", "relic"};
    const int counts[] = {12, 8, 12, 6, 5};
    for (int k = 0; k < 5; ++k) {
        for (int n = 0; n < counts[k]; ++n) {
            for (int attempt = 0; attempt < 40; ++attempt) {
                Point point{static_cast<double>(rng.randint(2, world.width - 3)),
                            static_cast<double>(rng.randint(2, world.height - 3))};
                int x = static_cast<int>(point.x), y = static_cast<int>(point.y);
                if (world.water[idx(world.width, x, y)] || !spot_ok(world, point) || !far_from(point, centers)) continue;
                ResourceNode node = make_node(mechanics, world.next_id, kinds[k], point);
                world.next_id += 1;
                world.resources.set(node.id, node);
                if (!node.passable) world.invalidate();
                break;
            }
        }
    }
}

struct FishOrder {
    const char* kind;
    int count;
    double spacing;
    const char* where;
    double min_player;
    bool scale;
};

int scaled_count(int count, int side, bool enabled) {
    if (!enabled || count >= 9999) return count;
    double product = count * ((side * side) / 10000.0);
    return static_cast<int>(std::floor(product));
}

bool fish_ok(WorldMap& world, Point point, double spacing) {
    int x = static_cast<int>(point.x), y = static_cast<int>(point.y);
    if (!world.in_bounds_xy(x, y) || !world.water[idx(world.width, x, y)]) return false;
    for (int id : world.resources.order) {
        ResourceNode* n = world.resources.get(id);
        if (!n) continue;
        if ((n->kind == "fish" || n->kind == "deep_fish") && dist(point, n->position) < spacing) return false;
    }
    return true;
}

int scatter_fish(WorldMap& world, const std::vector<Point>& centers, const Json& mechanics, const std::string& kind,
                 int count, double spacing, const std::string& where, double min_player) {
    if (centers.empty() || count <= 0) return 0;
    struct Spot {
        int x, y;
        double d;
    };
    std::vector<Spot> spots;
    const int dirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    for (int y = 0; y < world.height; ++y) {
        for (int x = 0; x < world.width; ++x) {
            if (!world.water[idx(world.width, x, y)]) continue;
            if (where == "shore") {
                bool shore = false;
                for (auto& dxy : dirs) {
                    int nx = x + dxy[0], ny = y + dxy[1];
                    if (world.in_bounds_xy(nx, ny) && !world.water[idx(world.width, nx, ny)]) shore = true;
                }
                if (!shore) continue;
            }
            double best = 1e300;
            for (Point c : centers) best = std::min(best, dist(Point{static_cast<double>(x), static_cast<double>(y)}, c));
            spots.push_back({x, y, best});
        }
    }
    std::sort(spots.begin(), spots.end(), [](const Spot& a, const Spot& b) {
        if (a.d != b.d) return a.d < b.d;
        if (a.x != b.x) return a.x < b.x;
        return a.y < b.y;
    });
    int made = 0;
    for (auto& spot : spots) {
        if (made >= count) break;
        Point tile{static_cast<double>(spot.x), static_cast<double>(spot.y)};
        if (min_player && spot.d < min_player) continue;
        if (!fish_ok(world, tile, spacing)) continue;
        ResourceNode node = make_node(mechanics, world.next_id, kind, tile);
        world.next_id += 1;
        world.resources.set(node.id, node);
        ++made;
    }
    return made;
}

void place_fish(WorldMap& world, const std::string& key, const std::vector<Point>& centers, const Json& mechanics) {
    std::vector<FishOrder> orders;
    if (key == "city_of_lakes") {
        orders = {{"deep_fish", 140, 7, "water", 0, true},
                  {"deep_fish", 140, 7, "water", 0, true},
                  {"deep_fish", 140, 9, "water", 0, true},
                  {"fish", 100, 7, "shore", 0, true}};
    } else if (key == "salt_marsh") {
        orders = {{"deep_fish", 140, 7, "water", 0, true}};
    } else if (key == "pacific_islands") {
        orders = {{"deep_fish", 9999, 16, "water", 0, false}};
    } else if (key == "alpine_lakes") {
        orders = {{"deep_fish", 9999, 6, "water", 22, false}};
    } else if (key == "crater_lake") {
        orders = {{"deep_fish", 6, 4, "water", 0, true}, {"deep_fish", 170, 8, "water", 0, true}};
    } else if (key == "bog_islands") {
        orders = {{"deep_fish", 6, 4, "water", 0, true}, {"deep_fish", 170, 8, "water", 0, true}};
    }
    if (orders.empty()) {
        scatter_fish(world, centers, mechanics, "fish", 14, 3, "shore", 0);
        return;
    }
    std::stable_sort(orders.begin(), orders.end(), [](const FishOrder& a, const FishOrder& b) {
        int as = std::string(a.where) == "shore" ? 0 : 1;
        int bs = std::string(b.where) == "shore" ? 0 : 1;
        return as < bs;
    });
    for (auto& order : orders) {
        int requested = scaled_count(order.count, world.width, order.scale);
        scatter_fish(world, centers, mechanics, order.kind, requested, order.spacing, order.where, order.min_player);
    }
}

double resource_radius(const std::string& key) {
    if (key == "pacific_islands" || key == "bog_islands") return 9.0;
    if (key == "migration") return 11.0;
    if (key == "socotra") return 12.0;
    if (key == "mired" || key == "water_nomad") return 10.0;
    return 26.0;
}

const char* kNamedMaps[] = {"pilgrims",         "migration",       "pacific_islands", "bog_islands",
                            "salt_marsh",      "nomad",           "city_of_lakes",   "alpine_lakes",
                            "crater_lake",     "socotra",         "border_dispute",  "chaos_pit",
                            "mired",           "enclosed",        "shipwreck",       "dorothea_quarry",
                            "crater",          "volcanic_island", "graupel",         "water_nomad"};

}  // namespace

std::string named_base_key(const std::string& key) {  // 19 Nov 2026: "alpine_lakes#4" = the real saved sample, seed 4
    auto h = key.find('#');
    return h == std::string::npos ? key : key.substr(0, h);
}

// Imported editor samples use "name#seed", for example arabia#0. The name is lowercase
// and may include digits and underscores; the seed is a decimal editor sample number.
// Those keys are valid even when the name is outside the 20-map simulator list.
static bool editor_map_key(const std::string& key) {
    const auto hash = key.find('#');
    if (hash == std::string::npos || hash == 0 || hash + 1 == key.size()) return false;
    const std::string name = key.substr(0, hash);
    const std::string seed = key.substr(hash + 1);
    if (name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos) return false;
    if (seed.find_first_not_of("0123456789") != std::string::npos) return false;
    return true;
}

bool named_map_key(const std::string& key) {
    if (key.find('#') != std::string::npos) return editor_map_key(key);
    for (const char* name : kNamedMaps)
        if (key == name) return true;
    return false;
}

int wood_band(WorldMap& world, const Json& mechanics, double cx, double cy, double inner, double outer) {
    int made = 0;
    double r0 = inner * inner, r1 = outer * outer;
    for (int y = 0; y < world.height; ++y) {
        for (int x = 0; x < world.width; ++x) {
            double d2 = (x + 0.5 - cx) * (x + 0.5 - cx) + (y + 0.5 - cy) * (y + 0.5 - cy);
            if (d2 <= r0 || d2 > r1) continue;
            Point point{static_cast<double>(x), static_cast<double>(y)};
            if (!spot_ok(world, point)) continue;
            ResourceNode node = make_node(mechanics, world.next_id, "wood", point);
            world.next_id += 1;
            world.resources.set(node.id, node);
            world.invalidate();
            ++made;
        }
    }
    return made;
}

int drop_kinds(WorldMap& world, const std::vector<std::string>& kinds) {
    std::vector<int> drop;
    for (int id : world.resources.order) {
        const ResourceNode* node = world.resources.get(id);
        if (!node) continue;
        for (const std::string& kind : kinds)
            if (node->kind == kind) drop.push_back(id);
    }
    for (int id : drop) world.resources.erase(id);
    world.invalidate();
    return static_cast<int>(drop.size());
}

static bool tile_taken(const WorldMap& world, int x, int y, const std::vector<uint8_t>& occupied) {
    if (occupied[y * world.width + x]) return true;
    if (!world.water.empty() && world.water[y * world.width + x]) return true;
    return false;
}

int separate_enclosed(WorldMap& world, double cx, double cy, double inner, double outer) {
    double r_in = inner * inner, r_out = outer * outer;
    std::vector<int> ids;
    for (int id : world.resources.order) {
        const ResourceNode* node = world.resources.get(id);
        if (!node) continue;
        const std::string& k = node->kind;
        if (k == "berries" || k == "gold" || k == "stone" || k == "wood" || k == "sheep" || k == "boar" || k == "deer")
            ids.push_back(id);
    }
    std::vector<uint8_t> occupied(world.width * world.height, 0);
    for (int id : world.resources.order) {
        const ResourceNode* node = world.resources.get(id);
        if (!node) continue;
        int x = static_cast<int>(node->position.x), y = static_cast<int>(node->position.y);
        if (world.in_bounds_xy(x, y)) occupied[y * world.width + x] = 1;
    }
    for (int id : world.buildings.order) {
        const Building* b = world.buildings.get(id);
        if (!b) continue;
        int x0 = static_cast<int>(b->position.x), y0 = static_cast<int>(b->position.y);
        for (int y = y0; y < y0 + b->height; ++y)
            for (int x = x0; x < x0 + b->width; ++x)
                if (world.in_bounds_xy(x, y)) occupied[y * world.width + x] = 1;
    }
    int moved = 0;
    for (int id : ids) {
        ResourceNode* node = world.resources.get(id);
        if (!node) continue;
        int px = static_cast<int>(node->position.x), py = static_cast<int>(node->position.y);
        double d2 = (px + 0.5 - cx) * (px + 0.5 - cx) + (py + 0.5 - cy) * (py + 0.5 - cy);
        bool want_outside = node->kind == "berries" || node->kind == "gold" || node->kind == "stone";
        if (want_outside && d2 > r_out) continue;
        if (!want_outside && d2 <= r_in) continue;
        if (world.in_bounds_xy(px, py)) occupied[py * world.width + px] = 0;
        bool found = false;
        int fx = 0, fy = 0;
        for (int y = 1; y < world.height - 1 && !found; ++y) {
            for (int x = 1; x < world.width - 1; ++x) {
                double dd = (x + 0.5 - cx) * (x + 0.5 - cx) + (y + 0.5 - cy) * (y + 0.5 - cy);
                if (want_outside) {
                    if (dd <= r_out) continue;
                } else if (dd > r_in) {
                    continue;
                }
                if (tile_taken(world, x, y, occupied)) continue;
                fx = x;
                fy = y;
                found = true;
                break;
            }
        }
        if (!found) {
            if (world.in_bounds_xy(px, py)) occupied[py * world.width + px] = 1;
            continue;
        }
        node->position = {static_cast<double>(fx), static_cast<double>(fy)};
        occupied[fy * world.width + fx] = 1;
        ++moved;
    }
    world.invalidate();
    return moved;
}

int drop_in_disk(WorldMap& world, double cx, double cy, double radius) {
    double r2 = radius * radius;
    std::vector<int> drop;
    for (int id : world.resources.order) {
        const ResourceNode* node = world.resources.get(id);
        if (!node) continue;
        double d2 = (node->position.x + 0.5 - cx) * (node->position.x + 0.5 - cx) +
                    (node->position.y + 0.5 - cy) * (node->position.y + 0.5 - cy);
        if (d2 <= r2) drop.push_back(id);
    }
    for (int id : drop) world.resources.erase(id);
    world.invalidate();
    return static_cast<int>(drop.size());
}

int drop_kind_near(WorldMap& world, const std::string& kind, const std::vector<Point>& centers, double radius) {
    double r2 = radius * radius;
    std::vector<int> drop;
    for (int id : world.resources.order) {
        const ResourceNode* node = world.resources.get(id);
        if (!node || node->kind != kind) continue;
        for (const Point& center : centers) {
            double dx = node->position.x + 0.5 - center.x;
            double dy = node->position.y + 0.5 - center.y;
            if (dx * dx + dy * dy <= r2) {
                drop.push_back(id);
                break;
            }
        }
    }
    for (int id : drop) world.resources.erase(id);
    world.invalidate();
    return static_cast<int>(drop.size());
}

void add_node(WorldMap& world, const Json& mechanics, const std::string& kind, int x, int y) {
    ResourceNode node = make_node(mechanics, world.next_id, kind, Point{static_cast<double>(x), static_cast<double>(y)});
    world.next_id += 1;
    world.resources.set(node.id, node);
    world.invalidate();
}

void pilgrims_kit(WorldMap& world, const Json& mechanics) {
    double camp_hp = mechanics["buildings"]["lumber_camp"]["hp"].n;
    int sheep[4][2] = {{-2, 0}, {-2, 1}, {-1, -1}, {-1, 2}};
    int wood[8][2] = {{0, 3}, {1, 3}, {0, 4}, {1, 4}, {-3, -1}, {-3, 0}, {-4, 0}, {-4, 1}};
    std::vector<Point> starts;
    starts.push_back(world.start1);
    if (world.has_start2) starts.push_back(world.start2);
    int pid = 1;
    for (const Point& origin : starts) {
        int ox = static_cast<int>(origin.x);
        int oy = static_cast<int>(origin.y);
        for (auto& off : sheep) add_node(world, mechanics, "sheep", ox + off[0], oy + off[1]);
        for (auto& off : wood) add_node(world, mechanics, "wood", ox + off[0], oy + off[1]);
        Building camp;
        camp.id = world.next_id++;
        camp.kind = "lumber_camp";
        camp.position = Point{static_cast<double>(ox + 2), static_cast<double>(oy)};
        camp.width = 2;
        camp.height = 2;
        camp.owner = pid;
        camp.hp = camp_hp;
        camp.progress = 1;
        world.buildings.set(camp.id, camp);
        ++pid;
    }
    world.invalidate();
}

static std::string cached_player_counts(const Json& cache, const std::string& key) {
    std::vector<int> counts;
    for (const auto& kv : cache.o) {
        if (!kv.second.has(key)) continue;
        try {
            int n = std::stoi(kv.first);
            if (n >= 1 && n <= 8) counts.push_back(n);
        } catch (const std::exception&) {
        }
    }
    std::sort(counts.begin(), counts.end());
    std::string text;
    for (size_t i = 0; i < counts.size(); ++i) {
        if (i) text += ", ";
        text += std::to_string(counts[i]);
    }
    return text;
}

WorldMap generate_named(const std::string& key, int n_players, const Json& mechanics, int size) {
    // Only a well-formed editor key reads AOE_REAL_MAP_CACHE, and only under that exact key.
    const bool from_editor = editor_map_key(key);
    if (!from_editor && !named_map_key(key)) throw std::runtime_error("unknown named map " + key);
    if (n_players < 1 || n_players > 8)
        throw std::runtime_error("player count must be from 1 to 8; Gaia is not a player slot; requested " +
                                 std::to_string(n_players));
    if (!from_editor && n_players != 1 && n_players != 2)
        throw std::runtime_error("map " + key + " supports 1 or 2 players; requested " + std::to_string(n_players));
    if (size != 120 && !from_editor) throw std::runtime_error("named maps are Tiny, side 120");
    // AOE_NAMED_MAP_CACHE overrides the file (e.g. named_map_cache_basepack.json, see tools/patch_named_basepack.py).
    const Json& cache = [&]() -> const Json& {
        if (from_editor) {
            const char* path = std::getenv("AOE_REAL_MAP_CACHE");
            static const Json real_cache = load_json_file(path ? path : AOE2_REVISED_DIR "/data/named_map_cache_real.json");
            return real_cache;
        }
        const char* path = std::getenv("AOE_NAMED_MAP_CACHE");
        static const Json named_cache = [&]() {
            if (path) return load_json_file(path);
            const std::string v13 = AOE2_REVISED_DIR "/data/named_map_cache_v13.json";
            std::ifstream probe(v13);
            if (probe.good()) return load_json_file(v13);
            return load_json_file(AOE2_REVISED_DIR "/data/named_map_cache.json");
        }();
        return named_cache;
    }();
    const Json* table = cache.find(std::to_string(n_players));
    if (!table || !table->has(key)) {
        const std::string counts = cached_player_counts(cache, key);
        if (!counts.empty())
            throw std::runtime_error(key + " has starts for player counts " + counts + "; requested " +
                                     std::to_string(n_players));
        throw std::runtime_error("named map cache missing " + key);
    }
    const Json& entry = (*table)[key];
    WorldMap world;
    world.width = size;
    world.height = size;
    world.option = "named";
    world.map_key = named_base_key(key);
    const std::string& bits = entry["water"].s;
    if (from_editor) {  // real samples: Socotra 96, Migration 132, Nomad 126, Pacific Islands 144
        size = static_cast<int>(std::lround(std::sqrt(static_cast<double>(bits.size()))));
        world.width = size;
        world.height = size;
    }
    if (static_cast<int>(bits.size()) != size * size) throw std::runtime_error("water length");
    world.water.assign(size * size, 0);
    for (int i = 0; i < size * size; ++i) world.water[i] = bits[i] == '1' ? 1 : 0;
    world.amphibious.assign(size * size, 0);
    if (entry.has("amphibious")) {
        const std::string& amp = entry["amphibious"].s;
        for (int i = 0; i < size * size && i < static_cast<int>(amp.size()); ++i)
            world.amphibious[i] = amp[i] == '1' ? 1 : 0;
    }
    world.nofarm.assign(size * size, 0);  // cache v13 (18 Nov 2026): ordinary shallows
    if (entry.has("nofarm")) {
        const std::string& nf = entry["nofarm"].s;
        for (int i = 0; i < size * size && i < static_cast<int>(nf.size()); ++i) world.nofarm[i] = nf[i] == '1' ? 1 : 0;
    }
    world.unbuildable.assign(size * size, 0);
    if (entry.has("unbuildable")) {
        const std::string& ub = entry["unbuildable"].s;
        for (int i = 0; i < size * size && i < static_cast<int>(ub.size()); ++i) world.unbuildable[i] = ub[i] == '1' ? 1 : 0;
    }
    world.start_villagers = entry.inum("start_villagers", -1);
    world.start_scouts = entry.inum("start_scouts", -1);
    world.start_transports = entry.inum("start_transports", 0);
    world.start_fishing_ships = entry.inum("start_fishing_ships", 0);
    if (from_editor && n_players == 2 && entry.has("player_two_starting_units")) {
        const Json& units = entry["player_two_starting_units"];
        world.player_two_starting_units = StartingUnits{
            units.inum("villagers", -1), units.inum("scouts", -1),
            units.inum("transports", 0), units.inum("fishing_ships", 0)};
    }
    int next_id = 1;
    for (const Json& item : entry["resources"].a) {
        int node_id = static_cast<int>(item[0].n);
        ResourceNode node = make_node(mechanics, node_id, item[1].s, Point{item[2].n, item[3].n});
        world.resources.set(node.id, node);
        next_id = std::max(next_id, node.id + 1);
    }
    bool any_start = false;
    auto note_start = [&](int pid, Point origin) {
        if (pid < 1 || pid > 8) return;
        if (static_cast<int>(world.starts_by_player.size()) <= pid) {
            world.starts_by_player.resize(pid + 1);
            world.has_player_start.resize(pid + 1);
        }
        world.starts_by_player[pid] = origin;
        world.has_player_start[pid] = 1;
        if (pid == 1) world.start1 = origin;
        if (pid == 2) {
            world.start2 = origin;
            world.has_start2 = true;
        }
        any_start = true;
    };
    for (const Json& item : entry["buildings"].a) {
        Building b;
        b.id = static_cast<int>(item[0].n);
        b.kind = item[1].s;
        b.position = Point{item[2].n, item[3].n};
        b.owner = static_cast<int>(item[4].n);
        b.width = static_cast<int>(item[5].n);
        b.height = static_cast<int>(item[6].n);
        // Optional 8th field: 0 means the piece does not block walking (an open gate).
        b.blocks_movement = item.a.size() < 8 || item[7].n != 0;
        b.hp = building_mechanics(mechanics, b.kind)["hp"].n;
        b.progress = 1;
        world.buildings.set(b.id, b);
        next_id = std::max(next_id, b.id + 1);
        if (b.kind == "town_center") note_start(b.owner, b.position);
    }
    for (const Json& item : entry["starts"].a) {
        int pid = static_cast<int>(item[0].n);
        note_start(pid, Point{item[1].n, item[2].n});
    }
    if (!any_start) throw std::runtime_error("named map has no start");
    if (from_editor) {
        for (int pid = 1; pid <= n_players; ++pid) {
            if (world.has_start_for(pid)) continue;
            if (pid == 2) throw std::runtime_error("editor map has no Player 2 start: " + key);
            throw std::runtime_error("editor map " + key + " has no Player " + std::to_string(pid) + " start");
        }
    }
    world.next_id = next_id;
    world.invalidate();
    return world;
}

std::string named_map_fingerprint(const WorldMap& world) {
    std::ostringstream out;
    int water_n = 0;
    for (int y = 0; y < world.height; ++y)
        for (int x = 0; x < world.width; ++x)
            if (world.water[idx(world.width, x, y)]) ++water_n;
    out << "water " << water_n << "\n";
    for (int y = 0; y < world.height; ++y)
        for (int x = 0; x < world.width; ++x)
            if (world.water[idx(world.width, x, y)]) out << x << "," << y << "\n";
    int amp_n = 0;
    for (int y = 0; y < world.height; ++y)
        for (int x = 0; x < world.width; ++x)
            if (x + y * world.width < static_cast<int>(world.amphibious.size()) && world.amphibious[y * world.width + x])
                ++amp_n;
    out << "amphibious " << amp_n << "\n";
    for (int y = 0; y < world.height; ++y)
        for (int x = 0; x < world.width; ++x)
            if (y * world.width + x < static_cast<int>(world.amphibious.size()) && world.amphibious[y * world.width + x])
                out << x << "," << y << "\n";
    int rock_n = 0;
    for (int y = 0; y < world.height; ++y)
        for (int x = 0; x < world.width; ++x)
            if (!world.unbuildable.empty() && world.unbuildable[y * world.width + x]) ++rock_n;
    out << "unbuildable " << rock_n << "\n";
    for (int y = 0; y < world.height; ++y)
        for (int x = 0; x < world.width; ++x)
            if (!world.unbuildable.empty() && world.unbuildable[y * world.width + x]) out << x << "," << y << "\n";
    out << "resources " << world.resources.order.size() << "\n";
    for (int id : world.resources.order) {
        const ResourceNode* n = world.resources.get(id);
        out << n->id << "," << n->kind << "," << static_cast<int>(n->position.x) << "," << static_cast<int>(n->position.y)
            << "\n";
    }
    out << "buildings " << world.buildings.order.size() << "\n";
    for (int id : world.buildings.order) {
        const Building* b = world.buildings.get(id);
        out << b->id << "," << b->kind << "," << static_cast<int>(b->position.x) << "," << static_cast<int>(b->position.y)
            << "," << b->owner << "\n";
    }
    out << "start " << static_cast<int>(world.start1.x) << "," << static_cast<int>(world.start1.y) << "\n";
    return sha256(out.str());
}

}  // namespace aoe
