#pragma once
// Particles over unseen map generation. Each particle is one full layout from the
// map generator, so resource clusters, terrain, and routes stay tied together.
// An observation constrains explored tiles only. A tile that was seen empty rejects
// a deposit; a tile that has not been seen does not. The scenario seed is not an input.

#include "sim.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace aoe {

inline std::string map_canonical_kind(const std::string& kind) {
    if (kind == "tree") return "wood";
    if (kind == "berry") return "berries";
    return kind;
}

inline bool map_static_kind(const std::string& kind) {
    const std::string canon = map_canonical_kind(kind);
    return canon == "wood" || canon == "gold" || canon == "stone" || canon == "berries";
}

inline bool map_tile_water(const WorldMap& layout, int x, int y) {
    if (x < 0 || y < 0 || x >= layout.width || y >= layout.height) return false;
    if (layout.water.empty()) return false;
    const std::size_t index = static_cast<std::size_t>(y * layout.width + x);
    if (index >= layout.water.size()) return false;
    return layout.water[index] != 0;
}

struct SeenCluster {
    std::string kind;
    int x = 0;
    int y = 0;
    bool depleted = false;
    bool visible = false;
    bool operator==(const SeenCluster& other) const {
        return kind == other.kind && x == other.x && y == other.y && depleted == other.depleted &&
               visible == other.visible;
    }
};

// Player-facing evidence. Terrain is -1 where the tile is still unseen, 0 for land, and 1 for water.
// Clusters are matched by kind and tile. Entity ids are omitted because placement order can leak them.
struct MapSight {
    int width = 0;
    int height = 0;
    std::vector<std::int8_t> terrain;
    std::vector<SeenCluster> clusters;
    bool operator==(const MapSight& other) const {
        return width == other.width && height == other.height && terrain == other.terrain && clusters == other.clusters;
    }
};

inline MapSight map_sight_from(const WorldMap& world, const FogMap& fog, const OMap<KnownNode>& known) {
    MapSight sight;
    sight.width = world.width;
    sight.height = world.height;
    sight.terrain.assign(static_cast<std::size_t>(sight.width * sight.height), -1);
    if (fog.width == world.width && fog.height == world.height) {
        for (int y = 0; y < sight.height; ++y) {
            for (int x = 0; x < sight.width; ++x) {
                if (!fog.is_explored(Point{static_cast<double>(x), static_cast<double>(y)})) continue;
                const int index = y * sight.width + x;
                sight.terrain[static_cast<std::size_t>(index)] = map_tile_water(world, x, y) ? 1 : 0;
            }
        }
    }
    for (int id : known.order) {
        const KnownNode* node = known.get(id);
        if (!node) continue;
        SeenCluster cluster;
        cluster.kind = map_canonical_kind(node->kind);
        cluster.x = tile_coord(node->x);
        cluster.y = tile_coord(node->y);
        if (cluster.x < 0 || cluster.y < 0 || cluster.x >= sight.width || cluster.y >= sight.height) continue;
        cluster.depleted = !node->alive || !(node->amount > 0);
        cluster.visible = node->visible;
        sight.clusters.push_back(cluster);
    }
    return sight;
}

inline const ResourceNode* map_static_at(const WorldMap& layout, int x, int y, const std::string& kind) {
    const std::string want = map_canonical_kind(kind);
    for (int id : layout.resources.order) {
        const ResourceNode* node = layout.resources.get(id);
        if (!node || !map_static_kind(node->kind)) continue;
        if (tile_coord(node->position.x) != x || tile_coord(node->position.y) != y) continue;
        if (map_canonical_kind(node->kind) == want) return node;
    }
    return nullptr;
}

inline bool map_sight_has(const MapSight& sight, int x, int y, const std::string& kind) {
    const std::string want = map_canonical_kind(kind);
    for (const SeenCluster& cluster : sight.clusters) {
        if (cluster.x == x && cluster.y == y && map_static_kind(cluster.kind) && map_canonical_kind(cluster.kind) == want)
            return true;
    }
    return false;
}

// A remembered deposit still has to be present, including after it was gathered down to nothing.
// Mobile animals are recorded in the sight and are not tile constraints, because they move.
inline bool map_consistent(const WorldMap& layout, const MapSight& sight) {
    if (layout.width != sight.width || layout.height != sight.height) return false;
    const int cells = sight.width * sight.height;
    if (static_cast<int>(sight.terrain.size()) != cells) return false;
    for (int index = 0; index < cells; ++index) {
        if (sight.terrain[static_cast<std::size_t>(index)] < 0) continue;
        const int x = index % sight.width;
        const int y = index / sight.width;
        const bool water = sight.terrain[static_cast<std::size_t>(index)] == 1;
        if (map_tile_water(layout, x, y) != water) return false;
    }
    std::vector<char> explained(static_cast<std::size_t>(cells), 0);
    for (const SeenCluster& cluster : sight.clusters) {
        if (!map_static_kind(cluster.kind)) continue;
        if (cluster.x < 0 || cluster.y < 0 || cluster.x >= sight.width || cluster.y >= sight.height) return false;
        if (!map_static_at(layout, cluster.x, cluster.y, cluster.kind)) return false;
        explained[static_cast<std::size_t>(cluster.y * sight.width + cluster.x)] = 1;
    }
    for (int id : layout.resources.order) {
        const ResourceNode* node = layout.resources.get(id);
        if (!node || !map_static_kind(node->kind)) continue;
        const int x = tile_coord(node->position.x);
        const int y = tile_coord(node->position.y);
        if (x < 0 || y < 0 || x >= sight.width || y >= sight.height) continue;
        const int index = y * sight.width + x;
        if (sight.terrain[static_cast<std::size_t>(index)] < 0) continue;
        if (!explained[static_cast<std::size_t>(index)] || !map_sight_has(sight, x, y, node->kind)) return false;
    }
    return true;
}

inline int map_particle_seed(std::uint32_t sample_seed, int index) {
    std::mt19937 rng(sample_seed);
    int seed = 0;
    for (int i = 0; i <= index; ++i) seed = static_cast<int>(rng() & 0x7fffffffu);
    return seed;
}

struct MapParticle {
    int generator_seed = 0;
    WorldMap layout;
};

struct MapParticlePrior {
    std::string script = "none";
    int size = 64;
    int players = 1;
    std::vector<MapParticle> particles;

    void sample(const Json& mechanics, int count, std::uint32_t sample_seed) {
        particles.clear();
        particles.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            MapParticle particle;
            particle.generator_seed = map_particle_seed(sample_seed, i);
            particle.layout = generate_map(particle.generator_seed, size, players, script, 0, mechanics);
            particles.push_back(std::move(particle));
        }
    }

    int condition(const MapSight& sight) {
        std::vector<MapParticle> kept;
        kept.reserve(particles.size());
        for (MapParticle& particle : particles) {
            if (map_consistent(particle.layout, sight)) kept.push_back(std::move(particle));
        }
        particles.swap(kept);
        return static_cast<int>(particles.size());
    }

    // Draw new generator layouts until `count` match the sight or `attempts` are spent.
    int refill(const Json& mechanics, const MapSight& sight, int count, std::uint32_t sample_seed, int attempts) {
        particles.clear();
        int tries = 0;
        while (static_cast<int>(particles.size()) < count && tries < attempts) {
            MapParticle particle;
            particle.generator_seed = map_particle_seed(sample_seed, tries);
            particle.layout = generate_map(particle.generator_seed, size, players, script, 0, mechanics);
            ++tries;
            if (!map_consistent(particle.layout, sight)) continue;
            particles.push_back(std::move(particle));
        }
        return static_cast<int>(particles.size());
    }
};

// Shared input for QMDP and POMCP. Rebuild generator_seeds with script, size, and players.
// The seed of the real scenario is not stored.
struct MapBelief {
    std::string script = "none";
    int size = 64;
    int players = 1;
    MapSight sight;
    std::vector<int> generator_seeds;
    bool operator==(const MapBelief& other) const {
        return script == other.script && size == other.size && players == other.players && sight == other.sight &&
               generator_seeds == other.generator_seeds;
    }
};

inline MapBelief map_belief(const MapParticlePrior& prior, const MapSight& sight) {
    MapBelief belief;
    belief.script = prior.script;
    belief.size = prior.size;
    belief.players = prior.players;
    belief.sight = sight;
    belief.generator_seeds.reserve(prior.particles.size());
    for (const MapParticle& particle : prior.particles) belief.generator_seeds.push_back(particle.generator_seed);
    return belief;
}

}  // namespace aoe
