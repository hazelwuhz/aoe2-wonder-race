#include "paths.hpp"
#include "sim.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
constexpr int MAP_SIZE = 96;
constexpr int BANK_SIZE = 256;
constexpr int TEST_SIZE = 64;
constexpr int RESOURCE_TYPES = 4;

struct LayoutEvidence {
    std::vector<std::uint8_t> observed_tiles;
    std::array<int, RESOURCE_TYPES * 4> observed_counts{};
    bool eastern_stone = false;
};

int resource_type(const std::string& kind) {
    if (kind == "wood" || kind == "tree") return 0;
    if (kind == "berries" || kind == "berry") return 1;
    if (kind == "gold") return 2;
    if (kind == "stone") return 3;
    return -1;
}

LayoutEvidence evidence(int seed, int radius, const aoe::Json& mechanics) {
    const auto map = aoe::generate_map(seed, MAP_SIZE, 1, "none", 0, mechanics);
    LayoutEvidence result;
    const int side = 2 * radius + 1;
    result.observed_tiles.resize(side * side);
    const int center = MAP_SIZE / 2;
    for (const auto& entry : map.resources.data) {
        const auto& node = entry.second;
        const int type = resource_type(node.kind);
        if (type < 0) continue;
        const int x = static_cast<int>(node.position.x) - center;
        const int y = static_cast<int>(node.position.y) - center;
        if (type == 3 && x > radius && x <= 24 && std::abs(y) <= 12)
            result.eastern_stone = true;
        if (std::abs(x) > radius || std::abs(y) > radius) continue;
        result.observed_tiles[(y + radius) * side + x + radius] |= 1u << type;
        const int quadrant = 2 * (y >= 0) + (x >= 0);
        ++result.observed_counts[quadrant * RESOURCE_TYPES + type];
    }
    return result;
}

double distance(const LayoutEvidence& observation, const LayoutEvidence& candidate) {
    double sum = 0;
    for (std::size_t i = 0; i < observation.observed_counts.size(); ++i) {
        const int seen = observation.observed_counts[i], proposed = candidate.observed_counts[i];
        sum += std::abs(seen - proposed) / (1.0 + seen);
    }
    return sum;
}
} // namespace

int main() {
    const auto mechanics = aoe::load_json_file(AOE2_REVISED_DIR "/data/mechanics.json");
    std::cout << "radius,test_maps,exact_support,mean_ess,prior_brier,weighted_brier\n";
    for (int radius : {4, 8, 12}) {
        std::vector<LayoutEvidence> bank;
        for (int i = 0; i < BANK_SIZE; ++i) bank.push_back(evidence(170000 + i, radius, mechanics));
        const double prior = std::count_if(bank.begin(), bank.end(), [](const auto& map) {
            return map.eastern_stone;
        }) / static_cast<double>(bank.size());
        int exact_support = 0;
        double ess = 0, prior_loss = 0, weighted_loss = 0;
        for (int i = 0; i < TEST_SIZE; ++i) {
            const auto observation = evidence(180000 + i, radius, mechanics);
            double total = 0, squares = 0, stone_weight = 0;
            bool exact = false;
            for (const auto& candidate : bank) {
                exact |= observation.observed_tiles == candidate.observed_tiles;
                const double weight = std::exp(-distance(observation, candidate));
                total += weight;
                squares += weight * weight;
                if (candidate.eastern_stone) stone_weight += weight;
            }
            exact_support += exact;
            ess += total * total / squares;
            const double prior_error = prior - observation.eastern_stone;
            const double weighted_error = stone_weight / total - observation.eastern_stone;
            prior_loss += prior_error * prior_error;
            weighted_loss += weighted_error * weighted_error;
        }
        std::cout << radius << ',' << TEST_SIZE << ',' << exact_support << ',' << ess / TEST_SIZE << ','
                  << prior_loss / TEST_SIZE << ',' << weighted_loss / TEST_SIZE << '\n';
    }
}
