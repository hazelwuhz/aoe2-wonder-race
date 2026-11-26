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
constexpr int CALIBRATION_SIZE = 64;
constexpr int TEST_SIZE = 256;
constexpr int RESOURCE_TYPES = 4;

struct LayoutEvidence {
    std::vector<std::uint8_t> observed_tiles;
    std::array<int, RESOURCE_TYPES * 4> observed_counts{};
    int stones_at_east_edge = 0;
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
        // A partially revealed cluster can extend just beyond the square.
        if (type == 3 && x >= radius - 2) ++result.stones_at_east_edge;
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
struct Estimate {
    double stone_probability, effective_particles;
    bool exact_support;
};

Estimate estimate(const LayoutEvidence& observation, const std::vector<LayoutEvidence>& bank, double strength) {
    double total = 0, squares = 0, stone_weight = 0;
    bool exact = false;
    for (const auto& candidate : bank) {
        exact |= observation.observed_tiles == candidate.observed_tiles;
        const double weight = std::exp(-strength * distance(observation, candidate));
        total += weight;
        squares += weight * weight;
        if (candidate.eastern_stone) stone_weight += weight;
    }
    return {stone_weight / total, total * total / squares, exact};
}

double squared_error(const Estimate& prediction, const LayoutEvidence& observation) {
    const double error = prediction.stone_probability - observation.eastern_stone;
    return error * error;
}

double east_edge_probability(const LayoutEvidence& observation, const std::vector<LayoutEvidence>& bank,
                             double prior, int& support) {
    const int observed_bucket = std::min(2, observation.stones_at_east_edge);
    int target_count = 0;
    support = 0;
    for (const auto& candidate : bank) {
        if (std::min(2, candidate.stones_at_east_edge) != observed_bucket) continue;
        ++support;
        target_count += candidate.eastern_stone;
    }
    // Shrink rare edge observations toward the whole-bank probability.
    constexpr double prior_weight = 20;
    return (target_count + prior_weight * prior) / (support + prior_weight);
}

double calibrate_strength(int radius, const std::vector<LayoutEvidence>& bank, const aoe::Json& mechanics) {
    constexpr std::array<double, 5> strengths{0, 0.125, 0.25, 0.5, 1};
    std::array<double, strengths.size()> errors{};
    for (int i = 0; i < CALIBRATION_SIZE; ++i) {
        const auto observation = evidence(180000 + i, radius, mechanics);
        for (std::size_t j = 0; j < strengths.size(); ++j)
            errors[j] += squared_error(estimate(observation, bank, strengths[j]), observation);
    }
    return strengths[std::min_element(errors.begin(), errors.end()) - errors.begin()];
}
} // namespace

int main() {
    const auto mechanics = aoe::load_json_file(AOE2_REVISED_DIR "/data/mechanics.json");
    std::cout << "radius,test_maps,exact_support,unit_strength_ess,prior_brier,unit_strength_brier,"
                 "calibrated_strength,calibrated_ess,calibrated_brier,east_edge_brier,mean_edge_support,edge_delta_se\n";
    for (int radius : {4, 8, 12}) {
        std::vector<LayoutEvidence> bank;
        for (int i = 0; i < BANK_SIZE; ++i) bank.push_back(evidence(170000 + i, radius, mechanics));
        const double strength = calibrate_strength(radius, bank, mechanics);
        int exact_support = 0;
        double unit_ess = 0, calibrated_ess = 0;
        double prior_loss = 0, unit_loss = 0, calibrated_loss = 0, edge_loss = 0;
        double edge_delta = 0, edge_delta_sq = 0;
        int edge_support = 0;
        for (int i = 0; i < TEST_SIZE; ++i) {
            const auto observation = evidence(200000 + i, radius, mechanics);
            const auto prior = estimate(observation, bank, 0);
            const auto unit = estimate(observation, bank, 1);
            const auto calibrated = estimate(observation, bank, strength);
            int support;
            const double edge = east_edge_probability(observation, bank, prior.stone_probability, support);
            const double edge_error = edge - observation.eastern_stone;
            const double edge_squared_error = edge_error * edge_error;
            const double delta = edge_squared_error - squared_error(prior, observation);
            edge_loss += edge_squared_error;
            edge_delta += delta;
            edge_delta_sq += delta * delta;
            edge_support += support;
            exact_support += unit.exact_support;
            unit_ess += unit.effective_particles;
            calibrated_ess += calibrated.effective_particles;
            prior_loss += squared_error(prior, observation);
            unit_loss += squared_error(unit, observation);
            calibrated_loss += squared_error(calibrated, observation);
        }
        const double delta_variance = std::max(0.0,
            (edge_delta_sq - edge_delta * edge_delta / TEST_SIZE) / (TEST_SIZE - 1));
        std::cout << radius << ',' << TEST_SIZE << ',' << exact_support << ',' << unit_ess / TEST_SIZE << ','
                  << prior_loss / TEST_SIZE << ',' << unit_loss / TEST_SIZE << ',' << strength << ','
                  << calibrated_ess / TEST_SIZE << ',' << calibrated_loss / TEST_SIZE << ','
                  << edge_loss / TEST_SIZE << ',' << static_cast<double>(edge_support) / TEST_SIZE << ','
                  << std::sqrt(delta_variance / TEST_SIZE) << '\n';
    }
}
