#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

int run_rl_train(int argc, char** argv);

namespace aoe {

inline double max_linear_q(const std::vector<double>& weights, const std::vector<double>& features,
                           const std::vector<int>& legal) {
    if (legal.empty()) return 0.0;
    double best = -std::numeric_limits<double>::infinity();
    for (int action : legal) {
        double value = 0;
        for (std::size_t i = 0; i < features.size(); ++i)
            value += weights[action * features.size() + i] * features[i];
        best = std::max(best, value);
    }
    return best;
}


inline void accumulate_sarsa_trace(std::vector<double>& trace, int action,
                                   const std::vector<double>& features, double discount_decay) {
    for (double& entry : trace) entry *= discount_decay;
    const std::size_t offset = action * features.size();
    for (std::size_t i = 0; i < features.size(); ++i) trace[offset + i] += features[i];
}

}  // namespace aoe
