#pragma once

#include <cstddef>
#include <vector>

int run_rl_train(int argc, char** argv);

namespace aoe {

inline void accumulate_sarsa_trace(std::vector<double>& trace, int action,
                                   const std::vector<double>& features, double discount_decay) {
    for (double& entry : trace) entry *= discount_decay;
    const std::size_t offset = action * features.size();
    for (std::size_t i = 0; i < features.size(); ++i) trace[offset + i] += features[i];
}

}  // namespace aoe
