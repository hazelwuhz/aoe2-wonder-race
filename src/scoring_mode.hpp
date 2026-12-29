#pragma once
// The engine's old "fitness" score, 1 + (H - t)/H for a Wonder at t and otherwise
// 0.999 * (age + progress)/4, is no longer used or reported unless a command is given
// --legacy-fitness (accepted by every aoe2sim command). With it, transfer searches on
// mean fitness again, rl_train's default reward adds the fitness term again, and the
// fitness fields come back in the output, so earlier results can be reproduced.
namespace aoe::scoring {
inline bool& legacy_fitness() {
    static bool on = false;
    return on;
}
}  // namespace aoe::scoring
