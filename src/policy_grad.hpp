#pragma once
#include <string>
namespace aoe {
// One wonder_race macro game at the zero actor, then one real update.
// method is full_return, reward_to_go, baseline, natural, trpo, ppo, or restricted_actor.
void run_one_policy_gradient(const std::string& method, int seed, double seconds, double tick, bool legacy,
                             const std::string& map, const std::string& mechanics_path, int n_players = 1);
}
