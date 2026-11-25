#pragma once
#include <string>
namespace aoe {
// One wonder_race macro game. method is a chapter 16 or 17 algorithm name.
void run_chapter_method(const std::string& method, int seed, double seconds, double tick, bool legacy,
                        const std::string& map, const std::string& mechanics_path, int n_players = 1);
}
