#pragma once
#include <string>
namespace aoe {
struct Simulation;
void set_snapshot_path(const std::string& path);
void write_end_snapshot_if_set(const Simulation& sim);
}
