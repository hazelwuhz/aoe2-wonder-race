/* Test-only. Linked into aoe2selftest, not into libaoe2live. */
#include "live_match.hpp"

int aoe_live_test_move(void* match, int id, double x, double y) {
    Live* live = as_live(match);
    if (!live || !live->S()) return -1;
    aoe::Villager* villager = live->S()->villagers.get(id);
    if (!villager) return -1;
    villager->position = {x, y};
    live->S()->update_fog();
    live->discard_frame();
    return 0;
}

int aoe_live_test_progress(void* match, int id, double progress) {
    Live* live = as_live(match);
    if (!live || !live->S()) return -1;
    aoe::Building* building = live->S()->world.buildings.get(id);
    if (!building) return -1;
    building->progress = progress;
    live->S()->update_fog();
    live->discard_frame();
    return 0;
}
