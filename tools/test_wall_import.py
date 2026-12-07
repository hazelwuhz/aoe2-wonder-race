#!/usr/bin/env python3
"""Importer keeps starting walls and gates, including a two-player Arena ring.

Arena.rms (AoE2DE resources/_common/drs/gamedata_x2/Arena.rms) places stone wall
117 for every player through includes/walls.inc (WALL_TYPE 117). This machine has
that script and no saved "arena 1v1 seed N.aoe2scenario", so the fixture is the
editor unit list that export would write for one ring per player.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from import_scenarios import barrier_of, entry, structure_record


def ring(player, x0, y0):
    """Square of stone walls with a closed gate on the south side and one open gate."""
    units = []
    for x in range(x0, x0 + 9):
        for y in (y0, y0 + 8):
            const = 64 if (x == x0 + 4 and y == y0) else 117
            units.append((player, const, float(x), float(y)))
    for y in range(y0 + 1, y0 + 8):
        units.append((player, 117, float(x0), float(y)))
        units.append((player, 117, float(x0 + 8), float(y)))
    units.append((player, 78, x0 + 4 + 0.9, y0 + 8 + 0.1))  # open gate, floored onto the north wall
    return units


def pack(units):
    blank = {"v": 0, "scout": 0, "ship": 0, "fish": 0}
    return {
        "size": 1,
        "water": "0",
        "amph": "0",
        "nofarm": "0",
        "unbuildable": "0",
        "res1": [],
        "res2": [],
        "blds": [row for row in (structure_record(*unit) for unit in units) if row],
        "starts": {1: [1, 10, 10], 2: [2, 30, 10]},
        "su": {1: dict(blank), 2: dict(blank)},
    }


def main():
    expect = {
        117: ("stone_wall", True),
        155: ("fortified_wall", True),
        72: ("palisade_wall", True),
        119: ("fortified_palisade_wall", True),
        64: ("stone_gate", True),
        78: ("stone_gate", False),
        789: ("palisade_gate", True),
        790: ("palisade_gate", False),
        109: None,  # town center stays on its own import path
        83: None,
    }
    for unit_id, want in expect.items():
        if barrier_of(unit_id) != want:
            print("barrier", unit_id, barrier_of(unit_id), "want", want)
            return 1
    floored = structure_record(1, 117, 10.9, 4.0)
    if floored[2] != 10 or floored[3] != 4 or floored[5:] != [1, 1, 1]:
        print("wall tile", floored)
        return 1

    units = ring(1, 6, 6) + ring(2, 26, 6) + [(0, 117, 1.2, 1.2)]
    recorded = [row for row in (structure_record(*unit) for unit in units) if row]
    # The previous importer recorded a town center only, so this unit list contributed nothing.
    before = sum(1 for _player, const, _x, _y in units if const == 109)
    after_walls = sum(1 for row in recorded if row[1] in ("stone_wall", "fortified_wall", "palisade_wall", "fortified_palisade_wall"))
    after_gates = sum(1 for row in recorded if "gate" in row[1])
    if before != 0 or after_walls == 0 or after_gates == 0 or len(recorded) != len(units):
        print("before", before, "walls", after_walls, "gates", after_gates, "rows", len(recorded), "units", len(units))
        return 1

    cached = pack(units)
    two = entry(cached, 2)
    one = entry(cached, 1)
    two_p2 = [row for row in two["buildings"] if row[4] == 2]
    one_p2 = [row for row in one["buildings"] if row[4] not in (0, 1)]
    one_p1 = [row for row in one["buildings"] if row[4] == 1]
    if not two_p2 or one_p2 or len(one_p1) != len(ring(1, 6, 6)):
        print("players", len(two["buildings"]), len(one["buildings"]), len(one_p1), len(two_p2))
        return 1
    sample = one["buildings"][0]
    if len(sample) != 8 or sample[5] != 1 or sample[6] != 1:
        print("cache row", sample)
        return 1
    open_gate = [row for row in one["buildings"] if row[1] == "stone_gate" and row[7] == 0]
    closed_gate = [row for row in one["buildings"] if row[1] == "stone_gate" and row[7] == 1]
    if len(open_gate) != 1 or len(closed_gate) != 1 or open_gate[0][2:4] != [10, 14]:
        print("gates", closed_gate, open_gate)
        return 1
    gaia = [row for row in two["buildings"] if row[4] == 0]
    if len(gaia) != 1:
        print("gaia wall missing from the two-player table", gaia)
        return 1
    print("arena#0 before walls=0 gates=0; after walls=%d gates=%d; one-player keeps %d player-1 pieces"
          % (after_walls, after_gates, len(one_p1)))
    return saved_arena()


def saved_arena():
    """Write and re-read a two-player Arena enclosure. This machine has Arena.rms and no editor export."""
    import tempfile
    from AoE2ScenarioParser import settings
    settings.PRINT_STATUS_UPDATES = False
    settings.NOTIFY_UNKNOWN_BYTES = False
    from AoE2ScenarioParser.scenarios.aoe2_de_scenario import AoE2DEScenario
    from import_scenarios import load

    scenario = AoE2DEScenario.from_default()
    units = scenario.unit_manager
    placed = [
        (1, 109, 12, 12),      # town center, reference point; origin is 12-2
        (2, 109, 40, 40),
        (1, 117, 10, 6),       # stone wall
        (1, 117, 11.5, 6),     # centered on tile 11
        (1, 64, 10, 8),        # closed stone gate
        (1, 78, 10.9, 14.1),   # open stone gate, floors to (10, 14)
        (2, 117, 30, 30),
        (0, 117, 1.2, 1.2),    # gaia wall
        (1, 83, 12, 13),       # villager, not a building
    ]
    for player, const, x, y in placed:
        units.add_unit(player=player, unit_const=const, x=x, y=y)
    path = os.path.join(tempfile.gettempdir(), "arena 1v1 seed 0.aoe2scenario")
    scenario.write_to_file(path)
    _key, loaded = load(("arena#0", path))
    got = sorted(tuple(row) for row in loaded["blds"])
    want = sorted([
        (0, "stone_wall", 1, 1, 0, 1, 1, 1),
        (1, "town_center", 10, 10, 1, 4, 4),
        (1, "stone_wall", 10, 6, 1, 1, 1, 1),
        (1, "stone_wall", 11, 6, 1, 1, 1, 1),
        (1, "stone_gate", 10, 8, 1, 1, 1, 1),
        (1, "stone_gate", 10, 14, 1, 1, 1, 0),
        (2, "town_center", 38, 38, 2, 4, 4),
        (2, "stone_wall", 30, 30, 2, 1, 1, 1),
    ])
    if got != want or loaded["starts"][1] != [1, 10, 10] or loaded["su"][1]["v"] != 1:
        print("saved arena", got, loaded["starts"], loaded["su"])
        return 1
    two = entry(loaded, 2)
    one = entry(loaded, 1)
    before = [row for row in two["buildings"] if row[1] == "town_center"]
    after = [row for row in two["buildings"] if row[1] != "town_center"]
    one_owners = {row[4] for row in one["buildings"]}
    one_walls = [row for row in one["buildings"] if row[1] == "stone_wall"]
    if len(before) != 2 or len(after) != 6 or one_owners != {0, 1} or len(one_walls) != 3:
        print("saved before", before, "after", after, "one", one["buildings"])
        return 1
    print("source arena 1v1 seed 0.aoe2scenario (Arena.rms stone wall 117; no Steam export on disk)")
    print("before town_centers=%d walls=0 gates=0; after town_centers=%d other=%d; one-player owners %s"
          % (len(before), len(before), len(after), sorted(one_owners)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
