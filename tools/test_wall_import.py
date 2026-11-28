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
    one_p2 = [row for row in one["buildings"] if row[4] != 1]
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
    print("source Arena.rms WALL_TYPE 117; no saved arena 1v1 seed file on this machine")
    return 0


if __name__ == "__main__":
    sys.exit(main())
