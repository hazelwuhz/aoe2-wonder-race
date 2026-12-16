#!/usr/bin/env python3
"""Unit tests for the seat cut in tools/engine_bench_suite.py (no engine build needed)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_bench_suite as suite  # noqa: E402


def eight_seat_entry():
    starts = [[p, 10 * p, 5 * p] for p in range(1, 9)]
    buildings = [[1000 + p, "town_center", 10 * p, 5 * p, p, 4, 4, 1] for p in range(1, 9)]
    buildings += [[2000 + p, "stone_wall", p, p, p, 1, 1, 1] for p in range(1, 9)]
    buildings.append([3000, "stone_wall", 0, 0, 0, 1, 1, 1])  # Gaia
    units = {str(p): {"villagers": 3, "scouts": 1, "transports": 0, "fishing_ships": 0} for p in range(1, 9)}
    return {"water": "0" * 16, "resources": [[1, "relic", 3, 3]], "starts": starts, "buildings": buildings,
            "start_villagers": 3, "player_starting_units": units, "n_players_found": 8}


class CutSeats(unittest.TestCase):
    def test_keeps_first_seats_and_gaia(self):
        out = suite.cut_seats(eight_seat_entry(), 4)
        self.assertEqual([s[0] for s in out["starts"]], [1, 2, 3, 4])
        owners = sorted({b[4] for b in out["buildings"]})
        self.assertEqual(owners, [0, 1, 2, 3, 4])
        self.assertEqual(sorted(out["player_starting_units"]), ["1", "2", "3", "4"])
        self.assertEqual(out["n_players_found"], 4)
        self.assertEqual(out["resources"], eight_seat_entry()["resources"])
        self.assertEqual(out["water"], eight_seat_entry()["water"])

    def test_kept_seats_are_unchanged(self):
        src = eight_seat_entry()
        out = suite.cut_seats(src, 2)
        self.assertEqual(out["starts"], src["starts"][:2])
        self.assertIn(src["buildings"][0], out["buildings"])

    def test_refuses_to_invent_a_seat(self):
        src = eight_seat_entry()
        src["starts"] = [s for s in src["starts"] if s[0] != 3]
        src["buildings"] = [b for b in src["buildings"] if not (b[1] == "town_center" and b[4] == 3)]
        with self.assertRaises(SystemExit):
            suite.cut_seats(src, 4)

    def test_derive_cache_uses_eight_seat_entry_as_is(self):
        derived = suite.derive_cache({"8": {"m#0": eight_seat_entry()}}, [("open", "m#0")], [2, 8])
        self.assertEqual(sorted(derived), ["2", "8"])
        self.assertEqual(derived["8"]["m#0"], eight_seat_entry())
        self.assertEqual(len(derived["2"]["m#0"]["starts"]), 2)


if __name__ == "__main__":
    unittest.main()
