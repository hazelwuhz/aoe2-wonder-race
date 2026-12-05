import unittest
from itertools import product

from audit_factorial_interactions import audit


class FactorialAuditTest(unittest.TestCase):
    def test_detects_map_algorithm_interaction(self):
        rows = []
        for game_map, algo, civ in product((0, 1), repeat=3):
            for _ in range(2):
                rows.append({"map": str(game_map), "algo": str(algo), "civ": str(civ),
                             "wonder": 3600 + 600 * (game_map != algo)})
        result = audit(rows, "time")
        self.assertAlmostEqual(result["residual_percent"], 0.0, places=8)
        partial = result["interaction_partial_percent_of_total"]
        self.assertGreater(partial["map:algo"], 0)
        self.assertAlmostEqual(partial["map:civ"], 0.0, places=8)
        self.assertAlmostEqual(partial["algo:civ"], 0.0, places=8)

    def test_excludes_failures_and_conditions_finish_time(self):
        rows = []
        for game_map, algo, civ in product((0, 1), repeat=3):
            rows.append({"map": str(game_map), "algo": str(algo), "civ": str(civ),
                         "wonder": 3600 if game_map == algo else None})
            rows.append({"map": str(game_map), "algo": str(algo), "civ": str(civ),
                         "wonder": 3600 + 120 * game_map + 30 * algo})
        rows.append({"map": "0", "algo": "0", "civ": "0", "failed": True, "wonder": 100})
        self.assertEqual(audit(rows, "completion")["matches"], 16)
        self.assertEqual(audit(rows, "time")["matches"], 12)


if __name__ == "__main__":
    unittest.main()
