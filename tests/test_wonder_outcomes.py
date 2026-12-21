"""Wonder Race ranking uses finished Wonders and censored completion time."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from wonder_outcomes import wonder_order, wonder_rank


def game(wonder=None, status="played"):
    return {"status": status, "wonder": wonder}


class WonderOutcomeTests(unittest.TestCase):
    def test_more_wonders_outrank_a_faster_single_wonder(self):
        horizon = 100
        two = [game(90), game(95)]
        one_fast = [game(10), game(None)]
        self.assertGreater(wonder_order(two, horizon), wonder_order(one_fast, horizon))

    def test_unfinished_games_are_censored_at_the_horizon(self):
        rank = wonder_rank([game(40), game(None)], 100)
        self.assertEqual(rank["wonders"], 1)
        self.assertEqual(rank["censored_median"], 70)
        self.assertEqual(rank["censored_mean"], 70)

    def test_same_wonder_count_prefers_the_faster_median(self):
        horizon = 100
        faster = [game(20), game(80)]
        slower = [game(40), game(90)]
        self.assertGreater(wonder_order(faster, horizon), wonder_order(slower, horizon))


if __name__ == "__main__":
    unittest.main()
