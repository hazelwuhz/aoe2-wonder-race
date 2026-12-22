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

    def test_dataset_wonder_minus_one_is_not_a_finish(self):
        # score_and_log writes "wonder": -1 and no status field.
        unfinished = {"wonder": -1}
        rank = wonder_rank([game(40), unfinished], 100)
        self.assertEqual(rank["wonders"], 1)
        self.assertEqual(rank["censored_median"], 70)
        self.assertEqual(rank["censored_mean"], 70)
        self.assertLess(wonder_order([unfinished, unfinished], 100), wonder_order([game(90), game(95)], 100))

    def test_a_finish_after_the_horizon_is_censored(self):
        rank = wonder_rank([{"wonder": 140}], 100)
        self.assertEqual(rank["wonders"], 0)
        self.assertEqual(rank["censored_mean"], 100)

    def test_same_wonder_count_prefers_the_faster_median(self):
        horizon = 100
        faster = [game(20), game(80)]
        slower = [game(40), game(90)]
        self.assertGreater(wonder_order(faster, horizon), wonder_order(slower, horizon))


if __name__ == "__main__":
    unittest.main()
