"""Tests for analysis/wonder_score.py, the Wonder Race scores that replaced the fitness score."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis"))
import wonder_score as ws  # noqa: E402

H = 3600.0


def game(wonder=None, age="castle", **kw):
    return {"wonder": wonder, "age": age, "status": "played", **kw}


class WonderScoreTest(unittest.TestCase):
    def test_censoring(self):
        self.assertEqual(ws.censored_time(game(1800.0), H), 1800.0)
        self.assertEqual(ws.censored_time(game(None), H), H)
        self.assertEqual(ws.censored_time(game(-1), H), H)
        self.assertEqual(ws.censored_time(game(4000.0), H), H)  # after the horizon
        self.assertEqual(ws.censored_time(game(1800.0, status="failed"), H), H)
        self.assertEqual(ws.time_saved(game(900.0), H), 0.75)
        self.assertEqual(ws.time_saved(game(None, age="imperial"), H), 0.0)

    def test_no_partial_credit_for_unfinished_games(self):
        # resources, Wonder progress and stock do not change the score of an unfinished game
        a = game(None, age="imperial", wonder_progress=0.9, gathered=[9e3, 9e3, 9e3, 9e3])
        b = game(None, age="imperial", wonder_progress=0.0, gathered=[0, 0, 0, 0])
        self.assertEqual(ws.row_score([a], H), ws.row_score([b], H))

    def test_row_score_order(self):
        two = [game(3500.0), game(3500.0), game(None)]
        one_fast = [game(600.0), game(None), game(None)]
        self.assertGreater(ws.row_score(two, H), ws.row_score(one_fast, H))  # more Wonders first
        faster_median = [game(3000.0), game(3100.0), game(None)]
        self.assertGreater(ws.row_score(faster_median, H), ws.row_score(two, H))
        # same count and median: the censored mean decides
        a = [game(1000.0), game(2000.0), game(None)]
        b = [game(1500.0), game(2000.0), game(None)]
        self.assertGreater(ws.row_score(a, H), ws.row_score(b, H))
        # ages play no part
        self.assertEqual(ws.row_score([game(None, "imperial")], H), ws.row_score([game(None, "feudal")], H))
        self.assertEqual(ws.rank_key([game(2000.0, "dark")], H), ws.rank_key([game(2000.0, "imperial")], H))
        self.assertGreater(ws.row_score([game(3599.5, "dark")], H), ws.row_score([game(None, "imperial")], H))

    def test_scalar_is_lexicographic_on_tick_grid(self):
        # every pair of 3-game rows on a 0.5 s grid near the horizon: the scalar orders them as the tuple
        import itertools
        times = [None, 3599.5, 3599.0, 3000.0, 2999.5, 600.0]
        rows = [[game(a), game(b), game(c)] for a, b, c in itertools.combinations_with_replacement(times, 3)]
        for x, y in itertools.permutations(rows, 2):
            kx, ky = ws.rank_key(x, H), ws.rank_key(y, H)
            sx, sy = ws.row_score(x, H), ws.row_score(y, H)
            self.assertEqual(kx > ky, sx > sy, (x, y))
            self.assertEqual(kx == ky, sx == sy, (x, y))

    def test_rank_scores(self):
        rows = [[game(None)], [game(3000.0)], [game(None)], [game(1000.0)]]
        self.assertEqual(ws.rank_scores(rows, H), [0.0, 1.0, 0.0, 2.0])

    def test_matches_engine_formula(self):
        # main.cpp wonder_objective: wonders + 0.5 (1 - median/H) + 5e-7 (1 - mean/H)
        g = [game(1200.0, "imperial"), game(None, 2), game(3000.0, 3), game(None, "feudal")]
        t = sorted([1200.0, H, 3000.0, H])
        median, mean = (t[1] + t[2]) / 2, sum(t) / 4
        expected = 2 + 0.5 * (1 - median / H) + 5e-7 * (1 - mean / H)
        self.assertAlmostEqual(ws.row_score(g, H), expected, places=15)

    def test_summary(self):
        s = ws.summary([game(1200.0), game(None), game(2400.0)], H)
        self.assertEqual((s["wonders"], s["games"]), (2, 3))
        self.assertEqual(s["censored_median_s"], 2400.0)
        self.assertEqual(s["censored_mean_s"], (1200.0 + H + 2400.0) / 3)
        self.assertEqual(s["wonder_time_mean_finished_s"], 1800.0)
        self.assertNotIn("fitness", s)


if __name__ == "__main__":
    unittest.main()
