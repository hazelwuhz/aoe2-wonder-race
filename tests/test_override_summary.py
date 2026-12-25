"""Checks summarize_override_comparison.py on hand-made files shaped like
rl_train and macroeval output. The numbers here are test inputs, not results."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "checklist_override"))
import summarize_override_comparison as s  # noqa: E402


def rl_game(map_name, civ, wonder, choice, overrides):
    return {"map": map_name, "seed": 0, "civ": civ, "wonder": wonder,
            "checklist": {"decisions": choice + 2, "choice_decisions": choice, "overrides": overrides,
                          "override_rate": overrides / choice if choice else None}}


class OverrideSummaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        early = {"checkpoint": "ac_gae@8", "games": [rl_game("baltic#0", "britons", 9999, 10, 10)]}
        final = {"checkpoint": "ac_gae@16", "games": [rl_game("baltic#0", "britons", 3000, 100, 0),
                           rl_game("graupel#0", "aztecs", None, 100, 50)]}
        (self.dir / "rl_ac_gae_on.json").write_text(json.dumps({"algo": "ac_gae", "episodes": 16,
                                                                "evals": [early, final]}))
        macro = {"reach": "fixed", "ac_episodes": 16, "algos": {"mcts": {"games": [
            {"map": "baltic#0", "seed": 0, "civ": "britons", "wonder": None, "status": "played",
             "checklist": {"decisions": 5, "choice_decisions": 4, "overrides": 1, "override_rate": 0.25}}]}}}
        (self.dir / "macro_off.json").write_text(json.dumps(macro))

    def tearDown(self):
        self.tmp.cleanup()

    def test_uses_last_evaluation_and_pools_rates(self):
        rows = s.collect(self.dir)
        ac = [r for r in rows if r["method"] == "ac_gae" and r["final"]]
        self.assertEqual(len(ac), 2, "the final evaluation's games")
        self.assertEqual({r["nudge"] for r in ac}, {"on"})
        self.assertEqual({r["checkpoint_train_games"] for r in ac}, {16})
        summary = {(x["method"], x["nudge"]): x for x in s.summarize(rows)}
        a = summary[("ac_gae", "on")]
        self.assertAlmostEqual(a["pooled_override_rate"], 50 / 200)
        self.assertEqual(a["games_with_any_override"], 1)
        self.assertEqual(a["wonder_by_2h"], "1/2")
        self.assertAlmostEqual(a["median_wonder_min_finished"], 50.0)
        self.assertIsNone(a["median_wonder_min_all"], "one of two games missed, so the median is past 2 h")
        m = summary[("mcts", "off")]
        self.assertEqual(m["wonder_by_2h"], "0/1")
        self.assertIsNone(m["median_wonder_min_finished"])

    def test_every_checkpoint_table(self):
        rows = [r for r in s.collect(self.dir) if r["source"] == "rl_train"]
        table = s.summarize(rows, by_checkpoint=True)
        self.assertEqual([x["train_games"] for x in table], [8, 16], "checkpoints in training order")
        self.assertEqual(table[0]["wonder_by_2h"], "1/1")
        self.assertAlmostEqual(table[0]["pooled_override_rate"], 1.0)

    def test_median_counts_misses(self):
        self.assertEqual(s.median_with_misses([10.0, 20.0, 30.0], 4), 25.0)
        self.assertEqual(s.median_with_misses([10.0, 20.0, 30.0], 5), 30.0)
        self.assertIsNone(s.median_with_misses([10.0], 2))
        self.assertIsNone(s.median_with_misses([], 0))

    def test_rejects_legacy_reach(self):
        (self.dir / "macro_on.json").write_text(json.dumps({"reach": "legacy", "algos": {}}))
        with self.assertRaises(SystemExit):
            s.collect(self.dir)


if __name__ == "__main__":
    unittest.main()
