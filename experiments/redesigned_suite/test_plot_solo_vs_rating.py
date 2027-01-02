"""Checks for plot_solo_vs_rating.py against the committed result JSONs."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import plot_solo_vs_rating as p


class SoloVsRatingTest(unittest.TestCase):
    def test_ffa8_pairs_all_32_algorithms(self):
        solo = p.load_solo_medians(p.FACTORIAL_FULL)
        keys, x, y = p.pair_up(solo, p.load_ffa8(p.FFA8_360))
        self.assertEqual(len(keys), 32)
        # Pearson r printed on the committed figure is -0.774.
        self.assertAlmostEqual(p.correlations(x, y)["pearson_r"], -0.774, places=3)

    def test_full_and_28clean_medians_agree(self):
        full = p.load_solo_medians(p.FACTORIAL_FULL)
        clean = p.load_solo_medians(p.FACTORIAL_FULL.with_name("FACTORIAL_32_ANOVA_28CLEAN.json"))
        self.assertEqual({k: v["med_min"] for k, v in full.items()},
                         {k: v["med_min"] for k, v in clean.items()})

    def test_spearman_uses_average_ranks_for_ties(self):
        x = np.array([1.0, 2.0, 2.0, 3.0])
        self.assertEqual(list(p._ranks(x)), [1.0, 2.5, 2.5, 4.0])
        self.assertAlmostEqual(p.correlations(x, -x)["spearman_rho"], -1.0)

    def test_unknown_algorithm_is_rejected(self):
        solo = p.load_solo_medians(p.FACTORIAL_FULL)
        with self.assertRaises(SystemExit):
            p.pair_up(solo, {"not_an_algo": 1500.0})

    def test_ratings_subcommand_without_plot(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "r.json"
            src.write_text(json.dumps({"ps_cem": 1800.0, "rl_q_lin": 1300.0, "ps_cma_es": 1900.0}))
            out = Path(d) / "s.json"
            self.assertEqual(p.main(["--no-plot", "--json-out", str(out), "ratings", str(src)]), 0)
            self.assertEqual(json.loads(out.read_text())["stats"]["n"], 3)

    def test_ffa8_caption_comes_from_the_chosen_file(self):
        self.assertEqual(p.ffa8_caption(p.ffa8_match_counts(p.FFA8_360)),
                         "346 valid of 360 scheduled matches")
        older = p.FFA8_360.parents[1] / "ffa8_real_32algos" / "FFA8_FINAL_336_GLICKO.json"
        self.assertEqual(p.ffa8_caption(p.ffa8_match_counts(older)),
                         "322 valid matches; scheduled count not recorded")

    def test_custom_ffa8_input_does_not_inherit_default_caption(self):
        standings = json.loads(p.FFA8_360.read_text())["standings"]
        captured = {}

        def fake_plot(keys, x, y, solo, stats, title, ylabel, out, labels=None):
            captured.update(title=title, out=out)

        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "ffa_small.json"
            src.write_text(json.dumps({"total_matches": 100, "valid_matches": 90,
                                       "standings": standings}))
            out = Path(d) / "s.json"
            real_plot, p.plot = p.plot, fake_plot
            try:
                p.main(["--json-out", str(out), "--out", str(Path(d) / "f.png"),
                        "ffa8", "--ffa8", str(src)])
            finally:
                p.plot = real_plot
            self.assertIn("90 valid of 100 scheduled matches", captured["title"])
            self.assertNotIn("360", captured["title"])
            self.assertEqual(json.loads(out.read_text())["ffa8_match_counts"],
                             {"total_matches": 100, "valid_matches": 90})


if __name__ == "__main__":
    unittest.main()
