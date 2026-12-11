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


if __name__ == "__main__":
    unittest.main()
