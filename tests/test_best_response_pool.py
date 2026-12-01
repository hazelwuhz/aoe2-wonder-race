import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import iterated_best_response as response


class BestResponsePoolTests(unittest.TestCase):
    def test_all_draws_do_not_duplicate_or_reweight_opponents(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            binary, vector, tasks, output = root / "binary", root / "start.vec", root / "tasks.json", root / "out"
            binary.write_bytes(b"fake binary used only by this test")
            np.savetxt(vector, np.array([0.5, 0.5]))
            tasks.write_text(json.dumps([{"map": "arabia#0", "seed": 7000, "civ": "aztecs"}]))

            class Space:
                N = 2
                LO, HI = np.zeros(2), np.ones(2)
                data = {"n": 2}

                def to_unit(self, values):
                    return values

                def from_unit(self, values):
                    return np.clip(values, 0, 1)

            pool_sizes = []

            def all_draws(binary, candidates, opponents, tasks, horizon, wall_limit, seed, round_number, output):
                pool_sizes.append(len(opponents))
                return np.full(len(candidates), 0.5), [], 0.0, 0.0

            argv = ["best_response", "--binary", str(binary), "--tasks", str(tasks),
                    "--start-vector", str(vector), "--opponent-vector", str(vector),
                    "--opponent-vector", str(vector), "--out-dir", str(output),
                    "--rounds", "3", "--candidates", "1"]
            with patch.object(sys, "argv", argv), patch.object(response, "PolicyBounds", return_value=Space()), \
                 patch.object(response, "score_candidates", side_effect=all_draws):
                response.main()
            config = json.loads((output / "config.json").read_text())
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(config["opponent_weighting"], "equal_per_distinct_exact_vector")
            self.assertEqual(config["initial_duplicates_skipped"], 1)
            self.assertEqual(pool_sizes, [1, 1, 1])
            self.assertTrue(all(round_["selected"] == 0 and not round_["opponent_added"] for round_ in summary))
            self.assertTrue(all(round_["opponents"] == round_["opponents_after"] == 1 for round_ in summary))

    def test_distinct_opponent_is_added_once(self):
        pool = []
        self.assertTrue(response.add_distinct_opponent(pool, np.array([0.1, 0.2])))
        self.assertTrue(response.add_distinct_opponent(pool, np.array([0.2, 0.1])))
        self.assertFalse(response.add_distinct_opponent(pool, np.array([0.1, 0.2])))
        self.assertEqual(len(pool), 2)


if __name__ == "__main__":
    unittest.main()
