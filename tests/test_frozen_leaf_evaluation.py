import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from evaluate_frozen_leaf import summarize


class FrozenLeafEvaluationTests(unittest.TestCase):
    def test_time_error_uses_only_completed_matches(self):
        records = [
            {"completed": 1, "completion_probability": 0.8,
             "actual_wonder_seconds": 3000, "predicted_wonder_seconds": 3100},
            {"completed": 0, "completion_probability": 0.3,
             "actual_wonder_seconds": None, "predicted_wonder_seconds": 4000},
        ]
        result = summarize(records)
        self.assertEqual(result["matches"], 2)
        self.assertEqual(result["time_mae_completed_matches"], 1)
        self.assertEqual(result["time_mae_seconds"], 100)
        self.assertAlmostEqual(result["brier"], 0.065)
        self.assertAlmostEqual(result["always_predict_zero_brier"], 0.5)
        self.assertAlmostEqual(result["mean_predicted_probability"], 0.55)
        self.assertEqual(result["auc"], 1.0)

    def test_auc_is_undefined_for_one_outcome_class(self):
        result = summarize([{"completed": 0, "completion_probability": 0.2}])
        self.assertIsNone(result["auc"])
        self.assertIsNone(result["time_mae_seconds"])


if __name__ == "__main__":
    unittest.main()
