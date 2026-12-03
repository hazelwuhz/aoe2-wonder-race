import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from policy_bounds import PolicyBounds


class PolicyBoundsTests(unittest.TestCase):
    def test_uses_requested_binary_even_if_dimensions_match(self):
        def run(command, **kwargs):
            class Result:
                stdout = json.dumps({"n": 2, "lo": [0, 0],
                                     "hi": [1, 10 if command[0] == "a" else 20],
                                     "integer": [0, 1]})
            return Result()
        with patch("policy_bounds.subprocess.run", side_effect=run):
            a, b = PolicyBounds("a"), PolicyBounds("b")
        np.testing.assert_allclose(a.from_unit([0.5, 0.5]), [0.5, 5])
        np.testing.assert_allclose(b.from_unit([0.5, 0.5]), [0.5, 10])

    def test_fractional_integer_flag_is_rejected(self):
        class Result:
            stdout = json.dumps({"n": 1, "lo": [0], "hi": [1], "integer": [0.5]})
        with patch("policy_bounds.subprocess.run", return_value=Result()):
            with self.assertRaises(ValueError):
                PolicyBounds("bad-engine")


if __name__ == "__main__":
    unittest.main()
