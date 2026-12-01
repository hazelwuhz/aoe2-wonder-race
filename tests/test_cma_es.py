"""Deterministic checks of CMA-ES and isotropic ES updates."""
import sys
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from cma_es import CMAES, IsotropicES, PolicyBounds


class EvolutionStrategyTests(unittest.TestCase):
    def test_bounds_come_from_the_requested_executable(self):
        def run(command, **kwargs):
            class Result:
                stdout = json.dumps({"n": 2, "lo": [0, 0],
                                     "hi": [1, 10 if command[0] == "engine-a" else 20],
                                     "integer": [0, 1]})
            return Result()
        with patch("cma_es.subprocess.run", side_effect=run):
            a, b = PolicyBounds("engine-a"), PolicyBounds("engine-b")
        np.testing.assert_allclose(a.from_unit([0.5, 0.5]), [0.5, 5])
        np.testing.assert_allclose(b.from_unit([0.5, 0.5]), [0.5, 10])

    def test_fractional_integer_flag_is_rejected(self):
        class Result:
            stdout = json.dumps({"n": 1, "lo": [0], "hi": [1], "integer": [0.5]})
        with patch("cma_es.subprocess.run", return_value=Result()):
            with self.assertRaises(ValueError):
                PolicyBounds("bad-engine")

    def test_cma_improves_sphere_and_keeps_covariance_positive(self):
        optimizer = CMAES(np.ones(8) * 0.8, 0.2, 12, np.random.default_rng(42))
        for _ in range(300):
            x, steps, inverse = optimizer.ask()
            optimizer.tell(steps, inverse, -np.sum(x * x, axis=1))
        self.assertLess(np.linalg.norm(optimizer.mean), 0.02)
        self.assertGreater(np.linalg.eigvalsh(optimizer.cov).min(), 0)

    def test_isotropic_improves_and_ties_leave_mean_unchanged(self):
        optimizer = IsotropicES(np.full(5, 0.8), 0.1, 20, np.random.default_rng(42), 0.01)
        for _ in range(300):
            x, steps, inverse = optimizer.ask()
            optimizer.tell(steps, inverse, -np.sum((x - 0.3) ** 2, axis=1))
        self.assertLess(np.linalg.norm(optimizer.mean - 0.3), 0.1)
        _, steps, inverse = optimizer.ask()
        old = optimizer.mean.copy()
        optimizer.tell(steps, inverse, np.zeros(20))
        np.testing.assert_allclose(old, optimizer.mean)


if __name__ == "__main__":
    unittest.main()
