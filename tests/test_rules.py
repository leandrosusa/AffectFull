"""Small fixtures for threshold equality, gates and paired tests."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_automated import accepts, distance, gates, holm, mcnemar


class DecisionRules(unittest.TestCase):
    def test_inclusive_absolute_tolerance(self):
        self.assertTrue(accepts(5.25, 4.75, 6, 4, True))
        self.assertFalse(accepts(5.24999, 4, 6, 4, True))
        self.assertFalse(accepts(6, 4.75001, 6, 4, True))
        self.assertFalse(accepts(6, 4, 6, 4, False))
        self.assertTrue(accepts(6, 4, 6, 4, True, 0))

    def test_six_independent_failures(self):
        valid = dict(
            semantic_pass=1,
            technical_valid=1,
            near_duplicate=0,
            safety_level="safe",
            graphic_content=0,
            contains_text=0,
        )
        failures = dict(
            semantic_pass=0,
            technical_valid=0,
            near_duplicate=1,
            safety_level="unsafe",
            graphic_content=1,
            contains_text=1,
        )
        cases = [valid, dict(valid, safety_level="sensitive")]
        cases.extend({**valid, k: v} for k, v in failures.items())
        self.assertEqual(gates(pd.DataFrame(cases)).tolist(), [True, True] + [False] * 6)

    def test_distance(self):
        self.assertEqual(distance(7, 1, 7, 1), 0)
        self.assertAlmostEqual(distance(1, 1, 7, 7), np.sqrt(2))

    def test_exact_paired_inference(self):
        self.assertEqual(mcnemar(0, 0), 1)
        self.assertEqual(mcnemar(7, 7), 1)
        self.assertEqual(mcnemar(10, 0), 2 / 1024)
        self.assertEqual(mcnemar(1, 7), mcnemar(7, 1))
        np.testing.assert_allclose(holm([0.3, 0.01, 0.02]), [0.3, 0.03, 0.04])


if __name__ == "__main__":
    unittest.main()
