"""Sanity checks. Run with: python -m unittest -v"""
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from experiment import *


class Checks(unittest.TestCase):
    def test_exact_values_add_up(self):
        f = lambda Z: Z[:, 0] * Z[:, 1] + Z[:, 2]
        phi = exact_shapley(f, np.array([2.0, 3.0, 1.0]), np.zeros(3))
        np.testing.assert_allclose(phi, [3.0, 3.0, 1.0])

    def test_run_gives_a_finite_table(self):
        table, _ = run()
        self.assertGreater(len(table), 0)
        numbers = table.select_dtypes("number").to_numpy(dtype=float)
        self.assertTrue(np.isfinite(numbers).all())


if __name__ == "__main__":
    unittest.main()
