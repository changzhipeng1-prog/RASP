import unittest
import numpy as np
from rasp import log_score, spectrum, evaluate, select


class TestScore(unittest.TestCase):
    def test_decay_and_zero_mode(self):
        l, c = spectrum([2, 3], [[1], [0]])
        for t in (0, 0.5, 1e5):
            self.assertAlmostEqual(
                np.exp(log_score(l, c, t, 2)), (4 * np.exp(-2 * t) + 9) / 2
            )
        self.assertTrue(np.isneginf(log_score([1], [0], 1, 1)))

    def test_adam_mean(self):
        l, _ = spectrum([1, 2], np.eye(2), adam=True, mean=True)
        np.testing.assert_allclose(l, 1 / (np.array([2, 1]) + 2e-8))

    def test_ties(self):
        np.testing.assert_equal(select([2, 1, 1]), [1, 2])
        np.testing.assert_allclose(evaluate([[0], [0]], [1, 2], 2), [[0.5, 1.5]])

    def test_ranking(self):
        self.assertLess(log_score([1], [1], 0, 1), log_score([10], [3], 0, 1))
        self.assertGreater(log_score([1], [1], 1, 1), log_score([10], [3], 1, 1))
