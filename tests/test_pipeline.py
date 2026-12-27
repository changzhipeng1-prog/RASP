"""Check the training manifest and the selection-to-plot interface without GPUs."""

import unittest
import tempfile
from pathlib import Path
import numpy as np

from experiments.pipeline import assemble, jobs, subsets
from rasp import evaluate


class TestPipeline(unittest.TestCase):
    def test_manifest(self):
        names = [name for name, _ in jobs()]
        self.assertEqual(len(set(names)), 26)
        self.assertEqual(sum("network_width" in k for k in names), 4)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "heat.csv"):
                assemble(Path(tmp), Path(tmp) / "processed")

    def test_tied_distances(self):
        candidates = [
            dict(intuition=abs(rho - 1), mse0=s, log_score_exponential=[v], curve=[err])
            for rho, s, v, err in [
                (0.7, 1.0, -1.0, 3.0),
                (1.3, 2.0, -2.0, 1.0),
                (0.5, 3.0, -3.0, 2.0),
            ]
        ]
        expected = evaluate(
            [[0.3, 1.0, -1.0], [0.3, 2.0, -2.0], [0.5, 3.0, -3.0]], [3.0, 1.0, 2.0], 2
        )
        np.testing.assert_allclose(subsets(candidates, 0, 2).mean(0), expected)
