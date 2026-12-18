"""Small release checks; run with `python -m unittest discover -s tests`."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import evaluate  # noqa: E402
from model import load_model  # noqa: E402


class ReleaseTests(unittest.TestCase):
    def test_checkpoint_and_shapes(self):
        for scale in (2, 4):
            model = load_model(scale)
            with torch.inference_mode():
                prediction = model(torch.zeros(1, 1, 128 // scale, 128 // scale))
            self.assertEqual(tuple(prediction.shape), (1, 1, 128, 128))
            self.assertTrue(torch.isfinite(prediction).all())

    def test_released_clean_rmse(self):
        for scale, expected in ((2, 0.20484001775040772), (4, 1.885007)):
            rows = evaluate(scale, 0.0, 1, ROOT / "data" / f"llewellyn24_x{scale}.npz", "cpu")
            actual = float(np.mean([row["rmse_nt"] for row in rows]))
            self.assertAlmostEqual(actual, expected, delta=2e-5)


if __name__ == "__main__":
    unittest.main()
