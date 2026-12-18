"""Training-stage compatibility and tiny end-to-end smoke tests."""

from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import BackboneSR, TRAIN_MEAN_NT, TRAIN_STD_NT, load_model  # noqa: E402
from train import PhysicsLoss, build_model, stage_settings, train  # noqa: E402


class TrainingTests(unittest.TestCase):
    def test_final_stage_defaults_match_released_runs(self):
        self.assertEqual(stage_settings(2, "final"), (70, 1e-5, (30, 50), 0.0, 0.0))
        self.assertEqual(stage_settings(4, "final"), (150, 1e-5, (100,), 0.05, 0.01))

    def test_released_weights_fit_both_training_stages(self):
        for scale in (2, 4):
            released = torch.load(ROOT / "weights" / f"x{scale}.pt", map_location="cpu", weights_only=True)
            backbone = BackboneSR(scale)
            backbone.load_state_dict({key: value for key, value in released.items()
                                      if key in backbone.state_dict()}, strict=True)
            final = build_model(scale, "final", None)
            expected_prefix = "tail_1x1_adapter." if scale == 2 else "large_scale_mlka_only_blocks."
            trainable = {key for key, parameter in final.named_parameters() if parameter.requires_grad}
            self.assertTrue(trainable)
            self.assertTrue(all(key.startswith(expected_prefix) for key in trainable))
            self.assertIsNone(final.cem)

    def test_physics_loss_has_finite_gradient(self):
        prediction = torch.randn(1, 1, 128, 128, requires_grad=True)
        reference = torch.zeros_like(prediction)
        loss = PhysicsLoss(0.05, 0.02)(prediction, reference)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_backbone_to_final_smoke(self):
        test_output = ROOT / "outputs"
        test_output.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_output) as directory:
            root = Path(directory)
            hr = np.full((1, 128, 128), TRAIN_MEAN_NT, dtype=np.float64)
            for scale in (2, 4):
                lr = np.full((1, 128 // scale, 128 // scale), TRAIN_MEAN_NT, dtype=np.float64)
                for split in ("train", "val"):
                    np.savez(root / f"{split}_x{scale}.npz", lr=lr, hr=hr,
                             mean=TRAIN_MEAN_NT, std=TRAIN_STD_NT)
                common = dict(scale=scale, data_dir=root, train_data=None, val_data=None,
                              output_dir=root / "output", backbone_weights=None, resume=None,
                              device="cpu", seed=1, batch_size=1, workers=0, epochs=1,
                              lr=None, max_steps=1)
                backbone_path = train(argparse.Namespace(**common, stage="backbone"))
                self.assertTrue(backbone_path.is_file())
                if scale == 2:
                    resumed = dict(common, epochs=2, resume=backbone_path.parent / "last.ckpt")
                    train(argparse.Namespace(**resumed, stage="backbone"))
                final_path = train(argparse.Namespace(**common, stage="final"))
                self.assertTrue(final_path.is_file())
                model = load_model(scale, weights=final_path)
                with torch.inference_mode():
                    output = model(torch.zeros(1, 1, 128 // scale, 128 // scale))
                self.assertEqual(tuple(output.shape), (1, 1, 128, 128))


if __name__ == "__main__":
    unittest.main()
