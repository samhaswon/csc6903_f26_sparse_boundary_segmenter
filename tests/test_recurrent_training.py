"""Verify frozen weights, both full-resolution losses, and bounded tile replay."""

from __future__ import annotations

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import train_recurrent as training
from evaluate import load_checkpoint_model
from evaluate_recurrent import refine_resolution
from losses import FinalPredictionLoss
from model import ModelConfig, SparseBoundarySegmenter


class RecurrentTrainingTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.model = SparseBoundarySegmenter(ModelConfig(
            image_size=32, output_tile_size=32, refine_halo=2,
            decoder_dim=8, detail_dim=4, semantic_refine_dim=2,
            context_refine_dim=2, refine_dim=8, refine_blocks=2,
            pretrained_encoder=False,
        ))
        training.freeze_base(self.model)
        self.image = torch.randn(1, 3, 128, 128)
        self.mask = (torch.rand(1, 1, 128, 128) > 0.5).float()
        self.criterion = FinalPredictionLoss(1.0, 0.5, 0.25, ssim_window_size=3)

    def test_both_full_resolution_losses_match_direct_gradients(self) -> None:
        reference = copy.deepcopy(self.model)
        with patch.multiple(training, TILE_BATCH_SIZE=2, MAX_REFINE_FRACTION=0.1875,
                            RESOLUTION_STEPS=1):
            final, metrics = training.run_image(
                self.model, self.image, self.mask, self.criterion, training=True
            )
        with torch.no_grad():
            core = F.interpolate(self.image, size=32, mode="bilinear", align_corners=False)
            features = reference.encoder(core)
            _, coarse, router, decoded, _ = reference.decoder(features, 8)
            detail = reference.detail_stem(core)
            semantic = reference.semantic_proj(decoded)
            context = reference.context_proj(features[-1])
        initial, _, _, _ = reference._refine(detail, decoded, features[-1], coarse, router, None)
        core_loss, _ = self.criterion(
            F.interpolate(initial, size=128, mode="bilinear", align_corners=False), self.mask
        )
        recurrent, _ = refine_resolution(
            reference, self.image, initial.detach(), semantic, context, router, 128, 0.1875, 2
        )
        recurrent_loss, _ = self.criterion(recurrent, self.mask)
        (core_loss + recurrent_loss).backward()
        torch.testing.assert_close(final, recurrent.detach())
        self.assertAlmostEqual(metrics["core_loss"], float(core_loss.detach()), places=6)
        self.assertAlmostEqual(metrics["pass_128_loss"], float(recurrent_loss.detach()), places=6)
        self.assertAlmostEqual(
            metrics["final_loss"], float((core_loss + recurrent_loss).detach()), places=6
        )
        for (name, parameter), (_, expected) in zip(
            self.model.named_parameters(), reference.named_parameters(), strict=True
        ):
            if name.startswith("refiner."):
                self.assertIsNotNone(parameter.grad, name)
                torch.testing.assert_close(parameter.grad, expected.grad, rtol=1e-4, atol=1e-6)
            else:
                self.assertFalse(parameter.requires_grad, name)
                self.assertIsNone(parameter.grad, name)
        frozen_before = {
            name: parameter.detach().clone() for name, parameter in self.model.named_parameters()
            if not parameter.requires_grad
        }
        torch.optim.SGD(self.model.refiner.parameters(), lr=0.1).step()
        for name, parameter in self.model.named_parameters():
            if name in frozen_before:
                torch.testing.assert_close(parameter, frozen_before[name], rtol=0, atol=0)

    def test_validation_has_no_gradients_and_matches_training_prediction(self) -> None:
        with patch.multiple(training, TILE_BATCH_SIZE=2, MAX_REFINE_FRACTION=0.1875,
                            RESOLUTION_STEPS=1):
            expected, training_metrics = training.run_image(
                self.model, self.image, self.mask, self.criterion, training=True
            )
            self.model.zero_grad(set_to_none=True)
            actual, metrics = training.run_image(
                self.model, self.image, self.mask, self.criterion, training=False
            )
        torch.testing.assert_close(actual, expected)
        self.assertEqual(metrics, training_metrics)
        self.assertFalse(actual.requires_grad)
        self.assertTrue(all(parameter.grad is None for parameter in self.model.parameters()))

    def test_every_pass_is_supervised_at_training_resolution(self) -> None:
        shapes: list[tuple[int, ...]] = []

        def record_shape(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            shapes.append(tuple(args[0].shape))
            self.assertEqual(args[0].shape, args[1].shape)

        hook = self.criterion.register_forward_pre_hook(record_shape)
        try:
            with patch.multiple(training, TILE_BATCH_SIZE=2, MAX_REFINE_FRACTION=0.1875,
                                RESOLUTION_STEPS=2):
                result, metrics = training.run_image(
                    self.model, self.image, self.mask, self.criterion, training=False
                )
        finally:
            hook.remove()
        self.assertEqual(shapes, [(1, 1, 128, 128)] * 3)
        self.assertEqual(result.shape, self.mask.shape)
        self.assertAlmostEqual(metrics["final_loss"], metrics["core_loss"]
                               + metrics["pass_64_loss"] + metrics["pass_128_loss"], places=6)

    def test_default_resume_and_evaluator_compatibility(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base_path = root / "base.pt"
            best_path = root / "best.pt"
            with patch.multiple(training, CHECKPOINT_DIR=directory, BASE_CHECKPOINT=str(base_path),
                                RESUME_CHECKPOINT=None):
                self.assertEqual(training.checkpoint_path(), base_path)
                torch.save(
                    {"config": self.model.config, "model": self.model.state_dict()}, best_path
                )
                self.assertEqual(training.checkpoint_path(), best_path)
                loaded, _ = training.load_model(best_path)
                evaluator = load_checkpoint_model(best_path)
                self.assertEqual(loaded.config.image_size, 32)
                for name, value in loaded.state_dict().items():
                    torch.testing.assert_close(value, evaluator.state_dict()[name])
                with patch.object(training, "RESUME_CHECKPOINT", str(base_path)):
                    self.assertEqual(training.checkpoint_path(), base_path)


if __name__ == "__main__":
    unittest.main()
