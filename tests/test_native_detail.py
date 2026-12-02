"""Native detail shape, residual initialization, and refinement gradient contracts."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from detail_initialization import load_detail_initialization
from losses import RefinementFocusedLoss
from model import ModelConfig, NativeDetailStem, SparseBoundarySegmenter
from tests.test_utility_routing import TinyEncoder


class NativeDetailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_shape_and_exact_residual_initialization(self) -> None:
        for width in (24, 32):
            stem = NativeDetailStem(24, expanded=True, internal_channels=width)
            image = torch.randn(2, 3, 41, 53)
            self.assertEqual(stem(image).shape, (2, 24, 41, 53))
            torch.testing.assert_close(stem(image), stem.net(image), rtol=0, atol=0)
            self.assertFalse(any(isinstance(module, torch.nn.BatchNorm2d)
                                 for module in stem.modules()))

    def test_checkpoint_upgrade_and_legacy_configuration(self) -> None:
        config = ModelConfig(image_size=64, encoder_dims=(8, 8, 8, 8), decoder_dim=8,
                             semantic_refine_dim=2, context_refine_dim=2,
                             refine_dim=4, refine_blocks=2, pretrained_encoder=False,
                             expanded_native_detail=False, bottleneck_attention_blocks=0)
        with patch("model.SwinV2TinyEncoder", TinyEncoder), tempfile.TemporaryDirectory() as root:
            original = SparseBoundarySegmenter(config).eval()
            path = Path(root) / "old.pt"
            old_config = replace(config)
            object.__delattr__(old_config, "expanded_native_detail")
            object.__delattr__(old_config, "native_detail_channels")
            object.__delattr__(old_config, "bottleneck_attention_blocks")
            torch.save({"config": old_config, "model": original.state_dict()}, path)
            restored = SparseBoundarySegmenter(old_config).eval()
            restored.load_state_dict(original.state_dict(), strict=True)
            self.assertIsNone(restored.detail_stem.enhancement)
            expanded = load_detail_initialization(path).eval()
            ablation = load_detail_initialization(path, expanded=False).eval()
            self.assertIsNone(ablation.detail_stem.enhancement)
            narrower = load_detail_initialization(path, internal_channels=24)
            self.assertEqual(narrower.detail_stem.enhancement[0].out_channels, 24)
            for name, value in original.state_dict().items():
                torch.testing.assert_close(expanded.state_dict()[name], value, rtol=0, atol=0)
            image = torch.randn(1, 3, 64, 64)
            with torch.no_grad():
                torch.testing.assert_close(expanded(image)["logits"], original(image)["logits"],
                                           rtol=0, atol=0)
            broken = original.state_dict()
            broken.pop("refiner.output.weight")
            torch.save({"config": old_config, "model": broken}, path)
            with self.assertRaises(ValueError):
                load_detail_initialization(path)

    def test_both_refinement_losses_train_branch_and_isolate_dense_auxiliary(self) -> None:
        config = ModelConfig(image_size=128, encoder_dims=(8, 8, 8, 8), decoder_dim=8,
                             semantic_refine_dim=2, context_refine_dim=2,
                             refine_dim=4, refine_blocks=2, pretrained_encoder=False)
        with patch("model.SwinV2TinyEncoder", TinyEncoder):
            model = SparseBoundarySegmenter(config)
        image = torch.randn(1, 3, 128, 128)
        target = (image[:, :1] > 0).float()
        criterion = RefinementFocusedLoss(1.0, 0.5, 4, 8)
        for warmed_up in (False, True):
            if warmed_up:
                with torch.no_grad():
                    model.detail_stem.enhancement[-1].weight.normal_(std=0.01)
            for auxiliary in (False, True):
                model.zero_grad(set_to_none=True)
                outputs = model(image, primary_tiles=4, auxiliary_tiles=4)
                logits = outputs["auxiliary_logits" if auxiliary else "logits"]
                region = outputs["auxiliary_refined_mask" if auxiliary else "refined_mask"]
                loss, _ = criterion(logits, target, outputs["coarse_logits"].detach(), region)
                loss.backward()
                for name, parameter in model.detail_stem.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    if warmed_up or not name.startswith("enhancement.") or name.startswith(
                            "enhancement.4."):
                        self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
                if auxiliary:
                    for module in (model.encoder, model.decoder, model.semantic_proj,
                                   model.context_proj):
                        self.assertTrue(all(parameter.grad is None
                                            for parameter in module.parameters()))


if __name__ == "__main__":
    unittest.main()
