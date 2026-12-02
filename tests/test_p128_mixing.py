"""P128 identity, placement, checkpointing, and checkpoint upgrade contracts."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from detail_initialization import load_detail_initialization
from joint_refinement import JointRefinementConfig
from losses import FinalPredictionLoss, RefinementFocusedLoss
from model import ModelConfig, P128FeatureMixer, SparseBoundarySegmenter
from routing_supervision import RoutingSupervisionConfig
from tests.test_utility_routing import TinyEncoder
import train


class P128MixingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_identity_and_gradient_warmup(self) -> None:
        block = P128FeatureMixer(8)
        image = torch.randn(2, 8, 13, 17, requires_grad=True)
        torch.testing.assert_close(block(image), image, rtol=0, atol=0)
        for warmed in (False, True):
            block.zero_grad(set_to_none=True)
            if warmed:
                with torch.no_grad():
                    block.project.weight.normal_(std=0.01)
            block(image).square().mean().backward()
            for name, parameter in block.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                if warmed or name.startswith("project."):
                    self.assertGreater(parameter.grad.abs().sum().item(), 0, name)

    def test_upgrade_placement_full_loss_and_checkpoint_equivalence(self) -> None:
        config = ModelConfig(image_size=128, encoder_dims=(8, 8, 8, 8), decoder_dim=8,
                             semantic_refine_dim=2, context_refine_dim=2, refine_dim=4,
                             refine_blocks=2, pretrained_encoder=False, p128_mixing=False)
        with patch("model.SwinV2TinyEncoder", TinyEncoder), TemporaryDirectory() as root:
            baseline = SparseBoundarySegmenter(config).eval()
            legacy = replace(config)
            object.__delattr__(legacy, "p128_mixing")
            object.__delattr__(legacy, "p128_mixing_checkpoint")
            restored = SparseBoundarySegmenter(legacy)
            restored.load_state_dict(baseline.state_dict(), strict=True)
            self.assertFalse(restored.config.p128_mixing)
            path = Path(root) / "baseline.pt"
            torch.save({"config": legacy, "model": baseline.state_dict()}, path)
            model = load_detail_initialization(path, p128_mixing=True).eval()
            for name, value in baseline.state_dict().items():
                torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
            image = torch.randn(2, 3, 128, 128)
            with torch.no_grad():
                expected = baseline(image, primary_tiles=4)
                actual = model(image, primary_tiles=4)
            for key in ("logits", "coarse_logits", "router_logits", "selected_tile_indices"):
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            captured: dict[str, torch.Tensor] = {}

            def capture(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...],
                        output: torch.Tensor) -> None:
                captured["mixed"] = output

            def check(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                self.assertIs(inputs[0], captured["mixed"])

            hooks = [model.decoder.p128_mixer.register_forward_hook(capture),
                     model.decoder.delta_heads[1].register_forward_pre_hook(check),
                     model.decoder.semantic_gates[1].register_forward_pre_hook(check),
                     model.decoder.stages[2].register_forward_pre_hook(check)]
            with torch.no_grad():
                model(image, primary_tiles=4)
            for hook in hooks:
                hook.remove()
            self.assertEqual(captured["mixed"].shape, (2, 8, 16, 16))
            target = (image[:, :1] > 0).float()
            gradients: list[dict[str, torch.Tensor]] = []
            with torch.no_grad():
                model.decoder.p128_mixer.project.weight.normal_(std=0.01)
            for checkpointed in (False, True):
                model.train().zero_grad(set_to_none=True)
                model.decoder.p128_mixing_checkpoint = checkpointed
                torch.manual_seed(123)
                outputs = model(image, primary_tiles=4, auxiliary_tiles=4,
                                auxiliary_chunk_size=2)
                loss, _ = train.compute_loss(
                    outputs, target, 32, FinalPredictionLoss(1.0, 0.5, 0.25),
                    RefinementFocusedLoss(1.0, 0.5, 4, 8), 25, RoutingSupervisionConfig(),
                    JointRefinementConfig(4, 4, auxiliary_chunk_size=2))
                loss.backward()
                gradients.append({name: parameter.grad.clone() for name, parameter
                                  in model.decoder.p128_mixer.named_parameters()})
                self.assertTrue(torch.isfinite(loss))
            for name in gradients[0]:
                torch.testing.assert_close(gradients[0][name], gradients[1][name])
                self.assertGreater(gradients[1][name].abs().sum().item(), 0, name)
            torch.save({"config": model.config, "model": model.state_dict()}, path)
            loaded = load_detail_initialization(path)
            loaded.load_state_dict(model.state_dict(), strict=True)
            ablation = load_detail_initialization(path, p128_mixing=False)
            self.assertIsInstance(ablation.decoder.p128_mixer, torch.nn.Identity)
            for name, value in ablation.state_dict().items():
                torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
            broken = baseline.state_dict()
            broken.pop("decoder.stages.0.gate.weight")
            torch.save({"config": legacy, "model": broken}, path)
            with self.assertRaises(ValueError):
                load_detail_initialization(path, p128_mixing=True)
            broken = model.state_dict()
            broken.pop("decoder.p128_mixer.project.bias")
            torch.save({"config": model.config, "model": broken}, path)
            with self.assertRaisesRegex(ValueError, "incomplete P128"):
                load_detail_initialization(path)


if __name__ == "__main__":
    unittest.main()
