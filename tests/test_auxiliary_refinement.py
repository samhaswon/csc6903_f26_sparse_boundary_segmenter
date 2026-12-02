"""Training-only auxiliary selection, gradient isolation, and chunk normalization."""

from dataclasses import asdict
import unittest
from unittest.mock import patch

import torch

from joint_refinement import JointRefinementConfig
from losses import FinalPredictionLoss, RefinementFocusedLoss
from model import ModelConfig, SparseBoundarySegmenter
from routing_supervision import (
    RoutingSupervisionConfig, candidate_supervision, sample_auxiliary_tiles,
)
from tests.test_utility_routing import TinyEncoder
import train


def tiny_model(size: int = 1024) -> SparseBoundarySegmenter:
    """Use a deterministic cheap encoder with the real decoder, router, and refiner.

    :param size: Native image side length, divisible by 32.
    """
    config = ModelConfig(image_size=size, encoder_dims=(8, 8, 8, 8), decoder_dim=8,
                         detail_dim=2, semantic_refine_dim=2, context_refine_dim=2,
                         refine_dim=4, refine_blocks=2, pretrained_encoder=False)
    with patch("model.SwinV2TinyEncoder", TinyEncoder):
        return SparseBoundarySegmenter(config)


class AuxiliaryRefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_sampling_ranks_counts_ties_and_controls(self) -> None:
        torch.manual_seed(52)
        scores = torch.randn(3, 1024, requires_grad=True)
        primary = scores.topk(128, dim=1).indices
        auxiliary, labels = sample_auxiliary_tiles(scores, primary, 128)
        ranks = scores.argsort(dim=1, descending=True).argsort(dim=1).gather(1, auxiliary)
        self.assertEqual(auxiliary.shape, (3, 128))
        self.assertTrue(((ranks[:, :64] >= 128) & (ranks[:, :64] < 384)).all())
        self.assertTrue((ranks[:, 64:] >= 384).all())
        for selected, extra in zip(primary, auxiliary):
            self.assertEqual(extra.unique().numel(), 128)
            self.assertFalse(torch.isin(extra, selected).any())
        self.assertTrue((labels[:, :64] == 0).all())
        self.assertTrue((labels[:, 64:] == 1).all())
        tied = torch.zeros(3, 1024)
        selected = torch.stack([torch.randperm(1024)[:128] for _ in range(3)])
        extra, _ = sample_auxiliary_tiles(tied, selected, 128)
        self.assertFalse(any(torch.isin(a, p).any() for a, p in zip(extra, selected)))
        for settings in (JointRefinementConfig(auxiliary_tiles=0),
                         JointRefinementConfig(auxiliary_loss_weight=0)):
            self.assertEqual(settings.forward_kwargs()["auxiliary_tiles"], 0)
            self.assertEqual(settings.primary_tiles, 128)
        settings = JointRefinementConfig(auxiliary_chunk_size=17)
        self.assertEqual(train.joint_refinement_config({"joint_refinement": asdict(settings)}),
                         settings)
        self.assertEqual(train.joint_refinement_config({"epoch": 79}).primary_tiles, 128)
        self.assertEqual(train.resumed_best_iou({"evaluation": {"iou": 0.8}}, 128, 192),
                         float("-inf"))
        self.assertEqual(train.resumed_best_iou(
            {"evaluation": {"iou": 0.8, "primary_refinement_tiles": 128}}, 128, 192), 0.8)
        for weight in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                JointRefinementConfig(auxiliary_loss_weight=weight)

    def test_full_counts_isolation_and_unchanged_inference(self) -> None:
        torch.manual_seed(11)
        model = tiny_model()
        image = torch.randn(1, 3, 1024, 1024)
        with torch.no_grad():
            primary_only = model(image, primary_tiles=128)
        calls: list[int] = []
        with model.refiner.register_forward_hook(lambda module, args, output:
                                                 calls.append(args[0].shape[0])):
            outputs = model(image, primary_tiles=128, auxiliary_tiles=128,
                            auxiliary_chunk_size=32)
        self.assertEqual(calls, [128, 32, 32, 32, 32])
        self.assertEqual(outputs["selected_tile_indices"].shape[1], 128)
        self.assertEqual(int(outputs["refined_mask"].sum()), 128 * 32 ** 2)
        self.assertEqual(int(outputs["auxiliary_refined_mask"].sum()), 128 * 32 ** 2)
        self.assertFalse((outputs["auxiliary_refined_mask"] & outputs["refined_mask"]).any())
        for name in ("logits", "refined_mask", "selected_tile_indices", "coarse_logits"):
            torch.testing.assert_close(outputs[name], primary_only[name], rtol=0, atol=0)
        target = (image[:, :1] > 0).float()
        focused = RefinementFocusedLoss(1.0, 0.5, 4, 8)
        _, primary_regions = focused(outputs["logits"], target, outputs["coarse_logits"],
                                     outputs["refined_mask"])
        _, control_regions = focused(
            primary_only["logits"], target, primary_only["coarse_logits"],
            primary_only["refined_mask"])
        for name in primary_regions:
            torch.testing.assert_close(primary_regions[name], control_regions[name], rtol=0, atol=0)
        auxiliary_loss, _ = focused(outputs["auxiliary_logits"], target,
                                    outputs["coarse_logits"].detach(),
                                    outputs["auxiliary_refined_mask"])
        auxiliary_loss.backward()
        for name, parameter in model.named_parameters():
            if name.startswith(("refiner.", "detail_stem.")):
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            else:
                self.assertIsNone(parameter.grad, name)
        self.assertFalse(outputs["exploration_logits"].requires_grad)
        model.eval()
        with torch.no_grad():
            self.assertEqual(model(image)["selected_tile_indices"].shape[1], 192)
            self.assertEqual(model(image, primary_tiles=256)["selected_tile_indices"].shape[1], 256)

    def test_chunks_preserve_loss_and_refiner_gradient(self) -> None:
        torch.manual_seed(18)
        model = tiny_model(256)
        image = torch.randn(1, 3, 256, 256)
        target = (image[:, :1] > 0).float()
        criterion = RefinementFocusedLoss(1.0, 0.5, 4, 8)
        losses: list[torch.Tensor] = []
        gradients: list[dict[str, torch.Tensor]] = []
        selections: list[torch.Tensor] = []
        for chunk in (3, 8):
            model.zero_grad(set_to_none=True)
            torch.manual_seed(99)
            outputs = model(image, primary_tiles=8, auxiliary_tiles=8, auxiliary_chunk_size=chunk)
            loss, _ = criterion(outputs["auxiliary_logits"], target,
                                outputs["coarse_logits"].detach(), outputs["auxiliary_refined_mask"])
            loss.backward()
            losses.append(loss.detach())
            selections.append(outputs["auxiliary_tile_indices"])
            gradients.append({name: parameter.grad.clone() for name, parameter
                              in model.refiner.named_parameters()})
        torch.testing.assert_close(selections[0], selections[1], rtol=0, atol=0)
        torch.testing.assert_close(losses[0], losses[1], rtol=1e-6, atol=1e-7)
        for name in gradients[0]:
            torch.testing.assert_close(gradients[0][name], gradients[1][name],
                                       rtol=1e-4, atol=1e-6)

    def test_compiled_auxiliary_gradients_are_isolated(self) -> None:
        torch.manual_seed(21)
        model = tiny_model()
        compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
        image = torch.randn(1, 3, 1024, 1024)
        outputs = compiled(image, primary_tiles=128, auxiliary_tiles=128,
                           auxiliary_chunk_size=32)
        loss, _ = RefinementFocusedLoss(1.0, 0.5, 4, 8)(
            outputs["auxiliary_logits"], (image[:, :1] > 0).float(),
            outputs["coarse_logits"].detach(), outputs["auxiliary_refined_mask"])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name, parameter in model.named_parameters():
            if not name.startswith(("refiner.", "detail_stem.")) and parameter.grad is not None:
                torch.testing.assert_close(parameter.grad, torch.zeros_like(parameter.grad),
                                           rtol=0, atol=0)
        self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                            for parameter in model.refiner.parameters()))

    def test_joint_primary_and_utility_gradients_remain_functional(self) -> None:
        torch.manual_seed(19)
        model = tiny_model(256)
        image = torch.randn(1, 3, 256, 256)
        target = (image[:, :1] > 0).float()
        settings = JointRefinementConfig(8, 8, 0.1, 3)
        outputs = model(image, **settings.forward_kwargs())
        final = FinalPredictionLoss(1.0, 0.5, 0.25)
        focused = RefinementFocusedLoss(1.0, 0.5, 4, 8)
        loss, metrics = train.compute_loss(outputs, target, 32, final, focused, 25,
                                           RoutingSupervisionConfig(), settings)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in metrics.values()))
        self.assertEqual(metrics["routing_utility_candidates"], 16)
        self.assertEqual(metrics["auxiliary_refinement_tiles"], 8)
        self.assertEqual(metrics["routing_utility_weight"], 0.8)
        self.assertAlmostEqual(metrics["routing_boundary_weight"], 0.2)
        loss.backward()
        for prefix in ("encoder.", "decoder.", "refiner.", "semantic_proj.", "detail_stem."):
            self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                                for name, parameter in model.named_parameters()
                                if name.startswith(prefix)), prefix)
        model.zero_grad(set_to_none=True)
        outputs = model(image, **settings.forward_kwargs())
        with torch.no_grad():
            primary = outputs["selected_tile_indices"]
            primary_mask = torch.zeros_like(target)
            for tile in primary[0].tolist():
                row, col = divmod(tile, 8)
                primary_mask[:, :, row * 32:(row + 1) * 32, col * 32:(col + 1) * 32] = 1
            outputs["logits"] = (2 * primary_mask - 1).detach()
            outputs["exploration_logits"] = torch.zeros_like(outputs["exploration_logits"])
            outputs["exploration_logits"][:, ::2] = 4
            outputs["exploration_logits"][:, 1::2] = -4
            outputs["coarse_logits"] = outputs["coarse_logits"] * 0 - 1
        routing_loss, _ = candidate_supervision(outputs, torch.ones_like(target), 32, True)
        routing_loss.backward()
        self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                            for name, parameter in model.named_parameters()
                            if name.startswith("decoder.")))
        self.assertTrue(all(parameter.grad is None for parameter in model.refiner.parameters()))


if __name__ == "__main__":
    unittest.main()
