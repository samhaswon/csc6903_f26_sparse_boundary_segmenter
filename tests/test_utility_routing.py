"""Utility schedule, target detachment, exploration isolation, and joint gradients."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from losses import FinalPredictionLoss, RefinementFocusedLoss, make_route_target
from model import ModelConfig, SparseBoundarySegmenter
from routing_supervision import (
    RoutingSupervisionConfig,
    candidate_supervision,
    correction_utility,
    finalize_routing_metrics,
    restore_routing_config,
    sample_exploration_tiles,
    utility_ranking_loss,
    within_image_spearman,
)
import train
from evaluate import load_checkpoint_model


class TinyEncoder(nn.Module):
    """Small deterministic pyramid for native-grid training-path tests."""

    def __init__(self, config: ModelConfig, **kwargs: object) -> None:
        super().__init__()
        self.projections = nn.ModuleList(nn.Conv2d(3, dim, 1) for dim in config.encoder_dims)

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        return [projection(F.avg_pool2d(image, stride, stride))
                for projection, stride in zip(self.projections, (4, 8, 16, 32), strict=True)]


def predictions() -> tuple[dict, torch.Tensor]:
    """Construct known beneficial, harmful, neutral, and exploratory corrections."""
    mask = torch.zeros(1, 1, 16, 16)
    mask[:, :, :4, :4] = 1
    mask[:, :, :4, 12:16] = 1
    final = torch.full_like(mask, -2)
    final[:, :, :4, :8] = 2
    outputs = {
        "logits": final.requires_grad_(),
        "coarse_logits": torch.full((1, 1, 4, 4), -2.0, requires_grad=True),
        "router_logits": torch.zeros(1, 1, 4, 4, requires_grad=True),
        "selected_tile_indices": torch.tensor([[0, 1, 2]]),
        "exploration_tile_indices": torch.tensor([[3]]),
        "exploration_logits": torch.full((1, 1, 4, 4), 2.0, requires_grad=True),
        "exploration_strata": torch.tensor([[0]]),
        "side_logits": [torch.zeros(1, 1, size, size, requires_grad=True)
                        for size in (2, 4, 8, 16)],
        "refined_mask": torch.zeros_like(mask, dtype=torch.bool),
        "semantic_selected_tiles": torch.tensor(3.0),
        "final_selected_tiles": torch.tensor(3.0),
        "semantic_gates": [torch.ones(1, 1, size, size) for size in (4, 8, 16)],
    }
    outputs["refined_mask"][:, :, :4, :12] = True
    return outputs, mask


class UtilityRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(4)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_schedule_and_resume_use_absolute_epoch_and_saved_settings(self) -> None:
        settings = RoutingSupervisionConfig()
        for epoch in range(11):
            self.assertEqual(settings.alpha(epoch), 0)
            self.assertEqual(settings.exploration_for_epoch(epoch), 0)
        self.assertEqual(settings.alpha(15), 0.4)
        for epoch in (20, 50, 100):
            self.assertEqual(settings.alpha(epoch), 0.8)
            self.assertEqual(settings.exploration_for_epoch(epoch), 32)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            for epoch in (0, 10, 15, 20, 50):
                torch.save({"epoch": epoch - 1, "routing_supervision": asdict(settings)}, path)
                checkpoint = torch.load(path, weights_only=True)
                restored = restore_routing_config(
                    checkpoint, RoutingSupervisionConfig(40, 60, 8, 0.6))
                self.assertEqual(restored.alpha(checkpoint["epoch"] + 1), settings.alpha(epoch))
        self.assertEqual(restored.exploration_tiles, 32)
        self.assertEqual(restore_routing_config({"epoch": 95}, settings).alpha(96), 0.8)
        legacy = {"routing_supervision": {"start_epoch": 12, "full_epoch": 24,
                                           "exploration_tiles": 16}}
        restored = restore_routing_config(legacy, RoutingSupervisionConfig(final_weight=0.6))
        self.assertEqual(restored, RoutingSupervisionConfig(12, 24, 16, 0.6))
        explicit = {"routing_supervision": asdict(RoutingSupervisionConfig(final_weight=1.0))}
        self.assertEqual(restore_routing_config(explicit, settings).alpha(50), 1.0)
        with patch.object(train, "UTILITY_FINAL_WEIGHT", 0.6):
            self.assertEqual(train.routing_config(legacy).final_weight, 0.6)
            self.assertEqual(train.routing_config(explicit).final_weight, 1.0)
        for args in ((10, 10, 32), (-1, 20, 32), (10, 20, -1)):
            with self.assertRaises(ValueError):
                RoutingSupervisionConfig(*args)
        for weight in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                RoutingSupervisionConfig(final_weight=weight)

    def test_binary_utility_has_correct_sign_area_and_no_gradient(self) -> None:
        base = torch.full((1, 3, 4), -2.0, requires_grad=True)
        corrected = torch.tensor([[[2.0] * 4, [2.0] * 4, [-2.0] * 4]], requires_grad=True)
        target = torch.tensor([[[1.0] * 4, [0.0] * 4, [0.0] * 4]], requires_grad=True)
        utility, fixed, broken = correction_utility(base, corrected, target)
        torch.testing.assert_close(utility, torch.tensor([[1.0, -1.0, 0.0]]))
        torch.testing.assert_close(fixed, torch.tensor([[4.0, 0.0, 0.0]]))
        torch.testing.assert_close(broken, torch.tensor([[0.0, 4.0, 0.0]]))
        self.assertFalse(utility.requires_grad)
        self.assertFalse(fixed.requires_grad or broken.requires_grad)

    def test_ranking_gradients_use_combined_score_and_detached_labels(self) -> None:
        outputs, mask = predictions()
        coarse = outputs["coarse_logits"].detach().clone()
        coarse[:, :, 0, 1] = -4
        outputs["coarse_logits"] = coarse.requires_grad_()
        loss, metrics = candidate_supervision(outputs, mask, 4, enabled=True)
        expected_scores = torch.tensor([[-2.0, -4.0, -2.0, -2.0]])
        expected_utility = torch.tensor([[1.0, -1.0, 0.0, 1.0]])
        torch.testing.assert_close(loss, utility_ranking_loss(expected_scores, expected_utility))
        loss.backward()
        gradient = outputs["router_logits"].grad.flatten()
        self.assertLess(float(gradient[0]), 0)
        self.assertGreater(float(gradient[1]), 0)
        self.assertIsNone(outputs["coarse_logits"].grad)
        self.assertIsNone(outputs["logits"].grad)
        self.assertIsNone(outputs["exploration_logits"].grad)
        self.assertEqual(metrics["routing_selected_pixels_fixed"], 16)
        self.assertEqual(metrics["routing_selected_pixels_broken"], 16)
        self.assertAlmostEqual(metrics["routing_selected_beneficial_fraction"], 1 / 3)
        self.assertEqual(metrics["routing_sampled_positive_utility_capture"], 0.5)

    def test_ranking_is_magnitude_aware_and_neutral_pairs_do_not_dominate(self) -> None:
        scores = torch.zeros(1, 3, requires_grad=True)
        utility = torch.tensor([[1.0, 0.1, -0.1]])
        utility_ranking_loss(scores, utility).backward()
        self.assertGreater(abs(float(scores.grad[0, 0])), abs(float(scores.grad[0, 1])))
        original = utility_ranking_loss(torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]]))
        duplicated = utility_ranking_loss(
            torch.tensor([[1.0] + [0.0] * 100]), torch.tensor([[1.0] + [0.0] * 100]))
        torch.testing.assert_close(original, duplicated)
        neutral = torch.randn(2, 50, requires_grad=True)
        zero = utility_ranking_loss(neutral, torch.zeros_like(neutral))
        self.assertEqual(float(zero.detach()), 0)
        zero.backward()
        torch.testing.assert_close(neutral.grad, torch.zeros_like(neutral))
        good = utility_ranking_loss(torch.tensor([[2.0, -2.0]]), torch.tensor([[1.0, -1.0]]))
        bad = utility_ranking_loss(torch.tensor([[-2.0, 2.0]]), torch.tensor([[1.0, -1.0]]))
        self.assertLess(float(good), float(bad))

    def test_stratified_exploration_is_unique_unselected_and_rank_balanced(self) -> None:
        scores = torch.arange(1024, 0, -1).float().repeat(2, 1)
        selected = scores.topk(192, dim=1).indices
        random_state = torch.random.get_rng_state()
        empty, _ = sample_exploration_tiles(scores, selected, 0)
        self.assertEqual(empty.shape, (2, 0))
        self.assertTrue(torch.equal(random_state, torch.random.get_rng_state()))
        explored, strata = sample_exploration_tiles(scores, selected, 32)
        for index in range(2):
            self.assertEqual(len(set(explored[index].tolist())), 32)
            self.assertFalse(set(explored[index].tolist()) & set(selected[index].tolist()))
            for stratum in range(4):
                tiles = explored[index][strata[index] == stratum]
                self.assertEqual(len(tiles), 8)
                self.assertTrue(((tiles >= 192 + stratum * 208)
                                 & (tiles < 192 + (stratum + 1) * 208)).all())
        explored, _ = sample_exploration_tiles(torch.arange(6.0)[None], torch.tensor([[5]]), 5)
        self.assertEqual(len(set(explored.flatten().tolist())), 5)
        with self.assertRaises(ValueError):
            sample_exploration_tiles(scores, selected, 833)

    def test_mixture_is_exact_and_epoch_log_schema_is_stable(self) -> None:
        outputs, mask = predictions()
        global_loss = FinalPredictionLoss(1, 0.5, 0.25, ssim_window_size=3)
        focused_loss = RefinementFocusedLoss(1, 0.5, 1, 1, ssim_window_size=3)
        losses: list[torch.Tensor] = []
        records: list[dict] = []
        for epoch in (0, 10, 15, 20, 50):
            loss, metrics = train.compute_loss(outputs, mask, 4, global_loss, focused_loss,
                                               epoch, RoutingSupervisionConfig())
            losses.append(loss)
            records.append(metrics)
        boundary = F.binary_cross_entropy_with_logits(outputs["router_logits"],
            make_route_target(mask, 4).float(), pos_weight=torch.tensor(4.0))
        self.assertEqual(records[0]["router"], float(boundary.detach()))
        torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
        torch.testing.assert_close(losses[2], (losses[0] + losses[3]) / 2)
        torch.testing.assert_close(losses[3], losses[4], rtol=0, atol=0)
        for record, utility_weight in zip(records, (0, 0, 0.4, 0.8, 0.8), strict=True):
            self.assertAlmostEqual(record["routing_boundary_weight"], 1 - utility_weight)
            self.assertEqual(record["routing_utility_weight"], utility_weight)
            self.assertAlmostEqual(record["router"],
                                   record["routing_boundary_weighted_loss"]
                                   + record["routing_utility_weighted_loss"], places=6)
            self.assertAlmostEqual(record["routing_boundary_contribution"],
                                   train.ROUTER_LOSS_WEIGHT * (1 - utility_weight)
                                   * record["routing_boundary_loss"])
            self.assertAlmostEqual(record["routing_utility_contribution"],
                                   train.ROUTER_LOSS_WEIGHT * utility_weight
                                   * record["routing_utility_loss"])
        utility, _ = candidate_supervision(outputs, mask, 4, True)
        router = outputs["router_logits"]
        boundary_gradient = torch.autograd.grad(boundary, router, retain_graph=True)[0]
        utility_gradient = torch.autograd.grad(utility, router, retain_graph=True)[0]
        combined_gradient = torch.autograd.grad(losses[-1], router)[0]
        for gradient in (boundary_gradient, utility_gradient, combined_gradient):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)
        torch.testing.assert_close(combined_gradient, train.ROUTER_LOSS_WEIGHT
                                   * (0.2 * boundary_gradient + 0.8 * utility_gradient))
        self.assertEqual(records[0]["routing_utility_loss"], records[3]["routing_utility_loss"])
        self.assertTrue(all(set(record) == set(records[0]) for record in records))
        with TemporaryDirectory() as directory, patch.object(train, "LOG_DIR", directory):
            optimizer = torch.optim.AdamW([nn.Parameter(torch.zeros(1))])
            settings = RoutingSupervisionConfig(12, 24, 16, 0.65)
            logger = train.create_run_logger(ModelConfig(), optimizer, 15,
                                            routing_settings=settings)
            snapshot = json.loads((logger.run_dir / "hyperparameters.json").read_text())
            self.assertEqual(snapshot["routing_supervision"], asdict(settings))
            self.assertEqual(snapshot["training"]["UTILITY_START_EPOCH"], 12)
            self.assertEqual(snapshot["training"]["UTILITY_FINAL_WEIGHT"], 0.65)
            for epoch, metrics in zip((0, 10, 15, 20, 50), records, strict=True):
                logger.log_epoch(epoch, 1, metrics, {"iou": 0.5}, {"decoder": 2e-4})

    def test_spearman_ties_and_undefined_images(self) -> None:
        score = torch.tensor([[0.0, 1, 1, 3], [1.0, 1, 1, 1]])
        value = torch.tensor([[0.0, 2, 2, 3], [0.0, 1, 2, 3]])
        total, count = within_image_spearman(score, value)
        self.assertAlmostEqual(total, 1)
        self.assertEqual(count, 1)
        metrics = {"routing_sampled_spearman_sum": 0.6,
                   "routing_sampled_spearman_images": 0.75}
        finalize_routing_metrics(metrics)
        self.assertAlmostEqual(metrics["routing_sampled_spearman"], 0.8)

    def test_compiled_forward_keeps_exploration_outside_predictions(self) -> None:
        config = ModelConfig(image_size=128, encoder_dims=(8, 8, 8, 8), decoder_dim=8,
                             detail_dim=2, semantic_refine_dim=2, context_refine_dim=2,
                             refine_dim=4, refine_blocks=2, pretrained_encoder=False)
        with patch("model.SwinV2TinyEncoder", TinyEncoder):
            model = SparseBoundarySegmenter(config)
        image = torch.randn(1, 3, 128, 128)
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        with torch.no_grad():
            reference = model(image)
            warmup = compiled(image)
            utility = compiled(image, exploration_tiles=4)
        torch.testing.assert_close(warmup["logits"], reference["logits"], rtol=0, atol=0)
        torch.testing.assert_close(utility["logits"], reference["logits"], rtol=0, atol=0)
        self.assertFalse(utility["exploration_logits"].requires_grad)
        torch.compiler.reset()

    def test_evaluation_loader_ignores_new_training_metadata(self) -> None:
        config = ModelConfig(image_size=128, encoder_dims=(8, 8, 8, 8), decoder_dim=8,
                             detail_dim=2, semantic_refine_dim=2, context_refine_dim=2,
                             refine_dim=4, refine_blocks=2, pretrained_encoder=False)
        with patch("model.SwinV2TinyEncoder", TinyEncoder):
            original = SparseBoundarySegmenter(config)
            checkpoint = {"config": config, "model": original.state_dict(), "epoch": 14,
                          "routing_supervision": asdict(RoutingSupervisionConfig())}
            with patch("evaluate.torch.load", return_value=checkpoint):
                loaded = load_checkpoint_model(Path("unused.pt")).eval()
        self.assertEqual(set(loaded.state_dict()), set(original.state_dict()))
        with torch.no_grad():
            outputs = loaded(torch.randn(1, 3, 128, 128))
        self.assertNotIn("exploration_logits", outputs)
        self.assertEqual(outputs["selected_tile_indices"].shape[1], 3)

    def test_bfloat16_utility_backward_is_finite(self) -> None:
        config = ModelConfig(image_size=128, encoder_dims=(8, 8, 8, 8), decoder_dim=8,
                             detail_dim=2, semantic_refine_dim=2, context_refine_dim=2,
                             refine_dim=4, refine_blocks=2, pretrained_encoder=False)
        with patch("model.SwinV2TinyEncoder", TinyEncoder):
            model = SparseBoundarySegmenter(config)
        image = torch.randn(1, 3, 128, 128)
        target = (torch.rand(1, 1, 128, 128) > 0.5).float()
        global_loss = FinalPredictionLoss(1, 0.5, 0.25, ssim_window_size=3)
        focused_loss = RefinementFocusedLoss(1, 0.5, 1, 1, ssim_window_size=3)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outputs = model(image, exploration_tiles=4)
            loss, _ = train.compute_loss(outputs, target, 32, global_loss, focused_loss, 20)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters() if parameter.grad is not None))

    def test_native_grid_exploration_is_isolated_and_joint_backward_is_finite(self) -> None:
        config = ModelConfig(image_size=1024, encoder_dims=(8, 8, 8, 8), decoder_dim=8,
                             detail_dim=2, semantic_refine_dim=2, context_refine_dim=2,
                             refine_dim=4, refine_blocks=1, pretrained_encoder=False)
        with patch("model.SwinV2TinyEncoder", TinyEncoder):
            model = SparseBoundarySegmenter(config)
        keys = set(model.state_dict())
        image = torch.randn(1, 3, 1024, 1024)
        target = (torch.rand(1, 1, 1024, 1024) > 0.5).float()
        with torch.no_grad():
            reference = model(image)
        calls: list[tuple[int, bool]] = []

        def record(module: nn.Module, args: tuple, output: torch.Tensor) -> torch.Tensor:
            calls.append((args[0].shape[0], torch.is_grad_enabled()))
            return torch.full_like(output, 1e4) if args[0].shape[0] == 32 else output

        with model.refiner.register_forward_hook(record):
            outputs = model(image, exploration_tiles=32)
        self.assertEqual(calls, [(192, True), (32, False)])
        torch.testing.assert_close(outputs["logits"], reference["logits"], rtol=0, atol=0)
        selected = outputs["selected_tile_indices"]
        explored = outputs["exploration_tile_indices"]
        self.assertEqual(len(set(selected.flatten().tolist())), 192)
        self.assertEqual(len(set(explored.flatten().tolist())), 32)
        self.assertFalse(set(selected.flatten().tolist()) & set(explored.flatten().tolist()))
        self.assertEqual(int(outputs["refined_mask"].sum()), 192 * 32 * 32)
        self.assertFalse(outputs["exploration_logits"].requires_grad)
        self.assertEqual(set(model.state_dict()), keys)
        global_loss = FinalPredictionLoss(1, 0.5, 0.25, ssim_window_size=3)
        focused_loss = RefinementFocusedLoss(1, 0.5, 1, 1, ssim_window_size=3)
        loss, metrics = train.compute_loss(outputs, target, 32, global_loss, focused_loss,
                                           50, RoutingSupervisionConfig())
        self.assertAlmostEqual(metrics["routing_boundary_weight"], 0.2)
        self.assertGreater(metrics["routing_boundary_contribution"], 0)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in metrics.values()))
        loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for module in (model.encoder, model.decoder, model.decoder.router, model.refiner):
            self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                                for parameter in module.parameters()))
        self.assertGreater(float(model.decoder.head32.weight.grad.abs().sum()), 0)
        self.assertTrue(all(head.weight.grad.abs().sum() > 0 for head in model.decoder.delta_heads))
        model.eval()
        with torch.no_grad():
            evaluated = model(image)
        self.assertNotIn("exploration_logits", evaluated)
        self.assertEqual(evaluated["selected_tile_indices"].shape[1], 192)


if __name__ == "__main__":
    unittest.main()
