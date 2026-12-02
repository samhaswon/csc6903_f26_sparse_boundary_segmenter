"""Delayed cosine boundaries, resume, and validation aggregation regressions."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from lr_schedule import DelayedCosine, create_scheduler, lr_metrics
from losses import FinalPredictionLoss, RefinementFocusedLoss
import train


class DelayedCosineTests(unittest.TestCase):
    def optimizer(self) -> torch.optim.AdamW:
        return torch.optim.AdamW([
            {"params": [nn.Parameter(torch.ones(1))], "lr": 2e-4, "name": "decoder"},
            {"params": [nn.Parameter(torch.ones(1))], "lr": 1e-5, "name": "encoder"},
        ])

    def test_boundaries_unfreezing_and_resume(self) -> None:
        optimizer = self.optimizer()
        scheduler, settings = create_scheduler(optimizer, DelayedCosine(100, 20, 0.1))
        for epoch in range(100):
            metrics = lr_metrics(optimizer, settings, epoch)
            self.assertAlmostEqual(metrics["decoder"] / metrics["encoder"], 20)
            self.assertAlmostEqual(metrics["decoder"], 2e-4 * settings(epoch))
            if epoch <= 20:
                self.assertEqual(metrics["decoder"], 2e-4)
            if epoch == 21:
                self.assertLess(metrics["multiplier"], 1)
            if epoch == 99:
                self.assertAlmostEqual(metrics["decoder"], 2e-5)
                self.assertAlmostEqual(metrics["encoder"], 1e-6)
            for parameter in optimizer.param_groups[1]["params"]:
                parameter.requires_grad_(bool(train.encoder_stages_for_epoch(epoch)))
            optimizer.step()
            scheduler.step()
            if epoch in (4, 19, 20, 53, 98):
                checkpoint = deepcopy({"optimizer": optimizer.state_dict(),
                                       "scheduler": scheduler.state_dict(),
                                       "lr_schedule": vars(settings)})
                resumed = self.optimizer()
                resumed.load_state_dict(checkpoint["optimizer"])
                restored, effective = create_scheduler(
                    resumed, DelayedCosine(200, None, 1), epoch + 1, checkpoint)
                self.assertEqual(restored.state_dict(), scheduler.state_dict())
                self.assertEqual(lr_metrics(resumed, effective, epoch + 1),
                                 lr_metrics(optimizer, settings, epoch + 1))

    def test_constant_and_legacy_resume(self) -> None:
        optimizer = self.optimizer()
        scheduler, settings = create_scheduler(optimizer, DelayedCosine(100, None, 0.1))
        for _ in range(100):
            optimizer.step()
            scheduler.step()
            self.assertEqual([g["lr"] for g in optimizer.param_groups], [2e-4, 1e-5])
        legacy = self.optimizer()
        scheduler, settings = create_scheduler(legacy, DelayedCosine(100, 20, 0.1), 54, {})
        self.assertEqual(scheduler.last_epoch, 54)
        self.assertAlmostEqual(legacy.param_groups[0]["lr"], 2e-4 * settings(54))

    def test_training_validation_smoke_and_aggregation(self) -> None:
        torch.manual_seed(8)
        mask = torch.randint(0, 2, (1, 1, 16, 16)).float()
        logits = nn.Parameter(torch.randn_like(mask))
        outputs = {"logits": logits, "coarse_logits": torch.randn(1, 1, 4, 4),
                   "side_logits": [torch.randn(1, 1, n, n) for n in (2, 4, 8, 16)],
                   "semantic_gates": [torch.ones(1, 1, n, n) for n in (4, 8, 16)],
                   "router_logits": torch.randn(1, 1, 4, 4),
                   "refined_mask": torch.ones_like(mask, dtype=torch.bool),
                   "semantic_selected_tiles": torch.tensor(4.),
                   "final_selected_tiles": torch.tensor(4.)}
        final = FinalPredictionLoss(1, 0.5, 0.25)
        refinement = RefinementFocusedLoss(1, 0.5, 4, 8)
        loss, metrics = train.compute_loss(outputs, mask, 4, final, refinement)
        global_loss, _ = final(logits, mask)
        local_loss, _ = refinement(logits, mask, outputs["coarse_logits"],
                                   outputs["refined_mask"])
        # Diagnostic floats leave the original prediction gradients intact.
        expected_grad = torch.autograd.grad(global_loss + 0.5 * local_loss, logits)[0]
        loss.backward()
        torch.testing.assert_close(logits.grad, expected_grad)
        original = logits.detach().clone()

        class FakeModel(nn.Module):
            config = SimpleNamespace(output_tile_size=4)

            def forward(self, image: torch.Tensor) -> dict:
                return outputs

        model = FakeModel()
        with patch.object(train, "USE_AMP", False):
            evaluation = train.validate(model, [(mask, mask)], torch.device("cpu"),
                                        final, refinement)
        torch.testing.assert_close(logits.detach(), original)
        torch.testing.assert_close(logits.grad, expected_grad)
        for name in ("final_bce", "final_iou", "final_ssim", "localized_bce",
                     "localized_ssim", "refinement_loss", "final_global_loss"):
            self.assertEqual(evaluation[name], metrics[name])
        reconstructed = (evaluation["final_global_loss"]
                         + evaluation["refinement_contribution"]
                         + sum(evaluation[f"side_{i}_contribution"] for i in range(4))
                         + evaluation["router_contribution"]
                         + evaluation["auxiliary_refinement_contribution"])
        self.assertAlmostEqual(reconstructed, evaluation["loss"], places=5)
        torch.optim.SGD([logits], lr=0.01).step()
        self.assertFalse(torch.equal(logits.detach(), original))
