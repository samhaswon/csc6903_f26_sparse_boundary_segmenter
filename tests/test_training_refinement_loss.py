import unittest

import torch

from losses import FinalPredictionLoss, RefinementFocusedLoss
from train import compute_loss, is_validation_diagnostic


class TrainingRefinementLossTest(unittest.TestCase):
    def test_validation_retains_semantic_routing_diagnostics(self) -> None:
        for name in (
            "semantic_selected_tiles",
            "final_selected_tiles",
        ):
            self.assertTrue(is_validation_diagnostic(name), name)

    def test_combined_loss_is_finite_and_backpropagates_only_through_predictions(self) -> None:
        target = torch.randint(0, 2, (2, 1, 16, 16), dtype=torch.float32)
        final_logits = torch.randn_like(target, requires_grad=True)
        coarse_logits = torch.randn(2, 1, 4, 4, requires_grad=True)
        side_logits = [
            torch.randn(2, 1, size, size, requires_grad=True)
            for size in (2, 4, 8, 16)
        ]
        router_logits = torch.randn(2, 1, 4, 4, requires_grad=True)
        semantic_gates = [torch.sigmoid(torch.randn(2, 1, size, size)) for size in (4, 8, 16)]
        outputs: dict[str, torch.Tensor | list[torch.Tensor]] = {
            "logits": final_logits,
            "coarse_logits": coarse_logits,
            "side_logits": side_logits,
            "semantic_gates": semantic_gates,
            "router_logits": router_logits,
            "refined_mask": torch.zeros_like(target, dtype=torch.bool),
            "semantic_selected_tiles": torch.tensor(4.0),
            "final_selected_tiles": torch.tensor(4.0),
        }
        global_loss = FinalPredictionLoss(1.0, 0.5, 0.25)
        focused_loss = RefinementFocusedLoss(1.0, 0.5, 4, 8)

        loss, metrics = compute_loss(outputs, target, 4, global_loss, focused_loss)

        self.assertTrue(torch.isfinite(loss))
        for name in (
            "final_bce",
            "final_iou",
            "final_ssim",
            "localized_bce",
            "localized_ssim",
            "refinement_loss",
            "final_global_loss",
            "final_loss",
            "refinement_region_fraction",
            "semantic_selected_tiles",
            "final_selected_tiles",
            "gate64_mean",
            "gate128_mean",
            "gate256_mean",
            "gate64_lt_0.75",
            "gate128_lt_0.50",
            "gate256_lt_0.25",
        ):
            self.assertTrue(torch.isfinite(torch.tensor(metrics[name])), name)
        loss.backward()
        self.assertIsNotNone(final_logits.grad)
        self.assertTrue(torch.isfinite(final_logits.grad).all())
        self.assertIsNone(coarse_logits.grad)


if __name__ == "__main__":
    unittest.main()
