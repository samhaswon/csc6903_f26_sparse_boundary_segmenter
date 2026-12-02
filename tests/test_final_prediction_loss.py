import unittest

import torch

from losses import FinalPredictionLoss, RefinementFocusedLoss


class FinalPredictionLossTest(unittest.TestCase):
    def setUp(self) -> None:
        self.loss_fn = FinalPredictionLoss(1.0, 0.5, 0.25)

    def test_terms_are_finite_and_propagate_gradients_for_mask_extremes(self) -> None:
        targets = (
            torch.zeros(2, 1, 17, 19),
            torch.ones(2, 1, 17, 19),
            torch.randint(0, 2, (2, 1, 17, 19), dtype=torch.float32),
        )
        for target in targets:
            logits = torch.randn_like(target, requires_grad=True)
            final_loss, components = self.loss_fn(logits, target)
            self.assertTrue(torch.isfinite(final_loss))
            for name in ("final_bce", "final_iou", "final_ssim", "final_loss"):
                self.assertTrue(torch.isfinite(components[name]), name)

            for name in ("final_bce", "final_iou", "final_ssim"):
                logits.grad = None
                components[name].backward(retain_graph=True)
                self.assertIsNotNone(logits.grad, name)
                self.assertTrue(torch.isfinite(logits.grad).all(), name)
                self.assertGreater(logits.grad.abs().sum().item(), 0.0, name)

    def test_refinement_terms_are_finite_differentiable_and_detached_from_coarse(self) -> None:
        geometric_target = torch.zeros(2, 1, 17, 19)
        geometric_target[:, :, 4:13, 5:14] = 1.0
        targets = (
            torch.zeros(2, 1, 17, 19),
            torch.ones(2, 1, 17, 19),
            geometric_target,
            torch.randint(0, 2, (2, 1, 17, 19), dtype=torch.float32),
        )
        loss_fn = RefinementFocusedLoss(
            bce_weight=1.0,
            ssim_weight=0.5,
            boundary_radius=4,
            region_dilation=8,
        )
        for target in targets:
            logits = torch.randn_like(target, requires_grad=True)
            coarse_logits = torch.randn(2, 1, 9, 10, requires_grad=True)
            refined_mask = torch.zeros_like(target, dtype=torch.bool)
            loss, components = loss_fn(logits, target, coarse_logits, refined_mask)
            self.assertTrue(torch.isfinite(loss))
            for name in ("localized_bce", "localized_ssim", "refinement_loss"):
                self.assertTrue(torch.isfinite(components[name]), name)
                logits.grad = None
                coarse_logits.grad = None
                components[name].backward(retain_graph=True)
                self.assertIsNotNone(logits.grad, name)
                self.assertTrue(torch.isfinite(logits.grad).all(), name)
                self.assertIsNone(coarse_logits.grad, name)

    def test_empty_refinement_region_is_finite_and_safe(self) -> None:
        target = torch.zeros(2, 1, 17, 19)
        logits = torch.randn_like(target, requires_grad=True)
        coarse_logits = torch.full((2, 1, 9, 10), -100.0, requires_grad=True)
        refined_mask = torch.zeros_like(target, dtype=torch.bool)
        loss_fn = RefinementFocusedLoss(1.0, 0.5, boundary_radius=4, region_dilation=8)
        loss, components = loss_fn(logits, target, coarse_logits, refined_mask)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(components["refinement_region_fraction"].item(), 0.0)
        self.assertEqual(components["ssim_region_fraction"].item(), 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertIsNone(coarse_logits.grad)


if __name__ == "__main__":
    unittest.main()
