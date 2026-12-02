"""Check target-free post-refinement feature geometry before dataset extraction."""

from __future__ import annotations

import unittest

import torch

from analysis.acceptance_features import post_refinement_features


class AcceptanceFeatureTests(unittest.TestCase):
    """Validate tile-wise feature alignment and zero-correction behavior."""

    def test_selection_permutation_preserves_features(self) -> None:
        """Features track tile identity rather than the order returned by top-k."""
        torch.set_num_threads(2)
        generator: torch.Generator = torch.Generator().manual_seed(29)
        base: torch.Tensor = torch.randn(1, 1, 1024, 1024, generator=generator)
        final: torch.Tensor = base + 0.1 * torch.randn(base.shape, generator=generator)
        router: torch.Tensor = torch.randn(1, 1, 32, 32, generator=generator)
        uncertainty: torch.Tensor = -router.abs()
        selected: torch.Tensor = torch.randperm(1024, generator=generator)[:192]
        semantic: torch.Tensor = torch.randn(1024, 48, generator=generator)
        context: torch.Tensor = torch.randn(1024, 32, generator=generator)
        features, names = post_refinement_features(
            base, final, router, uncertainty, selected, semantic, context)
        order: torch.Tensor = torch.randperm(192, generator=generator)
        reordered, reordered_names = post_refinement_features(
            base, final, router, uncertainty, selected[order], semantic, context)
        self.assertEqual(names, reordered_names)
        self.assertEqual(len(set(names)), len(names))
        torch.testing.assert_close(reordered, features[order], rtol=0, atol=0)
        torch.testing.assert_close(features[:, names.index("semantic_00")], semantic[selected, 0])

    def test_zero_correction_has_no_flips(self) -> None:
        """Unchanged logits cannot produce a correction or a binary-flip feature."""
        base: torch.Tensor = torch.ones(1, 1, 1024, 1024)
        selected: torch.Tensor = torch.arange(192)
        router: torch.Tensor = torch.zeros(1, 1, 32, 32)
        features, names = post_refinement_features(
            base, base, router, router, selected, torch.zeros(1024, 48),
            torch.zeros(1024, 32))
        for name in ("correction_abs_mean", "binary_flip_fraction", "foreground_added",
                     "foreground_removed", "confidence_change"):
            self.assertEqual(int(torch.count_nonzero(features[:, names.index(name)])), 0)


if __name__ == "__main__":
    unittest.main()
