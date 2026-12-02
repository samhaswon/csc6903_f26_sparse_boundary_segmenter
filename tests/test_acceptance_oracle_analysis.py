"""Validate tile geometry and exact IoU subset optimization on small exhaustive cases."""

from __future__ import annotations

import itertools
import unittest

import numpy as np

from analysis.correction_acceptance_oracle import iou_acceptance, tile_view, untile


class AcceptanceAnalysisTests(unittest.TestCase):
    """Check the analysis helpers without model inference or checkpoint changes."""

    def test_tile_geometry(self) -> None:
        """Preserve pixel placement and row-major tile order."""
        image: np.ndarray = np.arange(1024 * 1024).reshape(1024, 1024)
        tiles: np.ndarray = tile_view(image)
        np.testing.assert_array_equal(tiles[33].reshape(32, 32), image[32:64, 32:64])
        np.testing.assert_array_equal(untile(tiles), image)

    def test_iou_subset_matches_exhaustive_search(self) -> None:
        """Find the true ratio maximum across all subsets, including interacting decisions."""
        generator: np.random.Generator = np.random.default_rng(184)
        subsets: np.ndarray = np.array(list(itertools.product((False, True), repeat=8)))
        for _ in range(100):
            truth: np.ndarray = generator.random((8, 16)) < 0.3
            base: np.ndarray = generator.random((8, 16)) < 0.4
            refined: np.ndarray = generator.random((8, 16)) < 0.5
            intersection: int = int((truth & base).sum())
            union: int = int((truth | base).sum())
            delta_i: np.ndarray = ((truth & refined).sum(axis=1)
                                  - (truth & base).sum(axis=1))
            delta_u: np.ndarray = ((truth | refined).sum(axis=1)
                                  - (truth | base).sum(axis=1))
            accepted: np.ndarray = iou_acceptance(intersection, union, delta_i, delta_u)
            actual: float = ((intersection + delta_i[accepted].sum())
                             / (union + delta_u[accepted].sum()))
            expected: float = float(np.max((intersection + subsets @ delta_i)
                                          / (union + subsets @ delta_u)))
            self.assertAlmostEqual(actual, expected, places=14)

    def test_iou_objective_can_accept_binary_harm(self) -> None:
        """IoU and binary error accept different subsets even with exact ground truth."""
        delta_i: np.ndarray = np.array([2, -1])
        delta_u: np.ndarray = np.array([3, -5])
        accepted: np.ndarray = iou_acceptance(20, 100, delta_i, delta_u)
        np.testing.assert_array_equal(accepted, [True, True])
        self.assertEqual(int((delta_i - delta_u)[0]), -1)


if __name__ == "__main__":
    unittest.main()
