"""Check image partition isolation and magnitude-aware acceptance accounting."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analysis.learn_acceptance_study import load_partition, rejection_statistics


class AcceptanceIsolationTests(unittest.TestCase):
    """Prevent accidental tile leakage into predictor fitting or threshold selection."""

    def test_partition_loader_reads_only_requested_training_images(self) -> None:
        """Fit, tune, and confirmation arrays have disjoint source images."""
        with tempfile.TemporaryDirectory() as directory:
            root: Path = Path(directory)
            (root / "cache/train").mkdir(parents=True)
            rows: list = []
            for index, name in enumerate(("fit", "tune", "confirm")):
                rows.append({"image": f"/{name}.png", "partition": name})
                np.savez(root / "cache/train" / f"{index:04d}.npz", image=np.array(name),
                         features=np.full((192, 3), index, dtype=np.float32),
                         utility=np.full(192, index, dtype=np.int32))
            (root / "plan.json").write_text(json.dumps({"train": rows, "vd": []}))
            for index, name in enumerate(("fit", "tune", "confirm")):
                features, utility, indices = load_partition(root, name)
                self.assertEqual(indices, [index])
                np.testing.assert_array_equal(features, np.full((192, 3), index))
                np.testing.assert_array_equal(utility, np.full((1, 192), index))
            with self.assertRaises(AssertionError):
                load_partition(root, "vd")

    def test_rejection_cost_accounts_for_beneficial_magnitude(self) -> None:
        """Detecting a harmful tile can still lose utility by rejecting a valuable correction."""
        utility: np.ndarray = np.array([[10, -4, -1, 0]])
        rejected: np.ndarray = np.array([[True, True, False, True]])
        result: dict = rejection_statistics(utility, rejected)
        self.assertEqual(result["net_saved_per_image"], -6)
        self.assertEqual(result["beneficial_false_rejection"], 1)
        self.assertEqual(result["harmful_recall"], 0.5)
        self.assertEqual(result["harmful_damage_captured"], 0.8)


if __name__ == "__main__":
    unittest.main()
