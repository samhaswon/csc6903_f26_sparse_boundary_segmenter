"""Check inference interventions against explicit projected-residual computations."""
import unittest

import torch
import torch.nn.functional as F

from analysis.p256_attention_ablation import residual_scale
from model import P256GlobalContext


class InterventionTests(unittest.TestCase):
    def test_residuals_and_context_order(self) -> None:
        """Verify exact identity and preserve trained normalization/projection order."""
        torch.manual_seed(17)
        block = P256GlobalContext(8, dim=8, heads=2, context_size=2, chunk_size=5).eval()
        torch.nn.init.normal_(block.project.weight, std=0.2)
        torch.nn.init.normal_(block.project.bias, std=0.1)
        features, context = torch.randn(1, 8, 3, 4), torch.randn(1, 8, 4, 4)
        state = {name: value.clone() for name, value in block.state_dict().items()}
        with torch.inference_mode():
            residual = block.residual(features, context)
            for scale in (0.0, 0.5, 1.0):
                with residual_scale(block, scale):
                    actual = block(features, context)
                torch.testing.assert_close(actual, features + scale * residual, rtol=0, atol=0)
            _, values = block.context(context)
            average = values.mean(2).reshape(1, 1, -1)
            expected = features + block.project(average).transpose(1, 2).unsqueeze(-1)
            with residual_scale(block, 1.0, "uniform"):
                actual = block(features, context)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            pooled = F.adaptive_avg_pool2d(context, 1).flatten(2).transpose(1, 2)
            value = block.key_value(block.context_norm(pooled)).chunk(2, -1)[1]
            expected = features + block.project(value).transpose(1, 2).unsqueeze(-1)
            with residual_scale(block, 1.0, "global"):
                actual = block(features, context)
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        for name, value in block.state_dict().items():
            self.assertTrue(torch.equal(value, state[name]))
        self.assertNotIn("forward", block.__dict__)
        self.assertNotIn("attend", block.__dict__)
        self.assertNotIn("context", block.__dict__)

class SourceMetricCacheTests(unittest.TestCase):
    def test_identical_masks_keep_distinct_probability_mae(self) -> None:
        """Source caching must not reuse native probability-dependent metrics."""
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import cv2
        import numpy as np

        import analysis.p256_attention_ablation as study

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "records").mkdir()
            (root / "masks").mkdir()
            truth = np.zeros((128, 128), dtype=np.uint8)
            truth[32:96, 32:96] = 255
            cv2.imwrite(str(root / "truth.png"), truth)
            probabilities = {"full_dense": np.full((1024, 1024), 0.6, np.float32),
                             "disabled_dense": np.full((1024, 1024), 0.9, np.float32)}
            with (patch.object(study, "BUDGETS", ()),
                  patch.object(study, "WeightedFMeasure", wraps=study.WeightedFMeasure) as measure):
                study.measure_image(1, str(root / "truth.png"), probabilities, {}, str(root))
            self.assertEqual(measure.call_count, 1)
            rows = json.loads((root / "records/0001.json").read_text())
            self.assertNotEqual(rows[0]["mae"], rows[1]["mae"])
            for field in ("source_iou", "source_iou_at", "source_mae", "s_measure", "hce",
                          "e_measure_mean", "weighted_f"):
                self.assertEqual(rows[0][field], rows[1][field])


class ResumeIdentityTests(unittest.TestCase):
    def test_json_roundtrip_and_rejection_of_mixed_inputs(self) -> None:
        """Allow tuple serialization while rejecting different weights or image pairs."""
        from analysis.p256_attention_ablation import verify_resume_identity

        previous = {"script_sha256": "old", "checkpoint_sha256": "weights",
                    "pairs": [["image", "mask"]], "chunk_size": 192}
        current = {**previous, "script_sha256": "new", "pairs": [("image", "mask")]}
        verify_resume_identity(previous, current, "old")
        with self.assertRaises(ValueError):
            verify_resume_identity(previous, current)
        for changed in ({"checkpoint_sha256": "other"}, {"pairs": [("other", "mask")]},
                        {"chunk_size": 128}):
            with self.assertRaises(ValueError):
                verify_resume_identity(previous, {**current, **changed}, "old")


if __name__ == "__main__":
    unittest.main()
