import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from model import ModelConfig, SparseBoundarySegmenter


class LogitsOnlyTest(unittest.TestCase):
    def test_logits_match_without_refinement_mask_fold(self) -> None:
        model = SparseBoundarySegmenter(
            ModelConfig(image_size=64, pretrained_encoder=False),
            load_pretrained_encoder=False,
        ).eval()
        image = torch.randn(1, 3, 64, 64)
        with torch.inference_mode():
            for quota in (0, 1, 4):
                with self.subTest(primary_tiles=quota):
                    full = model(image, primary_tiles=quota)
                    with patch("model.F.fold", wraps=F.fold) as fold:
                        output = model(image, primary_tiles=quota, logits_only=True)
                    self.assertEqual(set(output), {"logits"})
                    torch.testing.assert_close(output["logits"], full["logits"], rtol=0, atol=0)
                    self.assertEqual(fold.call_count, int(quota > 0))


if __name__ == "__main__":
    unittest.main()
