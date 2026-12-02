"""Check temporary correction reuse against direct model evaluation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from data import IMAGENET_MEAN, IMAGENET_STD
import evaluate_tile_budget as sweep
from model import ModelConfig, SparseBoundarySegmenter
from tests.test_utility_routing import TinyEncoder


class TileBudgetEvaluationTests(unittest.TestCase):
    def test_cached_logits_match_direct_budgets(self) -> None:
        """Reuse corrections across zero, sparse, and full budgets in small chunks."""
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.manual_seed(73)
        config = ModelConfig(
            image_size=64, encoder_dims=(8, 8, 8, 8), decoder_dim=8,
            detail_dim=2, semantic_refine_dim=2, context_refine_dim=2,
            refine_dim=4, refine_blocks=2, pretrained_encoder=False,
        )
        with patch("model.SwinV2TinyEncoder", TinyEncoder):
            model = SparseBoundarySegmenter(config).eval()
        pixels = np.random.default_rng(73).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        rgb = torch.from_numpy(pixels).float().permute(2, 0, 1)[None] / 255.0
        mean = rgb.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = rgb.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
        rgb = (rgb - mean) / std
        with TemporaryDirectory() as directory:
            cache_path = Path(directory) / "image.npz"
            with patch.object(sweep, "BUDGETS", (0, 1, 3, 4)), \
                    patch.object(sweep, "TILE_BATCH_SIZE", 2), \
                    patch.object(sweep, "USE_AMP", False), \
                    patch.object(model.encoder, "forward", wraps=model.encoder.forward) as encoder:
                sweep.cache_image(model, image, torch.device("cpu"), cache_path)
                self.assertEqual(encoder.call_count, 1)
            with np.load(cache_path, allow_pickle=False) as cached, torch.inference_mode():
                for index, budget in enumerate((0, 1, 3, 4)):
                    if budget:
                        expected = model(rgb, primary_tiles=budget)["logits"]
                    else:
                        features = model.encoder(rgb)
                        _, coarse, _, _, _ = model.decoder(features, 8)
                        expected = F.interpolate(coarse, 64, mode="bilinear", align_corners=False)
                    selected = cached["selections"][index]
                    self.assertEqual(int(selected.sum()), budget)
                    canvas = selected.repeat(32, 0).repeat(32, 1)
                    actual = cached["base"] + np.where(canvas, cached["correction"], 0.0)
                    torch.testing.assert_close(torch.from_numpy(actual), expected[0, 0],
                                               rtol=1e-5, atol=1e-5)
                    prediction = sweep.cached_prediction(cache_path, index, image.size)
                    np.testing.assert_array_equal(
                        prediction, (expected[0, 0].sigmoid() > 0.5).numpy().astype(np.uint8) * 255
                    )
            resized = sweep.cached_prediction(cache_path, 0, (19, 23))
            self.assertEqual(resized.shape, (23, 19))
        self.assertFalse(cache_path.exists())


if __name__ == "__main__":
    unittest.main()
