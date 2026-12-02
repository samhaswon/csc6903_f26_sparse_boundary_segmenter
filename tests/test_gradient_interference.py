"""Check diagnostic vector math and checkpointed refinement gradients."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis.gradient_interference import compare, efficient_refinement
from model import ModelConfig, SparseBoundarySegmenter
from tests.test_utility_routing import TinyEncoder


class GradientInterferenceTests(unittest.TestCase):
    def test_vector_direction_magnitude_and_degenerate_status(self) -> None:
        reference = np.array([1., 2., -1.], dtype=np.float32)
        result = compare(reference, -2 * reference)
        self.assertAlmostEqual(result['cosine'], -1.)
        self.assertAlmostEqual(result['norm_ratio'], 2.)
        self.assertAlmostEqual(result['projection_coefficient'], -2.)
        self.assertEqual(compare(reference, None)['status'], 'missing')
        self.assertEqual(compare(reference, np.zeros_like(reference))['status'], 'near_zero')
        self.assertEqual(compare(reference, reference * np.nan)['status'], 'nonfinite')
        self.assertAlmostEqual(compare(np.array([1., 0.]), np.array([0., 1.]))['cosine'], 0.)

    def test_tile_checkpointing_preserves_values_and_selected_gradients(self) -> None:
        torch.set_num_threads(2)
        torch.manual_seed(45)
        config = ModelConfig(image_size=128, encoder_dims=(8, 8, 8, 8), decoder_dim=8,
                             detail_dim=2, semantic_refine_dim=2, context_refine_dim=2,
                             refine_dim=4, refine_blocks=2, pretrained_encoder=False)
        with patch('model.SwinV2TinyEncoder', TinyEncoder):
            model = SparseBoundarySegmenter(config).train()
        detail = torch.randn(1, 2, 128, 128)
        decoded = torch.randn(1, 8, 32, 32, requires_grad=True)
        bottleneck = torch.randn(1, 8, 4, 4)
        coarse = torch.randn(1, 1, 32, 32, requires_grad=True)
        indices = torch.arange(9).view(1, -1)
        targets = (decoded, coarse, model.refiner.input_proj.weight)
        expected = model._tile_corrections(detail, decoded, bottleneck, coarse, indices)
        upstream = torch.randn_like(expected)
        expected_grad = torch.autograd.grad((expected * upstream).sum(), targets)
        efficient_refinement(model)
        actual = model._tile_corrections(detail, decoded, bottleneck, coarse, indices)
        actual_grad = torch.autograd.grad((actual * upstream).sum(), targets)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        for first, second in zip(actual_grad, expected_grad, strict=True):
            torch.testing.assert_close(first, second, rtol=1e-4, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
