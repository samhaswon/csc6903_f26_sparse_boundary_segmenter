import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

import evaluate_recurrent
import visual_inspect
from evaluate_recurrent import refine_resolution, resolution_sizes, sample_patches
from model import ModelConfig, NativeDetailStem, SparseBoundarySegmenter, TileRefiner


class LogitCorrection(nn.Module):
    def forward(self, patches: torch.Tensor, halo: int) -> torch.Tensor:
        correction = patches[:, 3:4]
        return correction[:, :, halo:-halo, halo:-halo] if halo else correction


class RecurrentEvaluationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = cast(SparseBoundarySegmenter, SimpleNamespace(
            config=SimpleNamespace(output_tile_size=8, refine_halo=2),
            detail_stem=nn.Identity(),
            refiner=LogitCorrection(),
        ))
        self.image = torch.zeros(1, 3, 16, 16)
        self.semantic = torch.zeros(1, 2, 4, 4)
        self.context = torch.zeros(1, 2, 2, 2)
        self.router = torch.zeros(1, 1, 2, 2)

    def test_resolution_schedule(self) -> None:
        self.assertEqual(resolution_sizes(1024, 4096, 1, 32), [4096])
        self.assertEqual(resolution_sizes(1024, 4096, 2, 32), [2048, 4096])
        for steps in (0, -1, 1000):
            with self.assertRaises(ValueError):
                resolution_sizes(1024, 4096, steps, 32)

    def test_sampling_matches_native_tile_extraction_with_halo(self) -> None:
        feature = torch.arange(256).float().reshape(1, 1, 16, 16)
        indices = torch.tensor([0, 3])
        patches = sample_patches(feature, indices, 16, 8, 2)
        padded = F.pad(feature, (2, 2, 2, 2))
        expected = torch.cat((padded[:, :, :12, :12], padded[:, :, 8:20, 8:20]))
        torch.testing.assert_close(patches, expected)

    def test_sparse_corrections_leave_other_tiles_unchanged(self) -> None:
        previous = torch.ones(1, 1, 16, 16)
        with torch.inference_mode():
            result, count = refine_resolution(
                self.model, self.image, previous, self.semantic, self.context,
                self.router, 32, 0.1875, 2,
            )
        self.assertEqual(count, 3)
        self.assertEqual(int((result > 1.5).sum()), 3 * 8 * 8)
        self.assertTrue(torch.all((result == 1) | (result == 2)))
        torch.testing.assert_close(previous, torch.ones_like(previous))

    def test_next_resolution_consumes_corrected_logits(self) -> None:
        with torch.inference_mode():
            first, _ = refine_resolution(
                self.model, self.image, torch.ones(1, 1, 16, 16),
                self.semantic, self.context, self.router, 32, 1.0, 3,
            )
            second, count = refine_resolution(
                self.model, self.image, first, self.semantic, self.context,
                self.router, 64, 1.0, 5,
            )
        self.assertEqual(count, 64)
        torch.testing.assert_close(second, torch.full_like(second, 4.0))

    def test_zero_fraction_only_upsamples(self) -> None:
        previous = torch.randn(1, 1, 16, 16)
        routing_masks: dict[str, torch.Tensor] = {}
        result, count = refine_resolution(
            self.model, self.image, previous, self.semantic, self.context,
            self.router, 32, 0.0, 2, routing_masks,
        )
        self.assertEqual(count, 0)
        self.assertFalse(routing_masks["selected_tile_mask"].any())
        torch.testing.assert_close(
            result, F.interpolate(previous, size=32, mode="bilinear", align_corners=False)
        )

    def test_real_refiner_is_finite_and_independent_of_tile_batch_size(self) -> None:
        config = ModelConfig(
            image_size=32, output_tile_size=8, refine_halo=2,
            detail_dim=4, semantic_refine_dim=2, context_refine_dim=2,
            refine_dim=8, refine_blocks=2, pretrained_encoder=False,
        )
        model = cast(SparseBoundarySegmenter, SimpleNamespace(
            config=config,
            detail_stem=NativeDetailStem(config.detail_dim).eval(),
            refiner=TileRefiner(config).eval(),
        ))
        previous = torch.randn(1, 1, 16, 16)
        with torch.inference_mode():
            first, _ = refine_resolution(
                model, self.image, previous, self.semantic, self.context,
                self.router, 32, 0.1875, 1,
            )
            second, _ = refine_resolution(
                model, self.image, previous, self.semantic, self.context,
                self.router, 32, 0.1875, 3,
            )
        self.assertTrue(torch.isfinite(first).all())
        torch.testing.assert_close(first, second)

    def test_end_to_end_returns_original_dimensions_and_pass_diagnostics(self) -> None:
        config = ModelConfig(
            image_size=32, decoder_dim=8, detail_dim=4,
            semantic_refine_dim=2, context_refine_dim=2,
            refine_dim=8, refine_blocks=2, pretrained_encoder=False,
        )
        model = SparseBoundarySegmenter(config).eval()
        image = Image.fromarray(np.zeros((40, 60, 3), dtype=np.uint8))
        diagnostics: dict[str, float] = {}
        with patch.multiple(
            evaluate_recurrent, CORE_IMAGE_SIZE=32, OUTPUT_IMAGE_SIZE=128,
            RESOLUTION_STEPS=1, MAX_REFINE_FRACTION=0.1875, USE_AMP=False,
        ):
            result = evaluate_recurrent.inference(
                model, image, torch.device("cpu"), diagnostics
            )
        self.assertEqual(result.shape, (40, 60))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(diagnostics, {"selected_tiles_32": 1.0, "selected_tiles_128": 3.0})
        self.assertEqual(model.config.image_size, 32)

    def test_source_rgb_is_resized_before_transfer_and_each_refinement_pass(self) -> None:
        config = ModelConfig(
            image_size=32, decoder_dim=8, detail_dim=4,
            semantic_refine_dim=2, context_refine_dim=2,
            refine_dim=8, refine_blocks=2, pretrained_encoder=False,
        )
        model = SparseBoundarySegmenter(config).eval()
        pixels = np.random.default_rng(42).integers(0, 256, (173, 211, 3), dtype=np.uint8)
        source = torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255.0
        mean = source.new_tensor(evaluate_recurrent.IMAGENET_MEAN).view(1, 3, 1, 1)
        std = source.new_tensor(evaluate_recurrent.IMAGENET_STD).view(1, 3, 1, 1)
        transferred_shapes: list[torch.Size] = []
        original_to = torch.Tensor.to

        def record_transfer(tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            transferred_shapes.append(tensor.shape)
            return original_to(tensor, *args, **kwargs)

        with patch.object(
            evaluate_recurrent, "refine_resolution", wraps=refine_resolution
        ) as refinement, patch.object(
            torch.Tensor, "to", new=record_transfer
        ):
            evaluate_recurrent.predict_recurrent(
                model, Image.fromarray(pixels), torch.device("cpu"), core_size=32,
                output_size=128, steps=2, fraction=0.1875, batch_size=2, use_amp=False,
            )
        self.assertEqual(refinement.call_count, 2)
        for call, size in zip(refinement.call_args_list, (64, 128)):
            working_rgb = call.args[1]
            self.assertEqual(working_rgb.shape[-2:], (size, size))
            expected = F.interpolate(
                (source - mean) / std, size=(size, size),
                mode="bilinear", align_corners=False,
            )
            torch.testing.assert_close(working_rgb, expected)
        self.assertTrue(transferred_shapes)
        for shape in transferred_shapes:
            self.assertNotEqual(shape[-2:], (173, 211))

    def test_visual_inspection_recurrent_path_returns_sides_and_final_routing(self) -> None:
        config = ModelConfig(
            image_size=32, decoder_dim=8, detail_dim=4,
            semantic_refine_dim=2, context_refine_dim=2,
            refine_dim=8, refine_blocks=2, pretrained_encoder=False,
        )
        model = SparseBoundarySegmenter(config).eval()
        image = np.full((40, 60, 3), 128, dtype=np.uint8)
        with patch.multiple(
            visual_inspect, USE_RECURRENT=True, IMAGE_SIZE=32, OUTPUT_IMAGE_SIZE=128,
            RESOLUTION_STEPS=2, MAX_REFINE_FRACTION=0.1875, TILE_BATCH_SIZE=2, USE_AMP=False,
        ), redirect_stdout(StringIO()) as output:
            prediction, sides, resized_sides, semantic_mask, detail_mask = (
                visual_inspect.inference(model, image, "cpu")
            )
        for array in [prediction, *sides, *resized_sides, semantic_mask, detail_mask]:
            self.assertEqual(array.shape, (40, 60))
            self.assertEqual(array.dtype, np.uint8)
        self.assertEqual(len(sides), 4)
        self.assertEqual(len(resized_sides), 4)
        self.assertEqual(int(np.count_nonzero(semantic_mask)), 3 * 10 * 15)
        self.assertFalse(detail_mask.any())
        self.assertIn("selected_tiles_64=1", output.getvalue())
        self.assertIn("selected_tiles_128=3", output.getvalue())
        self.assertEqual(model.config.image_size, 32)
        with patch.multiple(visual_inspect, USE_RECURRENT=False, IMAGE_SIZE=32), patch.object(
            visual_inspect.recurrent, "predict_recurrent"
        ) as recurrent_call:
            baseline_prediction = visual_inspect.inference(model, image, "cpu")
        recurrent_call.assert_not_called()
        self.assertEqual(baseline_prediction[0].shape, (40, 60))


if __name__ == "__main__":
    unittest.main()
