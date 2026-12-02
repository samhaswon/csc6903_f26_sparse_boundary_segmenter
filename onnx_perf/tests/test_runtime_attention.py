"""Check fixed attention against torchvision across shifts, stages, and batch sizes."""

import unittest

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torchvision.models.swin_transformer import ShiftedWindowAttentionV2

from onnx_perf.runtime_optimization import FixedAttention
from onnx_perf.runtime_optimization import specialize
from onnx_perf.runtime_onnx import lower_nonoverlapping_fold
from model import ModelConfig, SparseBoundarySegmenter


class FixedAttentionTests(unittest.TestCase):
    def test_equivalent_outputs(self) -> None:
        """Preserve cosine attention, learned bias, finite masks, and window order."""
        torch.set_num_threads(2)
        for side, shift, batch in ((16, 0, 1), (16, 4, 1), (16, 4, 2), (8, 4, 1)):
            torch.manual_seed(42)
            source = ShiftedWindowAttentionV2(96, [8, 8], [shift, shift], 3).eval()
            image = torch.randn(batch, side, side, 96)
            with torch.inference_mode():
                expected = source(image)
                for mode in ("cached", "sdpa", "addressed"):
                    with self.subTest(side=side, shift=shift, batch=batch, mode=mode):
                        attention = FixedAttention(source, side, mode).eval()
                        actual = attention(image)
                        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    def test_fixed_geometry_guard(self) -> None:
        """Reject a different input size rather than silently applying the wrong mask."""
        source = ShiftedWindowAttentionV2(96, [8, 8], [4, 4], 3).eval()
        attention = FixedAttention(source, 16, "cached")
        with self.assertRaisesRegex(ValueError, "geometry"):
            attention(torch.randn(1, 8, 8, 96))

    def test_static_routing_diagnostics(self) -> None:
        """Preserve tile selection and all diagnostics when preallocating scalar values."""
        model = SparseBoundarySegmenter(ModelConfig(image_size=64),
                                         load_pretrained_encoder=False).eval()
        coarse = torch.randn(2, 1, 16, 16)
        router = torch.randn(2, 1, 2, 2)
        expected_indices, expected = model._route_tiles(coarse, router, None)
        specialize(model, "static", 64)
        actual_indices, actual = model._route_tiles(coarse, router, None)
        torch.testing.assert_close(actual_indices, expected_indices)
        self.assertEqual(set(actual), set(expected))
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key])


class FoldLoweringTests(unittest.TestCase):
    def test_multichannel_batch(self) -> None:
        """Preserve nonoverlapping folding for multiple channels and batch elements."""
        columns = torch.randn(2, 3 * 4 * 4, 4 * 4)
        graph = onnx.helper.make_graph(
            [onnx.helper.make_node("Col2Im", ["columns", "size", "block"], ["image"],
                                   strides=[4, 4], name="fold")],
            "fold_test",
            [onnx.helper.make_tensor_value_info("columns", onnx.TensorProto.FLOAT,
                                                [2, 48, 16])],
            [onnx.helper.make_tensor_value_info("image", onnx.TensorProto.FLOAT,
                                                [2, 3, 16, 16])],
            initializer=[onnx.numpy_helper.from_array(np.array([16, 16], dtype=np.int64),
                                                      "size"),
                         onnx.numpy_helper.from_array(np.array([4, 4], dtype=np.int64),
                                                      "block")],
        )
        model = onnx.helper.make_model(graph,
                                       opset_imports=[onnx.helper.make_opsetid("", 21)])
        lowered = lower_nonoverlapping_fold(model)
        onnx.checker.check_model(lowered)
        session = ort.InferenceSession(lowered.SerializeToString(),
                                       providers=["CPUExecutionProvider"])
        result = session.run(None, {"columns": columns.numpy()})[0]
        expected = torch.nn.functional.fold(columns, (16, 16), 4, stride=4).numpy()
        np.testing.assert_array_equal(result, expected)

    def test_reject_overlap(self) -> None:
        """Reject overlapping windows instead of applying an invalid rearrangement."""
        graph = onnx.helper.make_graph(
            [onnx.helper.make_node("Col2Im", ["columns", "size", "block"], ["image"],
                                   strides=[2, 2], name="fold")],
            "fold_test", [], [],
            initializer=[onnx.numpy_helper.from_array(np.array([16, 16], dtype=np.int64),
                                                      "size"),
                         onnx.numpy_helper.from_array(np.array([4, 4], dtype=np.int64),
                                                      "block")],
        )
        with self.assertRaisesRegex(ValueError, "nonoverlapping"):
            lower_nonoverlapping_fold(onnx.helper.make_model(graph))


if __name__ == "__main__":
    unittest.main()
