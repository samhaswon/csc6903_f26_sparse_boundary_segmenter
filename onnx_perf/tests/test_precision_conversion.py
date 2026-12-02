"""Protect normalization accumulation semantics during full-FP16 conversion."""

from __future__ import annotations

import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from onnx_perf.precision_conversion import convert_full_fp16


class PrecisionConversionTests(unittest.TestCase):
    def test_half_data_retains_normalization_stash(self) -> None:
        """Use half model tensors while preserving GroupNormalization's FP32 statistics."""
        graph = helper.make_graph(
            [helper.make_node('GroupNormalization', ['image', 'scale', 'bias'], ['logits'],
                              num_groups=2, stash_type=1, epsilon=1e-5)],
            'normalization',
            [helper.make_tensor_value_info('image', TensorProto.FLOAT, [1, 4, 8, 8])],
            [helper.make_tensor_value_info('logits', TensorProto.FLOAT, [1, 4, 8, 8])],
            initializer=[numpy_helper.from_array(np.ones(4, dtype=np.float32), 'scale'),
                         numpy_helper.from_array(np.zeros(4, dtype=np.float32), 'bias')])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 21)], ir_version=10)
        half, policy = convert_full_fp16(model)
        onnx.checker.check_model(half, full_check=True)
        self.assertEqual(half.graph.input[0].type.tensor_type.elem_type, TensorProto.FLOAT16)
        self.assertEqual(half.graph.output[0].type.tensor_type.elem_type, TensorProto.FLOAT16)
        self.assertTrue(all(value.data_type == TensorProto.FLOAT16
                            for value in half.graph.initializer))
        node = next(value for value in half.graph.node if value.op_type == 'GroupNormalization')
        stash = next(attribute.i for attribute in node.attribute if attribute.name == 'stash_type')
        self.assertEqual(stash, TensorProto.FLOAT)
        self.assertEqual(policy['group_normalization_nodes'], 1)
        self.assertEqual(policy['op_block_list'], [])

    def test_reject_expanded_stash_primitive_graph(self) -> None:
        """Reject the conversion order that downgraded inlined statistics to FP16."""
        graph = helper.make_graph(
            [helper.make_node('Cast', ['image'], ['_inlfunc_GroupNormalization_XU'], to=1)],
            'already_inlined',
            [helper.make_tensor_value_info('image', TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info('_inlfunc_GroupNormalization_XU',
                                           TensorProto.FLOAT, [1])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 21)], ir_version=10)
        with self.assertRaisesRegex(ValueError, 'pre-ORT-inlining'):
            convert_full_fp16(model)


if __name__ == '__main__':
    unittest.main()
