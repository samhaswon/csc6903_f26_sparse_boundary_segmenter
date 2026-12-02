"""Convert model data to FP16 while retaining normalization's schema accumulation rules."""

from __future__ import annotations

from collections import Counter
from typing import Any

import onnx

FP16_POLICY_VERSION = 2


def convert_full_fp16(source: onnx.ModelProto) -> tuple[onnx.ModelProto, dict[str, Any]]:
    """Convert before ORT expands normalization functions into FP32 stash primitives.

    :param source: Geometry-folded FP32 graph before ORT basic session preprocessing.
    :return: Checked FP16 graph and explicit conversion-policy metadata.
    """
    from onnxruntime.transformers.float16 import convert_float_to_float16

    from .runtime_onnx import lower_nonoverlapping_fold

    if any('_inlfunc_GroupNormalization' in output
           for node in source.graph.node for output in node.output):
        raise ValueError('FP16 conversion requires the pre-ORT-inlining geometry graph')
    graph = lower_nonoverlapping_fold(source)
    normalizations = [node for node in graph.graph.node if node.op_type == 'GroupNormalization']
    for node in normalizations:
        stash_type = next((attribute.i for attribute in node.attribute
                           if attribute.name == 'stash_type'), onnx.TensorProto.FLOAT)
        if stash_type != onnx.TensorProto.FLOAT:
            raise ValueError(f'Unsupported GroupNormalization stash type: {stash_type}')
    half_graph = convert_float_to_float16(
        graph, keep_io_types=False, op_block_list=[], node_block_list=[],
        force_fp16_initializers=True,
    )
    onnx.checker.check_model(half_graph, full_check=True)
    for value in (*half_graph.graph.input, *half_graph.graph.output):
        if value.type.tensor_type.elem_type != onnx.TensorProto.FLOAT16:
            raise ValueError(f'Full FP16 graph retained non-half I/O: {value.name}')
    retained = [node for node in half_graph.graph.node if node.op_type == 'GroupNormalization']
    if len(retained) != len(normalizations):
        raise ValueError('FP16 converter unexpectedly changed normalization functions')
    policy = {
        'version': FP16_POLICY_VERSION, 'source_stage': 'geometry_before_ort_inlining',
        'op_block_list': [], 'node_block_list': [], 'keep_io_types': False,
        'force_fp16_initializers': True, 'min_positive_val': 5.96e-8, 'max_finite_val': 65504.0,
        'group_normalization_nodes': len(retained), 'normalization_stash_type': 'FLOAT',
        'note': 'FP16 model data/I/O; schema-required FP32 normalization accumulation preserved',
        'initializer_dtypes': dict(Counter(onnx.TensorProto.DataType.Name(value.data_type)
                                          for value in half_graph.graph.initializer)),
    }
    return half_graph, policy
