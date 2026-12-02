"""Generate standalone standard-ONNX NCHW operator trials."""

import argparse
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import ModelProto, NodeProto, helper, numpy_helper

from onnx_perf.fp32_folds import (
    add_constant, prepare_folded_onnx, replace_group_norm, rewrite, static_shapes,
)


def replace_pointwise(model: ModelProto, blocks: set[int]) -> int:
    """Rewrite selected 1×1 Conv nodes as broadcast-weight NCHW MatMul.

    :param model: Compatible selected-gather ONNX export.
    :param blocks: Tile-refiner block indices to replace.
    :return: Number of replaced convolution nodes.
    """
    shapes = static_shapes(model)
    weights = {tensor.name: tensor for tensor in model.graph.initializer}
    replaced = 0

    def replacement(node: NodeProto) -> list[NodeProto]:
        nonlocal replaced
        if node.op_type != "Conv" or len(node.input) != 3:
            return [node]
        x, weight_name, bias_name = node.input
        match = re.fullmatch(r"model\.refiner\.blocks\.(\d+)\.pw[12]\.weight", weight_name)
        if not match or int(match[1]) not in blocks:
            return [node]
        batch, channels, height, width = shapes[x]
        weight = numpy_helper.to_array(weights[weight_name])
        outputs, inputs, kh, kw = weight.shape
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        if ((inputs, kh, kw) != (channels, 1, 1) or attrs.get("group", 1) != 1
                or list(attrs.get("pads", [0] * 4)) != [0] * 4
                or list(attrs.get("strides", [1, 1])) != [1, 1]
                or attrs.get("auto_pad", b"NOTSET") not in (b"NOTSET", b"VALID")
                or min(batch, channels, height, width) <= 0):
            raise ValueError(f"Unsupported pointwise geometry at {node.name}")
        prefix = node.name + "_nchw_matmul"
        flat_shape = add_constant(model, prefix + "_flat_shape",
                                  np.array([batch, channels, height * width], dtype=np.int64))
        output_shape = add_constant(model, prefix + "_output_shape",
                                    np.array([batch, outputs, height, width], dtype=np.int64))
        matrix = add_constant(model, prefix + "_weight", weight[:, :, 0, 0].copy())
        bias = add_constant(model, prefix + "_bias",
                            numpy_helper.to_array(weights[bias_name]).reshape(1, outputs, 1))
        flat, product, biased = (prefix + suffix for suffix in ("_x", "_product", "_biased"))
        replaced += 1
        return [
            helper.make_node("Reshape", [x, flat_shape], [flat], name=prefix + "_flatten"),
            helper.make_node("MatMul", [matrix, flat], [product], name=prefix),
            helper.make_node("Add", [product, bias], [biased], name=prefix + "_add"),
            helper.make_node("Reshape", [biased, output_shape], list(node.output),
                             name=prefix + "_restore"),
        ]

    rewrite(model, replacement)
    return replaced


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("matmul", "instance"))
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blocks", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.variant == "matmul":
        model = onnx.load(args.baseline / "fp32.onnx")
        found = replace_pointwise(model, set(args.blocks))
        expected = 2 * len(set(args.blocks))
        path = args.output / "fp32.onnx"
    else:
        model = onnx.load(args.baseline / "geometry.onnx")
        found = replace_group_norm(model)
        expected = 2
        path = args.output / "geometry.onnx"
    if found != expected:
        raise ValueError(f"Expected {expected} rewrites, found {found}")
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)
    if args.variant == "instance":
        del model
        prepare_folded_onnx(path, args.output)


if __name__ == "__main__":
    main()
