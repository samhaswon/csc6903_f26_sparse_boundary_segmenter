"""Count static Conv/Gemm/MatMul arithmetic in the portable ONNX graph."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import onnx


def count_macs(path: Path) -> dict[str, int]:
    """Count multiply-accumulates with one MAC defined as two FLOPs.

    :param path: Static ONNX graph.
    :return: Counts by operator family.
    """
    graph = onnx.shape_inference.infer_shapes(onnx.load(path)).graph
    shapes = {
        value.name: tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)
        for value in (*graph.input, *graph.value_info, *graph.output)
    }
    shapes.update({weight.name: tuple(weight.dims) for weight in graph.initializer})
    totals: Counter[str] = Counter()
    for node in graph.node:
        if node.op_type not in ("Conv", "Gemm", "MatMul"):
            continue
        output = shapes[node.output[0]]
        if node.op_type == "Conv":
            width = math.prod(shapes[node.input[1]][1:])
        else:
            transpose = any(attr.name == "transA" and attr.i for attr in node.attribute)
            width = shapes[node.input[0]][-2 if transpose else -1]
        if not width or any(dim <= 0 for dim in output):
            raise ValueError(f"Unresolved shape at {node.name}")
        totals[node.op_type] += math.prod(output) * width
    return dict(totals)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.models:
        counts = count_macs(path)
        print(json.dumps({"file": str(path), "macs": counts, "flops": 2 * sum(counts.values())}))


if __name__ == "__main__":
    main()
