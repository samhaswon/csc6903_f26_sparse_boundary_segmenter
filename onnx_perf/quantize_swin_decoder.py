"""Export FP16 SwinV2 and calibrated signed INT8 decoder operators in one ONNX graph."""

import argparse
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, compose, helper
from onnxruntime.quantization import (
    CalibrationMethod, QuantFormat, QuantType, quantize_static,
)
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel

from .benchmark_precision import checksum, save_json
from .optimized_export import DEFAULT_OUTPUT
from .paths import PERF_ROOT
from .quantize_static import ImageCalibrationReader

DEFAULT_MIXED = PERF_ROOT / "optimized_fp16_int8.onnx"
DEFAULT_SELECTIVE_INT8 = PERF_ROOT / "optimized_selective_int8.onnx"


def late_mlp_targets(graph: onnx.GraphProto) -> list[str]:
    """Identify the two learned MLP projections in the last two SwinV2 stages.

    :param graph: Original optimized SwinV2 ONNX graph.
    :return: Names of the Gemm nodes to statically quantize.
    """
    pattern = re.compile(r"model\.encoder\.features\.[57]\.\d+\.mlp\.[03]\.bias")
    return [node.name for node in graph.node if node.op_type == "Gemm"
            and any(pattern.fullmatch(name) for name in node.input[1:])]


def encoder_boundaries(graph: onnx.GraphProto) -> list[str]:
    """Find the decoder consumers of the four exported Swin features.

    :param graph: Original optimized SwinV2 ONNX graph.
    :return: Feature tensor names from finest decoder seed to lateral features.
    """
    weights = [
        "model.decoder.seed_proj.0.weight",
        *(f"model.decoder.stages.{index}.lateral_proj.weight" for index in range(3)),
    ]
    convolutions = {node.input[1]: node.input[0] for node in graph.node
                    if node.op_type == "Conv" and len(node.input) > 1}
    return [convolutions[weight] for weight in weights]


def half_encoder(model: onnx.ModelProto, features: list[str]) -> tuple[onnx.ModelProto, int]:
    """Convert the encoder graph alone and reconnect its FP32 feature boundaries.

    :param model: Original graph or graph with QDQ downstream of the encoder.
    :param features: Four FP32 encoder output names in the original export.
    :return: Mixed graph and number of source encoder nodes.
    """
    inferred = onnx.shape_inference.infer_shapes(model)
    extractor = onnx.utils.Extractor(inferred)
    encoder = extractor.extract_model(["image"], features)
    tail = extractor.extract_model(["image", *features], ["logits"])
    half = convert_float_to_float16(
        encoder, keep_io_types=True, op_block_list=[], node_block_list=[],
        force_fp16_initializers=True, min_positive_val=5.96e-8,
    )
    OnnxModel(half).topological_sort()
    reconnect_encoder(inferred, half, tail, features, "swin_fp16/")
    inferred.graph.name = "swin_fp16_decoder_int8"
    return inferred, len(encoder.graph.node)


def reconnect_encoder(
    model: onnx.ModelProto, encoder: onnx.ModelProto, tail: onnx.ModelProto,
    features: list[str], prefix: str,
) -> None:
    """Replace the model graph with the encoded features feeding an extracted tail.

    :param model: Destination model with the required opset imports.
    :param encoder: Standalone image-to-features graph.
    :param tail: Standalone image-and-features-to-logits graph.
    :param features: Names of their shared feature tensors.
    :param prefix: Prefix to disambiguate encoder-internal tensors and nodes.
    """
    graph = compose.add_prefix(encoder, prefix).graph
    names = ("image", *features)
    replacements = {prefix + name: name for name in names}
    for node in graph.node:
        for values in (node.input, node.output):
            for index, name in enumerate(values):
                values[index] = replacements.get(name, name)
    joined = helper.make_graph(
        [*graph.node, *tail.graph.node], "swin_mixed_precision",
        list(tail.graph.input[:1]), list(tail.graph.output),
        initializer=[*graph.initializer, *tail.graph.initializer],
        value_info=[*graph.value_info, *tail.graph.input[1:], *tail.graph.value_info],
    )
    model.graph.CopyFrom(joined)
    onnx.checker.check_model(model, full_check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration_images", type=Path, help="DIS-TR image directory")
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--encoder", choices=("fp16", "int8-late-mlp"), default="fp16")
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args()
    args.output = args.output or (
        DEFAULT_MIXED if args.encoder == "fp16" else DEFAULT_SELECTIVE_INT8
    )
    candidates = sorted(path for path in args.calibration_images.iterdir()
                        if path.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not 1 <= args.samples <= len(candidates):
        parser.error("--samples must be between one and the number of calibration images")
    selected = np.random.default_rng(192).choice(len(candidates), args.samples, replace=False)
    paths = [candidates[index] for index in sorted(selected)]
    graph = onnx.load(args.input)
    targets = [node.name for node in graph.graph.node if node.op_type in ("Conv", "Gemm")
               and any(name.startswith("model.decoder.") for name in node.input[1:])]
    features = encoder_boundaries(graph.graph)
    if not targets or len(set(features)) != 4:
        raise ValueError("Expected the static optimized SwinV2 graph")
    encoder_targets = late_mlp_targets(graph.graph) if args.encoder == "int8-late-mlp" else []
    if args.encoder == "int8-late-mlp" and len(encoder_targets) != 16:
        raise ValueError(f"Expected 16 late-stage MLP projections, got {len(encoder_targets)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        root = Path(directory)
        preprocessed = root / "preprocessed.onnx"
        from onnxruntime.quantization.shape_inference import quant_pre_process

        quant_pre_process(args.input, preprocessed, skip_optimization=True,
                          skip_symbolic_shape=True)
        quantized = root / "decoder_qdq.onnx"
        quantize_static(
            preprocessed, quantized, ImageCalibrationReader(paths, 1024),
            quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8, per_channel=True,
            nodes_to_quantize=targets + encoder_targets,
            op_types_to_quantize=["Conv", "Gemm"], calibrate_method=CalibrationMethod.MinMax,
            calibration_providers=["CPUExecutionProvider"],
            extra_options={"ActivationSymmetric": True, "WeightSymmetric": True},
        )
        model = onnx.load(quantized)
        encoder_nodes = 0
        if args.encoder == "fp16":
            model, encoder_nodes = half_encoder(model, features)
        else:
            onnx.checker.check_model(model, full_check=True)
        output = root / "mixed.onnx"
        onnx.save(model, output)
        output.replace(args.output)

    dtypes = Counter(TensorProto.DataType.Name(value.data_type)
                     for value in model.graph.initializer)
    save_json(args.output.with_suffix(".json"), {
        "source_sha256": checksum(args.input), "output_sha256": checksum(args.output),
        "onnxruntime": ort.__version__, "calibration_seed": 192,
        "calibration_images": [path.name for path in paths], "method": "symmetric MinMax QDQ",
        "decoder_nodes": targets, "encoder_nodes": encoder_nodes,
        "encoder_policy": args.encoder, "encoder_int8_nodes": encoder_targets,
        "initializer_dtypes": dict(dtypes),
    })
    print(f"Wrote {args.output} with {encoder_nodes} FP16 encoder nodes and "
          f"{len(targets) + len(encoder_targets)} INT8 QDQ targets")


if __name__ == "__main__":
    main()
