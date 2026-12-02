"""Make an INT8 encoder control using the selective graph's calibrated weights and scales."""

import argparse
from pathlib import Path

import onnx

from onnx_perf.quantize_swin_decoder import encoder_boundaries, reconnect_encoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fp32", type=Path)
    parser.add_argument("mixed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dense = onnx.shape_inference.infer_shapes(onnx.load(args.fp32))
    quantized = onnx.shape_inference.infer_shapes(onnx.load(args.mixed))
    features = encoder_boundaries(dense.graph)
    encoder = onnx.utils.Extractor(quantized).extract_model(["image"], features)
    tail = onnx.utils.Extractor(dense).extract_model(["image", *features], ["logits"])
    reconnect_encoder(quantized, encoder, tail, features, "swin_int8/")
    onnx.save(quantized, args.output)


if __name__ == "__main__":
    main()
