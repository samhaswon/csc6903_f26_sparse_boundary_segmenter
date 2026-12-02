"""Generate a native ONNX Runtime reference mask for the bundled demo image."""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from benchmark import prepare_image
from onnx_perf.runtime_onnx import preload_libraries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    preload_libraries(tensor_rt=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(args.model), options, providers=[
            ("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider",
        ],
        disabled_optimizers=["QDQPropagationTransformer"],
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA EP did not initialize")
    image = prepare_image(args.image, 1024, torch.device("cpu")).numpy()
    logits = session.run(["logits"], {"image": image})[0][0, 0]
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite mask logits")
    with Image.open(args.image) as sample:
        size = sample.size
    mask = Image.fromarray((logits > 0).astype(np.uint8) * 255)
    mask.resize(size, Image.Resampling.NEAREST).save(args.output)


if __name__ == "__main__":
    main()
