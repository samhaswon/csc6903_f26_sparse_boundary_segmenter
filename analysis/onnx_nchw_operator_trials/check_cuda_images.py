"""Compare CUDA EP real-image logits with saved baseline outputs without timing."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from data import PairedSegmentationDataset
from onnx_perf.runtime_onnx import preload_libraries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dataset = PairedSegmentationDataset(
        str(args.dataset / "im"), str(args.dataset / "gt"), 1024, training=False,
    )
    indices = (0, len(dataset) // 2, len(dataset) - 1)
    preload_libraries(tensor_rt=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(args.model), options, providers=[
        ("CUDAExecutionProvider", {"use_tf32": "0", "prefer_nhwc": "0"}),
        "CPUExecutionProvider",
    ])
    if session.get_providers()[0] != "CUDAExecutionProvider" or not torch.cuda.is_available():
        raise RuntimeError("CUDA EP is unavailable")
    session.disable_fallback()
    actual = np.stack([
        session.run(["logits"], {"image": dataset[index][0].unsqueeze(0).numpy()})[0]
        for index in indices
    ])
    if args.output is None:
        np.save(args.baseline, actual)
        return
    expected = np.load(args.baseline)
    rows = [
        {"image": dataset.paths[index][0].name,
         "max_abs_logit_error": float(np.max(np.abs(output - reference))),
         "binary_disagreement_pixels": int(np.count_nonzero((output > 0) != (reference > 0))),
         "within_tolerance": bool(np.allclose(output, reference, rtol=1e-3, atol=1e-3))}
        for index, output, reference in zip(indices, actual, expected, strict=True)
    ]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print(rows, flush=True)


if __name__ == "__main__":
    main()
