"""Check portable ONNX folds on real inputs without measuring CPU performance."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from data import PairedSegmentationDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("variants", nargs="+", type=Path)
    args = parser.parse_args()
    dataset = PairedSegmentationDataset(
        str(args.dataset / "im"), str(args.dataset / "gt"), 1024, training=False,
    )
    indices = (0, len(dataset) // 2, len(dataset) - 1)
    images = [dataset[index][0].unsqueeze(0).numpy() for index in indices]
    names = [dataset.paths[index][0].name for index in indices]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4

    def run(path: Path) -> list[np.ndarray]:
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        return [session.run(["logits"], {"image": image})[0] for image in images]

    reference = run(args.baseline)
    results = {}
    for path in args.variants:
        rows = []
        for name, expected, actual in zip(names, reference, run(path), strict=True):
            rows.append({
                "image": name,
                "max_abs_logit_error": float(np.max(np.abs(expected - actual))),
                "binary_disagreement_pixels": int(
                    np.count_nonzero((expected > 0) != (actual > 0))
                ),
                "within_tolerance": bool(np.allclose(expected, actual, atol=1e-3, rtol=1e-3)),
            })
        results[path.parent.name] = rows
        print(path.parent.name, rows, flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    if any(not row["within_tolerance"] for rows in results.values() for row in rows):
        raise SystemExit("FP32 tolerance failed")


if __name__ == "__main__":
    main()
