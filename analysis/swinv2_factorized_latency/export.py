"""Place the evaluated SwinV2 factors into the existing portable K=192 graph."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analysis.onnx_fp32_folding.export_variants import Logits, apply_folds, prepare_portable_onnx
from analysis.swinv2_latent_factorization.evaluate import CASES, factorize
from analysis.tensorrt_k192_comparison.compare import CHECKPOINT, K
from export_onnx import load_model
from onnx_perf.benchmark_precision import checksum
from onnx_perf.runtime_optimization import specialize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("late_mlp_625", "mlp_625"))
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    references = args.output / "models" / f"k{K}"
    references.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    image = torch.from_numpy(np.load(args.image))
    np.save(args.output / "image.npy", image.numpy())
    model = load_model(CHECKPOINT).eval()
    with torch.inference_mode():
        counts = factorize(model, *CASES[args.case])
        eager = Logits(model)(image).numpy()
        specialize(model, "cached", model.config.image_size)
        apply_folds(model, "gather")
        prepared = Logits(model)(image).numpy()
        np.testing.assert_allclose(prepared, eager, atol=1e-3, rtol=1e-3)
        np.save(references / "reference.npy", eager)
        raw = args.output / "raw.onnx"
        torch.onnx.export(
            Logits(model).eval(), (image,), raw, input_names=["image"], output_names=["logits"],
            opset_version=21, dynamo=True, optimize=True, external_data=False,
        )
    prepare_portable_onnx(raw, args.output)
    manifest = {"case": args.case, "checkpoint": str(CHECKPOINT),
                "checkpoint_sha256": checksum(CHECKPOINT), "k": K,
                "image_sha256": checksum(args.image),
                "model_sha256": checksum(args.output / "fp32.onnx"), **counts}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
