"""Export static K=192 FP32 algebraic variants with standard ONNX operators."""

import argparse
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.swin_transformer import PatchMergingV2

from analysis.tensorrt_k192_comparison.compare import CHECKPOINT, K
from export_onnx import load_model
from model import SparseBoundarySegmenter
from onnx_perf.fp32_folds import apply_folds, prepare_folded_onnx, prepare_portable_onnx
from onnx_perf.runtime_optimization import specialize


def merge_with_conv(self: PatchMergingV2, value: torch.Tensor) -> torch.Tensor:
    """Apply the learned phase reduction directly to the spatial input."""
    height, width = value.shape[1:3]
    value = F.pad(value.permute(0, 3, 1, 2), (0, width % 2, 0, height % 2))
    reduced = F.conv2d(value, self.export_kernel, stride=2)
    return self.norm(reduced.permute(0, 2, 3, 1))


def apply_swin_merge(model: SparseBoundarySegmenter) -> None:
    """Reorder torchvision's (00, 10, 01, 11) phase weights into a spatial kernel."""
    for module in model.encoder.modules():
        if isinstance(module, PatchMergingV2):
            weight = module.reduction.weight
            kernel = weight.reshape(weight.shape[0], 2, 2, -1).permute(0, 3, 2, 1)
            module.register_buffer("export_kernel", kernel.contiguous())
            module.forward = MethodType(merge_with_conv, module)


class Logits(torch.nn.Module):
    """Keep the real inference path and the explicit tile budget in the graph."""

    def __init__(self, model: SparseBoundarySegmenter) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image, primary_tiles=K)["logits"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "variant",
        choices=("folds", "projection", "projection-low", "gather", "swin", "valid", "gather-valid"),
    )
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = load_model(CHECKPOINT).eval()
    image = torch.from_numpy(np.load(args.artifacts / "image.npy"))
    reference = np.load(args.artifacts / "models" / f"k{K}" / "reference.npy")
    with torch.inference_mode():
        original = model(image, primary_tiles=K)
        specialize(model, "cached", model.config.image_size)
        if args.variant == "swin":
            apply_swin_merge(model)
        else:
            apply_folds(model, args.variant)
        result = model(image, primary_tiles=K)
        torch.testing.assert_close(
            original["selected_tile_indices"].sort().values,
            result["selected_tile_indices"].sort().values,
        )
        logits = result["logits"].numpy()
        np.testing.assert_allclose(logits, reference, atol=1e-3, rtol=1e-3)
        print("FP32 max logit error", float(np.max(np.abs(logits - reference))), flush=True)
        raw = args.output / "raw.onnx"
        torch.onnx.export(
            Logits(model).eval(), (image,), raw, input_names=["image"], output_names=["logits"],
            opset_version=21, dynamo=True, optimize=True, external_data=False,
        )
    prepare_portable_onnx(raw, args.output)


if __name__ == "__main__":
    main()
