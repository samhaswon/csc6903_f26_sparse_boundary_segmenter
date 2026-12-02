"""Export the default optimized FP32 ONNX configuration for CUDA EP."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from torch import nn

from export_onnx import load_model
from model import SparseBoundarySegmenter, SwinV2TinyEncoder

from .fp32_folds import apply_folds, prepare_folded_onnx, replace_group_norm
from .paths import PERF_ROOT, PROJECT_ROOT
from .runtime_onnx import fold_static_data
from .runtime_optimization import specialize

DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints/baseline_dis/best.pt"
DEFAULT_OUTPUT = PERF_ROOT / "optimized.onnx"
PRIMARY_TILES = 192
OPSET = 21


def default_output(checkpoint: Path) -> Path:
    """Choose a preset path without replacing the canonical artifact for other checkpoints.

    :param checkpoint: Source checkpoint path.
    :return: Default destination for its optimized export.
    """
    if checkpoint.resolve() == DEFAULT_CHECKPOINT.resolve():
        return DEFAULT_OUTPUT
    return checkpoint.with_suffix(".optimized.onnx")


class OptimizedLogits(nn.Module):
    """Return raw logits at the default fixed tile budget."""

    def __init__(self, model: SparseBoundarySegmenter) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image, primary_tiles=PRIMARY_TILES)["logits"]


def export_optimized(
    checkpoint: Path, output: Path,
) -> tuple[OptimizedLogits, torch.Tensor]:
    """Export a checked static FP32 graph and return its dense eager reference.

    :param checkpoint: Path to a trained 1024×1024 SwinV2-T segmenter checkpoint.
    :param output: Final ONNX file.
    :return: Original eager logits wrapper and matching example input.
    """
    reference = OptimizedLogits(load_model(checkpoint)).eval()
    if (not isinstance(reference.model.encoder, SwinV2TinyEncoder)
            or reference.model.config.image_size != 1024
            or reference.model.tile_grid_size**2 < PRIMARY_TILES):
        raise ValueError("The optimized preset requires a 1024×1024 SwinV2-T checkpoint "
                         "with at least 192 tiles")
    model = load_model(checkpoint).eval()
    example = torch.zeros(1, 3, 1024, 1024, dtype=torch.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        directory = Path(temp)
        raw = directory / "raw.onnx"
        geometry = directory / "geometry.onnx"
        with torch.inference_mode():
            specialize(model, "cached", model.config.image_size)
            apply_folds(model, "gather-valid")
            torch.onnx.export(
                OptimizedLogits(model).eval(), (example,), raw, input_names=["image"],
                output_names=["logits"], opset_version=OPSET, dynamo=True, optimize=True,
                external_data=False,
            )
        folded = fold_static_data(onnx.load(raw))
        replace_group_norm(folded)
        onnx.save(folded, geometry)
        del folded
        prepare_folded_onnx(geometry, directory)
        (directory / "fp32.onnx").replace(output)
    return reference, example


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or default_output(args.checkpoint)
    export_optimized(args.checkpoint, output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
