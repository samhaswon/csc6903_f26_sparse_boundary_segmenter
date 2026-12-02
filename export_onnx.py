"""Export the newest Sparse Boundary Segmenter checkpoint to ONNX.

Examples:
    python export_onnx.py
    python export_onnx.py --checkpoint checkpoints/epoch_099.pt --output model.onnx
    python export_onnx.py --benchmark
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from model import ModelConfig, SparseBoundarySegmenter


class SegmentationLogits(nn.Module):
    """Expose the model's inference result as a single ONNX tensor output."""

    def __init__(self, model: SparseBoundarySegmenter) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        outputs = self.model(image)
        logits = outputs["logits"]
        if not isinstance(logits, torch.Tensor):
            raise TypeError("model logits must be a tensor")
        return logits


def latest_checkpoint(checkpoint_dir: Path) -> Path:
    checkpoints = [path for path in checkpoint_dir.glob("*.pt") if path.is_file()]
    if not checkpoints:
        raise FileNotFoundError(f"no .pt checkpoints found in {checkpoint_dir}")
    return max(checkpoints, key=lambda path: path.stat().st_mtime)


def checkpoint_state_dict(checkpoint: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    state_dict = checkpoint.get("model")
    if not isinstance(state_dict, Mapping):
        raise ValueError("checkpoint does not contain a model state dictionary")

    # ``torch.compile`` prefixes keys with ``_orig_mod.`` when its state dict is saved.
    return {
        key.removeprefix("_orig_mod."): value
        for key, value in state_dict.items()
        if isinstance(key, str) and isinstance(value, torch.Tensor)
    }


def load_model(checkpoint_path: Path) -> SparseBoundarySegmenter:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except (RuntimeError, OSError) as error:
        raise RuntimeError(
            f"could not read checkpoint {checkpoint_path}; ensure it was fully written"
        ) from error
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"checkpoint {checkpoint_path} is not a mapping")
    config = checkpoint.get("config")
    if not isinstance(config, ModelConfig):
        raise ValueError("checkpoint does not contain a ModelConfig")

    model = SparseBoundarySegmenter(config, load_pretrained_encoder=False)
    model.load_state_dict(checkpoint_state_dict(checkpoint), strict=True)
    return model.eval()


def print_benchmark_result(name: str, samples: list[float]) -> None:
    """Print latency and throughput for one execution backend.

    :param name: Human-readable backend name.
    :param samples: Measured execution times in seconds.
    """
    mean_seconds = statistics.fmean(samples)
    print(
        f"{name:<28} "
        f"mean {mean_seconds * 1_000:9.3f} ms  "
        f"median {statistics.median(samples) * 1_000:9.3f} ms  "
        f"{1.0 / mean_seconds:8.3f} images/s"
    )


def benchmark_pytorch(
    model: nn.Module,
    image: torch.Tensor,
    warmup_iterations: int,
    benchmark_iterations: int,
) -> None:
    """Benchmark eager FP32 PyTorch on CUDA when available, otherwise CPU.

    :param model: Export wrapper to benchmark.
    :param image: Example model input on CPU.
    :param warmup_iterations: Number of untimed executions.
    :param benchmark_iterations: Number of timed executions.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    device_image = image.to(device)

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with torch.inference_mode():
        for _ in range(warmup_iterations):
            _ = model(device_image)
        synchronize()

        samples: list[float] = []
        for _ in range(benchmark_iterations):
            synchronize()
            started = time.perf_counter()
            _ = model(device_image)
            synchronize()
            samples.append(time.perf_counter() - started)

    print_benchmark_result(f"PyTorch FP32 ({device.type})", samples)
    model.cpu()
    del device_image
    if device.type == "cuda":
        torch.cuda.empty_cache()


def benchmark_onnx_providers(
    model_path: Path,
    image: np.ndarray,
    warmup_iterations: int,
    benchmark_iterations: int,
) -> None:
    """Benchmark ONNX Runtime on CPU, CUDA, and TensorRT execution providers.

    :param model_path: Exported ONNX model.
    :param image: Contiguous NCHW float32 input.
    :param warmup_iterations: Number of untimed executions per provider.
    :param benchmark_iterations: Number of timed executions per provider.
    """
    try:
        import tensorrt

        _ = tensorrt.__version__
    except (ImportError, OSError):
        pass
    try:
        import onnxruntime as ort
    except ImportError:
        print("ONNX Runtime benchmarks skipped: onnxruntime is not installed")
        return

    available_providers = set(ort.get_available_providers())
    provider_configs = (
        ("ONNX Runtime CPU", "CPUExecutionProvider", ["CPUExecutionProvider"]),
        (
            "ONNX Runtime CUDA",
            "CUDAExecutionProvider",
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ),
        (
            "ONNX Runtime TensorRT",
            "TensorrtExecutionProvider",
            [
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ],
        ),
    )

    for name, required_provider, providers in provider_configs:
        if required_provider not in available_providers:
            print(f"{name:<28} skipped, {required_provider} is unavailable")
            continue
        enabled_providers = [
            provider for provider in providers if provider in available_providers
        ]
        try:
            if required_provider != "CPUExecutionProvider":
                ort.preload_dlls(directory="")
            session = ort.InferenceSession(model_path, providers=enabled_providers)
            if required_provider not in session.get_providers():
                print(f"{name:<28} skipped, provider failed to activate")
                continue
            input_name = session.get_inputs()[0].name
            for _ in range(warmup_iterations):
                session.run(None, {input_name: image})

            samples: list[float] = []
            for _ in range(benchmark_iterations):
                started = time.perf_counter()
                session.run(None, {input_name: image})
                samples.append(time.perf_counter() - started)
            print_benchmark_result(name, samples)
        except Exception as error:
            print(f"{name:<28} skipped, initialization or execution failed: {error}")


def run_performance_benchmark(
    model: nn.Module,
    model_path: Path,
    example_image: torch.Tensor,
    warmup_iterations: int,
    benchmark_iterations: int,
) -> None:
    """Run the opt-in PyTorch and ONNX Runtime performance comparison.

    :param model: Eager PyTorch model used as the baseline.
    :param model_path: Exported ONNX model path.
    :param example_image: Input shared by all backends.
    :param warmup_iterations: Number of untimed executions per backend.
    :param benchmark_iterations: Number of timed executions per backend.
    """
    print(
        f"\nPerformance benchmark: {warmup_iterations} warmups, "
        f"{benchmark_iterations} measured iterations"
    )
    print("Only synchronous model execution is timed; setup and warmup are excluded.")
    benchmark_pytorch(model, example_image, warmup_iterations, benchmark_iterations)
    onnx_image = np.ascontiguousarray(example_image.numpy())
    benchmark_onnx_providers(
        model_path,
        onnx_image,
        warmup_iterations,
        benchmark_iterations,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("baseline", "optimized"), default="baseline",
                        help="export the original graph or the static FP32 CUDA EP preset")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="checkpoint to export; defaults to the most recently modified .pt file",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints"),
        help="directory searched when --checkpoint is omitted (default: checkpoints)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output ONNX path; defaults to <checkpoint stem>.onnx",
    )
    parser.add_argument("--opset", type=int, default=21, help="ONNX opset version (default: 21)")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="benchmark PyTorch and ONNX Runtime CPU, CUDA, and TensorRT after export",
    )
    parser.add_argument(
        "--benchmark-warmup",
        type=int,
        default=5,
        help="untimed iterations per benchmark backend (default: 5)",
    )
    parser.add_argument(
        "--benchmark-iterations",
        type=int,
        default=20,
        help="timed iterations per benchmark backend (default: 20)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.benchmark_warmup < 0:
        raise ValueError("--benchmark-warmup cannot be negative")
    if args.benchmark_iterations < 1:
        raise ValueError("--benchmark-iterations must be at least 1")
    if args.preset == "optimized":
        from onnx_perf.optimized_export import DEFAULT_CHECKPOINT, OPSET, export_optimized
        from onnx_perf.optimized_export import default_output

        if args.opset != OPSET:
            raise ValueError(f"The optimized preset requires ONNX opset {OPSET}")
        checkpoint_path = args.checkpoint or DEFAULT_CHECKPOINT
        output_path = args.output or default_output(checkpoint_path)
        model, example_image = export_optimized(checkpoint_path, output_path)
        print(f"Wrote {output_path}")
        if args.benchmark:
            run_performance_benchmark(
                model, output_path, example_image, args.benchmark_warmup, args.benchmark_iterations,
            )
        return
    checkpoint_path = args.checkpoint or latest_checkpoint(args.checkpoint_dir)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    output_path = args.output or checkpoint_path.with_suffix(".onnx")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = SegmentationLogits(load_model(checkpoint_path)).eval()
    image_size = model.model.config.image_size
    example_image = torch.zeros(1, 3, image_size, image_size, dtype=torch.float32)

    print(f"Exporting {checkpoint_path} to {output_path} ({image_size}x{image_size})")
    torch.onnx.export(
        model,
        (example_image,),
        output_path,
        input_names=["image"],
        output_names=["logits"],
        opset_version=args.opset,
        dynamo=True,
        external_data=False,
    )
    print(f"Wrote {output_path}")
    if args.benchmark:
        run_performance_benchmark(
            model,
            output_path,
            example_image,
            args.benchmark_warmup,
            args.benchmark_iterations,
        )


if __name__ == "__main__":
    main()
