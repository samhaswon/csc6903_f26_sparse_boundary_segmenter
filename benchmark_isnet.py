"""Benchmark IS-Net forward-pass speed in eager and compiled PyTorch modes."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import gc
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from benchmark import (
    BenchmarkResult,
    dataset_pairs,
    peak_memory_usage,
    print_result,
    reset_memory_peaks,
    synchronize,
)
from evaluate import paired_files
from evaluate_isnet import CHECKPOINT_PATH, DIS_DATA_DIR, IMAGE_SIZE, load_checkpoint_model


def prepare_image(image_path: Path, image_size: int, device: torch.device) -> torch.Tensor:
    """Prepare an input with the same resize and normalization as IS-Net evaluation.

    :param image_path: Source RGB image.
    :param image_size: Square input side length.
    :param device: Device receiving the input.
    :return: Batch-one float32 input normalized by subtracting 0.5.
    """
    with Image.open(image_path) as source:
        rgb = np.array(source.convert("RGB"))
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    tensor = F.interpolate(
        tensor.float(), size=(image_size, image_size), mode="bilinear", align_corners=False
    ).to(torch.uint8)
    return tensor.float().div_(255.0).sub_(0.5).to(device)


def execute_once(
    model: nn.Module, image: torch.Tensor, device: torch.device, use_amp: bool
) -> float:
    """Time a forward pass, waiting for asynchronous CUDA work to finish.

    :param model: Eager or compiled IS-Net in evaluation mode.
    :param image: Prepared batch-one input.
    :param device: Active inference device.
    :param use_amp: Enable BF16 autocast.
    :return: Synchronized elapsed seconds, including Python dispatch overhead.
    """
    synchronize(device)
    started = time.perf_counter()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
        output = model(image)
    synchronize(device)
    elapsed = time.perf_counter() - started
    del output
    return elapsed


def run_benchmark(
    model: nn.Module,
    pairs: Sequence[tuple[Path, Path]],
    device: torch.device,
    image_size: int,
    mode: str,
    warmup_iterations: int,
    use_amp: bool,
) -> BenchmarkResult:
    """Warm up on the first image, then measure one forward pass per selected image.

    :param model: Model to measure.
    :param pairs: Ordered image/mask pairs; masks are not loaded.
    :param device: Active inference device.
    :param image_size: Square model input side length.
    :param mode: Execution mode label.
    :param warmup_iterations: Untimed passes, including lazy compilation.
    :param use_amp: Enable BF16 autocast.
    :return: Warm-up duration and individual forward-pass timings.
    """
    reset_memory_peaks(device)
    with torch.inference_mode():
        warmup_image = prepare_image(pairs[0][0], image_size, device)
        synchronize(device)
        started = time.perf_counter()
        for _ in range(warmup_iterations):
            execute_once(model, warmup_image, device, use_amp)
        warmup_seconds = time.perf_counter() - started
        warmup_memory = peak_memory_usage(device)
        del warmup_image
        reset_memory_peaks(device)
        samples: list[float] = []
        for image_path, _ in tqdm(pairs, desc=f"IS-Net {mode}", unit="image"):
            image = prepare_image(image_path, image_size, device)
            samples.append(execute_once(model, image, device, use_amp))
            del image
    return BenchmarkResult(
        mode, warmup_seconds, tuple(samples), warmup_memory, peak_memory_usage(device)
    )


def parse_args() -> argparse.Namespace:
    """Parse benchmark settings without initializing CUDA or loading weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--dataset", choices=("dis5k", "dis-validation", "skin"), default="dis5k")
    parser.add_argument("--dis5k-root", type=Path, default=Path(DIS_DATA_DIR))
    parser.add_argument("--skin-root", type=Path, default=Path("/home/samuel/da/skindataset"))
    parser.add_argument("--skin-start", type=int, default=1276,
                        help="Inclusive skin split start (validation: 1134; test: 1276).")
    parser.add_argument("--skin-stop", type=int, default=1418,
                        help="Exclusive skin split stop (validation: 1276; test: 1418).")
    parser.add_argument("--size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--mode", choices=("both", "eager", "compiled"), default="both")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup-iterations", type=int, default=10)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--amp", action="store_true", help="Enable CUDA BF16 autocast.")
    args = parser.parse_args()
    if args.size < 1 or args.warmup_iterations < 1:
        parser.error("--size and --warmup-iterations must be positive")
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be positive")
    return args


def main() -> None:
    """Compare warmed-up IS-Net model execution with identical inputs and precision."""
    args = parse_args()
    device = torch.device(args.device)
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("--device must select CUDA or CPU")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; use --device cpu explicitly")
    if args.amp:
        if device.type != "cuda":
            raise ValueError("--amp requires CUDA")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("--amp requires CUDA BF16 support")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    if args.dataset == "dis-validation":
        directory = args.dis5k_root / "DIS-VD"
        pairs = paired_files(directory / "im", directory / "gt")
    else:
        pairs = dataset_pairs(
            args.dataset, args.dis5k_root, args.skin_root, args.skin_start, args.skin_stop
        )
    if args.max_images is not None:
        pairs = pairs[:args.max_images]
    modes = ("eager", "compiled") if args.mode == "both" else (args.mode,)
    print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
    print(f"Device: {device}; precision: {'BF16 autocast' if args.amp else 'FP32'}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
        print(
            f"TF32: matmul={torch.backends.cuda.matmul.allow_tf32}, "
            f"cuDNN={torch.backends.cudnn.allow_tf32}"
        )
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Dataset: {args.dataset}; images: {len(pairs)}; input: 1x3x{args.size}x{args.size}")
    print(
        "Timing includes the complete IS-Net forward pass and device synchronization. "
        "Image decoding, preprocessing, transfers, mask postprocessing, and warm-up "
        "are excluded. Compilation is included in the reported warm-up duration."
    )
    results: dict[str, BenchmarkResult] = {}
    for mode in modes:
        model = load_checkpoint_model(args.checkpoint).to(device).eval()
        benchmark_model: nn.Module = (
            torch.compile(model, dynamic=False) if mode == "compiled" else model
        )
        try:
            result = run_benchmark(
                benchmark_model, pairs, device, args.size, mode, args.warmup_iterations, args.amp
            )
            print_result(result)
            results[mode] = result
        finally:
            del benchmark_model, model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if len(results) == 2:
        eager_mean = statistics.fmean(results["eager"].sample_seconds)
        compiled_mean = statistics.fmean(results["compiled"].sample_seconds)
        print(f"\nCompiled speedup: {eager_mean / compiled_mean:.3f}x")


if __name__ == "__main__":
    main()
