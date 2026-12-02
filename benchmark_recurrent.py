"""Benchmark recurrent SparseBoundarySegmenter inference on CUDA."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

from benchmark import (
    DEFAULT_DIS5K_ROOT,
    DEFAULT_SKIN_ROOT,
    BenchmarkResult,
    dataset_pairs,
    load_checkpoint_model,
    peak_memory_usage,
    print_result,
    reset_memory_peaks,
)
from data import IMAGENET_MEAN, IMAGENET_STD
from evaluate_recurrent import (
    MAX_REFINE_FRACTION,
    OUTPUT_IMAGE_SIZE,
    RESOLUTION_STEPS,
    TILE_BATCH_SIZE,
    recurrent_core,
    refine_resolution,
    resolution_sizes,
)
from model import SparseBoundarySegmenter


PRECISIONS = ("fp32", "amp-fp16", "static-fp16")


def prepare_inputs(
    image_path: Path,
    sizes: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, ...]:
    """Prepare GPU RGB inputs for all resolutions used by one prediction.

    :param image_path: Source image.
    :param sizes: Core resolution followed by recurrent resolutions.
    :param device: CUDA device receiving the inputs.
    :param dtype: Model input dtype after FP32 preprocessing.
    :return: Normalized RGB tensors in resolution order.
    """
    with Image.open(image_path) as image:
        pixels = np.array(image.convert("RGB"))
    rgb = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    mean = rgb.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = rgb.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    core_size, *recurrent_sizes = sizes
    core = F.interpolate(rgb, (core_size, core_size), mode="bilinear", align_corners=False)
    inputs = [core.sub_(mean).div_(std).to(device=device, dtype=dtype)]
    rgb.sub_(mean).div_(std)
    for size in recurrent_sizes:
        resized = F.interpolate(rgb, (size, size), mode="bilinear", align_corners=False)
        inputs.append(resized.to(device=device, dtype=dtype))
    return tuple(inputs)


@torch.inference_mode()
def run_benchmark(
    model: SparseBoundarySegmenter,
    images: Sequence[Path],
    sizes: Sequence[int],
    device: torch.device,
    precision: str,
    warmup_iterations: int,
    fraction: float,
    batch_size: int,
    execution: str,
) -> BenchmarkResult:
    """Measure synchronized latency for a core pass and all recurrent passes.

    :param model: Model on the active CUDA device.
    :param images: Source images to time.
    :param sizes: Core resolution followed by recurrent resolutions.
    :param device: Active CUDA device.
    :param precision: Requested execution precision.
    :param warmup_iterations: Number of warm-up predictions on the first image.
    :param fraction: Fraction of tiles selected at each recurrent resolution.
    :param batch_size: Maximum tile count per recurrent refiner call.
    :param execution: Label for the eager or compiled encoder case.
    :return: Per-image latencies, warm-up duration, and CUDA memory peaks.
    """
    use_amp = precision == "amp-fp16"
    dtype = torch.float16 if precision == "static-fp16" else torch.float32
    mode = f"{device} {precision} recurrent ({execution})"

    def time_prediction(inputs: tuple[torch.Tensor, ...]) -> float:
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits, _, semantic, context, router, _ = recurrent_core(model, inputs[0])
            for size, rgb in zip(sizes[1:], inputs[1:]):
                logits, _ = refine_resolution(
                    model, rgb, logits, semantic, context, router, size, fraction, batch_size
                )
        torch.cuda.synchronize(device)
        return time.perf_counter() - started

    reset_memory_peaks(device)
    warmup_inputs = prepare_inputs(images[0], sizes, device, dtype)
    warmup_seconds = sum(time_prediction(warmup_inputs) for _ in range(warmup_iterations))
    warmup_memory = peak_memory_usage(device)
    del warmup_inputs
    reset_memory_peaks(device)

    sample_seconds: list[float] = []
    for image_path in tqdm(images, desc=mode, unit="image"):
        inputs = prepare_inputs(image_path, sizes, device, dtype)
        sample_seconds.append(time_prediction(inputs))
        del inputs
    return BenchmarkResult(
        mode, warmup_seconds, tuple(sample_seconds), warmup_memory, peak_memory_usage(device)
    )


def main() -> None:
    """Parse options and measure the selected CUDA inference precisions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--dataset", choices=("dis5k", "skin"), default="dis5k")
    parser.add_argument("--dis5k-root", type=Path, default=DEFAULT_DIS5K_ROOT)
    parser.add_argument("--skin-root", type=Path, default=DEFAULT_SKIN_ROOT)
    parser.add_argument("--skin-start", type=int, default=1276)
    parser.add_argument("--skin-stop", type=int, default=1418)
    parser.add_argument("--device", default="cuda", help="CUDA device, such as cuda or cuda:0.")
    parser.add_argument("--precision", choices=("all", *PRECISIONS), default="all")
    parser.add_argument(
        "--mode", choices=("eager", "compiled"), default="eager",
        help="Compiled mode compiles the encoder only.",
    )
    parser.add_argument(
        "--max-images", type=int, default=200, help="Measure only the first N selected images.",
    )
    parser.add_argument("--warmup-iterations", type=int, default=3)
    parser.add_argument("--output-size", type=int, default=OUTPUT_IMAGE_SIZE)
    parser.add_argument("--steps", type=int, default=RESOLUTION_STEPS)
    parser.add_argument("--fraction", type=float, default=MAX_REFINE_FRACTION)
    parser.add_argument("--tile-batch-size", type=int, default=TILE_BATCH_SIZE)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("--device must specify a CUDA device")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.warmup_iterations < 1 or args.tile_batch_size < 1:
        parser.error("--warmup-iterations and --tile-batch-size must be positive")
    if args.max_images < 1:
        parser.error("--max-images must be positive")
    if not 0.0 <= args.fraction <= 1.0:
        parser.error("--fraction must be in [0, 1]")

    pairs = dataset_pairs(
        args.dataset, args.dis5k_root, args.skin_root, args.skin_start, args.skin_stop
    )
    images = [image_path for image_path, _ in pairs[:args.max_images]]
    precisions = PRECISIONS if args.precision == "all" else (args.precision,)
    print(f"Dataset: {args.dataset} ({len(images):,} images)")
    print(f"Checkpoint: {args.checkpoint}")
    print(
        "Timing covers the core and recurrent passes through final logits. "
        "Images are decoded, resized, normalized, and uploaded before timing."
    )

    torch.backends.cudnn.benchmark = True
    for precision in precisions:
        use_amp = precision == "amp-fp16"
        dtype = torch.float16 if precision == "static-fp16" else torch.float32
        torch.set_float32_matmul_precision("medium" if use_amp else "highest")
        torch.backends.cuda.matmul.allow_tf32 = use_amp
        torch.backends.cudnn.allow_tf32 = use_amp
        model = load_checkpoint_model(args.checkpoint)
        core_size = model.config.image_size
        try:
            sizes = [core_size, *resolution_sizes(
                core_size, args.output_size, args.steps, model.config.output_tile_size
            )]
        except ValueError as exc:
            parser.error(str(exc))
        print(
            f"Resolutions: {sizes}, recurrent tile fraction: {args.fraction}, "
            f"tile batch size: {args.tile_batch_size}"
        )
        model.to(device=device, dtype=dtype).eval()
        execution = "eager"
        if args.mode == "compiled":
            model.encoder = torch.compile(model.encoder)
            execution = "compiled encoder"
        result = run_benchmark(
            model, images, sizes, device, precision, args.warmup_iterations,
            args.fraction, args.tile_batch_size, execution,
        )
        print_result(result)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
