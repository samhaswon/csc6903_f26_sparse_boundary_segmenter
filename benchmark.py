from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import gc
from itertools import product
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from data import IMAGENET_MEAN, IMAGENET_STD
from model import ModelConfig, SparseBoundarySegmenter


DEFAULT_DIS5K_ROOT = Path("/home/samuel/ai_data/DIS5K")
# DEFAULT_DIS5K_ROOT = Path(".")
DEFAULT_SKIN_ROOT = Path("/home/samuel/da/skindataset")


@dataclass(frozen=True)
class GPUMemoryUsage:
    """Peak process-local PyTorch CUDA allocator usage, in bytes."""

    allocated_bytes: int
    reserved_bytes: int


@dataclass(frozen=True)
class CPUMemoryUsage:
    """Process resident RAM snapshot and lifetime high-water mark, in bytes."""

    resident_bytes: int
    lifetime_peak_resident_bytes: int


@dataclass(frozen=True)
class BenchmarkResult:
    """Timing summary for one model execution mode."""

    mode: str
    warmup_seconds: float
    sample_seconds: tuple[float, ...]
    warmup_memory: GPUMemoryUsage | CPUMemoryUsage | None = None
    inference_memory: GPUMemoryUsage | CPUMemoryUsage | None = None

    @property
    def total_seconds(self) -> float:
        return sum(self.sample_seconds)


def paired_files(image_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    """Return image and mask paths paired by filename stem.

    :param image_dir: Directory containing source images.
    :param mask_dir: Directory containing ground-truth masks.
    :return: Sorted image/mask pairs.
    """

    def files_by_stem(directory: Path) -> dict[str, Path]:
        if not directory.is_dir():
            raise FileNotFoundError(f"dataset directory does not exist: {directory}")
        paths: dict[str, Path] = {}
        for path in directory.iterdir():
            if not path.is_file():
                continue
            if path.stem in paths:
                raise ValueError(f"duplicate basename {path.stem!r} in {directory}")
            paths[path.stem] = path
        return paths

    images = files_by_stem(image_dir)
    masks = files_by_stem(mask_dir)
    basenames = sorted(images.keys() & masks.keys())
    if not basenames:
        raise RuntimeError(f"no image/mask pairs found in {image_dir} and {mask_dir}")
    return [(images[name], masks[name]) for name in basenames]


def dataset_pairs(
    dataset: str,
    dis5k_root: Path,
    skin_root: Path,
    skin_start: int | None,
    skin_stop: int | None,
) -> list[tuple[Path, Path]]:
    """Resolve the evaluation pairs for the requested dataset.

    :param dataset: Either ``dis5k`` or ``skin``.
    :param dis5k_root: Root containing DIS-TE1 through DIS-TE4.
    :param skin_root: Root containing skin ``images`` and ``masks`` directories.
    :param skin_start: Optional inclusive skin split index.
    :param skin_stop: Optional exclusive skin split index.
    :return: Ordered evaluation pairs.
    """
    if dataset == "skin":
        pairs = paired_files(skin_root / "images", skin_root / "masks")
        pairs = pairs[slice(skin_start, skin_stop)]
        if not pairs:
            raise RuntimeError("the configured skin dataset slice contains no pairs")
        return pairs

    pairs: list[tuple[Path, Path]] = []
    for subset in ("DIS-TE1", "DIS-TE2", "DIS-TE3", "DIS-TE4"):
        subset_root = dis5k_root / subset
        pairs.extend(paired_files(subset_root / "im", subset_root / "gt"))
    return pairs


def load_checkpoint_model(checkpoint_path: Path) -> SparseBoundarySegmenter:
    """Load an uncompiled model from a training checkpoint.

    :param checkpoint_path: Checkpoint containing ``config`` and ``model`` entries.
    :return: Model with restored weights.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"checkpoint {checkpoint_path} is not a mapping")
    config = checkpoint.get("config")
    state_dict = checkpoint.get("model")
    if not isinstance(config, ModelConfig):
        raise ValueError("checkpoint does not contain a ModelConfig")
    if not isinstance(state_dict, Mapping):
        raise ValueError("checkpoint does not contain a model state dictionary")
    weights = {
        key.removeprefix("_orig_mod."): value
        for key, value in state_dict.items()
        if isinstance(key, str) and isinstance(value, torch.Tensor)
    }
    model = SparseBoundarySegmenter(config, load_pretrained_encoder=False)
    model.load_state_dict(weights, strict=True)
    return model


def prepare_image(
    image_path: Path,
    image_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Load and normalize one image outside the timed model region.

    :param image_path: Source image path.
    :param image_size: Square input side expected by the model.
    :param device: Device receiving the prepared tensor.
    :param dtype: Floating-point input dtype after normalization.
    :return: Normalized tensor with a batch dimension.
    """
    with Image.open(image_path) as source_image:
        image = np.asarray(source_image.convert("RGB"), dtype=np.float32).copy()
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    tensor = F.interpolate(tensor, image_size, mode="bilinear", align_corners=False)
    tensor = tensor.div_(255.0)
    mean = tensor.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = tensor.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return tensor.sub_(mean).div_(std).to(device=device, dtype=dtype)


def synchronize(device: torch.device) -> None:
    """Wait for queued device work when the backend is asynchronous.

    :param device: Active inference device.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_memory_peaks(device: torch.device) -> None:
    """Reset process-local CUDA memory peaks without freeing the allocator cache.

    :param device: Active inference device; CPU is a no-op.
    """
    if device.type == "cuda":
        synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_usage(device: torch.device) -> GPUMemoryUsage | CPUMemoryUsage:
    """Read CUDA allocator peaks or a CPU process RAM snapshot.

    :param device: Active inference device.
    :return: CUDA phase peaks or current/lifetime-peak CPU resident memory.
    """
    if device.type == "cpu":
        status = Path("/proc/self/status").read_text()
        fields = dict(line.split(":", 1) for line in status.splitlines())
        return CPUMemoryUsage(
            resident_bytes=int(fields["VmRSS"].split()[0]) * 1024,
            lifetime_peak_resident_bytes=int(fields["VmHWM"].split()[0]) * 1024,
        )
    if device.type != "cuda":
        raise ValueError(f"unsupported memory reporting device: {device}")
    return GPUMemoryUsage(
        allocated_bytes=torch.cuda.max_memory_allocated(device),
        reserved_bytes=torch.cuda.max_memory_reserved(device),
    )


def execute_once(
    model: nn.Module,
    image: torch.Tensor,
    device: torch.device,
    use_amp: bool,
) -> float:
    """Execute and synchronously time one model forward pass.

    :param model: Eager or compiled segmentation model.
    :param image: Prepared model input.
    :param device: Active inference device.
    :param use_amp: Whether to use float16 autocast.
    :return: Synchronized elapsed seconds.
    """
    synchronize(device)
    started = time.perf_counter()
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        output = model(image, logits_only=True)
        _ = output["logits"]
    synchronize(device)
    return time.perf_counter() - started


def run_benchmark(
    model: nn.Module,
    pairs: Sequence[tuple[Path, Path]],
    device: torch.device,
    image_size: int,
    mode: str,
    warmup_iterations: int,
    use_amp: bool,
    input_dtype: torch.dtype = torch.float32,
) -> BenchmarkResult:
    """Warm up and time every selected image once.

    :param model: Model to measure.
    :param pairs: Evaluation image/mask pairs.
    :param device: Active inference device.
    :param image_size: Square model input side.
    :param mode: Human-readable execution mode.
    :param warmup_iterations: Untimed executions before measurement.
    :param use_amp: Whether to use float16 autocast.
    :param input_dtype: Input dtype, matching the weights for static FP16.
    :return: Timing samples and warm-up duration.
    """
    reset_memory_peaks(device)
    warmup_image = prepare_image(pairs[0][0], image_size, device, input_dtype)
    warmup_started = time.perf_counter()
    with torch.inference_mode():
        for _ in range(warmup_iterations):
            execute_once(model, warmup_image, device, use_amp)
    warmup_seconds = time.perf_counter() - warmup_started
    warmup_memory = peak_memory_usage(device)
    del warmup_image
    reset_memory_peaks(device)

    sample_seconds: list[float] = []
    with torch.inference_mode():
        for image_path, _ in tqdm(pairs, desc=mode, unit="image"):
            image = prepare_image(image_path, image_size, device, input_dtype)
            sample_seconds.append(execute_once(model, image, device, use_amp))
            del image
    return BenchmarkResult(
        mode, warmup_seconds, tuple(sample_seconds), warmup_memory, peak_memory_usage(device)
    )


def percentile(values: Sequence[float], fraction: float) -> float:
    """Return a linearly interpolated percentile.

    :param values: Numeric observations.
    :param fraction: Quantile in the inclusive range zero through one.
    :return: Interpolated percentile.
    """
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def print_result(result: BenchmarkResult) -> None:
    """Print one benchmark summary.

    :param result: Completed benchmark result.
    """
    samples = result.sample_seconds
    mean_seconds = statistics.fmean(samples)
    print(f"\n{result.mode}")
    print(f"  images:          {len(samples):,}")
    print(f"  warm-up:         {result.warmup_seconds:.3f} s")
    print(f"  model total:     {result.total_seconds:.3f} s")
    print(f"  mean latency:    {mean_seconds * 1_000:.3f} ms/image")
    print(f"  median latency:  {statistics.median(samples) * 1_000:.3f} ms/image")
    print(f"  p95 latency:     {percentile(samples, 0.95) * 1_000:.3f} ms/image")
    print(f"  throughput:      {1.0 / mean_seconds:.3f} images/s")
    if isinstance(result.inference_memory, CPUMemoryUsage):
        for phase, memory in (
            ("warm-up", result.warmup_memory), ("inference", result.inference_memory)
        ):
            if isinstance(memory, CPUMemoryUsage):
                print(f"  {phase} process RSS: {memory.resident_bytes / 2**20:.1f} MiB")
        lifetime_peak = result.inference_memory.lifetime_peak_resident_bytes
        print(f"  process lifetime peak RSS: {lifetime_peak / 2**20:.1f} MiB")
        print(
            "  CPU RSS is resident RAM for the benchmark process, including model weights, "
            "inputs, runtime/compiler state and retained allocations. Phase values are "
            "end-of-phase snapshots; the lifetime peak includes earlier cases in this process. "
            "Compiler subprocess memory is excluded."
        )
    elif result.inference_memory is None:
        print("  Memory:          unavailable")
    else:
        for phase, memory in (
            ("warm-up", result.warmup_memory), ("inference", result.inference_memory)
        ):
            if isinstance(memory, GPUMemoryUsage):
                print(f"  {phase} peak allocated: {memory.allocated_bytes / 2**20:.1f} MiB")
                print(f"  {phase} peak reserved:  {memory.reserved_bytes / 2**20:.1f} MiB")
        print(
            "  Memory is process-local PyTorch allocator usage, including model weights, "
            "inputs, outputs, and compiled graph pools. Reserved memory includes cached "
            "blocks from warm-up; CUDA context and external allocations are excluded."
        )


def parse_args() -> argparse.Namespace:
    """Parse command-line benchmark configuration."""
    parser = argparse.ArgumentParser(
        description="Benchmark SparseBoundarySegmenter on DIS5K or the skin dataset.",
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--dataset", choices=("dis5k", "skin"), default="dis5k")
    parser.add_argument("--dis5k-root", type=Path, default=DEFAULT_DIS5K_ROOT)
    parser.add_argument("--skin-root", type=Path, default=DEFAULT_SKIN_ROOT)
    parser.add_argument("--skin-start", type=int, default=1276,
                        help="Inclusive skin split start (validation: 1134; test: 1276).")
    parser.add_argument("--skin-stop", type=int, default=1418,
                        help="Exclusive skin split stop (validation: 1276; test: 1418).")
    parser.add_argument("--mode", choices=("both", "eager", "compiled"), default="both")
    parser.add_argument(
        "--device", default="all",
        help="Default: CPU and available CUDA. Use cpu, cuda, or cuda:N for one device.",
    )
    parser.add_argument("--warmup-iterations", type=int, default=3)
    parser.add_argument("--max-images", type=int, help="Measure only the first N selected images.")
    parser.add_argument(
        "--cpu-simdlen", type=int, choices=(0, 1, 256, 512), default=1,
        help="CPU Inductor SIMD width: 1 works around SwinV2 codegen failures; "
             "0 restores native selection. Scalar code can be slower.",
    )
    parser.add_argument(
        "--cpu-max-fusion-size", type=int, default=1,
        help="CPU Inductor fusion limit: 1 avoids a refinement output mismatch; "
             "64 restores the installed PyTorch default.",
    )
    precision_group = parser.add_mutually_exclusive_group()
    precision_group.add_argument(
        "--precision",
        choices=("all", "fp32", "amp-fp16", "static-fp16"),
        default="all",
        help="Default: all three precisions on CUDA, FP32 on CPU.",
    )
    precision_group.add_argument(
        "--amp", action="store_true", help="Alias for --precision amp-fp16.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the requested execution-time benchmarks."""
    args = parse_args()
    if args.cpu_max_fusion_size < 1:
        raise ValueError("--cpu-max-fusion-size must be at least 1")
    if args.warmup_iterations < 1:
        raise ValueError("--warmup-iterations must be at least 1")
    if args.max_images is not None and args.max_images < 1:
        raise ValueError("--max-images must be at least 1")
    if args.device == "all":
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        else:
            print("CUDA is unavailable; running CPU benchmarks only.")
    else:
        devices = [torch.device(args.device)]
    for device in devices:
        if device.type not in ("cpu", "cuda"):
            raise ValueError("benchmark devices must be CPU or CUDA")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
    precision = "amp-fp16" if args.amp else args.precision
    if precision in ("amp-fp16", "static-fp16") and args.device != "all":
        if devices[0].type != "cuda":
            raise ValueError("FP16 benchmark modes require a CUDA device")
    cases: list[tuple[torch.device, str]] = []
    for device in devices:
        precisions = (
            ("fp32",) if device.type == "cpu"
            else ("fp32", "amp-fp16", "static-fp16") if precision == "all"
            else (precision,)
        )
        cases.extend((device, case_precision) for case_precision in precisions)
    if any(device.type == "cuda" for device in devices):
        torch.backends.cudnn.benchmark = True

    pairs = dataset_pairs(
        args.dataset,
        args.dis5k_root,
        args.skin_root,
        args.skin_start,
        args.skin_stop,
    )
    pairs = pairs[:args.max_images]
    modes = ("eager", "compiled") if args.mode == "both" else (args.mode,)
    print(f"Dataset: {args.dataset} ({len(pairs):,} images)")
    print(f"Checkpoint: {args.checkpoint}")
    print("Cases: " + ", ".join(f"{device} {precision}" for device, precision in cases))
    print(
        "Only synchronized logits-only model execution is timed; image decoding and preprocessing "
        "are excluded."
    )

    results: dict[tuple[str, str, str], BenchmarkResult] = {}
    for (device, precision), mode in product(cases, modes):
        use_amp = precision == "amp-fp16"
        input_dtype = torch.float16 if precision == "static-fp16" else torch.float32
        if device.type == "cuda":
            torch.set_float32_matmul_precision("medium" if use_amp else "highest")
            torch.backends.cuda.matmul.allow_tf32 = use_amp
            torch.backends.cudnn.allow_tf32 = use_amp
            torch.backends.cudnn.benchmark = True
        model = load_checkpoint_model(args.checkpoint).to(device=device, dtype=input_dtype).eval()
        image_size = model.config.image_size
        benchmark_model: nn.Module = model
        execution = mode
        if mode == "compiled":
            if device.type == "cpu":
                simdlen = args.cpu_simdlen or None
                print(
                    f"CPU Inductor SIMD width: {simdlen or 'native'}; "
                    f"maximum fusion size: {args.cpu_max_fusion_size}"
                )
                benchmark_model = torch.compile(
                    model,
                    options={
                        "cpp.simdlen": simdlen,
                        "max_fusion_size": args.cpu_max_fusion_size,
                    },
                )
            else:
                model.encoder = torch.compile(model.encoder)
                execution = "compiled encoder"
        result = run_benchmark(
            benchmark_model,
            pairs,
            device,
            image_size,
            f"{device.type.upper()} {precision} {execution}",
            args.warmup_iterations,
            use_amp,
            input_dtype,
        )
        print_result(result)
        results[str(device), precision, mode] = result
        del benchmark_model, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.mode == "both":
        for device, precision in cases:
            eager_mean = statistics.fmean(results[str(device), precision, "eager"].sample_seconds)
            compiled_mean = statistics.fmean(results[str(device), precision, "compiled"].sample_seconds)
            speedup = eager_mean / compiled_mean
            scope = "compiled encoder" if device.type == "cuda" else "compiled"
            print(f"\n{device} {precision} {scope} speedup: {speedup:.3f}x")


if __name__ == "__main__":
    main()
