"""Run a small QAT experiment and export floating-point and INT8 ONNX models.

The default experiment intentionally uses only ten DIS5K training samples. It
fine-tunes fake-quantized Conv2d and Linear weights/activations, exports the
tuned floating-point model, creates a QDQ INT8 ONNX model, benchmarks both on
available CPU/GPU providers, and evaluates the quantized model on DIS-TE1.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import random
import statistics
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import FakeQuantize, MovingAverageMinMaxObserver
from torch.ao.quantization.fake_quantize import default_per_channel_weight_fake_quant
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from .paths import DEFAULT_CHECKPOINT, PERF_ROOT

import train
from data import IMAGENET_MEAN, IMAGENET_STD, PairedSegmentationDataset
from evaluate import MetricProcessPool, paired_files
from losses import FinalPredictionLoss, RefinementFocusedLoss, make_route_target
from model import ModelConfig, SparseBoundarySegmenter


DEFAULT_TRAIN_ROOT = Path("/home/samuel/ai_data/DIS5K/DIS-TR")
DEFAULT_EVAL_ROOT = Path("/home/samuel/ai_data/DIS5K")
DEFAULT_OUTPUT_DIR = PERF_ROOT / "quantized"
TRAIN_SAMPLE_LIMIT = 10


def activation_fake_quantizer() -> FakeQuantize:
    """Create an unsigned per-tensor activation fake quantizer."""
    return FakeQuantize(
        observer=MovingAverageMinMaxObserver,
        quant_min=0,
        quant_max=255,
        dtype=torch.quint8,
        qscheme=torch.per_tensor_affine,
        reduce_range=False,
    )


class QATConv2d(nn.Module):
    """Apply fake quantization to a Conv2d weight and output activation."""

    def __init__(self, module: nn.Conv2d) -> None:
        super().__init__()
        self.module = module
        self.weight_fake_quant = default_per_channel_weight_fake_quant()
        self.activation_fake_quant = activation_fake_quantizer()

    @property
    def weight(self) -> torch.Tensor:
        return self.module.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.module.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = F.conv2d(
            x,
            self.weight_fake_quant(self.module.weight),
            self.module.bias,
            self.module.stride,
            self.module.padding,
            self.module.dilation,
            self.module.groups,
        )
        return self.activation_fake_quant(output)


class QATLinear(nn.Module):
    """Apply fake quantization to a Linear weight and output activation."""

    def __init__(self, module: nn.Linear) -> None:
        super().__init__()
        self.module = module
        self.weight_fake_quant = default_per_channel_weight_fake_quant()
        self.activation_fake_quant = activation_fake_quantizer()

    @property
    def weight(self) -> torch.Tensor:
        return self.module.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.module.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = F.linear(
            x,
            self.weight_fake_quant(self.module.weight),
            self.module.bias,
        )
        return self.activation_fake_quant(output)


def add_fake_quantization(module: nn.Module) -> int:
    """Recursively replace Conv2d and Linear children with QAT wrappers.

    :param module: Root module to modify.
    :return: Number of wrapped modules.
    """
    wrapped_count = 0
    for name, child in tuple(module.named_children()):
        if isinstance(child, nn.Conv2d):
            setattr(module, name, QATConv2d(child))
            wrapped_count += 1
        elif isinstance(child, nn.Linear):
            setattr(module, name, QATLinear(child))
            wrapped_count += 1
        else:
            wrapped_count += add_fake_quantization(child)
    return wrapped_count


def remove_fake_quantization(module: nn.Module) -> None:
    """Restore wrapped Conv2d and Linear modules with their tuned weights.

    :param module: Root module to modify.
    """
    for name, child in tuple(module.named_children()):
        if isinstance(child, (QATConv2d, QATLinear)):
            setattr(module, name, child.module)
        else:
            remove_fake_quantization(child)


def clean_state_dict(state: object) -> dict[str, torch.Tensor]:
    """Validate and remove optional torch.compile prefixes."""
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint does not contain a model state dictionary")
    return {
        key.removeprefix("_orig_mod."): value
        for key, value in state.items()
        if isinstance(key, str) and isinstance(value, torch.Tensor)
    }


def load_checkpoint_model(checkpoint_path: Path) -> SparseBoundarySegmenter:
    """Load the current checkpoint format strictly."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"checkpoint {checkpoint_path} is not a mapping")
    config = checkpoint.get("config")
    if not isinstance(config, ModelConfig):
        raise ValueError("checkpoint does not contain a ModelConfig")
    model = SparseBoundarySegmenter(config, load_pretrained_encoder=False)
    model.load_state_dict(clean_state_dict(checkpoint.get("model")), strict=True)
    return model


def create_losses(
    device: torch.device,
) -> tuple[FinalPredictionLoss, RefinementFocusedLoss]:
    """Construct the normal training losses without changing their weights."""
    final_loss = FinalPredictionLoss(
        bce_weight=train.FINAL_BCE_WEIGHT,
        iou_weight=train.FINAL_IOU_WEIGHT,
        ssim_weight=train.FINAL_SSIM_WEIGHT,
        iou_smooth=train.IOU_SMOOTH,
        ssim_window_size=train.SSIM_WINDOW_SIZE,
        ssim_sigma=train.SSIM_SIGMA,
    ).to(device)
    refinement_loss = RefinementFocusedLoss(
        bce_weight=train.REFINEMENT_BCE_WEIGHT,
        ssim_weight=train.REFINEMENT_SSIM_WEIGHT,
        boundary_radius=train.BOUNDARY_RADIUS,
        region_dilation=train.REFINEMENT_REGION_DILATION,
        ssim_window_size=train.SSIM_WINDOW_SIZE,
        ssim_sigma=train.SSIM_SIGMA,
    ).to(device)
    return final_loss, refinement_loss


def qat_fit(
    model: SparseBoundarySegmenter,
    train_root: Path,
    device: torch.device,
    learning_rate: float,
) -> tuple[SparseBoundarySegmenter, list[np.ndarray]]:
    """Fine-tune fake-quantized modules on exactly ten samples."""
    dataset = PairedSegmentationDataset(
        str(train_root / "im"),
        str(train_root / "gt"),
        model.config.image_size,
        training=True,
    )
    if len(dataset) < TRAIN_SAMPLE_LIMIT:
        raise RuntimeError(
            f"QAT requires {TRAIN_SAMPLE_LIMIT} samples, but the dataset has {len(dataset)}"
        )
    subset = Subset(dataset, range(TRAIN_SAMPLE_LIMIT))
    loader = DataLoader(subset, batch_size=1, shuffle=False, num_workers=0)

    wrapped_count = add_fake_quantization(model)
    model.encoder.set_trainable_stages(())
    model = model.to(device).train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(parameters, lr=learning_rate, weight_decay=0.0)
    final_loss, refinement_loss = create_losses(device)
    calibration_inputs: list[np.ndarray] = []

    progress = tqdm(loader, desc="QAT (10 samples)", unit="sample")
    for image, mask in progress:
        calibration_inputs.append(image.numpy())
        image = image.to(device)
        mask = mask.to(device)
        forced_tiles = make_route_target(mask, model.config.output_tile_size)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(image, forced_tile_mask=forced_tiles)
        loss, metrics = train.compute_loss(
            outputs,
            mask,
            model.config.output_tile_size,
            final_loss,
            refinement_loss,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, train.GRAD_CLIP_NORM)
        optimizer.step()
        progress.set_postfix(loss=f"{metrics['total']:.4f}")

    print(f"QAT wrapped {wrapped_count} Conv2d/Linear modules")
    remove_fake_quantization(model)
    return model.cpu().eval(), calibration_inputs


class SegmentationLogits(nn.Module):
    """Expose final segmentation logits as the sole ONNX output."""

    def __init__(self, model: SparseBoundarySegmenter) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        logits = self.model(image)["logits"]
        if not isinstance(logits, torch.Tensor):
            raise TypeError("model logits must be a tensor")
        return logits


def export_float_onnx(model: SparseBoundarySegmenter, output_path: Path) -> None:
    """Export tuned floating-point weights to ONNX."""
    example = torch.zeros(1, 3, model.config.image_size, model.config.image_size)
    torch.onnx.export(
        SegmentationLogits(model).eval(),
        (example,),
        output_path,
        input_names=["image"],
        output_names=["logits"],
        opset_version=21,
        dynamo=True,
        external_data=False,
    )


class ArrayCalibrationReader(CalibrationDataReader):
    """Feed the ten QAT images to ONNX Runtime calibration."""

    def __init__(self, inputs: Sequence[np.ndarray]) -> None:
        self.inputs = inputs
        self.iterator: Iterator[dict[str, np.ndarray]] | None = None

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.iterator is None:
            self.iterator = iter({"image": image} for image in self.inputs)
        return next(self.iterator, None)

    def rewind(self) -> None:
        self.iterator = None


def export_int8_onnx(
    float_path: Path,
    int8_path: Path,
    calibration_inputs: Sequence[np.ndarray],
) -> None:
    """Create a mixed-precision QDQ INT8 ONNX model."""
    quantize_static(
        model_input=float_path,
        model_output=int8_path,
        calibration_data_reader=ArrayCalibrationReader(calibration_inputs),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
    )


def normalized_image(image_path: Path, image_size: int) -> np.ndarray:
    """Load one ImageNet-normalized NCHW input."""
    with Image.open(image_path) as source:
        image = np.asarray(source.convert("RGB"), dtype=np.float32)
    image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    image = image.transpose(2, 0, 1)[None] / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)
    return np.ascontiguousarray((image - mean) / std)


def create_session(model_path: Path, target: str) -> ort.InferenceSession | None:
    """Create a CPU or CUDA session, returning None when CUDA cannot initialize."""
    if target == "cpu":
        providers: list[str | tuple[str, dict[str, Any]]] = ["CPUExecutionProvider"]
    else:
        ort.preload_dlls(directory="")
        if not torch.cuda.is_available() or "CUDAExecutionProvider" not in (
            ort.get_available_providers()
        ):
            return None
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    try:
        session = ort.InferenceSession(model_path, providers=providers)
    except Exception as error:
        print(f"{target.upper()} session unavailable for {model_path.name}: {error}")
        return None
    if target == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
        return None
    return session


@dataclass(frozen=True)
class TimingResult:
    target: str
    model_name: str
    samples: tuple[float, ...]

    @property
    def mean_ms(self) -> float:
        return statistics.fmean(self.samples) * 1_000.0


def benchmark_session(
    session: ort.InferenceSession,
    image: np.ndarray,
    target: str,
    model_name: str,
    warmup: int,
    iterations: int,
) -> TimingResult:
    """Measure synchronous ONNX Runtime latency."""
    for _ in range(warmup):
        session.run(["logits"], {"image": image})
    samples = []
    for _ in range(iterations):
        started = time.perf_counter()
        session.run(["logits"], {"image": image})
        samples.append(time.perf_counter() - started)
    return TimingResult(target, model_name, tuple(samples))


def compare_speed(
    float_path: Path,
    int8_path: Path,
    image: np.ndarray,
    warmup: int,
    iterations: int,
) -> None:
    """Print float versus INT8 timing for CPU and CUDA when available."""
    for target in ("cpu", "cuda"):
        results: dict[str, TimingResult] = {}
        for model_name, model_path in (("float", float_path), ("int8", int8_path)):
            session = create_session(model_path, target)
            if session is None:
                continue
            results[model_name] = benchmark_session(
                session,
                image,
                target,
                model_name,
                warmup,
                iterations,
            )
        if set(results) != {"float", "int8"}:
            print(f"{target.upper()} comparison skipped because both sessions are unavailable")
            continue
        float_ms = results["float"].mean_ms
        int8_ms = results["int8"].mean_ms
        print(
            f"{target.upper()}: float={float_ms:.3f} ms, int8={int8_ms:.3f} ms, "
            f"speedup={float_ms / int8_ms:.3f}x"
        )


def evaluation_pairs(eval_root: Path, fold: str) -> list[tuple[Path, Path]]:
    """Resolve one DIS5K test fold or all four folds."""
    folds = range(1, 5) if fold == "all" else (int(fold),)
    pairs: list[tuple[Path, Path]] = []
    for fold_index in folds:
        root = eval_root / f"DIS-TE{fold_index}"
        pairs.extend(paired_files(root / "im", root / "gt"))
    return pairs


def evaluate_quantized(
    int8_path: Path,
    pairs: Sequence[tuple[Path, Path]],
    image_size: int,
    provider: str,
    include_hce: bool,
) -> None:
    """Evaluate quantized ONNX output with the project's segmentation metrics."""
    session = create_session(int8_path, provider)
    if session is None:
        raise RuntimeError(f"requested {provider} provider is unavailable")
    metric_pool = MetricProcessPool(include_hce=include_hce)
    try:
        for image_path, mask_path in tqdm(pairs, desc="INT8 evaluation", unit="image"):
            image = normalized_image(image_path, image_size)
            logits = session.run(["logits"], {"image": image})[0]
            prediction = (logits[0, 0] >= 0.0).astype(np.uint8) * 255
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"could not read mask: {mask_path}")
            prediction = cv2.resize(
                prediction,
                (mask.shape[1], mask.shape[0]),
                interpolation=cv2.INTER_LANCZOS4,
            )
            metric_pool.submit(prediction, mask)
        metrics = metric_pool.finish()
    except Exception:
        metric_pool.terminate()
        raise

    f_measure = metrics["f_measure"]
    e_measure = metrics["e_measure"]
    print(f"INT8 mIoU: {float(metrics['iou']):.8f}")
    print(f"INT8 mIoU@0.5: {float(metrics['iou_at']):.8f}")
    print(f"INT8 S-measure: {float(metrics['s_measure']):.8f}")
    print(
        "INT8 F-measure (adaptive/mean/max): "
        f"{f_measure['adp']:.8f} / {np.mean(f_measure['curve']):.8f} / "
        f"{np.max(f_measure['curve']):.8f}"
    )
    print(
        "INT8 E-measure (adaptive/mean/max): "
        f"{e_measure['adp']:.8f} / {np.mean(e_measure['curve']):.8f} / "
        f"{np.max(e_measure['curve']):.8f}"
    )
    print(f"INT8 MAE: {float(metrics['mae']):.8f}")
    if include_hce:
        print(f"INT8 HCE: {float(metrics['hce']):.1f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--qat-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--benchmark-iterations", type=int, default=5)
    parser.add_argument("--eval-fold", choices=("1", "2", "3", "4", "all"), default="1")
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--accuracy-provider", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--include-hce", action="store_true")
    parser.add_argument(
        "--skip-accuracy",
        action="store_true",
        help="skip quantized-model segmentation metrics while retaining export and benchmarks",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.qat_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA QAT was requested but CUDA is unavailable; use --qat-device cpu")
    if args.warmup < 0 or args.benchmark_iterations < 1:
        raise ValueError("warmup must be non-negative and benchmark iterations must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(train.SEED)
    np.random.seed(train.SEED)
    torch.manual_seed(train.SEED)

    device = torch.device(args.qat_device)
    model = load_checkpoint_model(args.checkpoint)
    model, calibration_inputs = qat_fit(model, args.train_root, device, args.learning_rate)

    qat_checkpoint = args.output_dir / "best_qat_10.pt"
    float_path = args.output_dir / "best_qat_10.onnx"
    int8_path = args.output_dir / "best_qat_10_int8.onnx"
    torch.save(
        {
            "model": model.state_dict(),
            "config": model.config,
            "source_checkpoint": str(args.checkpoint),
            "qat_samples": TRAIN_SAMPLE_LIMIT,
        },
        qat_checkpoint,
    )
    export_float_onnx(model, float_path)
    export_int8_onnx(float_path, int8_path, calibration_inputs)
    print(f"Wrote QAT checkpoint: {qat_checkpoint}")
    print(f"Wrote float ONNX: {float_path} ({float_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Wrote INT8 ONNX: {int8_path} ({int8_path.stat().st_size / 1e6:.1f} MB)")

    compare_speed(
        float_path,
        int8_path,
        calibration_inputs[0],
        args.warmup,
        args.benchmark_iterations,
    )
    if args.skip_accuracy:
        print("INT8 accuracy evaluation skipped by --skip-accuracy")
        return

    pairs = evaluation_pairs(args.eval_root, args.eval_fold)
    if args.eval_limit is not None:
        if args.eval_limit < 1:
            raise ValueError("--eval-limit must be positive")
        pairs = pairs[:args.eval_limit]
    evaluate_quantized(
        int8_path,
        pairs,
        model.config.image_size,
        args.accuracy_provider,
        args.include_hce,
    )


if __name__ == "__main__":
    main()
