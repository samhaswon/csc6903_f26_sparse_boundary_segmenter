"""Calibrate signed INT8 ONNX inference and compare CPU/CUDA and DIS-TE1 results."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import gc
import hashlib
import json
from pathlib import Path
import platform
import statistics
import tempfile
import time
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.calibrate import create_calibrator, save_tensors_data
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch
from tqdm import tqdm

from benchmark import prepare_image
from evaluate import MetricProcessPool, load_checkpoint_model, paired_files
from export_onnx import SegmentationLogits
from .runtime_onnx import lower_nonoverlapping_fold


def normalized_image(path: Path, image_size: int) -> np.ndarray:
    """Use the project's PyTorch bilinear evaluation preprocessing.

    :param path: Source RGB image.
    :param image_size: Square input resolution.
    :return: Contiguous normalized NCHW float32 array.
    """
    return np.ascontiguousarray(prepare_image(path, image_size, torch.device("cpu")).numpy())


def preprocess_model(source: Path, destination: Path, threads: int) -> None:
    """Fold constants and batch normalization while preserving attention epsilon.

    :param source: Exported ONNX model.
    :param destination: Optimized model with quantization preprocessing metadata.
    :param threads: CPU session thread count.
    """
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(destination)
    session = ort.InferenceSession(str(source), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    del session
    quant_pre_process(destination, destination, skip_optimization=True, skip_symbolic_shape=True)


class ImageCalibrationReader(CalibrationDataReader):
    """Stream calibration images without retaining full-resolution inputs."""

    def __init__(self, paths: Sequence[Path], image_size: int) -> None:
        self.paths: Sequence[Path] = paths
        self.image_size: int = image_size
        self.position: int = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.position == len(self.paths):
            return None
        path = self.paths[self.position]
        self.position += 1
        print(f"Calibration {self.position}/{len(self.paths)}: {path.name}", flush=True)
        return {"image": normalized_image(path, self.image_size)}

    def rewind(self) -> None:
        self.position = 0


def calibrate_model(
    model_path: Path, cache_path: Path, reader: CalibrationDataReader,
    providers: Sequence[str], threads: int,
) -> None:
    """Collect all image ranges with explicitly bounded CPU thread usage.

    :param model_path: Preprocessed FP32 ONNX model.
    :param cache_path: Destination for reusable calibration ranges.
    :param reader: Calibration input stream.
    :param providers: Execution providers for the augmented model.
    :param threads: Intra-operation CPU threads.
    """
    with tempfile.TemporaryDirectory(prefix="sbs-calibration-") as directory:
        augmented_path = Path(directory) / "augmented.onnx"
        calibrator = create_calibrator(
            model_path, ["Conv", "MatMul", "Gemm"],
            augmented_model_path=str(augmented_path),
            calibrate_method=CalibrationMethod.MinMax, providers=list(providers),
        )
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        calibrator.infer_session = ort.InferenceSession(
            str(augmented_path), sess_options=options, providers=list(providers),
        )
        calibrator.collect_data(reader)
        save_tensors_data(calibrator.compute_data(), cache_path)
        del calibrator


def make_session(
    path: Path, target: str, threads: int, profile_prefix: Path | None = None,
) -> ort.InferenceSession:
    """Create a session and require the requested execution provider.

    :param path: ONNX artifact.
    :param target: CPU or CUDA.
    :param threads: CPU intra-operation thread count.
    :param profile_prefix: Optional profiling filename prefix.
    :return: Initialized inference session.
    """
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if profile_prefix is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_prefix)
    if target == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this process")
        ort.preload_dlls(directory="")
        providers: list[Any] = [
            ("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=providers,
        disabled_optimizers=["QDQPropagationTransformer"],
    )
    required = "CUDAExecutionProvider" if target == "cuda" else "CPUExecutionProvider"
    if required not in session.get_providers():
        raise RuntimeError(f"{required} failed to initialize")
    return session


def summarize_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Convert metric curves to JSON scalar summaries.

    :param metrics: Results from the project's metric workers.
    :return: Scalar metrics with adaptive, mean, and maximum F/E values.
    """
    results = {name: float(value) for name, value in metrics.items()
               if name not in {"f_measure", "e_measure"}}
    for name in ("f_measure", "e_measure"):
        results[f"{name}_adaptive"] = float(metrics[name]["adp"])
        results[f"{name}_mean"] = float(np.mean(metrics[name]["curve"]))
        results[f"{name}_max"] = float(np.max(metrics[name]["curve"]))
    return results


def evaluate_session(
    session: ort.InferenceSession, pairs: Sequence[tuple[Path, Path]], image_size: int,
    include_hce: bool,
) -> dict[str, float]:
    """Evaluate binary masks resized to original ground-truth resolution.

    :param session: Model session.
    :param pairs: TE1 image and mask paths.
    :param image_size: Model input resolution.
    :param include_hce: Whether to calculate human correction effort.
    :return: Aggregate project metrics.
    """
    pool = MetricProcessPool(include_hce=include_hce)
    try:
        for image_path, mask_path in tqdm(pairs, desc="TE1", unit="image"):
            logits = session.run(["logits"], {"image": normalized_image(
                image_path, image_size)})[0]
            if not np.isfinite(logits).all():
                raise RuntimeError(f"Nonfinite logits for {image_path}")
            prediction = (logits[0, 0] > 0).astype(np.uint8) * 255
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Cannot read {mask_path}")
            prediction = cv2.resize(prediction, (mask.shape[1], mask.shape[0]),
                                    interpolation=cv2.INTER_LANCZOS4)
            pool.submit(prediction, mask)
        return summarize_metrics(pool.finish())
    except BaseException:
        for task_queue in pool.task_queues.values():
            task_queue.cancel_join_thread()
        pool.result_queue.cancel_join_thread()
        pool.terminate()
        raise


def benchmark_session(
    session: ort.InferenceSession, images: Sequence[np.ndarray], warmup: int, iterations: int,
) -> dict[str, Any]:
    """Measure synchronous host-input/host-output inference on several real images.

    :param session: Runtime session.
    :param images: Preprocessed inputs, excluded from timing.
    :param warmup: Untimed iterations.
    :param iterations: Timed iterations cycling through the inputs.
    :return: Raw samples and latency/throughput summaries.
    """
    for index in range(warmup):
        session.run(["logits"], {"image": images[index % len(images)]})
    samples: list[float] = []
    for index in range(iterations):
        started = time.perf_counter()
        session.run(["logits"], {"image": images[index % len(images)]})
        samples.append((time.perf_counter() - started) * 1000)
    mean_ms = statistics.fmean(samples)
    return {"samples_ms": samples, "mean_ms": mean_ms,
            "median_ms": statistics.median(samples), "images_per_second": 1000 / mean_ms}


def profile_session(session: ort.InferenceSession, image: np.ndarray) -> dict[str, Any]:
    """Record actual provider/operator placement separately from benchmark timing.

    :param session: Session with profiling enabled.
    :param image: Representative normalized input.
    :return: Provider/operator counts and the raw profile path.
    """
    output = session.run(["logits"], {"image": image})[0]
    if not np.isfinite(output).all():
        raise RuntimeError("Nonfinite logits during profiling")
    path = Path(session.end_profiling())
    events = json.loads(path.read_text())
    nodes = [event for event in events
             if event.get("cat") == "Node" and event.get("args", {}).get("provider")]
    counts = Counter((event["args"]["provider"], event["args"].get("op_name"))
                     for event in nodes)
    return {"path": str(path), "operators": [
        {"provider": provider, "operator": operator, "count": count}
        for (provider, operator), count in sorted(counts.items())
    ]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("/home/samuel/ai_data/DIS5K"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("onnx_perf/runtime_results/efficientvit_static_int8"))
    parser.add_argument("--stage", choices=("export", "quantize", "benchmark", "evaluate", "all"),
                        default="all")
    parser.add_argument("--calibration-samples", type=int, default=64)
    parser.add_argument("--calibration-provider", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--target", choices=("cpu", "cuda", "both"), default="both")
    parser.add_argument("--accuracy-provider", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--model", choices=("fp32", "qint8", "both"), default="both")
    parser.add_argument("--accuracy-model", choices=("fp32", "qint8", "both"), default="qint8")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--skip-hce", action="store_true")
    args = parser.parse_args()
    if min(args.calibration_samples, args.threads, args.iterations) < 1 or args.warmup < 0:
        parser.error("sample, thread, iteration counts must be positive; warmup nonnegative")
    if args.eval_limit is not None and args.eval_limit < 1:
        parser.error("eval-limit must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    float_path = args.output_dir / "best_fp32.onnx"
    int8_path = args.output_dir / "best_qint8.onnx"
    manifest_path = args.output_dir / "manifest.json"
    if args.stage in {"export", "all"}:
        model = load_checkpoint_model(args.checkpoint).eval()
        if str(model.config.encoder_architecture.value) != "efficientvit_b2":
            raise ValueError("Expected the EfficientViT-B2 checkpoint")
        raw_path = args.output_dir / "best_export.onnx"
        with args.checkpoint.open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
        manifest = {"checkpoint": str(args.checkpoint.resolve()), "sha256": checksum,
                    "image_size": model.config.image_size, "torch": torch.__version__,
                    "onnxruntime": ort.__version__, "platform": platform.platform()}
        example = torch.zeros(1, 3, model.config.image_size, model.config.image_size)
        torch.onnx.export(SegmentationLogits(model).eval(), (example,), raw_path,
                          input_names=["image"], output_names=["logits"], opset_version=21,
                          dynamo=True, external_data=False, optimize=False)
        prepared_path = args.output_dir / "best_prepared.onnx"
        preprocess_model(raw_path, prepared_path, args.threads)
        prepared = onnx.load(prepared_path)
        for node in list(prepared.graph.node):
            if node.op_type == "Constant" and len(node.attribute) == 1:
                attribute = node.attribute[0]
                if attribute.name == "value" and attribute.type == onnx.AttributeProto.TENSOR:
                    tensor = onnx.TensorProto()
                    tensor.CopyFrom(attribute.t)
                    tensor.name = node.output[0]
                    prepared.graph.initializer.append(tensor)
                    prepared.graph.node.remove(node)
        lowered = lower_nonoverlapping_fold(prepared)
        onnx.checker.check_model(lowered)
        lowered_path = args.output_dir / "best_lowered.onnx"
        onnx.save(lowered, lowered_path)
        preprocess_model(lowered_path, float_path, args.threads)
        pairs = paired_files(args.data_root / "DIS-TE1/im", args.data_root / "DIS-TE1/gt")
        image = normalized_image(pairs[0][0], model.config.image_size)
        with torch.inference_mode():
            reference = model(torch.from_numpy(image))["logits"].numpy()
        session = make_session(float_path, "cpu", args.threads)
        exported = session.run(["logits"], {"image": image})[0]
        manifest["export_validation"] = {
            "max_abs_error": float(np.abs(reference - exported).max()),
            "mean_abs_error": float(np.abs(reference - exported).mean()),
            "binary_disagreement": float(np.mean((reference > 0) != (exported > 0))),
        }
        if not np.isfinite(exported).all() or not np.allclose(
                exported, reference, atol=0.01, rtol=0.001):
            raise RuntimeError(f"Export validation failed: {manifest['export_validation']}")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest, indent=2), flush=True)
        del session, model
        gc.collect()
    manifest = json.loads(manifest_path.read_text())
    image_size = manifest["image_size"]
    if args.stage in {"quantize", "all"}:
        train_pairs = paired_files(args.data_root / "DIS-TR/im", args.data_root / "DIS-TR/gt")
        if args.calibration_samples > len(train_pairs):
            raise ValueError("Requested more calibration images than available")
        rng = np.random.default_rng(42)
        indices = sorted(rng.choice(len(train_pairs), args.calibration_samples, replace=False))
        paths = [train_pairs[index][0] for index in indices]
        manifest["calibration"] = {"seed": 42, "split": "DIS-TR", "samples": len(paths),
                                   "images": [str(path) for path in paths], "method": "MinMax",
                                   "provider": args.calibration_provider,
                                   "threads": args.threads,
                                   "activation": "QInt8 symmetric per-tensor",
                                   "weight": "QInt8 symmetric per-channel",
                                   "operators": ["Conv", "MatMul", "Gemm"]}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        providers = ["CPUExecutionProvider"]
        if args.calibration_provider == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA calibration requested but unavailable")
            ort.preload_dlls(directory="")
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        cache_path = args.output_dir / "calibration.json"
        calibrate_model(float_path, cache_path, ImageCalibrationReader(paths, image_size),
                        providers, args.threads)
        quantize_static(float_path, int8_path, None,
                        quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
                        weight_type=QuantType.QInt8, per_channel=True,
                        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                        calibrate_method=CalibrationMethod.MinMax,
                        calibration_providers=providers,
                        calibration_cache_path=cache_path,
                        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True})
        graph = onnx.load(int8_path)
        onnx.checker.check_model(graph)
        manifest["quantized_operators"] = dict(Counter(node.op_type for node in graph.graph.node))
        manifest["sizes_bytes"] = {"fp32": float_path.stat().st_size,
                                   "qint8": int8_path.stat().st_size}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print("Static signed INT8 artifact written", flush=True)
    pairs = paired_files(args.data_root / "DIS-TE1/im", args.data_root / "DIS-TE1/gt")
    models = [("fp32", float_path), ("qint8", int8_path)]
    if args.model != "both":
        models = [item for item in models if item[0] == args.model]
    if args.stage in {"benchmark", "all"}:
        targets = ("cpu", "cuda") if args.target == "both" else (args.target,)
        images = [normalized_image(path, image_size) for path, _ in pairs[:5]]
        for target in targets:
            for name, path in models:
                print(f"Benchmark {target} {name}", flush=True)
                session = make_session(path, target, args.threads,
                                       args.output_dir / f"profile_{target}_{name}")
                placement = profile_session(session, images[0])
                result = {"target": target, "model": name, "threads": args.threads,
                          "warmup": args.warmup, "iterations": args.iterations,
                          "input": [1, 3, image_size, image_size],
                          "io": "host input/output; preprocessing excluded",
                          "providers": session.get_providers(), "placement": placement,
                          "disabled_optimizers": ["QDQPropagationTransformer"],
                          "timing": benchmark_session(session, images, args.warmup,
                                                      args.iterations)}
                (args.output_dir / f"benchmark_{target}_{name}.json").write_text(
                    json.dumps(result, indent=2) + "\n")
                print(json.dumps(result["timing"], indent=2), flush=True)
                del session
                gc.collect()
    if args.stage in {"evaluate", "all"}:
        if args.eval_limit is not None:
            pairs = pairs[:args.eval_limit]
        accuracy_models = [("fp32", float_path), ("qint8", int8_path)]
        if args.accuracy_model != "both":
            accuracy_models = [item for item in accuracy_models if item[0] == args.accuracy_model]
        for name, path in accuracy_models:
            print(f"Evaluate {name}: {len(pairs)} TE1 images", flush=True)
            session = make_session(path, args.accuracy_provider, args.threads)
            results = {"model": name, "split": "DIS-TE1", "images": len(pairs),
                       "provider": args.accuracy_provider,
                       "metrics": evaluate_session(session, pairs, image_size,
                                                   include_hce=not args.skip_hce)}
            (args.output_dir / f"accuracy_{args.accuracy_provider}_{name}.json").write_text(
                json.dumps(results, indent=2) + "\n")
            print(json.dumps(results, indent=2), flush=True)
            del session
            gc.collect()


if __name__ == "__main__":
    main()
