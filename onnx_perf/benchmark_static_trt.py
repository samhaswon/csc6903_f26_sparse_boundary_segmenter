"""Benchmark the saved FP32 and static QInt8 EfficientViT models through TensorRT EP."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from evaluate import paired_files
from .quantize_static import benchmark_session, make_session, normalized_image, profile_session
from .runtime_onnx import preload_libraries


def inspect_engines(directory: Path) -> list[dict[str, Any]]:
    """Save available TensorRT layer information without allocating execution contexts.

    :param directory: Engine cache for one model.
    :return: Engine paths and layer precision information when available.
    """
    import tensorrt as trt

    summaries: list[dict[str, Any]] = []
    logger = trt.Logger(trt.Logger.WARNING)
    with trt.Runtime(logger) as runtime:
        for path in sorted(directory.rglob("*.engine")):
            engine = runtime.deserialize_cuda_engine(path.read_bytes())
            if engine is None:
                raise RuntimeError(f"Cannot deserialize {path}")
            inspector = engine.create_engine_inspector()
            information = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
            inspector_path = path.with_suffix(".layers.json")
            inspector_path.write_text(information + "\n")
            data = json.loads(information)
            layers = data.get("Layers", []) if isinstance(data, dict) else []
            formats = Counter(
                tensor.get("Format/Datatype", "unknown")
                for layer in layers if isinstance(layer, dict) for key in ("Inputs", "Outputs")
                for tensor in layer.get(key, [])
                if isinstance(tensor, dict)
            )
            summaries.append({"path": str(path), "bytes": path.stat().st_size,
                              "layers": engine.num_layers, "inspector": str(inspector_path),
                              "tensor_formats": dict(formats),
                              "profiling_verbosity": str(engine.profiling_verbosity)})
            del inspector, engine
    return summaries


def verify_cached_models(
    root: Path, images: list[np.ndarray], threads: int, model_names: tuple[str, ...],
) -> None:
    """Inspect cached engines and capture actual GPU kernels outside benchmark timing.

    :param root: Directory containing benchmark reports and engine caches.
    :param images: Real inputs used for the benchmark.
    :param threads: CPU intra-operation thread count.
    :param model_names: Saved benchmark models to verify.
    """
    for name in model_names:
        report_path = root / f"benchmark_tensorrt_{name}.json"
        report = json.loads(report_path.read_text())
        if "error" in report:
            continue
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            report["path"], sess_options=options,
            providers=[("TensorrtExecutionProvider", report["trt_options"]),
                       ("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"],
            disabled_optimizers=["QDQPropagationTransformer"],
        )
        output = session.run(["logits"], {"image": images[0]})[0]
        trace_path = root / f"tensorrt_{name}" / "cuda_kernels.json"
        try:
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as trace:
                session.run(["logits"], {"image": images[0]})
                torch.cuda.synchronize()
            trace.export_chrome_trace(str(trace_path))
            events = json.loads(trace_path.read_text())["traceEvents"]
            names = Counter(event["name"] for event in events if event.get("cat") == "kernel")
            report["cuda_kernels"] = {"trace": str(trace_path), "counts": dict(names),
                                      "int8_convolution_launches": sum(
                                          count for kernel, count in names.items()
                                          if kernel.startswith(("trt_", "sm"))
                                          and "int8" in kernel.lower()
                                          and ("conv" in kernel or "icudnn" in kernel))}
        except Exception as error:
            report["kernel_profiling_error"] = repr(error)
        del session
        gc.collect()
        torch.cuda.empty_cache()
        report["engines"] = inspect_engines(root / f"tensorrt_{name}" / "engines")
        report.pop("inspection_error", None)
        reference_session = make_session(Path(report["path"]), "cuda", threads)
        reference = reference_session.run(["logits"], {"image": images[0]})[0]
        report["cuda_reference_check"] = {
            "image": "first sorted TE1 input; tensor equivalence only",
            "max_abs_error": float(np.abs(reference - output).max()),
            "mean_abs_error": float(np.abs(reference - output).mean()),
            "binary_disagreement": float(np.mean((reference > 0) != (output > 0))),
        }
        del reference_session, reference, output
        gc.collect()
        torch.cuda.empty_cache()
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"model": name, "engines": report["engines"],
                          "cuda_reference_check": report["cuda_reference_check"],
                          "int8_convolution_launches": report.get("cuda_kernels", {}).get(
                              "int8_convolution_launches"),
                          "kernel_profiling_error": report.get("kernel_profiling_error")},
                         indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("onnx_perf/runtime_results/efficientvit_static_int8"))
    parser.add_argument("--data-root", type=Path, default=Path("/home/samuel/ai_data/DIS5K"))
    parser.add_argument("--model", choices=("fp32", "qint8", "both"), default="both")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--verify-cached", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.iterations) < 1 or args.warmup < 0:
        parser.error("thread/iteration counts must be positive and warmup nonnegative")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use the project environment with GPU access")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    preload_libraries()
    import tensorrt as trt

    root = args.output_dir.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    image_size = manifest["image_size"]
    pairs = paired_files(args.data_root / "DIS-TE1/im", args.data_root / "DIS-TE1/gt")
    images = [normalized_image(path, image_size) for path, _ in pairs[:5]]
    names = ("fp32", "qint8") if args.model == "both" else (args.model,)
    if args.verify_cached:
        verify_cached_models(root, images, args.threads, names)
        return
    for name in names:
        path = root / f"best_{name}.onnx"
        run_dir = root / f"tensorrt_{name}"
        engine_dir = run_dir / "engines"
        engine_dir.mkdir(parents=True, exist_ok=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.enable_profiling = True
        options.profile_file_prefix = str(run_dir / "profile")
        trt_options = {
            "trt_engine_cache_enable": "True", "trt_engine_cache_path": str(engine_dir),
            "trt_timing_cache_enable": "True", "trt_timing_cache_path": str(run_dir),
            "trt_max_workspace_size": str(512 * 2 ** 20), "trt_min_subgraph_size": "1",
            "trt_fp16_enable": "False", "trt_int8_enable": str(name == "qint8"),
            "trt_detailed_build_log": "True", "trt_builder_optimization_level": "3",
        }
        providers = [("TensorrtExecutionProvider", trt_options),
                     ("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"]
        report: dict[str, Any] = {
            "model": name, "path": str(path), "target": "tensorrt",
            "tensorrt": trt.__version__, "onnxruntime": ort.__version__,
            "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
            "threads": args.threads, "warmup": args.warmup, "iterations": args.iterations,
            "input": [1, 3, image_size, image_size],
            "io": "host input/output; preprocessing excluded",
            "trt_options": trt_options,
            "disabled_optimizers": ["QDQPropagationTransformer"],
        }
        session = None
        print(f"Build/benchmark TensorRT {name}", flush=True)
        try:
            started = time.perf_counter()
            session = ort.InferenceSession(
                str(path), sess_options=options, providers=providers,
                disabled_optimizers=["QDQPropagationTransformer"],
            )
            report["session_setup_seconds"] = time.perf_counter() - started
            report["providers"] = session.get_providers()
            report["provider_options"] = session.get_provider_options()
            if "TensorrtExecutionProvider" not in session.get_providers():
                raise RuntimeError("TensorRT provider failed to activate")
            started = time.perf_counter()
            report["placement"] = profile_session(session, images[0])
            report["first_forward_seconds"] = time.perf_counter() - started
            if not any(item["provider"] == "TensorrtExecutionProvider"
                       for item in report["placement"]["operators"]):
                raise RuntimeError("No TensorRT execution was recorded")
            report["timing"] = benchmark_session(session, images, args.warmup, args.iterations)
            output = session.run(["logits"], {"image": images[0]})[0]
            report["output_sanity"] = {"finite": bool(np.isfinite(output).all()),
                                       "min": float(output.min()), "max": float(output.max()),
                                       "foreground_fraction": float(np.mean(output > 0))}
            del output
        except Exception as error:
            report["error"] = repr(error)
        finally:
            del session
            gc.collect()
            torch.cuda.empty_cache()
        try:
            report["engines"] = inspect_engines(engine_dir)
        except Exception as error:
            report["inspection_error"] = repr(error)
        (root / f"benchmark_tensorrt_{name}.json").write_text(
            json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: report[key] for key in
                          ("model", "session_setup_seconds", "first_forward_seconds", "timing",
                           "output_sanity", "engines", "error", "inspection_error")
                          if key in report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
