"""Compare canonical K=192 FP32 inference with GPU-resident input and output."""

import argparse
import hashlib
import json
import statistics
import tempfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from analysis.tensorrt_export_audit.profile_engine import capture_kernels
from export_onnx import load_model

CHECKPOINT = Path("checkpoints/baseline_dis/best.pt")
K = 192


class FixedBudgetLogits(torch.nn.Module):
    """Expose only logits at the canonical static tile budget."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image, primary_tiles=K)["logits"]


def prepare_naive(output: Path, image_path: Path) -> None:
    """Export without Swin specialization and apply historical CUDA compatibility passes.

    :param output: CUDA-compatible ONNX output path.
    :param image_path: Shape and dtype example shared by all runtimes.
    """
    import onnx
    import onnxruntime as ort

    from onnx_perf.runtime_onnx import lower_nonoverlapping_fold

    output.parent.mkdir(parents=True, exist_ok=True)
    model = FixedBudgetLogits(load_model(CHECKPOINT)).eval()
    image = torch.from_numpy(np.load(image_path))
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        raw_path = Path(temporary) / "naive.onnx"
        basic_path = Path(temporary) / "naive_basic.onnx"
        torch.onnx.export(
            model, (image,), raw_path, input_names=["image"], output_names=["logits"],
            opset_version=21, dynamo=True, optimize=False, external_data=False,
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(basic_path)
        session = ort.InferenceSession(str(raw_path), options, providers=["CPUExecutionProvider"])
        del session
        graph = lower_nonoverlapping_fold(onnx.load(basic_path))
        onnx.checker.check_model(graph, full_check=True)
        onnx.save(graph, output)


def initialize_ort(
    model_path: Path, image: torch.Tensor, output: torch.Tensor, stream: torch.cuda.Stream,
    *, prefer_nhwc: bool = False, optimized_path: Path | None = None,
) -> tuple[Callable[[], torch.Tensor], dict[str, int], str]:
    """Bind ORT CUDA to the same CUDA stream and tensors used by event timing.

    :param model_path: Prepared FP32 ONNX graph.
    :param image: Device input tensor.
    :param output: Preallocated device output tensor.
    :param stream: CUDA stream passed as the CUDA EP compute stream.
    :param prefer_nhwc: Prefer channel-last CUDA kernels where supported.
    :param optimized_path: Optional path to preserve the runtime graph for inspection.
    :return: Bound forward, executed node counts by provider, and ORT version.
    """
    import onnxruntime as ort

    from onnx_perf.runtime_onnx import preload_libraries

    preload_libraries(tensor_rt=False)

    with tempfile.TemporaryDirectory() as temporary:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.enable_profiling = True
        if optimized_path is not None:
            options.optimized_model_filepath = str(optimized_path)
        options.profile_file_prefix = str(Path(temporary) / "ort")
        providers = [
            ("CUDAExecutionProvider", {
                "use_tf32": "0", "user_compute_stream": str(stream.cuda_stream),
                "prefer_nhwc": str(int(prefer_nhwc)),
            }),
            "CPUExecutionProvider",
        ]
        session = ort.InferenceSession(str(model_path), options, providers=providers)
        if session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDA EP did not initialize")
        applied = session.get_provider_options()["CUDAExecutionProvider"].get("prefer_nhwc")
        if prefer_nhwc and applied != "1":
            raise RuntimeError(f"CUDA EP did not enable prefer_nhwc: {applied!r}")
        session.disable_fallback()
        binding = session.io_binding()
        binding.bind_input(session.get_inputs()[0].name, "cuda", 0, np.float32,
                           tuple(image.shape), image.data_ptr())
        binding.bind_output(session.get_outputs()[0].name, "cuda", 0, np.float32,
                            tuple(output.shape), output.data_ptr())
        session.run_with_iobinding(binding)
        events = json.loads(Path(session.end_profiling()).read_text())
    provider_counts = dict(Counter(
        event["args"]["provider"] for event in events
        if event.get("cat") == "Node" and "provider" in event.get("args", {})
    ))
    run_options = ort.RunOptions()
    run_options.add_run_config_entry("disable_synchronize_execution_providers", "1")

    def forward() -> torch.Tensor:
        session.run_with_iobinding(binding, run_options)
        return output

    return forward, provider_counts, ort.__version__


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare-naive", "cuda", "eager"))
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--timing-only", action="store_true", help="skip the separate CUPTI trace")
    parser.add_argument("--prefer-nhwc", action="store_true")
    parser.add_argument("--save-optimized", action="store_true")
    args = parser.parse_args()
    image_path = args.artifacts / "image.npy"
    if args.mode == "prepare-naive":
        prepare_naive(args.output, image_path)
        return
    if args.mode == "cuda" and args.model is None:
        parser.error("cuda requires --model")

    args.output.mkdir(parents=True, exist_ok=True)
    reference = np.load(args.artifacts / "models" / f"k{K}" / "reference.npy")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    stream = torch.cuda.Stream()
    image = torch.from_numpy(np.load(image_path)).cuda()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.inference_mode():
        providers = None
        if args.mode == "eager":
            model = FixedBudgetLogits(load_model(CHECKPOINT)).eval().cuda()

            def forward() -> torch.Tensor:
                return model(image)

            version = torch.__version__
            model_file = CHECKPOINT
        else:
            output = torch.empty(reference.shape, device="cuda")
            forward, providers, version = initialize_ort(
                args.model, image, output, stream, prefer_nhwc=args.prefer_nhwc,
                optimized_path=args.output / "optimized.onnx" if args.save_optimized else None,
            )
            model_file = args.model

        for _ in range(5):
            result = forward()
        stream.synchronize()
        actual = result.cpu().numpy()
        np.testing.assert_allclose(actual, reference, atol=1e-3, rtol=1e-3)
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(30)]
        for start, end in events:
            start.record(stream)
            result = forward()
            end.record(stream)
        stream.synchronize()

        def run_for_trace() -> None:
            forward()

        samples = [start.elapsed_time(end) for start, end in events]
        kernels = None
        if not args.timing_only:
            kernels = capture_kernels(run_for_trace, args.output / "cuda_trace.json")

    with model_file.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
    report = {
        "backend": args.mode,
        "version": version,
        "gpu": torch.cuda.get_device_name(),
        "file_sha256": fingerprint,
        "cuda_event_ms": samples,
        "median_cuda_event_ms": statistics.median(samples),
        "max_abs_logit_error": float(np.max(np.abs(actual - reference))),
        "binary_disagreement_pixels": int(np.count_nonzero((actual > 0) != (reference > 0))),
        "provider_nodes": providers,
        "prefer_nhwc": args.prefer_nhwc,
        "kernels": kernels,
    }
    (args.output / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
    detail = f", {kernels['launches']} CUDA kernels" if kernels is not None else ""
    print(f"{args.mode}: {statistics.median(samples):.3f} ms{detail}", flush=True)
    del run_for_trace, forward


if __name__ == "__main__":
    main()
