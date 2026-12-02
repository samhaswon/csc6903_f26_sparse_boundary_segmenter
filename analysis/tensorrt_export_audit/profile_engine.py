"""Inspect and time a static FP32 segmentation graph with TensorRT."""

import argparse
import hashlib
import json
import statistics
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch


class LayerProfiler(trt.IProfiler):
    """Collect per-engine-layer CUDA profiling samples."""

    def __init__(self) -> None:
        super().__init__()
        self.samples: dict[str, list[float]] = {}

    def report_layer_time(self, layer_name: str, ms: float) -> None:
        """Record one timing sample.

        :param layer_name: TensorRT engine layer name.
        :param ms: Elapsed device time in milliseconds.
        """
        self.samples.setdefault(layer_name, []).append(ms)


def capture_kernels(execute: Callable[[], None], path: Path) -> dict[str, object]:
    """Capture one forward through CUPTI outside the latency run.

    :param execute: Forward using an initialized GPU runtime.
    :param path: Chrome trace output path.
    :return: CUDA kernel launch counts and summed device durations.
    """
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as trace:
        execute()
        torch.cuda.synchronize()
    trace.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    kernels = [event for event in events if event.get("cat") == "kernel"]
    if not kernels:
        raise RuntimeError("CUPTI did not record any CUDA kernels")
    return {
        "launches": len(kernels),
        "sum_kernel_ms": sum(event["dur"] for event in kernels) / 1000,
        "names": dict(Counter(event["name"] for event in kernels)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--builder-level", type=int, choices=range(6), default=3)
    parser.add_argument("--non-default-stream", action="store_true")
    parser.add_argument("--capture-kernels", action="store_true")
    parser.add_argument("--timing-cache", type=Path)
    parser.add_argument("--nhwc-io", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_properties(0)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    onnx_parser = trt.OnnxParser(network, logger)
    if not onnx_parser.parse_from_file(str(args.model)):
        raise RuntimeError("\n".join(
            str(onnx_parser.get_error(i)) for i in range(onnx_parser.num_errors)
        ))
    if args.nhwc_io:
        for tensor in (network.get_input(0), network.get_output(0)):
            tensor.allowed_formats = 1 << int(trt.TensorFormat.HWC)
    parsed_layers = network.num_layers
    config = builder.create_builder_config()
    config.builder_optimization_level = args.builder_level
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 * 2**20)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if args.timing_cache is not None:
        cache_data = args.timing_cache.read_bytes() if args.timing_cache.exists() else b""
        cache = config.create_timing_cache(cache_data)
        if not config.set_timing_cache(cache, ignore_mismatch=False):
            raise RuntimeError("TensorRT timing cache could not be attached")
    print(f"Building FP32 engine, level {args.builder_level}", flush=True)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT engine build failed")
    if args.timing_cache is not None:
        args.timing_cache.write_bytes(bytes(config.get_timing_cache().serialize()))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("TensorRT engine deserialization failed")
    del plan, onnx_parser, network, config, builder
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("TensorRT execution context allocation failed")
    names = [engine.get_tensor_name(index) for index in range(engine.num_io_tensors)]
    bindings = {engine.get_tensor_mode(name): name for name in names}
    if engine.num_io_tensors != 2 or len(bindings) != 2:
        raise ValueError("The audit requires one input and one output")
    input_name = bindings[trt.TensorIOMode.INPUT]
    output_name = bindings[trt.TensorIOMode.OUTPUT]
    if any(engine.get_tensor_dtype(name) != trt.DataType.FLOAT for name in bindings.values()):
        raise ValueError("The audit requires FP32 input and output")
    image_data = np.load(args.image)
    if image_data.dtype != np.float32 or image_data.shape != tuple(
        engine.get_tensor_shape(input_name)
    ):
        raise ValueError("The image must match the engine's static FP32 input")
    expected_format = trt.TensorFormat.HWC if args.nhwc_io else trt.TensorFormat.LINEAR
    formats = {name: engine.get_tensor_format(name) for name in names}
    if any(format_ != expected_format for format_ in formats.values()):
        raise ValueError(f"Unexpected TensorRT binding formats: {formats}")
    memory_format = torch.channels_last if args.nhwc_io else torch.contiguous_format
    image = torch.from_numpy(image_data).cuda(memory_format=memory_format)
    output = torch.empty(tuple(engine.get_tensor_shape(output_name)), device="cuda",
                         memory_format=memory_format)
    for name, tensor in ((input_name, image), (output_name, output)):
        strides = context.get_tensor_strides(name)
        if any(size > 1 and actual != required
               for size, actual, required in zip(tensor.shape, tensor.stride(), strides)):
            raise ValueError(f"Binding strides differ for {name}: {tensor.stride()} vs {strides}")
    if not context.set_tensor_address(input_name, image.data_ptr()):
        raise RuntimeError("Input binding failed")
    if not context.set_tensor_address(output_name, output.data_ptr()):
        raise RuntimeError("Output binding failed")
    stream = torch.cuda.Stream() if args.non_default_stream else torch.cuda.current_stream()
    stream.wait_stream(torch.cuda.current_stream())

    def execute() -> None:
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("Inference enqueue failed")

    for _ in range(5):
        execute()
    stream.synchronize()
    actual = output.cpu().numpy()
    reference = np.load(args.reference)
    np.testing.assert_allclose(actual, reference, atol=1e-3, rtol=1e-3)
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(30)]
    for start, end in events:
        start.record(stream)
        execute()
        end.record(stream)
    stream.synchronize()
    samples = [start.elapsed_time(end) for start, end in events]
    inspector = engine.create_engine_inspector()
    inspector.execution_context = context
    layers = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    (args.output / "layers.json").write_text(layers + "\n")
    profiler = LayerProfiler()
    context.profiler = profiler
    for _ in range(5):
        execute()
    stream.synchronize()
    layer_means = {name: statistics.fmean(values) for name, values in profiler.samples.items()}
    with args.model.open("rb") as model_file:
        model_hash = hashlib.file_digest(model_file, "sha256").hexdigest()
    report = {
        "model_sha256": model_hash,
        "tensorrt": trt.__version__,
        "torch": torch.__version__,
        "gpu": device.name,
        "input_shape": list(image.shape),
        "builder_level": args.builder_level,
        "non_default_stream": args.non_default_stream,
        "binding_formats": {name: str(format_) for name, format_ in formats.items()},
        "parsed_layers": parsed_layers,
        "engine_layers": engine.num_layers,
        "max_abs_logit_error": float(np.max(np.abs(actual - reference))),
        "binary_disagreement_pixels": int(np.count_nonzero((actual > 0) != (reference > 0))),
        "cuda_event_ms": samples,
        "median_cuda_event_ms": statistics.median(samples),
        "layer_mean_cuda_ms": dict(
            sorted(layer_means.items(), key=lambda item: item[1], reverse=True)
        ),
    }
    (args.output / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Median GPU-resident inference: {statistics.median(samples):.3f} ms", flush=True)
    if args.capture_kernels:
        context.enqueue_emits_profile = False
        report["kernels"] = capture_kernels(execute, args.output / "cuda_trace.json")
        (args.output / "profile.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
