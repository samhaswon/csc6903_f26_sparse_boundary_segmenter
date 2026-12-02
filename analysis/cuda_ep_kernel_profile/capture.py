"""Capture ORT node launch windows and CUPTI kernels from the same warm forward."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from analysis.tensorrt_export_audit.profile_engine import capture_kernels
from onnx_perf.runtime_onnx import preload_libraries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    preload_libraries(tensor_rt=False)
    stream = torch.cuda.Stream()
    image = torch.from_numpy(np.load(args.image)).cuda()
    output = torch.empty((1, 1, *image.shape[-2:]), device="cuda")
    stream.wait_stream(torch.cuda.current_stream())

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_profiling = True
    options.profile_file_prefix = str(args.output / "ort")
    options.optimized_model_filepath = str(args.output / "optimized.onnx")
    providers = [
        ("CUDAExecutionProvider", {
            "use_tf32": "0", "user_compute_stream": str(stream.cuda_stream), "prefer_nhwc": "0",
        }),
        "CPUExecutionProvider",
    ]
    session = ort.InferenceSession(str(args.model), options, providers=providers)
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA EP did not initialize")
    session.disable_fallback()
    binding = session.io_binding()
    binding.bind_input("image", "cuda", 0, np.float32, tuple(image.shape), image.data_ptr())
    binding.bind_output("logits", "cuda", 0, np.float32, tuple(output.shape), output.data_ptr())
    run_options = ort.RunOptions()
    run_options.add_run_config_entry("disable_synchronize_execution_providers", "1")

    def execute() -> None:
        session.run_with_iobinding(binding, run_options)

    for _ in range(5):
        execute()
    stream.synchronize()
    start_ns = session.get_profiling_start_time_ns()
    summary = capture_kernels(execute, args.output / "cuda_trace.json")
    node_trace = Path(session.end_profiling())
    node_trace.replace(args.output / "ort_nodes.json")
    summary["ort_start_ns"] = start_ns
    (args.output / "capture.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {summary['launches']} CUDA launches and ORT node profile", flush=True)


if __name__ == "__main__":
    main()
