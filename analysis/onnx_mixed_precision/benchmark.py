"""Measure CUDA EP latency, NVML process memory, placement and segmentation accuracy."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import onnxruntime as ort
import torch

from analysis.tensorrt_export_audit.profile_engine import capture_kernels
from data import PairedSegmentationDataset
from onnx_perf.benchmark_precision import checksum, save_json
from onnx_perf.memory_monitor import ProcessMemorySampler
from onnx_perf.runtime_onnx import preload_libraries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = PairedSegmentationDataset(
        str(args.dataset / "im"), str(args.dataset / "gt"), 1024, training=False,
    )
    indices = sorted(np.random.default_rng(192).choice(len(dataset), args.samples, replace=False))
    test_image = dataset[indices[0]][0].unsqueeze(0)
    sampler = ProcessMemorySampler(args.output, gpu=True, interval_ms=15)
    sampler.start()
    try:
        sampler.phase("session")
        preload_libraries(tensor_rt=False)
        stream = torch.cuda.Stream()
        image = test_image.cuda()
        output = torch.empty((1, 1, 1024, 1024), device="cuda")
        stream.wait_stream(torch.cuda.current_stream())
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.enable_profiling = True
        options.profile_file_prefix = str(args.output / "ort")
        session = ort.InferenceSession(str(args.model), options, providers=[
            ("CUDAExecutionProvider", {
                "prefer_nhwc": "0", "use_tf32": "0", "user_compute_stream": str(stream.cuda_stream),
            }),
            "CPUExecutionProvider",
        ], disabled_optimizers=["QDQPropagationTransformer"])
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

        sampler.phase("inference")
        for _ in range(5):
            execute()
            stream.synchronize()
        placement_path = Path(session.end_profiling())
        sampler.pause()
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(30)]
        for start, end in events:
            start.record(stream)
            execute()
            end.record(stream)
        stream.synchronize()
        intervals = [start.elapsed_time(end) for start, end in events]
    finally:
        sampler.stop()

    import json

    placement = [event["args"] for event in json.loads(placement_path.read_text())
                 if event.get("cat") == "Node" and "provider" in event.get("args", {})]
    ops = {(node["provider"], node["op_name"], node["node_index"]) for node in placement}
    counts = Counter(f"{provider}/{operator}" for provider, operator, _ in ops)
    save_json(args.output / "results.json", {
        "model_sha256": checksum(args.model), "model_bytes": args.model.stat().st_size,
        "gpu": torch.cuda.get_device_name(), "ort": ort.__version__,
        "median_cuda_event_ms": median(intervals), "cuda_event_ms": intervals,
        "provider_ops": dict(counts),
    })
    print(f"{args.model.name}: {median(intervals):.2f} ms median CUDA event", flush=True)
    rows = []
    for index in indices:
        example, target = dataset[index]
        image.copy_(example.unsqueeze(0))
        stream.wait_stream(torch.cuda.current_stream())
        execute()
        stream.synchronize()
        logits = output.cpu().numpy()[0]
        if not np.isfinite(logits).all():
            raise ValueError(f"Nonfinite logits on {dataset.paths[index][0]}")
        pred, truth = logits > 0, target.numpy() > 0.5
        union = np.count_nonzero(pred | truth)
        rows.append({"image": dataset.paths[index][0].name,
                     "iou": np.count_nonzero(pred & truth) / union if union else 1.0})
    save_json(args.output / "accuracy.json",
              {"mean_iou": float(np.mean([row["iou"] for row in rows])), "examples": rows})
    print("Mean IoU:", np.mean([row["iou"] for row in rows]), flush=True)
    kernels = capture_kernels(execute, args.output / "cuda_trace.json")
    save_json(args.output / "kernels.json", kernels)


if __name__ == "__main__":
    main()
