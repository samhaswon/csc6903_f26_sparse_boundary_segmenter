"""Benchmark ONNX CUDA/TensorRT execution, partitioning, and fixed-address graph replay."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from export_onnx import SegmentationLogits, load_model

from .paths import DEFAULT_CHECKPOINT, RESULTS_DIR
from .runtime_optimization import benchmark


def fold_static_data(model: onnx.ModelProto) -> onnx.ModelProto:
    """Materialize bounded static zero tensors so geometry branches can fold.

    :param model: Exported graph with fixed geometry.
    :return: Graph with constant geometry and learned-bias computations folded.
    """
    from onnxscript import optimizer

    constants = {value.name: onnx.numpy_helper.to_array(value)
                 for value in model.graph.initializer}
    for node in list(model.graph.node):
        if node.op_type != "ConstantOfShape" or node.input[0] not in constants:
            continue
        shape = tuple(int(value) for value in constants[node.input[0]])
        if any(value < 0 for value in shape):
            continue
        fill = np.array([0], dtype=np.float32)
        for attribute in node.attribute:
            if attribute.name == "value":
                fill = onnx.numpy_helper.to_array(attribute.t)
        if int(np.prod(shape)) * fill.dtype.itemsize > 256 * 2 ** 20:
            continue
        array = np.full(shape, fill.item(), dtype=fill.dtype)
        model.graph.initializer.append(onnx.numpy_helper.from_array(array, node.output[0]))
        model.graph.node.remove(node)
    return optimizer.optimize(model, input_size_limit=256 * 2 ** 20,
                              output_size_limit=256 * 2 ** 20)


def lower_nonoverlapping_fold(model: onnx.ModelProto) -> onnx.ModelProto:
    """Replace nonoverlapping Col2Im with an exactly equivalent window rearrangement.

    :param model: ONNX graph with static output geometry and column channel counts.
    :return: Graph with supported nonoverlapping Col2Im nodes replaced.
    """
    constants = {value.name: onnx.numpy_helper.to_array(value)
                 for value in model.graph.initializer}
    shapes = {value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
              for value in (*model.graph.input, *model.graph.value_info)}
    rewritten: list[onnx.NodeProto] = []
    for node in model.graph.node:
        if node.op_type != "Col2Im":
            rewritten.append(node)
            continue
        if node.input[1] not in constants or node.input[2] not in constants:
            raise ValueError("Col2Im lowering requires constant image and block shapes")
        height, width = (int(value) for value in constants[node.input[1]])
        block_h, block_w = (int(value) for value in constants[node.input[2]])
        attributes = {value.name: onnx.helper.get_attribute_value(value)
                      for value in node.attribute}
        if (attributes.get("strides", [1, 1]) != [block_h, block_w]
                or attributes.get("pads", [0, 0, 0, 0]) != [0, 0, 0, 0]
                or attributes.get("dilations", [1, 1]) != [1, 1]
                or height % block_h or width % block_w):
            raise ValueError("Col2Im lowering only supports nonoverlapping unpadded tiles")
        column_channels = shapes[node.input[0]][1]
        if not column_channels or column_channels % (block_h * block_w):
            raise ValueError("Col2Im lowering requires a static valid column channel count")
        channels = column_channels // (block_h * block_w)
        prefix = node.name + "_lowered"
        shape_names = (prefix + "_shape", prefix + "_output_shape")
        for name, shape in zip(shape_names,
                               ([-1, channels, block_h, block_w,
                                 height // block_h, width // block_w],
                                [-1, channels, height, width])):
            model.graph.initializer.append(onnx.numpy_helper.from_array(
                np.array(shape, dtype=np.int64), name))
        rewritten.extend([
            onnx.helper.make_node("Reshape", [node.input[0], shape_names[0]],
                                  [prefix + "_view"], name=prefix + "_reshape"),
            onnx.helper.make_node("Transpose", [prefix + "_view"],
                                  [prefix + "_permuted"], perm=[0, 1, 4, 2, 5, 3],
                                  name=prefix + "_transpose"),
            onnx.helper.make_node("Reshape", [prefix + "_permuted", shape_names[1]],
                                  list(node.output), name=prefix + "_reverse"),
        ])
    del model.graph.node[:]
    model.graph.node.extend(rewritten)
    return model


def preload_libraries(*, tensor_rt: bool = True) -> None:
    """Load NVIDIA wheel libraries before creating GPU sessions.

    :param tensor_rt: Also load TensorRT libraries for TensorRT execution providers.
    """
    ort.preload_dlls(directory="")
    if not tensor_rt:
        return
    import tensorrt_libs

    directory = Path(tensorrt_libs.__file__).resolve().parent
    for name in ("libnvinfer.so.10", "libnvinfer_plugin.so.10", "libnvonnxparser.so.10"):
        ctypes.CDLL(str(directory / name), mode=ctypes.RTLD_GLOBAL)


def graph_summary(path: Path) -> dict[str, object]:
    """Describe a saved ONNX graph.

    :param path: ONNX model to inspect.
    :return: Operator and static-data counts.
    """
    graph = onnx.load(path).graph
    return {"nodes": len(graph.node),
            "operators": dict(Counter(node.op_type for node in graph.node)),
            "initializers": len(graph.initializer),
            "inputs": {value.name: [dim.dim_value or dim.dim_param
                                    for dim in value.type.tensor_type.shape.dim]
                       for value in graph.input}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--scope", choices=("encoder", "full"), default="encoder")
    parser.add_argument("--backend", choices=("cuda", "trt"), default="cuda")
    parser.add_argument("--optimization", choices=("disabled", "all"), default="all")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--nhwc", action="store_true")
    parser.add_argument("--min-subgraph", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--only-backend", choices=("cuda", "trt"))
    parser.add_argument("--scopes", nargs="+", choices=("encoder", "full"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extras", action="store_true")
    parser.add_argument("--fold", action="store_true")
    parser.add_argument("--fold-bias-only", action="store_true")
    parser.add_argument("--lower-fold", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if args.sweep:
        experiments = [("original", "cuda", "disabled", False, False, 1),
                       ("original", "cuda", "all", False, False, 1),
                       ("original_dynamic", "cuda", "all", False, False, 1),
                       ("cached", "cuda", "all", False, False, 1),
                       ("bias_folded", "cuda", "all", False, False, 1),
                       ("folded", "cuda", "all", False, False, 1),
                       ("folded_lowered", "cuda", "all", False, False, 1),
                       ("folded_lowered", "cuda", "all", True, False, 1),
                       ("sdpa", "cuda", "all", False, False, 1),
                       ("addressed", "cuda", "all", False, False, 1),
                       ("original", "cuda", "all", True, False, 1),
                       ("cached", "cuda", "all", True, False, 1),
                       ("original", "trt", "all", False, False, 1),
                       ("original_dynamic", "trt", "all", False, False, 1),
                       ("cached", "trt", "all", False, False, 1),
                       ("cached", "trt", "all", False, True, 1),
                       ("folded", "trt", "all", False, False, 1),
                       ("folded_lowered", "trt", "all", False, False, 1),
                       ("original", "trt", "all", False, False, 20)]
        if args.extras:
            experiments = [
                ("folded_lowered", "cuda", "all", False, False, 1),
                ("folded_lowered", "cuda", "all", True, False, 1),
                ("original", "cuda", "all", False, False, 1, True),
                ("folded_lowered", "cuda", "all", False, False, 1, True),
                ("folded_lowered", "trt", "all", True, False, 1),
                ("folded_lowered", "trt", "all", False, True, 1),
                ("folded_lowered", "trt", "all", True, True, 1),
            ]
        for scope in args.scopes or ("encoder", "full"):
            for experiment in experiments:
                variant, backend, optimization, graph, fp16, minimum = experiment[:6]
                nhwc = experiment[6] if len(experiment) > 6 else False
                if args.only_backend is not None and backend != args.only_backend:
                    continue
                model_path = output_dir / f"{scope}_{variant}.onnx"
                if not model_path.exists():
                    continue
                tag = f"ort_{scope}_{variant}_{backend}_{optimization}_{graph}_{fp16}_{minimum}"
                if nhwc:
                    tag += "_nhwc"
                result_path = output_dir / f"{tag}.json"
                if args.resume and result_path.exists():
                    previous = json.loads(result_path.read_text())
                    if "timing" in previous and "error" not in previous:
                        continue
                command = [sys.executable, "-m", "onnx_perf.runtime_onnx",
                           "--model", str(model_path),
                           "--scope", scope, "--backend", backend,
                           "--optimization", optimization, "--min-subgraph", str(minimum),
                           "--output-dir", str(output_dir)]
                if graph:
                    command.append("--graph")
                if fp16:
                    command.append("--fp16")
                if nhwc:
                    command.append("--nhwc")
                print(f"Running {tag}", flush=True)
                with (output_dir / f"{tag}.log").open("w") as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                            check=False)
                print(f"Finished {tag}: {result.returncode}", flush=True)
        return
    if args.model is None:
        parser.error("--model is required without --sweep")
    model_path = args.model.resolve()
    if args.lower_fold:
        lowered = lower_nonoverlapping_fold(onnx.load(model_path))
        onnx.checker.check_model(lowered)
        lowered_path = model_path.with_name(model_path.stem + "_lowered.onnx")
        onnx.save(lowered, lowered_path)
        print(json.dumps(graph_summary(lowered_path), indent=2))
        return
    if args.fold:
        from onnxscript import optimizer

        if args.fold_bias_only:
            optimized = optimizer.optimize(onnx.load(model_path), input_size_limit=256 * 2 ** 20,
                                           output_size_limit=256 * 2 ** 20)
        else:
            optimized = fold_static_data(onnx.load(model_path))
        onnx.checker.check_model(optimized)
        variant = "bias_folded" if args.fold_bias_only else "folded"
        folded_path = model_path.with_name(model_path.stem.replace("original", variant) + ".onnx")
        onnx.save(optimized, folded_path)
        print(json.dumps(graph_summary(folded_path), indent=2))
        return
    tag = (f"ort_{model_path.stem}_{args.backend}_{args.optimization}_"
           f"{args.graph}_{args.fp16}_{args.min_subgraph}"
           f"{'_nhwc' if args.nhwc else ''}")
    run_dir = output_dir / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {"model": str(model_path), "backend": args.backend,
                                "optimization": args.optimization, "graph": args.graph,
                                "fp16": args.fp16, "min_subgraph": args.min_subgraph,
                                "source_graph": graph_summary(model_path)}
    torch.set_num_threads(4)
    torch.manual_seed(20261003)
    model = load_model(DEFAULT_CHECKPOINT).cuda().eval()
    image = torch.randn(1, 3, model.config.image_size, model.config.image_size, device="cuda")
    with torch.inference_mode():
        reference = (model.encoder(image) if args.scope == "encoder"
                     else SegmentationLogits(model)(image))
        reference_list = reference if isinstance(reference, list) else [reference]
        reference_list = [value.cpu().numpy() for value in reference_list]
    del model, reference
    gc.collect()
    torch.cuda.empty_cache()
    os.chdir(run_dir)
    preload_libraries(tensor_rt=args.backend == "trt")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                                        if args.optimization == "disabled"
                                        else ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
    if args.backend == "cuda":
        options.optimized_model_filepath = str(run_dir / "optimized.onnx")
    options.enable_profiling = True
    options.profile_file_prefix = str(run_dir / "profile")
    cuda_options = {"enable_cuda_graph": str(int(args.graph and args.backend == "cuda")),
                    "do_copy_in_default_stream": "1"}
    if args.nhwc:
        cuda_options["prefer_nhwc"] = "1"
    providers: list[object] = [("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"]
    engine_directory = run_dir / "engines"
    if args.backend == "trt":
        if args.graph:
            uncaptured_tag = (f"ort_{model_path.stem}_{args.backend}_{args.optimization}_"
                              f"False_{args.fp16}_{args.min_subgraph}")
            engine_directory = output_dir / uncaptured_tag / "engines"
        timing_cache = output_dir / "trt_timing_cache"
        timing_cache.mkdir(exist_ok=True)
        trt_options = {"trt_dump_subgraphs": "True", "trt_engine_cache_enable": "True",
                       "trt_engine_cache_path": str(engine_directory),
                       "trt_timing_cache_enable": "True",
                       "trt_timing_cache_path": str(timing_cache),
                       "trt_max_workspace_size": str(512 * 2 ** 20),
                       "trt_fp16_enable": str(args.fp16),
                       "trt_cuda_graph_enable": str(args.graph),
                       "trt_min_subgraph_size": str(args.min_subgraph),
                       "trt_detailed_build_log": "True"}
        if "dynamic" in model_path.stem:
            min_shapes = "image:1x3x1024x1024"
            max_shapes = "image:2x3x1024x1024"
            if args.scope == "full":
                for name in ("col2im", "upsample_bilinear2d_6"):
                    min_shapes += f",{name}:1x1x1024x1024"
                    max_shapes += f",{name}:2x1x1024x1024"
            trt_options.update({"trt_profile_min_shapes": min_shapes,
                                "trt_profile_opt_shapes": min_shapes,
                                "trt_profile_max_shapes": max_shapes})
        providers.insert(0, ("TensorrtExecutionProvider", trt_options))
    started = time.perf_counter()
    try:
        session = ort.InferenceSession(str(model_path), options, providers=providers)
        report["session_setup_seconds"] = time.perf_counter() - started
        report["providers"] = session.get_providers()
        report["provider_options"] = session.get_provider_options()
        required = "TensorrtExecutionProvider" if args.backend == "trt" else "CUDAExecutionProvider"
        if required not in session.get_providers():
            raise RuntimeError(f"Requested {required} did not activate")
        binding = session.io_binding()
        binding.bind_input(session.get_inputs()[0].name, "cuda", 0, np.float32,
                           tuple(image.shape), image.data_ptr())
        for output in session.get_outputs():
            binding.bind_output(output.name, "cuda")
        session.run_with_iobinding(binding)
        output_values = binding.get_outputs()
        for output, value in zip(session.get_outputs(), output_values):
            binding.bind_ortvalue_output(output.name, value)
        results = binding.copy_outputs_to_cpu()
        errors = [result - reference_value for result, reference_value
                  in zip(results, reference_list)]
        report["max_abs_error"] = float(max(np.abs(error).max() for error in errors))
        report["mean_abs_error"] = float(np.mean([np.abs(error).mean() for error in errors]))
        report["finite"] = all(bool(np.isfinite(result).all()) for result in results)
        if args.scope == "full":
            report["binary_disagreement"] = float(np.mean(
                (results[0] > 0) != (reference_list[0] > 0)))
        profile_path = Path(session.end_profiling())
        profile_events = json.loads(profile_path.read_text())
        report["executed_nodes"] = [
            {"name": event["name"], "provider": event["args"]["provider"],
             "operator": event["args"].get("op_name")}
            for event in profile_events
            if event.get("cat") == "Node" and "provider" in event.get("args", {})]
        def run_bound() -> None:
            session.run_with_iobinding(binding)
            binding.synchronize_outputs()

        report["timing"] = benchmark(run_bound, args.iterations, args.warmup)
        if not args.graph:
            cpu_image = image.cpu().numpy()
            report["host_io_timing"] = benchmark(
                lambda: session.run(None, {session.get_inputs()[0].name: cpu_image}),
                args.iterations, args.warmup)
        else:
            cpu_tensor = image.cpu()

            def run_graph_host_io() -> None:
                image.copy_(cpu_tensor)
                run_bound()
                binding.copy_outputs_to_cpu()

            report["host_io_timing"] = benchmark(run_graph_host_io, args.iterations, args.warmup)
        if args.backend == "cuda":
            report["optimized_graph"] = graph_summary(run_dir / "optimized.onnx")
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    report["dumped_subgraphs"] = [str(path) for path in run_dir.glob("*.onnx")
                                  if path.name != "optimized.onnx"]
    report["engines"] = [str(path) for path in engine_directory.glob("*.engine")]
    (output_dir / f"{tag}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if "error" in report:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
