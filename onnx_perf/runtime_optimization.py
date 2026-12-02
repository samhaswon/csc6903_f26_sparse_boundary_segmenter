"""Reproducible runtime experiments without changing the core segmentation model."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import subprocess
import sys
import time
import traceback
from types import MethodType
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.swin_transformer import ShiftedWindowAttentionV2

from export_onnx import SegmentationLogits, load_model

from .paths import DEFAULT_CHECKPOINT, RESULTS_DIR


class FixedAttention(nn.Module):
    """Inference-only attention with frozen geometry and learned bias.

    :param source: Trained torchvision attention module in evaluation mode.
    :param height: Fixed spatial side at this stage.
    :param mode: Cached eager, SDPA, or indexed window addressing.
    """

    def __init__(self, source: ShiftedWindowAttentionV2, height: int, mode: str) -> None:
        super().__init__()
        self.qkv = source.qkv
        self.proj = source.proj
        self.heads = source.num_heads
        self.window = source.window_size[0]
        self.height = height
        if mode not in ("cached", "sdpa", "addressed"):
            raise ValueError(f"unsupported attention mode: {mode}")
        if height % self.window:
            raise ValueError("fixed attention requires geometry divisible by its window size")
        self.shift = source.shift_size[0] if height > self.window else 0
        self.mode = mode
        with torch.no_grad():
            bias = source.get_relative_position_bias().detach()
            scale = source.logit_scale.clamp(max=4.605170185988092).exp().detach()
            qkv_bias = source.qkv.bias.detach().clone()
            channels = qkv_bias.numel() // 3
            qkv_bias[channels:2 * channels].zero_()
        self.register_buffer("bias", bias)
        self.register_buffer("scale", scale)
        self.register_buffer("qkv_bias", qkv_bias)
        windows = (height // self.window) ** 2
        tokens = self.window ** 2
        mask = torch.zeros(height, height, device=bias.device, dtype=bias.dtype)
        if self.shift:
            slices = ((0, -self.window), (-self.window, -self.shift), (-self.shift, None))
            for row, h_slice in enumerate(slices):
                for column, w_slice in enumerate(slices):
                    mask[slice(*h_slice), slice(*w_slice)] = row * 3 + column
            mask = mask.view(height // self.window, self.window,
                             height // self.window, self.window)
            mask = mask.permute(0, 2, 1, 3).reshape(windows, tokens)
            mask = mask[:, None, :] - mask[:, :, None]
            mask = mask.ne(0).to(bias.dtype) * -100.0
            combined = bias + mask[:, None, :, :]
        else:
            combined = bias
        self.register_buffer("combined_bias", combined)
        indices = torch.arange(height * height, device=bias.device).view(height, height)
        if self.shift:
            indices = torch.roll(indices, (-self.shift, -self.shift), (0, 1))
        indices = indices.view(height // self.window, self.window,
                               height // self.window, self.window)
        indices = indices.permute(0, 2, 1, 3).reshape(-1)
        self.register_buffer("indices", indices)
        self.register_buffer("inverse_indices", indices.argsort())

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Execute fixed-shape inference.

        :param image: NHWC input at the configured geometry.
        :return: NHWC attention output.
        """
        batch, height, width, channels = image.shape
        if height != self.height or width != self.height:
            raise ValueError("input geometry differs from the fixed attention geometry")
        window = self.window
        windows = (height // window) * (width // window)
        tokens = window * window
        if self.mode == "addressed":
            x = image.reshape(batch, height * width, channels)[:, self.indices, :]
            x = x.reshape(batch * windows, tokens, channels)
        else:
            x = image
            if self.shift:
                x = torch.roll(x, (-self.shift, -self.shift), (1, 2))
            x = x.view(batch, height // window, window, width // window, window, channels)
            x = x.permute(0, 1, 3, 2, 4, 5).reshape(batch * windows, tokens, channels)
        qkv = F.linear(x, self.qkv.weight, self.qkv_bias)
        qkv = qkv.view(batch * windows, tokens, 3, self.heads, channels // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        query = F.normalize(query, dim=-1)
        key = F.normalize(key, dim=-1)
        bias = self.combined_bias
        if self.shift and batch > 1:
            bias = bias.repeat(batch, 1, 1, 1)
        if self.mode in ("sdpa", "addressed"):
            x = F.scaled_dot_product_attention(query * self.scale, key, value,
                                               attn_mask=bias, scale=1.0)
        else:
            attention = (query @ key.transpose(-2, -1)) * self.scale + bias
            x = attention.softmax(dim=-1) @ value
        x = x.transpose(1, 2).reshape(batch * windows, tokens, channels)
        x = self.proj(x)
        if self.mode == "addressed":
            x = x.reshape(batch, height * width, channels)[:, self.inverse_indices, :]
            return x.reshape(batch, height, width, channels)
        x = x.view(batch, height // window, width // window, window, window, channels)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(batch, height, width, channels)
        if self.shift:
            x = torch.roll(x, (self.shift, self.shift), (1, 2))
        return x.contiguous()


def specialize(model: nn.Module, variant: str, size: int) -> None:
    """Apply reversible inference substitutions to this model instance.

    :param model: Segmenter instance, never a training model.
    :param variant: Experiment variant.
    :param size: Fixed input side.
    """
    if variant == "bias":
        for module in model.modules():
            if isinstance(module, ShiftedWindowAttentionV2):
                with torch.no_grad():
                    module.register_buffer("frozen_bias", module.get_relative_position_bias())
                module.get_relative_position_bias = lambda module=module: module.frozen_bias
    elif any(name in variant for name in ("cached", "sdpa", "addressed")):
        mode = "addressed" if "addressed" in variant else "sdpa" if "sdpa" in variant else "cached"
        for stage, feature_index in enumerate(model.encoder.stage_feature_indices):
            for block in model.encoder.features[feature_index]:
                block.attn = FixedAttention(block.attn, size // (4 * 2 ** stage), mode)
    if "static" in variant:
        parameter = next(model.parameters())
        model.register_buffer("runtime_tile_count", torch.tensor(
            float(model.refinement_tile_quota()), device=parameter.device, dtype=parameter.dtype))

        def route(self: nn.Module, coarse: torch.Tensor, router: torch.Tensor,
                  forced: torch.Tensor | None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            tile = self.config.output_tile_size // self.config.patch_stride
            score = -F.avg_pool2d(coarse.abs(), tile, tile) + router
            if forced is not None:
                score = score + forced.to(score.dtype) * 1e4
            indices = torch.topk(score.flatten(1), self.refinement_tile_quota(),
                                 dim=1, sorted=False).indices
            selected_mask = torch.zeros(coarse.shape[0], self.tile_grid_size ** 2,
                                        dtype=torch.bool, device=coarse.device).scatter(
                                            1, indices, True)
            selected_mask = selected_mask.reshape(-1, self.tile_grid_size, self.tile_grid_size)
            return indices, {
                "semantic_selected_tiles": self.runtime_tile_count,
                "final_selected_tiles": self.runtime_tile_count,
                "semantic_selected_tile_mask": selected_mask,
                "detail_selected_tile_mask": torch.zeros_like(selected_mask),
            }

        model._route_tiles = MethodType(route, model)


def benchmark(function: Callable[[], object], iterations: int, warmup: int) -> dict[str, float]:
    """Measure synchronized host latency and CUDA event duration.

    :param function: GPU inference callable.
    :param iterations: Number of timed executions.
    :param warmup: Number of untimed executions.
    :return: Timing statistics in milliseconds.
    """
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    wall_times: list[float] = []
    gpu_times: list[float] = []
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    for _ in range(iterations):
        start = time.perf_counter()
        start_event.record()
        function()
        end_event.record()
        end_event.synchronize()
        wall_times.append((time.perf_counter() - start) * 1000)
        gpu_times.append(start_event.elapsed_time(end_event))
    return {"mean_ms": statistics.fmean(wall_times),
            "median_ms": statistics.median(wall_times),
            "min_ms": min(wall_times), "max_ms": max(wall_times),
            "gpu_mean_ms": statistics.fmean(gpu_times)}


def export_model(module: nn.Module, image: torch.Tensor, path: Path, dynamic: bool) -> None:
    """Export a float32 inference graph with fixed geometry.

    :param module: Inference module.
    :param image: Example image.
    :param path: Output ONNX model.
    :param dynamic: Export a symbolic batch dimension instead of batch one.
    """
    module.cpu().float().eval()
    export_image = image.cpu().float()
    dynamic_shapes = None
    if dynamic:
        export_image = export_image.repeat(2, 1, 1, 1)
        dynamic_shapes = ({0: torch.export.Dim("batch", min=1, max=4)},)
    torch.onnx.export(module, (export_image,), path, input_names=["image"],
                      opset_version=21, dynamo=True, external_data=False,
                      dynamic_shapes=dynamic_shapes)


def main() -> None:
    args_parser = argparse.ArgumentParser(description=__doc__)
    args_parser.add_argument("--variant", default="original")
    args_parser.add_argument("--scope", choices=("full", "encoder"), default="encoder")
    args_parser.add_argument("--iterations", type=int, default=30)
    args_parser.add_argument("--warmup", type=int, default=5)
    args_parser.add_argument("--profile", action="store_true")
    args_parser.add_argument("--export", action="store_true")
    args_parser.add_argument("--dynamic-export", action="store_true")
    args_parser.add_argument("--export-only", action="store_true")
    args_parser.add_argument("--sweep", action="store_true")
    args_parser.add_argument("--environment", action="store_true")
    args_parser.add_argument("--variants", nargs="+")
    args_parser.add_argument("--scopes", nargs="+", choices=("encoder", "full"))
    args_parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args_parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = args_parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    if args.environment:
        import onnxruntime
        import tensorrt
        import torchvision

        with args.checkpoint.open("rb") as checkpoint_file:
            checkpoint_hash = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
        metadata = {"torch": torch.__version__, "torchvision": torchvision.__version__,
                    "onnxruntime": onnxruntime.__version__, "tensorrt": tensorrt.__version__,
                    "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                    "device": str(torch.cuda.get_device_properties(0)),
                    "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                    "cudnn_benchmark": torch.backends.cudnn.benchmark,
                    "checkpoint_sha256": checkpoint_hash,
                    "nvidia_smi": subprocess.run(["nvidia-smi"], capture_output=True,
                                                  text=True, check=False).stdout}
        (args.output_dir / "environment.json").write_text(json.dumps(metadata, indent=2))
        print(json.dumps(metadata, indent=2))
        return
    if args.export_only:
        model = load_model(args.checkpoint).eval()
        image = torch.zeros(1, 3, model.config.image_size, model.config.image_size)
        with torch.inference_mode():
            specialize(model, args.variant, model.config.image_size)
            module = model.encoder if args.scope == "encoder" else SegmentationLogits(model)
            export_model(module, image,
                         args.output_dir / f"{args.scope}_{args.variant}.onnx",
                         args.dynamic_export)
        return
    if args.sweep:
        variants = args.variants or (
            "bias", "cached", "sdpa", "addressed", "channels", "graph",
            "cached_graph", "sdpa_graph", "fp16", "sdpa_fp16",
            "sdpa_fp16_channels", "sdpa_fp16_graph", "compile", "sdpa_compile")
        for scope in args.scopes or ("encoder", "full"):
            for variant in variants:
                command = [sys.executable, "-m", "onnx_perf.runtime_optimization",
                           "--scope", scope, "--variant", variant,
                           "--iterations", str(args.iterations), "--warmup", str(args.warmup),
                           "--checkpoint", str(args.checkpoint),
                           "--output-dir", str(args.output_dir)]
                if variant in ("bias", "cached", "sdpa", "addressed"):
                    command.append("--export")
                if variant in ("sdpa", "sdpa_fp16", "sdpa_compile"):
                    command.append("--profile")
                print(f"Running {scope} {variant}", flush=True)
                with (args.output_dir / f"{scope}_{variant}.log").open("w") as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                            check=False)
                print(f"Finished {scope} {variant}: {result.returncode}", flush=True)
        return
    torch.manual_seed(20261003)
    torch.set_num_threads(4)
    model = load_model(args.checkpoint).cuda().eval()
    size = model.config.image_size
    dtype = torch.float16 if "fp16" in args.variant else torch.float32
    image = torch.randn(1, 3, size, size, device="cuda")
    original = model.encoder if args.scope == "encoder" else SegmentationLogits(model)
    stem = f"{args.scope}_{args.variant}"
    report: dict[str, object] = {"variant": args.variant, "scope": args.scope,
                                "checkpoint": str(args.checkpoint), "size": size,
                                "iterations": args.iterations, "warmup": args.warmup}
    with torch.inference_mode():
        reference = original(image)
        reference_list = reference if isinstance(reference, list) else [reference]
        reference_list = [value.detach().cpu() for value in reference_list]
        del reference
        specialize(model, args.variant, size)
        model.eval()
        if "autotune" in args.variant:
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.benchmark_limit = 8
        if dtype == torch.float16:
            model.half()
            image = image.half()
        if "channels" in args.variant:
            model.to(memory_format=torch.channels_last)
            image = image.contiguous(memory_format=torch.channels_last)
        function_model = (model.encoder if args.scope == "encoder"
                          else SegmentationLogits(model).eval())
        if "compile" in args.variant:
            function_model = torch.compile(function_model, mode="default", fullgraph=True)
        function: Callable[[], object] = lambda: function_model(image)
        try:
            result = function()
            result_list = result if isinstance(result, list) else [result]
            errors = [(value.detach().float().cpu() - reference_value.float())
                      for value, reference_value in zip(result_list, reference_list)]
            report["max_abs_error"] = max(error.abs().max().item() for error in errors)
            report["mean_abs_error"] = statistics.fmean(
                error.abs().mean().item() for error in errors)
            report["finite"] = all(torch.isfinite(value).all().item() for value in result_list)
            if args.scope == "full":
                report["binary_disagreement"] = (
                    (result.float().cpu() > 0) != (reference_list[0] > 0)).float().mean().item()
            del result, result_list, errors
            if "graph" in args.variant:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        function_model(image)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = function_model(image)
                graph.replay()
                torch.cuda.synchronize()
                captured_list = captured if isinstance(captured, list) else [captured]
                report["graph_max_abs_error"] = max(
                    (value.float().cpu() - reference_value.float()).abs().max().item()
                    for value, reference_value in zip(captured_list, reference_list))
                function = graph.replay
            report["timing"] = benchmark(function, args.iterations, args.warmup)
            report["peak_memory_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
            if args.profile:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=True,
                ) as profiler:
                    for _ in range(3):
                        function()
                    torch.cuda.synchronize()
                profiler.export_chrome_trace(str(args.output_dir / f"{stem}_trace.json"))
                table = profiler.key_averages().table(sort_by="self_cuda_time_total", row_limit=70)
                (args.output_dir / f"{stem}_profile.txt").write_text(table)
                print(table, flush=True)
            if args.export:
                export_model(function_model, image, args.output_dir / f"{stem}.onnx",
                             args.dynamic_export)
        except Exception as error:
            report["error"] = f"{type(error).__name__}: {error}"
            (args.output_dir / f"{stem}_error.txt").write_text(traceback.format_exc())
            print(report["error"], flush=True)
        (args.output_dir / f"{stem}.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
    del model
    gc.collect()


if __name__ == "__main__":
    main()
