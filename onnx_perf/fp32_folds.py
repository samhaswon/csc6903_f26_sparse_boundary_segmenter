"""Weight-preserving graph and model folds for the static FP32 ONNX export."""

import math
from collections.abc import Callable
from pathlib import Path
from types import MethodType

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnx import ModelProto, NodeProto, helper, numpy_helper

from model import DecoderFusionStage, SeparableResidualBlock, SparseBoundarySegmenter, TileRefiner
from .runtime_onnx import fold_static_data, lower_nonoverlapping_fold


def resize(value: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(value, size=size, mode="bilinear", align_corners=False)


def gate_before_resize(
    self: DecoderFusionStage, previous: torch.Tensor, lateral: torch.Tensor,
) -> torch.Tensor:
    size = lateral.shape[-2:]
    gate = resize(self.gate(previous), size).sigmoid()
    gated = self.lateral_proj(lateral) * gate
    value = self.fuse(torch.cat((resize(previous, size), gated), dim=1))
    for block in self.blocks:
        value = block(value)
    return value


def crop(tensor: torch.Tensor, border: int) -> torch.Tensor:
    return tensor[..., border:-border, border:-border] if border else tensor


def cropped_refinement(self: TileRefiner, value: torch.Tensor) -> torch.Tensor:
    """Elide halo pixels after their last spatial dependency."""
    consumed = 0
    attention_after = len(self.blocks) // 2 - 1
    for index, block in enumerate(self.blocks):
        remaining = sum(other.dw.dilation[0] for other in self.blocks[index + 1:])
        removable = max(0, self.export_halo - remaining) if index > attention_after else 0
        border = removable - consumed
        normalized = block.norm(value)
        if self.export_valid_depthwise and border:
            depthwise = block.dw
            padding = depthwise.padding[0] - border
            residual = F.conv2d(
                crop(normalized, max(0, -padding)), depthwise.weight, depthwise.bias,
                padding=max(0, padding), dilation=depthwise.dilation, groups=depthwise.groups,
            )
        else:
            residual = crop(block.dw(normalized), border)
        residual = block.pw2(block.activation(block.pw1(residual)))
        value = crop(value, border) + residual
        consumed = removable
        if index == attention_after:
            pooled = F.avg_pool2d(value, 4, 4)
            pooled = self.local_attn(self.local_attn_norm(pooled))
            value = value + resize(pooled, value.shape[-2:])
    return self.output(crop(value, self.export_halo - consumed))


def cropped_refiner(self: TileRefiner, patches: torch.Tensor, halo: int) -> torch.Tensor:
    return cropped_refinement(self, self.input_proj(patches))


def projected_corrections(
    self: SparseBoundarySegmenter, detail: torch.Tensor, decoder_feature: torch.Tensor,
    bottleneck: torch.Tensor, coarse_logits: torch.Tensor, indices: torch.Tensor,
) -> torch.Tensor:
    """Project the low-resolution sources before resize or broadcast."""
    config = self.config
    tile = config.output_tile_size
    halo = config.refine_halo
    stride = config.patch_stride
    coarse_tile = tile // stride
    coarse_halo = (halo + stride - 1) // stride
    coarse_kernel = coarse_tile + 2 * coarse_halo
    full_kernel = tile + 2 * halo
    batch, budget = indices.shape
    semantic = self.semantic_proj(decoder_feature)
    context = self.context_proj(bottleneck).flatten(2)
    context = context.gather(2, indices[:, None, :].expand(-1, context.shape[1], -1))
    context = context.transpose(1, 2).reshape(batch * budget, config.context_refine_dim, 1, 1)

    native = self._gather_unfolded(detail, indices, full_kernel, tile, halo)
    coarse = self._gather_unfolded(coarse_logits, indices, coarse_kernel, coarse_tile, coarse_halo)
    semantic = self._gather_unfolded(semantic, indices, coarse_kernel, coarse_tile, coarse_halo)
    projection = self.refiner.input_proj
    weights = self.export_projection_weights
    value = F.conv2d(native, weights[0], projection.bias)
    low_resolution = F.conv2d(torch.cat((coarse, semantic), dim=1), weights[1])
    projected_context = F.conv2d(context, weights[2])
    if self.export_low_context:
        low_resolution = low_resolution + projected_context
        value = value + resize(low_resolution, (full_kernel, full_kernel))
    else:
        value = value + resize(low_resolution, (full_kernel, full_kernel)) + projected_context
    correction = cropped_refinement(self.refiner, value)
    return correction.reshape(batch, budget, -1).transpose(1, 2)


def gather_selected(
    tensor: torch.Tensor, indices: torch.Tensor, kernel_size: int, stride: int, padding: int,
) -> torch.Tensor:
    """Read selected halo patches directly from a padded NCHW feature map."""
    batch, channels, _, width = tensor.shape
    padded = F.pad(tensor, (padding,) * 4)
    row_length = padded.shape[-1]
    tiles_per_row = (width + 2 * padding - kernel_size) // stride + 1
    axis = torch.arange(kernel_size, device=indices.device)
    offsets = (axis[:, None] * row_length + axis).reshape(1, 1, -1)
    starts = (indices // tiles_per_row) * stride * row_length + (indices % tiles_per_row) * stride
    spatial = (starts.unsqueeze(-1) + offsets).reshape(batch, -1)
    selected = padded.flatten(2).gather(2, spatial[:, None, :].expand(-1, channels, -1))
    patches = selected.reshape(batch, channels, -1, kernel_size, kernel_size)
    return patches.transpose(1, 2).reshape(-1, channels, kernel_size, kernel_size)


def apply_folds(model: SparseBoundarySegmenter, variant: str) -> None:
    """Apply trained-weight folds and spatial dead-code elimination to a fresh model."""
    for stage in model.decoder.stages:
        stage.forward = MethodType(gate_before_resize, stage)
    for block in model.modules():
        if isinstance(block, SeparableResidualBlock):
            block.pw2.weight.mul_(block.scale[:, None, None, None])
            block.pw2.bias.mul_(block.scale)
            if not any(block is refiner_block for refiner_block in model.refiner.blocks):
                block.scale.fill_(1)
    model.refiner.export_halo = model.config.refine_halo
    model.refiner.export_valid_depthwise = variant in ("valid", "gather-valid")
    model.refiner.forward = MethodType(cropped_refiner, model.refiner)
    if variant in ("projection", "projection-low", "gather", "valid", "gather-valid"):
        config = model.config
        weights = model.refiner.input_proj.weight.split(
            (config.detail_dim, 1 + config.semantic_refine_dim, config.context_refine_dim), dim=1
        )
        for index, weight in enumerate(weights):
            model.register_buffer(f"export_projection_weight_{index}", weight.contiguous().clone())
        model.export_projection_weights = tuple(
            getattr(model, f"export_projection_weight_{index}") for index in range(len(weights))
        )
        model.export_low_context = variant in ("projection-low", "valid", "gather-valid")
        model._tile_corrections = MethodType(projected_corrections, model)
    if variant in ("gather", "gather-valid"):
        model._gather_unfolded = gather_selected


def rewrite(model: ModelProto, replacement: Callable[[NodeProto], list[NodeProto]]) -> None:
    """Replace nodes in topological order and retain external tensor names.

    :param model: Graph to modify in place.
    :param replacement: Function returning the nodes to emit at each position.
    """
    nodes = [operation for node in model.graph.node for operation in replacement(node)]
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def static_shapes(model: ModelProto) -> dict[str, tuple[int, ...]]:
    """Read inferred shapes of activations in the fixed-size graph.

    :param model: Graph with statically shaped input.
    :return: Tensor shapes by name.
    """
    graph = onnx.shape_inference.infer_shapes(model).graph
    return {
        t.name: tuple(dim.dim_value for dim in t.type.tensor_type.shape.dim)
        for t in (*graph.input, *graph.value_info, *graph.output)
    }


def add_constant(model: ModelProto, name: str, value: np.ndarray) -> str:
    """Register a constant initializer under a graph-local name.

    :param model: Graph that takes ownership of the initializer.
    :param name: Unique value name.
    :param value: Tensor value.
    :return: Registered initializer name.
    """
    model.graph.initializer.append(numpy_helper.from_array(value, name))
    return name


def replace_group_norm(model: ModelProto) -> int:
    """Normalize each NCHW group with InstanceNormalization and restore channel affine.

    :param model: Geometry-folded FP32 graph containing GroupNormalization nodes.
    :return: Number of replaced normalization nodes.
    """
    shapes = static_shapes(model)
    weights = {tensor.name: tensor for tensor in model.graph.initializer}
    replaced = 0

    def replacement(node: NodeProto) -> list[NodeProto]:
        nonlocal replaced
        if node.op_type != "GroupNormalization":
            return [node]
        x, weight_name, bias_name = node.input
        shape = shapes[x]
        batch, channels, height, width = shape
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        groups = attrs["num_groups"]
        if (min(shape) <= 0 or channels % groups or attrs.get("stash_type", 1) != 1
                or any(weights[name].data_type != onnx.TensorProto.FLOAT
                       or tuple(weights[name].dims) != (channels,)
                       for name in (weight_name, bias_name))):
            raise ValueError(f"Unsupported FP32 GroupNorm at {node.name}")
        prefix = node.name + "_instance"
        packed_shape = add_constant(model, prefix + "_packed_shape", np.array(
            [batch, groups, math.prod((channels // groups, height, width))], dtype=np.int64,
        ))
        restored_shape = add_constant(model, prefix + "_nchw", np.array(shape, dtype=np.int64))
        scale = add_constant(model, prefix + "_ones", np.ones(groups, dtype=np.float32))
        bias = add_constant(model, prefix + "_zeros", np.zeros(groups, dtype=np.float32))
        per_channel = [
            add_constant(model, prefix + suffix,
                         numpy_helper.to_array(weights[name]).reshape(1, channels, 1, 1))
            for name, suffix in ((weight_name, "_scale"), (bias_name, "_bias"))
        ]
        packed, norm, restored, scaled = (
            prefix + suffix for suffix in ("_x", "_normalized", "_restored", "_scaled")
        )
        replaced += 1
        return [
            helper.make_node("Reshape", [x, packed_shape], [packed], name=prefix + "_pack"),
            helper.make_node("InstanceNormalization", [packed, scale, bias], [norm],
                             epsilon=attrs.get("epsilon", 1e-5), name=prefix),
            helper.make_node("Reshape", [norm, restored_shape], [restored],
                             name=prefix + "_restore"),
            helper.make_node("Mul", [restored, per_channel[0]], [scaled], name=prefix + "_mul"),
            helper.make_node("Add", [scaled, per_channel[1]], list(node.output),
                             name=prefix + "_add"),
        ]

    rewrite(model, replacement)
    return replaced


def prepare_portable_onnx(raw: Path, output: Path) -> None:
    """Apply the common geometry folding and nonoverlapping Col2Im lowering.

    :param raw: Raw ONNX export.
    :param output: Output directory for the prepared graph.
    """
    folded = onnx.load(raw)
    geometry = output / "geometry.onnx"
    onnx.save(fold_static_data(folded), geometry)
    del folded
    prepare_folded_onnx(geometry, output)


def prepare_folded_onnx(geometry: Path, output: Path) -> None:
    """Apply compatibility passes to an already geometry-folded graph.

    :param geometry: Folded ONNX input.
    :param output: Directory for basic and final models.
    """
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    basic = output / "basic.onnx"
    options.optimized_model_filepath = str(basic)
    session = ort.InferenceSession(str(geometry), options, providers=["CPUExecutionProvider"])
    del session
    model_proto = lower_nonoverlapping_fold(onnx.load(basic))
    onnx.checker.check_model(model_proto, full_check=True)
    onnx.save(model_proto, output / "fp32.onnx")
