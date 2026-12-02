from __future__ import annotations

import argparse
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from model import EncoderArchitecture, ModelConfig, SparseBoundarySegmenter


class ReportingFlopCounter(FlopCounterMode):
    """Record dispatched operations without a counting formula."""

    def __init__(self) -> None:
        super().__init__(display=False)
        self.uncounted_operations: set[str] = set()

    def _count_flops(self, func_packet: Any, out: Any, args: Any, kwargs: Any) -> Any:
        """Count supported operations and record the rest.

        :param func_packet: Dispatched operator packet.
        :param out: Operator result.
        :param args: Positional operator arguments.
        :param kwargs: Keyword operator arguments.
        :return: Operator result.
        """
        if func_packet not in self.flop_registry:
            self.uncounted_operations.add(str(func_packet))
        return super()._count_flops(func_packet, out, args, kwargs)


class FlopProfile(nn.Module):
    """Static-shape FLOP profile equivalent to the inference compute path."""

    def __init__(self, model: SparseBoundarySegmenter) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        model = self.model
        config = model.config
        features = model.encoder(image)
        coarse_tile = config.output_tile_size // config.patch_stride
        side, coarse, router, decoded, semantic_gates = model.decoder(features, coarse_tile)
        detail = model.detail_stem(image)
        semantic = model.semantic_proj(decoded)
        context = model.context_proj(features[-1])

        grid = config.image_size // config.output_tile_size
        selected = model.refinement_tile_quota()
        full_kernel = config.output_tile_size + config.refine_halo * 2
        refine_input_channels = (
            config.detail_dim
            + 1
            + config.semantic_refine_dim
            + config.context_refine_dim
        )
        patches = torch.empty(
            selected,
            refine_input_channels,
            full_kernel,
            full_kernel,
            device=image.device,
            dtype=image.dtype,
        )
        refined = model.refiner(patches, config.refine_halo)
        return (
            *side,
            *semantic_gates,
            coarse,
            router,
            detail,
            semantic,
            context,
            refined,
        )


def module_flops(
    flop_counts: Mapping[str, Mapping[Any, int]],
    module_suffix: str,
) -> int:
    """Return the aggregate FLOPs recorded for one module.

    :param flop_counts: Per-module operation counts from ``FlopCounterMode``.
    :param module_suffix: Fully qualified module-name suffix to locate.
    :return: Aggregate FLOPs for the matching module.
    """
    matches = [
        sum(operation_counts.values())
        for name, operation_counts in flop_counts.items()
        if name == module_suffix or name.endswith(f".{module_suffix}")
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"expected one FLOP-counter module ending in {module_suffix!r}, "
            f"found {len(matches)}"
        )
    return matches[0]


def module_parameters(module: nn.Module) -> int:
    """Count module parameters, including frozen parameters and excluding buffers.

    :param module: Module whose parameters should be counted recursively.
    :return: Number of scalar parameters, counting shared tensors once per module.
    """
    return sum(parameter.numel() for parameter in module.parameters())


def encoder_stages(model: SparseBoundarySegmenter) -> nn.Module:
    """Return the architecture's stage container.

    :param model: Model to inspect.
    :return: Encoder stage modules.
    """
    if model.config.encoder_architecture == EncoderArchitecture.EFFICIENTVIT_B2:
        return model.encoder.backbone.stages
    return model.encoder.features


def encoder_stage_path(model: SparseBoundarySegmenter, index: int) -> str:
    """Return the counter path for one encoder stage.

    :param model: Model to inspect.
    :param index: Index in the encoder stage container.
    :return: Module path used by the FLOP counter.
    """
    container = "backbone.stages" if (
        model.config.encoder_architecture == EncoderArchitecture.EFFICIENTVIT_B2
    ) else "features"
    return f"encoder.{container}.{index}"


def print_parameter_breakdown(model: SparseBoundarySegmenter) -> None:
    """Print model and stage parameter counts using the FLOP breakdown's grouping.

    :param model: Model to summarize without running a forward pass.
    """
    print(f"Parameters: {module_parameters(model):,}")
    print(f"Encoder parameters: {module_parameters(model.encoder):,}")
    encoder_stage_counts = [
        module_parameters(encoder_stages(model)[index])
        for index in model.encoder.stage_feature_indices
    ]
    for index, count in enumerate(encoder_stage_counts, start=1):
        print(f"  Encoder stage {index}: {count:,}")
    encoder_other = module_parameters(model.encoder) - sum(encoder_stage_counts)
    print(f"  Other encoder parameters (patch embedding/merging): {encoder_other:,}")
    print(f"Decoder parameters: {module_parameters(model.decoder):,}")
    print(f"  Bottleneck attention parameters: "
          f"{module_parameters(model.decoder.bottleneck_attention):,}")
    decoder_stage_counts = [module_parameters(stage) for stage in model.decoder.stages]
    for index, count in enumerate(decoder_stage_counts, start=1):
        print(f"  Decoder stage {index}: {count:,}")
    decoder_other = (
        module_parameters(model.decoder)
        - sum(decoder_stage_counts)
        - module_parameters(model.decoder.bottleneck_attention)
    )
    print(f"  Other decoder parameters (projections/heads/gates/routing): {decoder_other:,}")
    print(f"Detail stem parameters: {module_parameters(model.detail_stem):,}")
    print(f"Semantic projection parameters: {module_parameters(model.semantic_proj):,}")
    print(f"Context projection parameters: {module_parameters(model.context_proj):,}")
    print(f"Final refiner parameters: {module_parameters(model.refiner):,}")
    print("Parameter counts include frozen weights, exclude buffers, and do not scale with tiles.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--refine-fraction", type=float, default=0.1875)
    parser.add_argument("--bottleneck-attention-blocks", type=int, default=1)
    parser.add_argument("--p32-attention-dim", type=int, choices=(112, 256), default=256)
    parser.add_argument("--p256-cross-attention", action="store_true")
    parser.add_argument("--encoder", choices=[item.value for item in EncoderArchitecture],
                        default=EncoderArchitecture.SWINV2_TINY.value)
    args = parser.parse_args()

    config = ModelConfig(
        image_size=args.size,
        encoder_architecture=EncoderArchitecture(args.encoder),
        max_refine_fraction=args.refine_fraction,
        bottleneck_attention_blocks=args.bottleneck_attention_blocks,
        p32_attention_dim=args.p32_attention_dim,
        p256_cross_attention=args.p256_cross_attention,
    )
    model = SparseBoundarySegmenter(config, load_pretrained_encoder=False).to("meta").eval()

    profile = FlopProfile(model)
    image = torch.empty(1, 3, args.size, args.size, device="meta")

    with ReportingFlopCounter() as counter:
        profile(image)

    total = counter.get_total_flops()
    flop_counts = counter.get_flop_counts()
    encoder_flops = module_flops(flop_counts, "encoder")
    stage_flops = [
        module_flops(flop_counts, encoder_stage_path(model, feature_index))
        for feature_index in model.encoder.stage_feature_indices
    ]
    if config.encoder_architecture == EncoderArchitecture.EFFICIENTVIT_B2:
        print(f"Backbone FLOPs: {module_flops(flop_counts, 'encoder.backbone') / 1e9:.3f} GFLOPs")
        adapter_flops = sum(module_flops(flop_counts, f"encoder.adapters.{i}")
                            for i in range(4))
        print(f"Feature adapter FLOPs: {adapter_flops / 1e9:.3f} GFLOPs")
        print(f"Feature adapter parameters: {module_parameters(model.encoder.adapters):,}")
    else:
        print(f"Backbone FLOPs: {encoder_flops / 1e9:.3f} GFLOPs")
        print("Feature adapter FLOPs: 0 (Swin layout conversion)")
    decoder_flops = module_flops(flop_counts, "decoder")
    decoder_stage_flops = [
        module_flops(flop_counts, f"decoder.stages.{stage_index}")
        for stage_index in range(len(model.decoder.stages))
    ]
    refiner_flops = module_flops(flop_counts, "refiner")
    refinement_grid = args.size // config.output_tile_size
    total_refinement_tiles = refinement_grid * refinement_grid
    selected_refinement_tiles = model.refinement_tile_quota()
    print_parameter_breakdown(model)
    print(f"PyTorch-counted model FLOPs: {total / 1e9:.2f} GFLOPs")
    print(f"Encoder FLOPs: {encoder_flops / 1e9:.2f} GFLOPs")
    for stage_index, flops in enumerate(stage_flops, start=1):
        print(f"  Encoder stage {stage_index}: {flops / 1e9:.2f} GFLOPs")
    print(
        "  Encoder stage rows exclude the stem, Swin patch merging, and feature adapters."
    )
    print(f"Decoder FLOPs: {decoder_flops / 1e9:.2f} GFLOPs")
    if config.bottleneck_attention_blocks:
        attention_flops = module_flops(flop_counts, "decoder.bottleneck_attention")
        print(f"  Bottleneck full attention: {attention_flops / 1e9:.3f} GFLOPs")
    for stage_index, flops in enumerate(decoder_stage_flops, start=1):
        output_size = args.size // (2 ** (5 - stage_index))
        print(
            f"  Decoder stage {stage_index} ({output_size}x{output_size}): "
            f"{flops / 1e9:.2f} GFLOPs"
        )
    print(
        "  Decoder stage rows count fusion modules only; bottleneck attention, seed projection, "
        "prediction heads, semantic gates, and routing are included in the decoder total."
    )
    print(
        f"Sparse {args.size}x{args.size} refinement stage "
        f"({selected_refinement_tiles}/{total_refinement_tiles} tiles): "
        f"{refiner_flops / 1e9:.2f} GFLOPs"
    )
    print(f"Budget utilization: {total / 450e9 * 100:.1f}% of 450 GFLOPs")
    print(
        "This profiles the dense encoder/decoder path plus the configured maximum "
        "number of heavy refinement tiles. Routing/gather/scatter bookkeeping is omitted."
    )
    print(
        "PyTorch's FlopCounterMode is formula-based; unsupported operators contribute zero "
        "unless they decompose into supported operators."
    )
    print("Operations without FLOP formulas (includes shape/view operations): "
          + ", ".join(sorted(counter.uncounted_operations)))


if __name__ == "__main__":
    main()
