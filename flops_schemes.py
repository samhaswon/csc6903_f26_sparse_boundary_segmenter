"""Count static recurrent FLOPs (MAC=2), without datasets or checkpoints.

Dense includes the 1024 full-image path and the extra semantic/context
projections cached by evaluate_recurrent. Refiner at 1024 counts the heavy
refiner; Refiner at 4096 includes its per-tile RGB detail stem. Routing,
sampling, interpolation and unsupported arithmetic are not counted, as in
flops.py. The core quota has a one-tile minimum; the 4096 quota can be zero.
"""

from __future__ import annotations

import argparse
import math

import torch

from flops import FlopProfile, ReportingFlopCounter, module_flops
from model import EncoderArchitecture, ModelConfig, SparseBoundarySegmenter


@torch.inference_mode()
def static_flops(config: ModelConfig) -> tuple[int, int, int]:
    """Profile one 1024 core pass followed by one 4096 refinement pass.

    :param config: Core architecture and static tile budget.
    :return: Dense, core refiner, and recurrent stem/refiner FLOPs.
    """
    if config.image_size != 1024 or not 0.0 <= config.max_refine_fraction <= 1.0:
        raise ValueError("require a 1024 core and refine fraction in [0, 1]")
    model = SparseBoundarySegmenter(config, load_pretrained_encoder=False).to("meta").eval()
    with ReportingFlopCounter() as counter:
        FlopProfile(model)(torch.empty(1, 3, 1024, 1024, device="meta"))
    counts = counter.get_flop_counts()
    core_refiner = module_flops(counts, "refiner")
    # predict_recurrent repeats these projections to retain the feature cache.
    dense = (counter.get_total_flops() - core_refiner
             + module_flops(counts, "semantic_proj") + module_flops(counts, "context_proj"))
    width = config.output_tile_size + 2 * config.refine_halo
    channels = (config.detail_dim + 1 + config.semantic_refine_dim
                + config.context_refine_dim)
    with ReportingFlopCounter() as counter:
        model.detail_stem(torch.empty(1, 3, width + 4, width + 4, device="meta"))
        model.refiner(torch.empty(1, channels, width, width, device="meta"), config.refine_halo)
    selected = math.ceil((4096 // config.output_tile_size) ** 2 * config.max_refine_fraction)
    return dense, core_refiner, selected * counter.get_total_flops()


def main() -> None:
    """Report aggregate FLOPs for the requested static allocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine-fraction", type=float, default=0.1875)
    parser.add_argument("--bottleneck-attention-blocks", type=int, default=1)
    parser.add_argument("--p32-attention-dim", type=int, choices=(112, 256), default=256)
    parser.add_argument("--p256-cross-attention", action="store_true")
    parser.add_argument("--encoder", choices=[item.value for item in EncoderArchitecture],
                        default=EncoderArchitecture.SWINV2_TINY.value)
    args = parser.parse_args()
    if not 0.0 <= args.refine_fraction <= 1.0:
        parser.error("--refine-fraction must be in [0, 1]")
    config = ModelConfig(
        image_size=1024,
        encoder_architecture=EncoderArchitecture(args.encoder),
        max_refine_fraction=args.refine_fraction,
        bottleneck_attention_blocks=args.bottleneck_attention_blocks,
        p32_attention_dim=args.p32_attention_dim,
        p256_cross_attention=args.p256_cross_attention,
    )
    counts = static_flops(config)
    for label, count in zip(
        ("Dense FLOPs", "Refiner at 1024", "Refiner at 4096"), counts
    ):
        print(f"{label}: {count / 1e9:.3f} GFLOPs")
    print(f"Total FLOPs: {sum(counts) / 1e9:.3f} GFLOPs")


if __name__ == "__main__":
    main()
