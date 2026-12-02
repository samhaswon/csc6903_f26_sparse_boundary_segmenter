"""Persist an exact integer-K sweep of supported arithmetic FLOPs on meta tensors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.flop_counter import FlopCounterMode

from model import EncoderArchitecture, ModelConfig, SparseBoundarySegmenter
from evaluate_dynamic_budget import FLOP_LOOKUP, TILE_BATCH_SIZE, predict


def main() -> None:
    """Count the evaluation execution path for every possible refinement budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--refine-fraction", type=float, default=0.1875)
    parser.add_argument("--bottleneck-attention-blocks", type=int, default=1)
    parser.add_argument("--p32-attention-dim", type=int, choices=(112, 256), default=256)
    parser.add_argument("--p256-cross-attention", action="store_true")
    parser.add_argument("--encoder", choices=[item.value for item in EncoderArchitecture],
                        default=EncoderArchitecture.SWINV2_TINY.value)
    args = parser.parse_args()
    model_config = ModelConfig(
        image_size=args.size,
        encoder_architecture=EncoderArchitecture(args.encoder),
        max_refine_fraction=args.refine_fraction,
        bottleneck_attention_blocks=args.bottleneck_attention_blocks,
        p32_attention_dim=args.p32_attention_dim,
        p256_cross_attention=args.p256_cross_attention,
    )
    model = SparseBoundarySegmenter(model_config, load_pretrained_encoder=False).eval()
    config = repr(model.config)
    model.to("meta")
    size = model.config.image_size
    tiles = (size // model.config.output_tile_size) ** 2
    rgb = torch.empty(1, 3, size, size, device="meta")
    counts: dict[str, int] = {}
    for budget in range(tiles + 1):
        indices = torch.arange(budget, device="meta").view(1, -1)
        with FlopCounterMode(display=False) as counter:
            predict(model, rgb, indices)
        counts[str(budget)] = counter.get_total_flops()
        if budget % 64 == 0:
            print(f"K={budget}/{tiles}: {counts[str(budget)]:,}", flush=True)
    FLOP_LOOKUP.parent.mkdir(parents=True, exist_ok=True)
    FLOP_LOOKUP.write_text(json.dumps({
        "config": config, "tile_batch_size": TILE_BATCH_SIZE,
        "torch_version": torch.__version__,
        "definition": "PyTorch supported arithmetic FLOPs; MAC=2; excludes selection, "
                      "preprocessing, metrics, and unsupported elementwise/memory operations",
        "flops_by_k": counts,
    }, indent=2) + "\n")
    print(FLOP_LOOKUP)


if __name__ == "__main__":
    main()
