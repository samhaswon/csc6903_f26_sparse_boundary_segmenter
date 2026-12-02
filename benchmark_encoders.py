"""Compare pretrained encoders with identical native-resolution inference settings."""

from __future__ import annotations

import argparse
import gc
import statistics
import time

import torch
from torch import nn

from model import EncoderArchitecture, ModelConfig, SparseBoundarySegmenter


def measure(module: nn.Module, image: torch.Tensor, warmup: int, iterations: int) -> float:
    """Return mean synchronized inference latency in milliseconds.

    :param module: Encoder or full model in evaluation mode.
    :param image: Resident batch-one input.
    :param warmup: Unmeasured warm-up iterations.
    :param iterations: Timed iterations.
    :return: Mean latency in milliseconds.
    """
    def synchronize() -> None:
        if image.is_cuda:
            torch.cuda.synchronize(image.device)

    times: list[float] = []
    with torch.inference_mode():
        for _ in range(warmup):
            module(image)
        synchronize()
        for _ in range(iterations):
            synchronize()
            start = time.perf_counter()
            module(image)
            synchronize()
            times.append((time.perf_counter() - start) * 1000)
    return statistics.mean(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--swin-weights")
    parser.add_argument("--efficientvit-weights")
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1 or args.threads < 1:
        parser.error("warmup must be nonnegative; iterations and threads must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    torch.manual_seed(1337)
    image = torch.randn(1, 3, 1024, 1024, device=device)
    print(f"Device={device}; torch={torch.__version__}; threads={args.threads}; "
          f"batch=1; size=1024; FP32; eager; warmup={args.warmup}; iterations={args.iterations}")
    print("TF32 matmul=" + str(torch.backends.cuda.matmul.allow_tf32)
          + "; TF32 cuDNN=" + str(torch.backends.cudnn.allow_tf32))
    print("Pretrained backbones, randomly initialized decoder/adapters; model-only latency.")
    for architecture in EncoderArchitecture:
        weights = args.swin_weights if architecture == EncoderArchitecture.SWINV2_TINY else (
            args.efficientvit_weights
        )
        model = SparseBoundarySegmenter(ModelConfig(
            encoder_architecture=architecture, pretrained_weights_path=weights
        )).to(device).eval()
        encoder_ms = measure(model.encoder, image, args.warmup, args.iterations)
        full_ms = measure(model, image, args.warmup, args.iterations)
        print(f"{architecture.value}: encoder={encoder_ms:.2f} ms; full_model={full_ms:.2f} ms")
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
