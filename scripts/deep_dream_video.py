"""Deep dream a mask video using SparseBoundarySegmenter's learned encoder.

Example: python scripts/deep_dream_video.py masks.mp4 dream.mp4 --test
Each grayscale mask seeds RGB pixels, optimized to amplify encoder feature energy.
Output is a color dream, not a segmentation mask. Frames are independent and may
flicker. More iterations cost more compute; gradients can require substantial
VRAM. Use --device cpu if necessary. Video is silent and constant-frame-rate;
PNG staging uses disk space proportional to duration. Odd dimensions are padded.
"""

from __future__ import annotations

from PIL import Image
import torch

try:
    from . import video_common as video
except ImportError:
    import video_common as video

from evaluate import load_checkpoint_model


def dream_frame(model: torch.nn.Module, image: Image.Image, device: torch.device,
                iterations: int, step_size: float, feature_level: int) -> Image.Image:
    """Perform normalized gradient ascent on encoder feature energy.

    :param model: Frozen evaluation model.
    :param image: Mask frame, interpreted as grayscale.
    :param device: Compute device.
    :param iterations: Number of gradient updates.
    :param step_size: Pixel update scale in [0, 1] units.
    :param feature_level: Encoder feature index, with -1 selecting the deepest.
    """
    pixels = video.image_tensor(image.convert("L"), model.config.image_size, device)
    with torch.enable_grad():
        for _ in range(iterations):
            pixels = pixels.detach().requires_grad_(True)
            features = model.encoder(video.normalize(pixels))
            if not -len(features) <= feature_level < len(features):
                raise ValueError(f"feature level must be between {-len(features)} "
                                 f"and {len(features) - 1}")
            objective = features[feature_level].square().mean()
            gradient, = torch.autograd.grad(objective, pixels)
            if not torch.isfinite(gradient).all():
                raise RuntimeError("Non-finite dream gradient; try a smaller --step-size")
            with torch.no_grad():
                pixels = (pixels + step_size * gradient / gradient.abs().mean().clamp_min(
                    1e-8)).clamp(0, 1)
            del features, objective, gradient
    return video.tensor_image(pixels, image.size)


def main() -> None:
    """Load frozen model weights and dream each decoded mask frame."""
    cli = video.parser(__doc__)
    cli.add_argument("--iterations", type=video.positive_int, default=20)
    cli.add_argument("--step-size", type=video.positive_float, default=0.02)
    cli.add_argument("--feature-level", type=int, default=-1,
                     help="Encoder feature index (default: -1, deepest).")
    args = cli.parse_args()
    video.validate_args(args, cli)
    device = torch.device(args.device)
    model = load_checkpoint_model(args.checkpoint).to(device).eval().requires_grad_(False)
    count = video.process_video(args, lambda image: dream_frame(
        model, image, device, args.iterations, args.step_size, args.feature_level))
    print(f"Saved {args.output}: {count} frames")


if __name__ == "__main__":
    main()
