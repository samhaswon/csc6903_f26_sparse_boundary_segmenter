"""Generate a grayscale probability-mask video with SparseBoundarySegmenter.

Example: python scripts/mask_video.py input.mov masks.mp4 --test
Frames are resized to the checkpoint resolution for inference and restored to
source dimensions. Output is silent, constant-frame-rate H.264; odd dimensions
are padded by one pixel. Temporary disk space scales with video length.
"""

from __future__ import annotations

from PIL import Image
import torch

try:
    from . import video_common as video
except ImportError:
    import video_common as video

from evaluate import load_checkpoint_model


def mask_frame(model: torch.nn.Module, image: Image.Image,
               device: torch.device) -> Image.Image:
    """Predict a continuous foreground mask, without per-frame min-max scaling.

    :param model: Loaded segmentation model.
    :param image: RGB source frame.
    :param device: Compute device.
    """
    with torch.inference_mode():
        pixels = video.image_tensor(image, model.config.image_size, device)
        probabilities = model(video.normalize(pixels))["logits"].sigmoid()
        return video.tensor_image(probabilities, image.size)


def main() -> None:
    """Load the checkpoint and process the input video."""
    cli = video.parser(__doc__)
    args = cli.parse_args()
    video.validate_args(args, cli)
    device = torch.device(args.device)
    model = load_checkpoint_model(args.checkpoint).to(device).eval()
    count = video.process_video(args, lambda image: mask_frame(model, image, device))
    print(f"Saved {args.output}: {count} frames")


if __name__ == "__main__":
    main()
