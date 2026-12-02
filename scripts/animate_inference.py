"""Animate dense predictions, selected tiles, and the final purple segmentation."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import visual_inspect as inspection
from evaluate import load_checkpoint_model


ImageArray = NDArray[np.uint8]


def positive_float(value: str) -> float:
    """Parse a finite positive CLI value.

    :param value: Command-line value.
    :return: Validated number.
    """
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return number


def parse_args() -> argparse.Namespace:
    """Parse input, output, and animation settings.

    :return: Parsed command-line options.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=PROJECT_ROOT / inspection.TEST_IMAGE_PATH)
    parser.add_argument("--checkpoint", type=Path,
                        default=PROJECT_ROOT / inspection.CHECKPOINT_DIR / "best.pt")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "test/inference.mp4")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fps", type=positive_float, default=30.0)
    parser.add_argument("--hold", type=positive_float, default=0.8,
                        help="Seconds to hold each stage (default: 0.8).")
    parser.add_argument("--transition", type=positive_float, default=1.0,
                        help="Seconds per smooth crossfade (default: 1.0).")
    parser.add_argument("--max-side", type=int, default=1024,
                        help="Maximum video image dimension, preserving aspect ratio.")
    parser.add_argument("--no-labels", action="store_true")
    args = parser.parse_args()
    if args.max_side < 2:
        parser.error("--max-side must be at least 2")
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must end in .mp4")
    if args.output.resolve() in (args.image.resolve(), args.checkpoint.resolve()):
        parser.error("--output must differ from the image and checkpoint")
    return args


def build_stages(image: ImageArray, masks: list[ImageArray], final_mask: ImageArray,
                 semantic_tiles: ImageArray, detail_tiles: ImageArray,
                 image_size: int) -> list[tuple[str, ImageArray]]:
    """Create colorized stages from actual model predictions.

    :param image: Original BGR image.
    :param masks: Dense side masks resized to the original image size.
    :param final_mask: Final mask from the inspection pipeline.
    :param semantic_tiles: Selected semantic-router regions.
    :param detail_tiles: Selected detail-router regions, if any.
    :param image_size: Checkpoint input resolution.
    :return: Ordered labels and BGR frames.
    """
    if len(masks) != 4:
        raise ValueError("Expected four dense side predictions (P32 through P256 at 1024).")
    stages = [("Input image", image)]
    for mask, stride in zip(masks, (32, 16, 8, 4), strict=True):
        size = image_size // stride
        stages.append((f"Dense prediction: {size} x {size}",
                       inspection.colorize(image, mask, hue=320, saturation=255)))
    tile_image = inspection.colorize_selected_tiles(stages[-1][1], semantic_tiles, detail_tiles)
    stages.append(("Selected tiles for sparse refinement", tile_image))
    stages.append(("Final segmentation", inspection.colorize(image, final_mask,
                                                             hue=320, saturation=255)))
    return stages


def write_video(stages: list[tuple[str, ImageArray]], output: Path, fps: float,
                hold: float, transition: float, max_side: int, labels: bool) -> int:
    """Stream held stages and smoothstep crossfades to an MP4 video.

    :param stages: Ordered stage labels and BGR images of the same size.
    :param output: MP4 destination.
    :param fps: Frames per second.
    :param hold: Hold duration per stage in seconds.
    :param transition: Crossfade duration in seconds.
    :param max_side: Maximum image dimension in the video.
    :param labels: Whether to add a separate label bar below the image.
    :return: Number of frames written.
    """
    height, width = stages[0][1].shape[:2]
    scale = min(1.0, max_side / max(height, width))
    video_width = max(2, int(width * scale) // 2 * 2)
    video_height = max(2, int(height * scale) // 2 * 2)
    bar_height = 48 if labels else 0
    frames = [cv2.resize(frame, (video_width, video_height), interpolation=cv2.INTER_AREA)
              for _, frame in stages]
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (video_width, video_height + bar_height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Could not open MP4 writer: {output}")
    hold_frames = max(1, round(hold * fps))
    transition_frames = max(1, round(transition * fps))
    frame_count = 0

    def emit(frame: ImageArray, label: str) -> None:
        """Write one frame with an optional fitted label.

        :param frame: Resized BGR image.
        :param label: Stage text.
        """
        if labels:
            frame = cv2.copyMakeBorder(frame, 0, bar_height, 0, 0, cv2.BORDER_CONSTANT,
                                       value=(30, 24, 30))
            text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
            font_scale = 0.6 * min(1.0, (video_width - 16) / max(1, text_width))
            if font_scale > 0:
                cv2.putText(frame, label, (8, video_height + 30), cv2.FONT_HERSHEY_SIMPLEX,
                            font_scale, (245, 245, 245), 1, cv2.LINE_AA)
        writer.write(frame)

    try:
        for index, (label, _) in enumerate(stages):
            if index:
                for step in range(1, transition_frames + 1):
                    progress = step / transition_frames
                    alpha = progress * progress * (3.0 - 2.0 * progress)
                    blended = cv2.addWeighted(frames[index - 1], 1.0 - alpha,
                                              frames[index], alpha, 0.0)
                    emit(blended, f"{stages[index - 1][0]} -> {label}")
                    frame_count += 1
            for _ in range(hold_frames):
                emit(frames[index], label)
                frame_count += 1
    finally:
        writer.release()
    return frame_count


def main() -> None:
    """Run one model inference and save an illustrative processing animation."""
    args = parse_args()
    device = torch.device(args.device)
    print(f"Loading {args.checkpoint} on {device}")
    model = load_checkpoint_model(args.checkpoint).to(device).eval()
    inspection.IMAGE_SIZE = model.config.image_size
    inspection.USE_RECURRENT = False
    inspection.USE_AMP = False
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    bgr_image = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    print("Running inference")
    final_mask, _, dense_masks, semantic_tiles, detail_tiles = inspection.inference(
        model, image, device)
    stages = build_stages(bgr_image, dense_masks, final_mask, semantic_tiles, detail_tiles,
                          model.config.image_size)
    count = write_video(stages, args.output, args.fps, args.hold, args.transition,
                        args.max_side, not args.no_labels)
    print(f"Saved {args.output}: {count} frames, {count / args.fps:.2f} seconds")


if __name__ == "__main__":
    main()
