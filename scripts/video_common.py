"""Shared bounded-memory FFmpeg video processing for the creative video tools."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data import IMAGENET_MEAN, IMAGENET_STD


def positive_int(value: str) -> int:
    """Parse a positive integer.

    :param value: CLI text.
    """
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def positive_float(value: str) -> float:
    """Parse a finite positive float.

    :param value: CLI text.
    """
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def parser(description: str) -> argparse.ArgumentParser:
    """Build common video options.

    :param description: CLI description.
    """
    result = argparse.ArgumentParser(description=description)
    result.add_argument("input", type=Path)
    result.add_argument("output", type=Path, help="MP4 output (silent H.264 video).")
    result.add_argument("--checkpoint", type=Path,
                        default=PROJECT_ROOT / "checkpoints/baseline_dis/best.pt")
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--test", action="store_true", help="Process only the first 20 frames.")
    result.add_argument("--fps", type=positive_float,
                        help="Constant output frame rate; defaults to the source average rate.")
    result.add_argument("--temp-dir", type=Path, help="Parent directory for temporary PNG frames.")
    return result


def validate_args(args: argparse.Namespace, cli: argparse.ArgumentParser) -> None:
    """Reject invalid paths before decoding or loading a model.

    :param args: Parsed options.
    :param cli: Parser used to report errors.
    """
    if not args.input.is_file():
        cli.error(f"input does not exist: {args.input}")
    if not args.checkpoint.is_file():
        cli.error(f"checkpoint does not exist: {args.checkpoint}")
    if args.output.suffix.lower() != ".mp4":
        cli.error("output must end in .mp4")
    if args.output.resolve() in (args.input.resolve(), args.checkpoint.resolve()):
        cli.error("output must differ from input and checkpoint")
    if args.output.exists():
        cli.error("output already exists; choose a new path")
    for executable in ("ffmpeg", "ffprobe"):
        if shutil.which(executable) is None:
            cli.error(f"{executable} is required on PATH")


def normalize(image: torch.Tensor) -> torch.Tensor:
    """Apply training normalization to RGB pixels in [0, 1].

    :param image: BCHW float tensor.
    """
    mean = image.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = image.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (image - mean) / std


def image_tensor(image: Image.Image, size: int, device: torch.device) -> torch.Tensor:
    """Resize RGB pixels to the model's saved resolution.

    :param image: Source image.
    :param size: Square model resolution.
    :param device: Compute device.
    """
    array = np.array(image.convert("RGB"), copy=True)
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    return F.interpolate(tensor, (size, size), mode="bilinear", align_corners=False).to(device)


def tensor_image(tensor: torch.Tensor, size: tuple[int, int]) -> Image.Image:
    """Convert BCHW pixels to an image at original dimensions.

    :param tensor: One or three channels in [0, 1].
    :param size: PIL width and height.
    """
    tensor = F.interpolate(tensor.detach(), (size[1], size[0]), mode="bilinear",
                           align_corners=False).clamp(0, 1)
    array = tensor[0].mul(255).round().byte().cpu().permute(1, 2, 0).numpy()
    return Image.fromarray(array[:, :, 0] if array.shape[2] == 1 else array)


def process_video(args: argparse.Namespace,
                  transform: Callable[[Image.Image], Image.Image]) -> int:
    """Decode to disk and transform one frame at a time, then encode silently.

    :param args: Common video options.
    :param transform: Single-frame transformation.
    :return: Number of processed frames.
    """
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=avg_frame_rate", "-of", "json", str(args.input.resolve())],
        check=True, capture_output=True, text=True,
    )
    streams = json.loads(probe.stdout).get("streams", [])
    if not streams:
        raise ValueError("Input contains no video stream")
    try:
        fps = Fraction(str(args.fps)) if args.fps else Fraction(streams[0]["avg_frame_rate"])
    except (ValueError, ZeroDivisionError, KeyError) as error:
        raise ValueError("Cannot determine source frame rate; specify --fps") from error
    if fps <= 0:
        raise ValueError("Invalid source frame rate; specify --fps")
    with tempfile.TemporaryDirectory(prefix="sbs-video-", dir=args.temp_dir) as directory:
        frames = Path(directory)
        pattern = str(frames / "%09d.png")
        command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(args.input.resolve()),
                   "-map", "0:v:0", "-vf", f"fps={fps}"]
        if args.test:
            command += ["-frames:v", "20"]
        subprocess.run(command + [pattern], check=True)
        count = 0
        while True:
            path = frames / f"{count + 1:09d}.png"
            if not path.exists():
                break
            with Image.open(path) as source:
                output = transform(source)
            output.save(path)
            output.close()
            count += 1
            print(f"Processed frame {count}", flush=True)
        if not count:
            raise ValueError("Input decoded to zero frames")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        staged = frames / "output.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-framerate", str(fps), "-i", pattern,
             "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-vf",
             "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(staged)], check=True,
        )
        with staged.open("rb") as source, args.output.open("xb") as destination:
            shutil.copyfileobj(source, destination)
    return count
