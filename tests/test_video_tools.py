"""CPU unit tests, without running either CLI or loading a project checkpoint."""

import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from scripts import video_common as video
from scripts.deep_dream_video import dream_frame
from scripts.mask_video import mask_frame


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(image_size=8)
        self.weight = nn.Parameter(torch.tensor(2.0))

    def encoder(self, pixels: torch.Tensor) -> list[torch.Tensor]:
        return [pixels * self.weight]

    def forward(self, pixels: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": pixels[:, :1] * 0}


class VideoToolsTest(unittest.TestCase):
    def test_mask_preserves_dimensions_and_probabilities(self) -> None:
        model = TinyModel()
        result = mask_frame(model, Image.new("RGB", (13, 9)), torch.device("cpu"))
        self.assertEqual(result.size, (13, 9))
        self.assertEqual(result.mode, "L")
        np.testing.assert_allclose(np.array(result) / 255.0, 0.5, atol=1 / 255.0)
        self.assertIsNone(model.weight.grad)

    def test_dream_ascends_without_accumulating_parameter_gradients(self) -> None:
        model = TinyModel().eval().requires_grad_(False)
        source = Image.new("L", (8, 8), 180)
        result = dream_frame(model, source, torch.device("cpu"), 3, 0.01, -1)
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.size, source.size)
        before = video.image_tensor(source, 8, torch.device("cpu"))
        after = video.image_tensor(result, 8, torch.device("cpu"))
        self.assertGreater(video.normalize(after).square().mean().item(),
                           video.normalize(before).square().mean().item())
        self.assertIsNone(model.weight.grad)
        with self.assertRaises(ValueError):
            dream_frame(model, source, torch.device("cpu"), 1, 0.01, 2)

    def test_ffmpeg_staging_limits_cleanup_and_rate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for limited in (True, False):
                commands = []
                staged_directories = []
                args = argparse.Namespace(input=root / "input.mov",
                                          output=root / f"{limited}.mp4", fps=None,
                                          test=limited, temp_dir=root)

                def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
                    commands.append(command)
                    if command[0] == "ffprobe":
                        return SimpleNamespace(stdout=json.dumps({"streams": [
                            {"avg_frame_rate": "30000/1001"}]}))
                    if command[-1].endswith(".png"):
                        frame_root = Path(command[-1]).parent
                        staged_directories.append(frame_root)
                        for index in (1, 2):
                            Image.new("RGB", (7, 5)).save(frame_root / f"{index:09d}.png")
                    else:
                        Path(command[-1]).write_bytes(b"encoded")
                    return SimpleNamespace()

                with patch.object(video.subprocess, "run", side_effect=fake_run):
                    count = video.process_video(args, lambda image: image.convert("L"))
                self.assertEqual(count, 2)
                self.assertEqual(args.output.read_bytes(), b"encoded")
                self.assertEqual("-frames:v" in commands[1], limited)
                if limited:
                    self.assertEqual(commands[1][commands[1].index("-frames:v") + 1], "20")
                self.assertIn("fps=30000/1001", commands[1])
                self.assertIn("30000/1001", commands[2])
                self.assertTrue(all(not path.exists() for path in staged_directories))

    def test_cleanup_on_transform_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = argparse.Namespace(input=root / "in.mov", output=root / "out.mp4",
                                      fps=24, test=True, temp_dir=root)

            def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
                if command[0] == "ffprobe":
                    return SimpleNamespace(stdout='{"streams": [{}]}')
                Image.new("RGB", (2, 2)).save(Path(command[-1]).parent / "000000001.png")
                return SimpleNamespace()

            with patch.object(video.subprocess, "run", side_effect=fake_run):
                with self.assertRaisesRegex(RuntimeError, "transform failed"):
                    video.process_video(args, lambda image: (_ for _ in ()).throw(
                        RuntimeError("transform failed")))
            self.assertEqual(list(root.iterdir()), [])

    def test_defaults_and_numeric_validation(self) -> None:
        args = video.parser("test").parse_args(["in.mov", "out.mp4"])
        self.assertFalse(args.test)
        self.assertEqual(args.checkpoint, video.PROJECT_ROOT / "checkpoints/baseline_dis/best.pt")
        for value in ("nan", "inf", "0", "-1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                video.positive_float(value)


if __name__ == "__main__":
    unittest.main()
