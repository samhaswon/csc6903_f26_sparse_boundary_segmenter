from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Suppress DecompressionBombWarning for high-resolution datasets, as cameras can actually do greater
# than this supposed resolution. Though, it could be an error in the dataset in some rare cases.
Image.MAX_IMAGE_PIXELS = None

class PairedSegmentationDataset(Dataset):
    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        image_size: int,
        training: bool = True,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size
        self.training = training
        # Keep this perturbation subtle: dense segmentation depends on precise
        # local structure near object boundaries.
        self.gaussian_noise = v2.GaussianNoise(mean=0.0, sigma=0.02, clip=True) if training else None
        images = self._files_by_stem(self.image_dir)
        masks = self._files_by_stem(self.mask_dir)
        basenames = sorted(images.keys() & masks.keys())
        self.paths = [(images[basename], masks[basename]) for basename in basenames]
        if not self.paths:
            raise RuntimeError("no image/mask pairs found")

    @staticmethod
    def _files_by_stem(directory: Path) -> dict[str, Path]:
        """Index files by basename so paired folders may use different extensions."""
        paths: dict[str, Path] = {}
        for path in directory.iterdir():
            if not path.is_file():
                continue
            if path.stem in paths:
                raise ValueError(f"duplicate basename {path.stem!r} in {directory}")
            paths[path.stem] = path
        return paths

    def __len__(self) -> int:
        return len(self.paths)

    def _resize(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        """Resize paired inputs to the square shape used during evaluation."""
        size = (self.image_size, self.image_size)
        return (
            TF.resize(image, size, InterpolationMode.BILINEAR, antialias=True),
            TF.resize(mask, size, InterpolationMode.NEAREST),
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.paths[index]
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        if image.size != mask.size:
            raise ValueError(f"size mismatch for {image_path.name}: {image.size} vs {mask.size}")

        image, mask = self._resize(image, mask)

        if self.training and random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        image_tensor = TF.to_tensor(image)
        if self.gaussian_noise is not None:
            image_tensor = self.gaussian_noise(image_tensor)
        image_tensor = TF.normalize(image_tensor, IMAGENET_MEAN, IMAGENET_STD)
        mask_tensor = TF.pil_to_tensor(mask).float().div_(255.0)
        # mask_tensor = (mask_tensor >= 0.5).float()
        return image_tensor, mask_tensor
