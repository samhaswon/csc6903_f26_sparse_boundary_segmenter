"""Offline MIT EfficientViT backbone integration, without segmentation-head construction."""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from model import ModelConfig


OFFICIAL_B2_SOURCE = (
    "https://huggingface.co/han-cai/efficientvit-seg/resolve/main/"
    "efficientvit_seg_b2_ade20k.pt"
)


def unwrap_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
    """Extract tensor weights from common, possibly nested checkpoint wrappers.

    :param checkpoint: Deserialized local checkpoint.
    :return: Tensor state dictionary with wrapper prefixes removed.
    """
    while isinstance(checkpoint, Mapping):
        wrapper = next(
            (key for key in ("state_dict", "model", "model_state_dict", "network")
             if isinstance(checkpoint.get(key), Mapping)),
            None,
        )
        if wrapper is None:
            break
        checkpoint = checkpoint[wrapper]
    if not isinstance(checkpoint, Mapping):
        raise ValueError("checkpoint does not contain a state dictionary")
    state: dict[str, torch.Tensor] = {}
    for key, value in checkpoint.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            continue
        while key.startswith(("module.", "_orig_mod.", "model.", "encoder.")):
            key = key.split(".", 1)[1]
        if key in state:
            raise ValueError(f"duplicate checkpoint key after normalization: {key}")
        state[key] = value
    if not state:
        raise ValueError("checkpoint contains no tensor weights")
    return state


class EfficientViTB2Encoder(nn.Module):
    """Native stride-4/8/16/32 B2 features projected to the existing decoder widths."""

    native_dims = (48, 96, 192, 384)
    stage_feature_indices = (0, 1, 2, 3)

    def __init__(self, config: ModelConfig, load_pretrained: bool = True) -> None:
        super().__init__()
        directory = Path(__file__).resolve().parent / "efficientvit"
        if not (directory / "efficientvit/models/efficientvit/backbone.py").is_file():
            raise FileNotFoundError("initialize the efficientvit git submodule first")
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
        from efficientvit.models.efficientvit.backbone import efficientvit_backbone_b2

        if config.encoder_dims != (96, 192, 384, 768) or config.patch_stride != 4:
            raise ValueError("EfficientViT-B2 requires stride 4 and decoder widths 96/192/384/768")
        self.backbone = efficientvit_backbone_b2()
        self.adapters = nn.ModuleList(
            nn.Conv2d(source, target, 1)
            for source, target in zip(self.native_dims, config.encoder_dims, strict=True)
        )
        self.pretrained_path: Path | None = None
        self.pretrained_source: str | None = config.pretrained_weights_source
        self.pretrained_sha256: str | None = config.pretrained_weights_sha256
        self.load_diagnostics = (0, 0, 0)
        self.load_report: dict[str, object] = {}
        if config.pretrained_encoder and load_pretrained:
            path = Path(config.pretrained_weights_path) if config.pretrained_weights_path else (
                directory.parent / "pretrained_weights/efficientvit_seg_b2_ade20k.pt"
            )
            self._load_pretrained(path)
            if config.pretrained_weights_sha256 not in (None, self.pretrained_sha256):
                raise ValueError("pretrained checkpoint SHA-256 differs from configured checksum")
            self.pretrained_source = config.pretrained_weights_source or (
                OFFICIAL_B2_SOURCE if path.name == "efficientvit_seg_b2_ade20k.pt" else str(path)
            )

    def _load_pretrained(self, path: Path) -> None:
        """Require every backbone parameter and buffer to match before strict loading.

        :param path: Local MIT B2 segmentation, classification, or backbone checkpoint.
        """
        with path.open("rb") as checkpoint_file:
            self.pretrained_sha256 = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
        state = unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        ignored = sorted(key for key in state if key.startswith("head."))
        backbone_state: dict[str, torch.Tensor] = {}
        for key, value in state.items():
            if key in ignored:
                continue
            target = key.removeprefix("backbone.")
            if target in backbone_state:
                raise ValueError(f"duplicate backbone key: {target}")
            backbone_state[target] = value
        expected = self.backbone.state_dict()
        missing = sorted(expected.keys() - backbone_state.keys())
        unexpected = sorted(backbone_state.keys() - expected.keys())
        mismatched = {
            key: (tuple(backbone_state[key].shape), tuple(expected[key].shape))
            for key in expected.keys() & backbone_state.keys()
            if backbone_state[key].shape != expected[key].shape
        }
        self.load_report = {
            "missing": missing, "unexpected": unexpected, "shape_mismatched": mismatched,
            "ignored_head_keys": ignored,
        }
        if missing or unexpected or mismatched:
            raise RuntimeError(f"checkpoint does not match MIT EfficientViT-B2: {self.load_report}")
        self.backbone.load_state_dict(backbone_state, strict=True)
        parameters = sum(parameter.numel() for parameter in self.backbone.parameters())
        self.load_report.update(loaded_keys=len(expected), loaded_parameters=parameters)
        self.load_diagnostics = (len(expected), 0, 0)
        self.pretrained_path = path.resolve()
        print(
            f"MIT EfficientViT-B2: loaded {parameters:,} parameters ({len(expected)} keys); "
            f"ignored {len(ignored)} head keys; missing=[] unexpected=[] shape_mismatched={{}}; "
            f"SHA-256={self.pretrained_sha256}"
        )

    def set_trainable_stages(self, stage_indices: tuple[int, ...]) -> None:
        """Follow the existing staged backbone schedule; always train the new adapters.

        :param stage_indices: Zero-based pyramid stages to unfreeze.
        """
        if any(index not in range(4) for index in stage_indices):
            raise ValueError("encoder stage indices must be in [0, 3]")
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        for index in stage_indices:
            for parameter in self.backbone.stages[index].parameters():
                parameter.requires_grad = True
        if 0 in stage_indices:
            for parameter in self.backbone.input_stem.parameters():
                parameter.requires_grad = True
        for parameter in self.adapters.parameters():
            parameter.requires_grad = True
        self.train(self.training)

    def train(self, mode: bool = True) -> EfficientViTB2Encoder:
        """Keep frozen backbone batch-normalization statistics fixed.

        :param mode: Whether to enable training behavior.
        :return: This encoder.
        """
        super().train(mode)
        if mode:
            for module in (self.backbone.input_stem, *self.backbone.stages):
                if not any(parameter.requires_grad for parameter in module.parameters()):
                    module.eval()
        return self

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        features = self.backbone(image)
        return [adapter(features[f"stage{index}"])
                for index, adapter in enumerate(self.adapters, 1)]
