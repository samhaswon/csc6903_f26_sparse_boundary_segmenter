from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import swin_v2_t

from routing_supervision import gather_tiles, sample_auxiliary_tiles, sample_exploration_tiles


class EncoderArchitecture(str, Enum):
    SWINV2_TINY = "swinv2_tiny"
    EFFICIENTVIT_B2 = "efficientvit_b2"


@dataclass(frozen=True)
class ModelConfig:
    image_size: int = 1024
    patch_stride: int = 4
    encoder_dims: tuple[int, ...] = (96, 192, 384, 768)
    decoder_dim: int = 112
    detail_dim: int = 24
    semantic_refine_dim: int = 48
    context_refine_dim: int = 32
    refine_dim: int = 96
    refine_blocks: int = 6
    output_tile_size: int = 32
    refine_halo: int = 4
    max_refine_fraction: float = 0.1875
    pretrained_encoder: bool = True
    pretrained_weights_path: str | None = None
    encoder_architecture: EncoderArchitecture = EncoderArchitecture.SWINV2_TINY
    pretrained_weights_source: str | None = None
    pretrained_weights_sha256: str | None = None
    bottleneck_attention_blocks: int = 1
    expanded_native_detail: bool = True
    native_detail_channels: int = 32
    p128_mixing: bool = True
    p128_mixing_checkpoint: bool = True
    p32_attention_dim: int = 256
    p32_attention_checkpoint: bool = True
    p256_cross_attention: bool = False
    p256_attention_dim: int = 32
    p256_attention_heads: int = 2
    p256_context_size: int = 8
    p256_query_chunk_size: int = 1024


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (x.shape[-1],), self.weight, self.bias)
        return x.permute(0, 3, 1, 2)


def _window_partition(x: torch.Tensor, window_size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    batch, channels, height, width = x.shape
    pad_h = (-height) % window_size
    pad_w = (-width) % window_size
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    padded_h, padded_w = x.shape[-2:]
    x = x.view(
        batch,
        channels,
        padded_h // window_size,
        window_size,
        padded_w // window_size,
        window_size,
    )
    x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
    windows = x.view(-1, window_size * window_size, channels)
    return windows, (pad_h, pad_w)


def _window_reverse(
    windows: torch.Tensor,
    window_size: int,
    batch: int,
    height: int,
    width: int,
    padding: tuple[int, int],
) -> torch.Tensor:
    pad_h, pad_w = padding
    padded_h = height + pad_h
    padded_w = width + pad_w
    channels = windows.shape[-1]
    x = windows.view(
        batch,
        padded_h // window_size,
        padded_w // window_size,
        window_size,
        window_size,
        channels,
    )
    x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
    x = x.view(batch, channels, padded_h, padded_w)
    return x[:, :, :height, :width]


class SpatialAttention(nn.Module):
    def __init__(self, channels: int, heads: int, window_size: int) -> None:
        super().__init__()
        if channels % heads:
            raise ValueError("channels must be divisible by heads")
        self.channels = channels
        self.heads = heads
        self.head_dim = channels // heads
        self.window_size = window_size
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)

    def _attend(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_windows, token_count, _ = tokens.shape
        qkv = self.qkv(tokens)
        qkv = qkv.view(batch_windows, token_count, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        attended = F.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(1, 2).reshape(batch_windows, token_count, self.channels)
        return self.proj(attended)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        if self.window_size == 0:
            tokens = x.flatten(2).transpose(1, 2)
            tokens = self._attend(tokens)
            return tokens.transpose(1, 2).view(batch, channels, height, width)

        windows, padding = _window_partition(x, self.window_size)
        windows = self._attend(windows)
        return _window_reverse(
            windows,
            self.window_size,
            batch,
            height,
            width,
            padding,
        )


class AttentionBlock(nn.Module):
    """Pre-normalized full attention and MLP with small learned residual scales."""

    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.attn = SpatialAttention(channels, heads, window_size=0)
        self.norm2 = LayerNorm2d(channels)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels * 4, 1),
            nn.GELU(),
            nn.Conv2d(channels * 4, channels, 1),
        )
        self.scale1 = nn.Parameter(torch.full((channels,), 1e-4))
        self.scale2 = nn.Parameter(torch.full((channels,), 1e-4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.scale1.view(1, -1, 1, 1) * self.attn(self.norm1(x))
        return x + self.scale2.view(1, -1, 1, 1) * self.mlp(self.norm2(x))


class SwinV2TinyEncoder(nn.Module):
    """Torchvision SwinV2-T exposed as a four-level feature pyramid."""

    stage_feature_indices = (1, 3, 5, 7)

    def __init__(self, config: ModelConfig, load_pretrained: bool = True) -> None:
        super().__init__()
        if config.encoder_dims != (96, 192, 384, 768):
            raise ValueError("SwinV2-T encoder_dims must be (96, 192, 384, 768)")
        backbone = swin_v2_t(weights=None)
        self.pretrained_path: Path | None = None
        self.load_diagnostics = (0, 0, 0)
        if config.pretrained_encoder and load_pretrained:
            path = self._resolve_weights_path(config.pretrained_weights_path)
            self.load_diagnostics = self._load_pretrained(backbone, path)
            self.pretrained_path = path
        self.features = backbone.features

    @staticmethod
    def _resolve_weights_path(configured_path: str | None) -> Path:
        if configured_path is not None:
            path = Path(configured_path)
            if not path.is_file():
                raise FileNotFoundError(f"SwinV2-T weights not found: {path}")
            return path
        directory = Path(__file__).resolve().parent / "pretrained_weights"
        default = directory / "swinv2_tiny_patch4_window8_256.pth"
        if default.is_file():
            return default
        candidates = [
            path for pattern in ("*.pth", "*.pt", "*.bin")
            for path in directory.glob(pattern) if path.is_file()
        ]
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"expected exactly one SwinV2-T checkpoint in {directory}, found "
                f"{len(candidates)}; set ModelConfig.pretrained_weights_path"
            )
        return candidates[0]

    @staticmethod
    def _unwrap_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
        state = checkpoint
        if isinstance(state, Mapping):
            for wrapper in ("state_dict", "model"):
                wrapped = state.get(wrapper)
                if isinstance(wrapped, Mapping):
                    state = wrapped
                    break
        if not isinstance(state, Mapping):
            raise ValueError("pretrained checkpoint does not contain a state dictionary")
        return {
            key.removeprefix("module."): value
            for key, value in state.items()
            if isinstance(key, str) and isinstance(value, torch.Tensor)
        }

    @staticmethod
    def _convert_upstream_state_dict(
        state: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Convert official Microsoft SwinV2 names to torchvision names."""
        if any(key.startswith("features.") for key in state):
            return state
        converted: dict[str, torch.Tensor] = {}
        attention_biases: dict[str, dict[str, torch.Tensor]] = {}
        for key, value in state.items():
            if key.startswith("patch_embed.proj."):
                target = "features.0.0." + key.removeprefix("patch_embed.proj.")
            elif key.startswith("patch_embed.norm."):
                target = "features.0.2." + key.removeprefix("patch_embed.norm.")
            elif key.startswith("layers."):
                parts = key.split(".")
                stage = int(parts[1])
                if parts[2] == "blocks":
                    target = f"features.{stage * 2 + 1}.{parts[3]}." + ".".join(parts[4:])
                    target = target.replace(".mlp.fc1.", ".mlp.0.")
                    target = target.replace(".mlp.fc2.", ".mlp.3.")
                elif parts[2] == "downsample":
                    target = f"features.{stage * 2 + 2}." + ".".join(parts[3:])
                else:
                    continue
            else:
                target = key
            if target.endswith(".attn_mask"):
                continue
            if target.endswith(".relative_position_index"):
                value = value.reshape(-1)
            if target.endswith(".attn.q_bias") or target.endswith(".attn.v_bias"):
                prefix, bias_name = target.rsplit(".", 1)
                attention_biases.setdefault(prefix, {})[bias_name] = value
                continue
            converted[target] = value
        for prefix, biases in attention_biases.items():
            query = biases.get("q_bias")
            value = biases.get("v_bias")
            if query is not None and value is not None:
                converted[f"{prefix}.qkv.bias"] = torch.cat(
                    (query, torch.zeros_like(query), value)
                )
        return converted

    def _load_pretrained(self, backbone: nn.Module, path: Path) -> tuple[int, int, int]:
        checkpoint_data = torch.load(path, map_location="cpu", weights_only=True)
        state = self._convert_upstream_state_dict(self._unwrap_state_dict(checkpoint_data))
        incompatible = backbone.load_state_dict(state, strict=True)
        loaded = len(backbone.state_dict())
        return loaded, len(incompatible.missing_keys), len(incompatible.unexpected_keys)

    def set_trainable_stages(self, stage_indices: tuple[int, ...]) -> None:
        """Enable selected Swin blocks, or the entire encoder when all stages are selected.

        :param stage_indices: Zero-based stages; all four also enable embedding and mergers.
        """
        if any(index not in range(4) for index in stage_indices):
            raise ValueError("encoder stage indices must be in [0, 3]")
        unfreeze_all = set(stage_indices) == set(range(4))
        for parameter in self.parameters():
            parameter.requires_grad = unfreeze_all
        if unfreeze_all:
            return
        for stage_index in stage_indices:
            feature_index = self.stage_feature_indices[stage_index]
            for parameter in self.features[feature_index].parameters():
                parameter.requires_grad = True

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features: list[torch.Tensor] = []
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index in self.stage_feature_indices:
                features.append(x.permute(0, 3, 1, 2).contiguous())
        return features


class SeparableResidualBlock(nn.Module):
    """Small stabilized residual block retained for sparse refinement and routing."""
    def __init__(
        self,
        channels: int,
        dilation: int = 1,
        activation: type[nn.Module] = nn.GELU,
    ) -> None:
        super().__init__()
        self.norm = LayerNorm2d(channels)
        self.dw = nn.Conv2d(
            channels,
            channels,
            3,
            padding=dilation,
            dilation=dilation,
            groups=channels,
        )
        self.pw1 = nn.Conv2d(channels, channels * 2, 1)
        self.pw2 = nn.Conv2d(channels * 2, channels, 1)
        self.activation = activation()
        self.scale = nn.Parameter(torch.ones(channels) * 1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.norm(x)
        residual = self.dw(residual)
        residual = self.pw2(self.activation(self.pw1(residual)))
        return x + self.scale.view(1, -1, 1, 1) * residual


class DecoderRefinementBlock(nn.Module):
    """Unscaled large-kernel correction block for the dense logit cascade.

    This is intentionally separate from ``SeparableResidualBlock``.  The latter
    retains its conservative residual scale for the pre-existing sparse tile
    refiner, while dense decoder corrections need to be able to change a wrong
    lower-resolution decision from the start of training.
    """

    def __init__(
        self,
        channels: int,
        expansion: int = 2,
        kernel_size: int = 7,
        activation: type[nn.Module] = nn.GELU,
    ) -> None:
        super().__init__()
        hidden = channels * expansion
        padding = kernel_size // 2
        self.norm = LayerNorm2d(channels)
        self.expand = nn.Conv2d(channels, hidden, 1)
        self.dw_first = nn.Conv2d(
            hidden, hidden, kernel_size, padding=padding, groups=hidden
        )
        self.mix = nn.Conv2d(hidden, channels, 1)
        self.dw_second = nn.Conv2d(
            channels, channels, kernel_size, padding=padding, groups=channels
        )
        self.activation = activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.expand(self.norm(x))
        residual = self.activation(self.dw_first(residual))
        residual = self.activation(self.mix(residual))
        residual = self.dw_second(residual)
        return x + residual


class P128FeatureMixer(nn.Module):
    """Mix spatial and channel features at constant width, initially as an identity."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = LayerNorm2d(channels)
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.mix = nn.Conv2d(channels, channels, 1)
        self.activation = nn.GELU()
        self.project = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.dw(self.norm(x))
        return x + self.project(self.activation(self.mix(residual)))


class P256GlobalContext(nn.Module):
    """Chunked global cross-attention with checkpointed activations and identity startup."""

    def __init__(self, channels: int, dim: int = 32, heads: int = 2,
                 context_size: int = 8, chunk_size: int = 1024) -> None:
        super().__init__()
        if min(dim, heads, context_size, chunk_size) < 1 or dim % heads:
            raise ValueError("positive attention dimensions and dim divisible by heads required")
        self.heads = heads
        self.context_size = context_size
        self.chunk_size = chunk_size
        self.query_norm = nn.LayerNorm(channels)
        self.context_norm = nn.LayerNorm(channels)
        self.query = nn.Linear(channels, dim)
        self.key_value = nn.Linear(channels, dim * 2)
        self.query_position = nn.Linear(2, dim, bias=False)
        self.key_position = nn.Linear(2, dim, bias=False)
        self.project = nn.Linear(dim, channels)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    @staticmethod
    def coordinates(height: int, width: int, reference: torch.Tensor) -> torch.Tensor:
        """Return normalized row/column coordinates in raster order.

        :param height: Grid height.
        :param width: Grid width.
        :param reference: Device and dtype reference.
        """
        rows = torch.linspace(-1, 1, height, device=reference.device, dtype=reference.dtype)
        cols = torch.linspace(-1, 1, width, device=reference.device, dtype=reference.dtype)
        return torch.stack(torch.meshgrid(rows, cols, indexing="ij"), dim=-1).reshape(-1, 2)

    def context(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool and project shared context keys/values.

        :param features: Mixed P128 feature grid.
        """
        pooled = F.adaptive_avg_pool2d(features, self.context_size).flatten(2).transpose(1, 2)
        key, value = self.key_value(self.context_norm(pooled)).chunk(2, dim=-1)
        key = key + self.key_position(self.coordinates(
            self.context_size, self.context_size, pooled))
        batch, tokens, dim = key.shape
        return (key.reshape(batch, tokens, self.heads, dim // self.heads).transpose(1, 2),
                value.reshape(batch, tokens, self.heads, dim // self.heads).transpose(1, 2))

    def queries(self, features: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Project one position-aware query chunk.

        :param features: Query tokens in B, N, C layout.
        :param positions: Normalized 2D query coordinates.
        """
        query = self.query(self.query_norm(features)) + self.query_position(positions)
        batch, tokens, dim = query.shape
        return query.reshape(batch, tokens, self.heads, dim // self.heads).transpose(1, 2)

    def attend(self, features: torch.Tensor, positions: torch.Tensor,
               key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """Attend one chunk without returning probabilities.

        :param features: Query feature chunk.
        :param positions: Query positions.
        :param key: Shared pooled keys.
        :param value: Shared pooled values.
        """
        query = self.queries(features, positions)
        attended = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)
        attended = attended.transpose(1, 2).reshape(features.shape[0], features.shape[1], -1)
        return self.project(attended)

    def residual(self, features: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Compute the correction with bounded attention workspace.

        :param features: Fused P256 feature grid.
        :param context: Mixed P128 feature grid.
        """
        key, value = self.context(context)
        batch, channels, height, width = features.shape
        tokens = features.flatten(2).transpose(1, 2)
        positions = self.coordinates(height, width, features)
        chunks: list[torch.Tensor] = []
        for start in range(0, height * width, self.chunk_size):
            args = (tokens[:, start:start + self.chunk_size],
                    positions[start:start + self.chunk_size], key, value)
            if self.training and torch.is_grad_enabled():
                correction = checkpoint(self.attend, *args, use_reentrant=False)
            else:
                correction = self.attend(*args)
            chunks.append(correction)
        return torch.cat(chunks, dim=1).transpose(1, 2).reshape(batch, channels, height, width)

    def forward(self, features: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Add checkpointed global context while preserving feature shape.

        :param features: Fused P256 feature grid.
        :param context: Mixed P128 feature grid, with gradients preserved.
        """
        if self.training and torch.is_grad_enabled():
            correction = checkpoint(self.residual, features, context, use_reentrant=False)
        else:
            correction = self.residual(features, context)
        return features + correction

    @torch.no_grad()
    def attention_diagnostic(self, features: torch.Tensor, context: torch.Tensor,
                             indices: torch.Tensor) -> torch.Tensor:
        """Return only selected query probabilities, shaped B, heads, queries, pool H, pool W.

        :param features: Fused P256 features before this residual.
        :param context: Mixed P128 context.
        :param indices: Selected flattened P256 indices, on the feature device.
        """
        if self.training:
            raise RuntimeError("attention diagnostics require evaluation mode")
        key, _ = self.context(context)
        positions = self.coordinates(*features.shape[-2:], features)[indices]
        tokens = features.flatten(2).transpose(1, 2)[:, indices]
        query = self.queries(tokens, positions)
        weights = (query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1])).softmax(-1)
        return weights.unflatten(-1, (self.context_size, self.context_size))


class DecoderFusionStage(nn.Module):
    """Fuse semantic context with a gated high-resolution encoder lateral."""

    def __init__(
        self,
        lateral_channels: int,
        decoder_channels: int,
        blocks: int,
        refinement_activation: type[nn.Module] = nn.GELU,
    ) -> None:
        super().__init__()
        self.lateral_proj = nn.Conv2d(lateral_channels, decoder_channels, 1)
        self.gate = nn.Conv2d(decoder_channels, decoder_channels, 1)
        # Begin permissive without allowing raw lateral texture to bypass gating.
        nn.init.constant_(self.gate.bias, 1.0)
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_channels * 2, decoder_channels, 1),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            DecoderRefinementBlock(decoder_channels, activation=refinement_activation)
            for _ in range(blocks)
        )

    def forward(self, previous: torch.Tensor, lateral: torch.Tensor) -> torch.Tensor:
        previous = F.interpolate(
            previous,
            size=lateral.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        gated_lateral = self.lateral_proj(lateral) * self.gate(previous).sigmoid()
        x = self.fuse(torch.cat((previous, gated_lateral), dim=1))
        for block in self.blocks:
            x = block(x)
        return x


class HierarchicalDecoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        dim = config.decoder_dim
        # Encoder features are ordered 256, 128, 64, 32.  The decoder is a
        # logit correction cascade in the reverse direction: 32 -> 64 -> 128 -> 256.
        attention_dim = config.p32_attention_dim
        if attention_dim < 1:
            raise ValueError("p32_attention_dim must be positive")
        self.seed_proj = nn.Sequential(
            nn.Conv2d(config.encoder_dims[-1], attention_dim, 1),
            nn.GELU(),
        )
        if config.bottleneck_attention_blocks < 0:
            raise ValueError("bottleneck_attention_blocks must be non-negative")
        heads = max(head for head in range(1, 5) if attention_dim % head == 0)
        self.bottleneck_attention = nn.Sequential(
            *(AttentionBlock(attention_dim, heads)
              for _ in range(config.bottleneck_attention_blocks))
        )
        self.p32_output_proj = (nn.Identity() if attention_dim == dim
                                else nn.Conv2d(attention_dim, dim, 1))
        self.p32_attention_checkpoint = config.p32_attention_checkpoint
        self.stages = nn.ModuleList(
            (
                DecoderFusionStage(config.encoder_dims[2], dim, blocks=2),
                DecoderFusionStage(
                    config.encoder_dims[1], dim, blocks=3, refinement_activation=nn.ReLU
                ),
                DecoderFusionStage(
                    config.encoder_dims[0], dim, blocks=5, refinement_activation=nn.ReLU
                ),
            )
        )
        self.head32 = nn.Conv2d(dim, 1, 1)
        self.p128_mixer = P128FeatureMixer(dim) if config.p128_mixing else nn.Identity()
        self.p256_context = (P256GlobalContext(
            dim, config.p256_attention_dim, config.p256_attention_heads,
            config.p256_context_size, config.p256_query_chunk_size)
            if config.p256_cross_attention else None)
        self.p128_mixing_checkpoint = config.p128_mixing_checkpoint
        self.delta_heads = nn.ModuleList(nn.Conv2d(dim, 1, 1) for _ in range(3))
        # Spatially control how much of each inherited prediction survives at
        # the next decoder resolution.  Zero weights plus a positive bias make
        # the initial behavior a mostly transparent logit cascade.
        self.semantic_gates = nn.ModuleList(nn.Conv2d(dim, 1, 1) for _ in range(3))
        for gate in self.semantic_gates:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, 2.0)
        self.router = nn.Sequential(
            SeparableResidualBlock(dim),
            nn.Conv2d(dim, 1, 1),
        )

    def forward(
        self,
        features: list[torch.Tensor],
        tile_coarse_size: int,
    ) -> tuple[
        list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]
    ]:
        decoded = self.seed_proj(features[-1])
        if self.training and torch.is_grad_enabled() and self.p32_attention_checkpoint:
            decoded = checkpoint(self.bottleneck_attention, decoded, use_reentrant=False)
        else:
            decoded = self.bottleneck_attention(decoded)
        decoded = self.p32_output_proj(decoded)
        logits = self.head32(decoded)
        side_logits = [logits]
        semantic_gates = []

        p128_context: torch.Tensor | None = None

        # Each stage owns an explicit residual correction to the previous mask,
        # rather than emitting an unrelated FPN side prediction.
        for index, (stage, lateral, delta_head, gate_head) in enumerate(
            zip(
                self.stages,
                reversed(features[:-1]),
                self.delta_heads,
                self.semantic_gates,
                strict=True,
            )
        ):
            decoded = stage(decoded, lateral)
            if index == 1:
                if (self.training and torch.is_grad_enabled()
                        and self.p128_mixing_checkpoint
                        and isinstance(self.p128_mixer, P128FeatureMixer)):
                    decoded = checkpoint(self.p128_mixer, decoded, use_reentrant=False)
                else:
                    decoded = self.p128_mixer(decoded)
                p128_context = decoded
            if index == 2 and self.p256_context is not None:
                if p128_context is None:
                    raise RuntimeError("P128 context missing")
                decoded = self.p256_context(decoded, p128_context)
            gate = gate_head(decoded).sigmoid()
            inherited_logits = F.interpolate(
                logits,
                size=decoded.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            logits = gate * inherited_logits + delta_head(decoded)
            side_logits.append(logits)
            semantic_gates.append(gate)

        finest = decoded
        coarse_logits = logits
        router_logits = self.router(finest)
        router_logits = F.avg_pool2d(router_logits, tile_coarse_size, tile_coarse_size)
        return side_logits, coarse_logits, router_logits, finest, semantic_gates


class NativeDetailResidualBlock(nn.Module):
    """Mix native RGB features with a residual depthwise-separable convolution."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(math.gcd(8, channels), channels),
            nn.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2,
                      groups=channels, bias=False),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class NativeDetailStem(nn.Module):
    def __init__(self, channels: int, expanded: bool = False, internal_channels: int = 32) -> None:
        super().__init__()
        if internal_channels < 1:
            raise ValueError("native detail internal channels must be positive")
        self.net = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.GELU(),
        )
        self.enhancement = None
        if expanded:
            self.enhancement = nn.Sequential(
                nn.Conv2d(3, internal_channels, 1, bias=False),
                nn.SiLU(),
                NativeDetailResidualBlock(internal_channels, 3),
                NativeDetailResidualBlock(internal_channels, 5),
                nn.Conv2d(internal_channels, channels, 1),
            )
            nn.init.zeros_(self.enhancement[-1].weight)
            nn.init.zeros_(self.enhancement[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original = self.net(x)
        return original if self.enhancement is None else original + self.enhancement(x)


class TileRefiner(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        input_channels = (
            config.detail_dim
            + 1
            + config.semantic_refine_dim
            + config.context_refine_dim
        )
        self.input_proj = nn.Conv2d(input_channels, config.refine_dim, 1)
        self.blocks = nn.ModuleList(
            SeparableResidualBlock(
                config.refine_dim,
                dilation=(1, 1, 2, 2, 3, 1)[index % 6],
                activation=nn.ReLU,
            )
            for index in range(config.refine_blocks)
        )
        desired_heads = max(1, config.refine_dim // 32)
        heads = max(
            head_count
            for head_count in range(1, desired_heads + 1)
            if config.refine_dim % head_count == 0
        )
        self.local_attn_norm = LayerNorm2d(config.refine_dim)
        self.local_attn = SpatialAttention(config.refine_dim, heads, window_size=0)
        self.output = nn.Conv2d(config.refine_dim, 1, 1)

    def forward(self, x: torch.Tensor, halo: int) -> torch.Tensor:
        x = self.input_proj(x)
        for index, block in enumerate(self.blocks):
            x = block(x)
            if index == len(self.blocks) // 2 - 1:
                pooled = F.avg_pool2d(x, 4, 4)
                pooled = self.local_attn(self.local_attn_norm(pooled))
                x = x + F.interpolate(pooled, size=x.shape[-2:], mode="bilinear", align_corners=False)
        correction = self.output(x)
        if halo:
            correction = correction[:, :, halo:-halo, halo:-halo]
        return correction


class SparseBoundarySegmenter(nn.Module):
    def __init__(
        self,
        config: ModelConfig | None = None,
        load_pretrained_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        legacy_p32 = "p32_attention_dim" not in vars(self.config)
        legacy_p256_enabled = vars(self.config).get("p256_cross_attention", False)
        legacy_detail = "expanded_native_detail" not in vars(self.config)
        legacy_p128 = "p128_mixing" not in vars(self.config)
        if "bottleneck_attention_blocks" not in vars(self.config):
            self.config = replace(self.config, bottleneck_attention_blocks=0)
        if legacy_detail:
            self.config = replace(self.config, expanded_native_detail=False)
        if legacy_p128:
            self.config = replace(self.config, p128_mixing=False)
        if legacy_p32:
            self.config = replace(self.config, p32_attention_dim=self.config.decoder_dim,
                                  p256_cross_attention=legacy_p256_enabled)
        config = self.config
        if config.image_size % 32:
            raise ValueError("image_size must be divisible by 32")
        if config.output_tile_size % config.patch_stride:
            raise ValueError("output_tile_size must be divisible by patch_stride")
        if config.image_size % config.output_tile_size:
            raise ValueError("image_size must be divisible by output_tile_size")
        architecture = EncoderArchitecture(config.encoder_architecture)
        if architecture == EncoderArchitecture.SWINV2_TINY:
            self.encoder = SwinV2TinyEncoder(config, load_pretrained=load_pretrained_encoder)
        else:
            from efficientvit_encoder import EfficientViTB2Encoder

            self.encoder = EfficientViTB2Encoder(config, load_pretrained=load_pretrained_encoder)
            if self.encoder.pretrained_path is not None:
                self.config = replace(
                    config,
                    pretrained_weights_path=str(self.encoder.pretrained_path),
                    pretrained_weights_source=self.encoder.pretrained_source,
                    pretrained_weights_sha256=self.encoder.pretrained_sha256,
                )
        self.decoder = HierarchicalDecoder(config)
        self.detail_stem = NativeDetailStem(
            config.detail_dim, config.expanded_native_detail, config.native_detail_channels)
        self.semantic_proj = nn.Conv2d(config.decoder_dim, config.semantic_refine_dim, 1)
        self.context_proj = nn.Conv2d(config.encoder_dims[-1], config.context_refine_dim, 1)
        self.refiner = TileRefiner(config)

    @property
    def tile_grid_size(self) -> int:
        return self.config.image_size // self.config.output_tile_size

    def refinement_tile_quota(self) -> int:
        """Return the number of tiles selected by the semantic router."""
        tile_count = self.tile_grid_size ** 2
        return min(
            tile_count,
            max(1, math.ceil(tile_count * self.config.max_refine_fraction)),
        )

    def _choose_tiles(
        self,
        coarse_logits: torch.Tensor,
        router_logits: torch.Tensor,
        forced_tile_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        indices, _ = self._route_tiles(coarse_logits, router_logits, forced_tile_mask)
        return indices

    def _route_tiles(
        self,
        coarse_logits: torch.Tensor,
        router_logits: torch.Tensor,
        forced_tile_mask: torch.Tensor | None,
        primary_tiles: int | None = None,
        return_diagnostics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        config = self.config
        grid = self.tile_grid_size
        tile_count = grid * grid
        total_quota = self.refinement_tile_quota() if primary_tiles is None else primary_tiles
        if not 0 <= total_quota <= tile_count:
            raise ValueError("primary tile count must be within the tile grid")
        coarse_tile = config.output_tile_size // config.patch_stride
        uncertainty = -F.avg_pool2d(coarse_logits.abs(), coarse_tile, coarse_tile)
        semantic_score = uncertainty + router_logits
        if forced_tile_mask is not None:
            semantic_score = semantic_score + forced_tile_mask.to(semantic_score.dtype) * 1e4

        indices = torch.topk(
            semantic_score.flatten(1),
            total_quota,
            dim=1,
            sorted=False,
        ).indices
        if not return_diagnostics:
            return indices, {}
        semantic_selected_mask = torch.zeros(
            coarse_logits.shape[0],
            tile_count,
            dtype=torch.bool,
            device=coarse_logits.device,
        ).scatter(1, indices, True)
        diagnostics = {
            "semantic_selected_tiles": semantic_score.new_tensor(float(total_quota)),
            "final_selected_tiles": semantic_score.new_tensor(float(total_quota)),
            "semantic_selected_tile_mask": semantic_selected_mask.reshape(-1, grid, grid),
            "detail_selected_tile_mask": torch.zeros_like(
                semantic_selected_mask.reshape(-1, grid, grid)
            ),
        }
        return indices, diagnostics

    @staticmethod
    def _gather_unfolded(
        tensor: torch.Tensor,
        indices: torch.Tensor,
        kernel_size: int,
        stride: int,
        padding: int,
    ) -> torch.Tensor:
        batch, channels = tensor.shape[:2]
        columns = F.unfold(
            tensor,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        gather_index = indices.unsqueeze(1).expand(-1, columns.shape[1], -1)
        selected = columns.gather(2, gather_index)
        selected = selected.transpose(1, 2).contiguous()
        return selected.view(
            batch * indices.shape[1],
            channels,
            kernel_size,
            kernel_size,
        )

    def _refiner_inputs(
        self,
        detail: torch.Tensor,
        decoder_feature: torch.Tensor,
        bottleneck: torch.Tensor,
        coarse_logits: torch.Tensor,
        indices: torch.Tensor,
        detach_dense: bool = False,
    ) -> torch.Tensor:
        """Gather existing halo patches for explicit tiles without changing selection.

        :param detail: Cached native detail features.
        :param decoder_feature: Cached finest dense decoder features.
        :param bottleneck: Cached encoder bottleneck.
        :param coarse_logits: Finest dense logits.
        :param indices: Explicit row-major tile indices.
        :param detach_dense: Isolate auxiliary supervision from dense features and projections.
        :return: Refiner input patches with image and tile dimensions combined.
        """
        config = self.config
        batch = coarse_logits.shape[0]
        tile_size = config.output_tile_size
        halo = config.refine_halo
        coarse_tile = tile_size // config.patch_stride
        coarse_halo = math.ceil(halo / config.patch_stride)
        coarse_kernel = coarse_tile + coarse_halo * 2
        full_kernel = tile_size + halo * 2

        with torch.set_grad_enabled(torch.is_grad_enabled() and not detach_dense):
            semantic = self.semantic_proj(decoder_feature)
            context = self.context_proj(bottleneck)
        tiles_per_image = indices.shape[1]

        detail_patches = self._gather_unfolded(
            detail,
            indices,
            kernel_size=full_kernel,
            stride=tile_size,
            padding=halo,
        )
        coarse_patches = self._gather_unfolded(
            coarse_logits,
            indices,
            kernel_size=coarse_kernel,
            stride=coarse_tile,
            padding=coarse_halo,
        )
        semantic_patches = self._gather_unfolded(
            semantic,
            indices,
            kernel_size=coarse_kernel,
            stride=coarse_tile,
            padding=coarse_halo,
        )
        coarse_patches = F.interpolate(
            coarse_patches,
            size=(full_kernel, full_kernel),
            mode="bilinear",
            align_corners=False,
        )
        semantic_patches = F.interpolate(
            semantic_patches,
            size=(full_kernel, full_kernel),
            mode="bilinear",
            align_corners=False,
        )

        context_flat = context.flatten(2)
        context_index = indices.unsqueeze(1).expand(-1, context.shape[1], -1)
        context_selected = context_flat.gather(2, context_index)
        context_selected = context_selected.transpose(1, 2).contiguous()
        context_selected = context_selected.view(batch * tiles_per_image, context.shape[1], 1, 1)
        context_patches = context_selected.expand(-1, -1, full_kernel, full_kernel)

        patches = torch.cat(
            [detail_patches, coarse_patches, semantic_patches, context_patches],
            dim=1,
        )
        return patches

    def _tile_corrections(
        self, detail: torch.Tensor, decoder_feature: torch.Tensor, bottleneck: torch.Tensor,
        coarse_logits: torch.Tensor, indices: torch.Tensor,
    ) -> torch.Tensor:
        """Compute existing corrections for explicit tiles.

        :param detail: Native detail features.
        :param decoder_feature: Finest decoder features.
        :param bottleneck: Encoder bottleneck.
        :param coarse_logits: Finest dense logits.
        :param indices: Row-major tile indices.
        """
        patches = self._refiner_inputs(detail, decoder_feature, bottleneck, coarse_logits, indices)
        corrections = self.refiner(patches, self.config.refine_halo)
        return corrections.reshape(coarse_logits.shape[0], indices.shape[1], -1).transpose(1, 2)

    def _refine(
        self,
        detail: torch.Tensor,
        decoder_feature: torch.Tensor,
        bottleneck: torch.Tensor,
        coarse_logits: torch.Tensor,
        router_logits: torch.Tensor,
        forced_tile_mask: torch.Tensor | None,
        primary_tiles: int | None = None,
        logits_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, dict[str, torch.Tensor]]:
        config = self.config
        batch = coarse_logits.shape[0]
        tile_size = config.output_tile_size
        grid = self.tile_grid_size
        base_logits = F.interpolate(
            coarse_logits, size=(config.image_size, config.image_size),
            mode="bilinear", align_corners=False,
        )
        indices, routing_diagnostics = self._route_tiles(
            coarse_logits, router_logits, forced_tile_mask, primary_tiles,
            return_diagnostics=not logits_only,
        )
        if indices.shape[1] == 0:
            refined_mask = None if logits_only else torch.zeros_like(base_logits, dtype=torch.bool)
            return base_logits, refined_mask, indices, routing_diagnostics
        corrections = self._tile_corrections(
            detail, decoder_feature, bottleneck, coarse_logits, indices,
        )

        scatter_index = indices.unsqueeze(1).expand(-1, tile_size * tile_size, -1)
        correction_columns = torch.zeros(
            batch,
            tile_size * tile_size,
            grid * grid,
            dtype=corrections.dtype,
            device=corrections.device,
        )
        correction_columns = correction_columns.scatter(2, scatter_index, corrections)
        correction_canvas = F.fold(
            correction_columns,
            output_size=(config.image_size, config.image_size),
            kernel_size=tile_size,
            stride=tile_size,
        )

        if logits_only:
            return base_logits + correction_canvas, None, indices, routing_diagnostics

        mask_columns = torch.zeros_like(correction_columns)
        mask_columns = mask_columns.scatter(2, scatter_index, torch.ones_like(corrections))
        refined_mask = F.fold(
            mask_columns,
            output_size=(config.image_size, config.image_size),
            kernel_size=tile_size,
            stride=tile_size,
        ).bool()
        return (
            base_logits + correction_canvas,
            refined_mask,
            indices,
            routing_diagnostics,
        )

    def forward(
        self,
        image: torch.Tensor,
        forced_tile_mask: torch.Tensor | None = None,
        exploration_tiles: int = 0,
        primary_tiles: int | None = None,
        auxiliary_tiles: int = 0,
        auxiliary_chunk_size: int = 32,
        router_gradient_mode: str = "full",
        logits_only: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        if logits_only and (exploration_tiles or auxiliary_tiles or router_gradient_mode != "full"):
            raise ValueError("logits-only output cannot include auxiliary training computations")
        if router_gradient_mode not in ("full", "utility_detached", "all_detached"):
            raise ValueError(f"unknown router gradient mode: {router_gradient_mode!r}")
        if exploration_tiles < 0:
            raise ValueError("exploration_tiles must be non-negative")
        if exploration_tiles and (not self.training or forced_tile_mask is not None):
            raise ValueError("exploration requires training with unforced score routing")
        if auxiliary_tiles < 0 or auxiliary_chunk_size < 1:
            raise ValueError("auxiliary count must be nonnegative and chunk size positive")
        if auxiliary_tiles and (exploration_tiles or not self.training
                                or forced_tile_mask is not None):
            raise ValueError("auxiliary refinement requires training without legacy exploration")
        if image.shape[-2:] != (self.config.image_size, self.config.image_size):
            raise ValueError(
                f"expected {self.config.image_size}x{self.config.image_size}, "
                f"got {tuple(image.shape[-2:])}"
            )
        features = self.encoder(image)
        tile_coarse_size = self.config.output_tile_size // self.config.patch_stride
        side_logits, coarse_logits, router_logits, decoded, semantic_gates = self.decoder(
            features,
            tile_coarse_size,
        )

        detail = self.detail_stem(image)
        (
            final_logits,
            refined_mask,
            selected_tile_indices,
            routing_diagnostics,
        ) = self._refine(
            detail,
            decoded,
            features[-1],
            coarse_logits,
            router_logits,
            forced_tile_mask,
            primary_tiles,
            logits_only=logits_only,
        )
        if logits_only:
            return {"logits": final_logits}
        outputs = {
            "logits": final_logits,
            "coarse_logits": coarse_logits,
            "side_logits": side_logits,
            "semantic_gates": semantic_gates,
            "router_logits": router_logits,
            "refined_mask": refined_mask,
            "selected_tile_indices": selected_tile_indices,
            **routing_diagnostics,
        }
        if router_gradient_mode != "full" and torch.is_grad_enabled():
            # Only the deterministic router head is repeated, with shared trainable weights.
            isolated_router_logits = F.avg_pool2d(
                self.decoder.router(decoded.detach()), tile_coarse_size, tile_coarse_size)
            outputs["utility_router_logits"] = isolated_router_logits
            if router_gradient_mode == "all_detached":
                outputs["boundary_router_logits"] = isolated_router_logits
        if auxiliary_tiles:
            scores = router_logits.detach() - F.avg_pool2d(
                coarse_logits.detach().abs(), tile_coarse_size, tile_coarse_size)
            auxiliary, strata = sample_auxiliary_tiles(
                scores, selected_tile_indices, auxiliary_tiles)
            auxiliary_columns: list[torch.Tensor] = []
            for indices in auxiliary.split(auxiliary_chunk_size, dim=1):
                patches = self._refiner_inputs(
                    detail, decoded.detach(), features[-1].detach(),
                    coarse_logits.detach(), indices, detach_dense=True)
                if torch.is_grad_enabled():
                    correction = checkpoint(
                        self.refiner, patches, self.config.refine_halo, use_reentrant=False)
                else:
                    correction = self.refiner(patches, self.config.refine_halo)
                auxiliary_columns.append(correction.reshape(image.shape[0], indices.shape[1], -1))
            corrections = torch.cat(auxiliary_columns, dim=1).transpose(1, 2)
            tile_pixels = self.config.output_tile_size ** 2
            scatter_indices = auxiliary[:, None].expand(-1, tile_pixels, -1)
            columns = corrections.new_zeros(image.shape[0], tile_pixels, self.tile_grid_size ** 2)
            canvas = F.fold(columns.scatter(2, scatter_indices, corrections),
                            image.shape[-2:], self.config.output_tile_size,
                            stride=self.config.output_tile_size)
            region = F.fold(columns.scatter(2, scatter_indices, torch.ones_like(corrections)),
                            image.shape[-2:], self.config.output_tile_size,
                            stride=self.config.output_tile_size).bool()
            base = F.interpolate(coarse_logits.detach(), image.shape[-2:], mode="bilinear",
                                 align_corners=False)
            auxiliary_logits = base + canvas
            outputs.update({"auxiliary_logits": auxiliary_logits,
                            "auxiliary_refined_mask": region,
                            "auxiliary_tile_indices": auxiliary,
                            "exploration_tile_indices": auxiliary,
                            "exploration_strata": strata,
                            "exploration_logits": gather_tiles(
                                auxiliary_logits.detach(), auxiliary,
                                self.config.output_tile_size).reshape(
                                    image.shape[0], auxiliary_tiles,
                                    self.config.output_tile_size, self.config.output_tile_size)})
        if exploration_tiles:
            with torch.no_grad():
                uncertainty = F.avg_pool2d(coarse_logits.detach().abs(),
                                           tile_coarse_size, tile_coarse_size)
                explored, strata = sample_exploration_tiles(
                    router_logits.detach() - uncertainty, selected_tile_indices, exploration_tiles,
                )
                corrections = self._tile_corrections(
                    detail.detach(), decoded.detach(), features[-1].detach(),
                    coarse_logits.detach(), explored,
                ).transpose(1, 2)
                base = F.interpolate(coarse_logits.detach(), size=image.shape[-2:],
                                     mode="bilinear", align_corners=False)
                explored_logits = gather_tiles(base, explored, self.config.output_tile_size)
                explored_logits = (explored_logits + corrections).reshape(
                    image.shape[0], exploration_tiles,
                    self.config.output_tile_size, self.config.output_tile_size,
                )
            outputs.update({"exploration_tile_indices": explored,
                            "exploration_strata": strata,
                            "exploration_logits": explored_logits})
        return outputs
