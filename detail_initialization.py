"""Strict initialization of an expanded detail model from compatible checkpoint weights."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import torch

from model import EncoderArchitecture, ModelConfig, SparseBoundarySegmenter


def load_detail_initialization(
    path: Path, expanded: bool = True, internal_channels: int | None = None,
    p128_mixing: bool | None = None, p128_checkpoint: bool = True,
    p256_cross_attention: bool | None = None,
    attention_dim: int | None = None, query_chunk_size: int | None = None,
    p32_attention_dim: int | None = None,
) -> SparseBoundarySegmenter:
    """Restore weights, allowing only complete absent detail, P128 or P256 branches.

    :param path: Trusted training checkpoint; optimizer and epoch state are not restored.
    :param expanded: Enable enhancement, or retain the original stem for a matched ablation.
    :param internal_channels: Optional override of the enhancement's saved internal width.
    :param p128_mixing: Enable, explicitly discard mixer weights for ablation, or preserve settings.
    :param p256_cross_attention: Preserve, enable or ablate global P256 context.
    :param p32_attention_dim: Global P32 width; replace incompatible P32 tensors explicitly.
    :param attention_dim: Optional attention embedding width override.
    :param query_chunk_size: Optional memory bound for each query chunk.
    :param p128_checkpoint: Checkpoint mixer activations during training.
    :return: Model with the checkpoint's dense and sparse architecture preserved.
    """
    with torch.serialization.safe_globals([ModelConfig, EncoderArchitecture]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get("config"), ModelConfig):
        raise ValueError("initialization checkpoint must contain a ModelConfig")
    config = checkpoint["config"]
    source_width = vars(config).get("p32_attention_dim", config.decoder_dim)
    source_detail = vars(config).get("expanded_native_detail", False)
    source_mixer = vars(config).get("p128_mixing", False)
    target_width = source_width if p32_attention_dim is None else p32_attention_dim
    source_blocks = vars(config).get("bottleneck_attention_blocks", 0)
    target_blocks = source_blocks if p32_attention_dim is None else 1
    changed_p32 = source_width != target_width or source_blocks != target_blocks
    migration_report: list[str] = []
    config = replace(config, expanded_native_detail=expanded,
                     p32_attention_dim=target_width,
                     bottleneck_attention_blocks=target_blocks,
                     p128_mixing=(vars(config).get("p128_mixing", False)
                                  if p128_mixing is None else p128_mixing),
                     p128_mixing_checkpoint=p128_checkpoint,
                     p256_cross_attention=(vars(config).get("p256_cross_attention", False)
                                           if p256_cross_attention is None
                                           else p256_cross_attention))
    if attention_dim is not None:
        config = replace(config, p256_attention_dim=attention_dim)
    if query_chunk_size is not None:
        config = replace(config, p256_query_chunk_size=query_chunk_size)
    if internal_channels is not None:
        config = replace(config, native_detail_channels=internal_channels)
    model = SparseBoundarySegmenter(config, load_pretrained_encoder=False)
    state = checkpoint.get("model")
    if not isinstance(state, Mapping):
        raise ValueError("initialization checkpoint must contain model weights")
    weights: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        while key.startswith(("module.", "_orig_mod.")):
            key = key.split(".", 1)[1]
        if p256_cross_attention is False and key.startswith("decoder.p256_context."):
            migration_report.append(f"unexpected (removed P256): {key}")
            continue
        if p128_mixing is False and key.startswith("decoder.p128_mixer."):
            continue
        if not key.startswith("detail_proposal."):
            weights[key] = value
    new_keys = {key for key in model.state_dict() if key.startswith("detail_stem.enhancement.")}
    supplied_new = new_keys.intersection(weights)
    if p32_attention_dim is not None and source_detail and new_keys and not supplied_new:
        raise ValueError("checkpoint is missing its declared detail enhancement branch")
    if supplied_new and supplied_new != new_keys:
        raise ValueError("checkpoint contains an incomplete detail enhancement branch")
    expected_missing = set() if supplied_new else new_keys
    mixer_keys = {key for key in model.state_dict() if key.startswith("decoder.p128_mixer.")}
    supplied_mixer = mixer_keys.intersection(weights)
    if p32_attention_dim is not None and source_mixer and mixer_keys and not supplied_mixer:
        raise ValueError("checkpoint is missing its declared P128 mixer")
    if supplied_mixer and supplied_mixer != mixer_keys:
        raise ValueError("checkpoint contains an incomplete P128 mixer")
    if not supplied_mixer:
        expected_missing.update(mixer_keys)
    attention_keys = {key for key in model.state_dict()
                      if key.startswith("decoder.p256_context.")}
    supplied_attention = attention_keys.intersection(weights)
    if supplied_attention and supplied_attention != attention_keys:
        raise ValueError("checkpoint contains an incomplete P256 context branch")
    if not supplied_attention:
        expected_missing.update(attention_keys)
    p32_prefixes = ("decoder.seed_proj.", "decoder.bottleneck_attention.",
                    "decoder.p32_output_proj.")
    target = model.state_dict()
    if changed_p32:
        source_p32 = {key for key in weights if key.startswith(p32_prefixes)}
        target_p32 = {key for key in target if key.startswith(p32_prefixes)}
        # Validate the source branch before deliberately replacing it in full.
        source_config = replace(config, p32_attention_dim=source_width,
                                bottleneck_attention_blocks=source_blocks)
        source_decoder = type(model.decoder)(source_config)
        source_expected = {f"decoder.{key}": value for key, value in
                           source_decoder.state_dict().items()
                           if f"decoder.{key}".startswith(p32_prefixes)}
        if source_p32 != set(source_expected):
            raise ValueError("incomplete or unexpected source P32 branch")
        for key in sorted(source_p32):
            if weights[key].shape != source_expected[key].shape:
                raise ValueError(f"invalid source P32 shape: {key}")
            if key in target and weights[key].shape != target[key].shape:
                migration_report.append(
                    f"shape mismatch: {key}: {tuple(weights[key].shape)} -> "
                    f"{tuple(target[key].shape)}")
            else:
                migration_report.append(f"reinitialized P32: {key}")
            del weights[key]
        expected_missing.update(target_p32)
    incompatible = model.load_state_dict(weights, strict=False)
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise ValueError(f"incompatible initialization checkpoint: {incompatible}")
    migration_report.extend(f"missing (newly initialized): {key}"
                            for key in sorted(incompatible.missing_keys))
    model.initialization_report = tuple(migration_report)
    for entry in migration_report:
        print(entry)
    return model
