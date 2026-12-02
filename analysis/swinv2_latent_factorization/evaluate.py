"""Measure SwinV2 MLP factorization sensitivity on a paired DIS-TE1 sample."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import PairedSegmentationDataset
from export_onnx import load_model

CASES = {
    "baseline": (0.0, (), False),
    "mlp_75": (0.75, (0, 1, 2, 3), False),
    "mlp_625": (0.625, (0, 1, 2, 3), False),
    "mlp_50": (0.50, (0, 1, 2, 3), False),
    "late_mlp_625": (0.625, (2, 3), False),
    "binary_init_625": (0.625, (0, 1, 2, 3), True),
}


def balanced(weight: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 factors with the square root of singular values split between them."""
    u, s, vh = torch.linalg.svd(weight, full_matrices=False)
    root = s[:rank].sqrt()
    return u[:, :rank] * root, root[:, None] * vh[:rank]


def scaled_sign(factor: torch.Tensor) -> torch.Tensor:
    """Approximate singular-factor magnitudes with LittleBit's rank-one scales."""
    u, s, vh = torch.linalg.svd(factor.abs(), full_matrices=False)
    magnitude = s[0] * u[:, :1].abs() * vh[:1].abs()
    return torch.where(factor < 0, -magnitude, magnitude)


def linear_pair(layer: nn.Linear, left: torch.Tensor, right: torch.Tensor) -> nn.Sequential:
    """Compose two FP32 linear layers with the original bias on the final layer."""
    rank = right.shape[0]
    first = nn.Linear(layer.in_features, rank, bias=False)
    second = nn.Linear(rank, layer.out_features, bias=layer.bias is not None)
    first.weight.copy_(right)
    second.weight.copy_(left)
    if layer.bias is not None:
        second.bias.copy_(layer.bias)
    return nn.Sequential(first, second)


def factorize(model: nn.Module, fraction: float, stages: tuple[int, ...], binary: bool) -> dict:
    """Replace selected MLP projections and count their weights and static MACs."""
    old_weights = new_weights = old_macs = new_macs = 0
    for stage in stages:
        side = model.config.image_size // (4 * 2**stage)
        for block in model.encoder.features[model.encoder.stage_feature_indices[stage]]:
            for index in (0, 3):
                layer = block.mlp[index]
                rank = int(min(layer.weight.shape) * fraction)
                if binary:
                    primary_rank = rank * 3 // 4
                    left, right = map(scaled_sign, balanced(layer.weight, primary_rank))
                    residual = layer.weight - left @ right
                    dl, dr = map(scaled_sign, balanced(residual, rank - primary_rank))
                    left, right = torch.cat((left, dl), dim=1), torch.cat((right, dr), dim=0)
                else:
                    left, right = balanced(layer.weight, rank)
                block.mlp[index] = linear_pair(layer, left, right)
                original = layer.weight.numel()
                replacement = left.numel() + right.numel()
                old_weights += original
                new_weights += replacement
                old_macs += side**2 * original
                new_macs += side**2 * replacement
    return {"dense_weights": old_weights, "factor_weights": new_weights,
            "saved_gflops": 2 * (old_macs - new_macs) / 1e9}


def iou(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """Return thresholded intersection over union, with empty masks scoring one."""
    intersection = (prediction & target).count_nonzero().item()
    union = (prediction | target).count_nonzero().item()
    return intersection / union if union else 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset = PairedSegmentationDataset(
        str(args.dataset / "im"), str(args.dataset / "gt"), 1024, training=False,
    )
    indices = sorted(np.random.default_rng(192).choice(len(dataset), args.samples, replace=False))
    with args.checkpoint.open("rb") as checkpoint:
        checksum = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    report = {"checkpoint_sha256": checksum, "seed": 192, "k": 192, "examples": [],
              "device": torch.cuda.get_device_name(), "cases": {}}
    report["examples"] = [dataset.paths[index][0].name for index in indices]
    teacher: list[tuple[torch.Tensor, torch.Tensor]] = []
    cases = ["baseline", *(case for case in args.cases if case != "baseline")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for case in cases:
        model = load_model(args.checkpoint).eval()
        rows = []
        with torch.no_grad():
            counts = factorize(model, *CASES[case])
            model.cuda().eval()
            for sample, index in enumerate(indices):
                image, mask = dataset[index]
                target = mask.cuda() > 0.5
                result = model(image.unsqueeze(0).cuda(), primary_tiles=192)
                logits = result["logits"][0]
                if not torch.isfinite(logits).all().item():
                    raise ValueError(f"Nonfinite logits in {case} for {dataset.paths[index][0]}")
                predicted = logits > 0
                selected = result["selected_tile_indices"].flatten()
                if case == "baseline":
                    teacher.append((predicted.cpu(), selected.cpu()))
                baseline_mask, baseline_tiles = teacher[sample]
                different_pixels = predicted != baseline_mask.cuda()
                shared_tiles = torch.isin(selected, baseline_tiles.cuda())
                rows.append({
                    "iou": iou(predicted, target),
                    "mae": (logits.sigmoid() - target.float()).abs().mean().item(),
                    "teacher_disagreement": different_pixels.float().mean().item(),
                    "tile_overlap": shared_tiles.float().mean().item(),
                })
                del result, logits, predicted, selected
            del model
            torch.cuda.empty_cache()
        report["cases"][case] = {
            **counts, "per_image": rows,
            **{metric: float(np.mean([row[metric] for row in rows])) for metric in rows[0]},
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(case, {key: val for key, val in report["cases"][case].items()
                     if key != "per_image"}, flush=True)


if __name__ == "__main__":
    main()
