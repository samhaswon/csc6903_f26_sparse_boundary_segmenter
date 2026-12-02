"""Evaluate frozen refinement weights recurrently from 1024 to 4096 pixels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

import evaluate as baseline
from data import IMAGENET_MEAN, IMAGENET_STD
from model import SparseBoundarySegmenter


CORE_IMAGE_SIZE: int = 1024
OUTPUT_IMAGE_SIZE: int = 4096
RESOLUTION_STEPS: int = 1
MAX_REFINE_FRACTION: float = 0.1875
TILE_BATCH_SIZE: int = 256
USE_AMP: bool = baseline.USE_AMP
DIS_VALIDATION: bool = False  # Overrides baseline dataset settings when True.


@dataclass
class RecurrentPrediction:
    logits: torch.Tensor
    side_logits: list[torch.Tensor]
    selected_tile_mask: torch.Tensor
    tile_counts: dict[str, int]


def resolution_sizes(core_size: int, output_size: int, steps: int, tile: int) -> list[int]:
    """Return increasing, tile-aligned resolutions ending at the requested output.

    :param core_size: Starting resolution.
    :param output_size: Final resolution.
    :param steps: Number of additional refinement passes.
    :param tile: Output tile width.
    :return: Geometrically spaced working resolutions.
    """
    if steps < 1 or output_size <= core_size or output_size % tile:
        raise ValueError("require positive steps and a larger, tile-aligned output size")
    sizes = [
        round(core_size * (output_size / core_size) ** (index / steps) / tile) * tile
        for index in range(1, steps + 1)
    ]
    if any(right <= left for left, right in zip([core_size, *sizes[:-1]], sizes)):
        raise ValueError("resolution steps must produce strictly increasing sizes")
    return sizes


def sample_patches(
    feature: torch.Tensor,
    indices: torch.Tensor,
    size: int,
    tile: int,
    halo: int,
) -> torch.Tensor:
    """Sample cached features in target-image coordinates with zero padding.

    :param feature: Single-image feature map.
    :param indices: Flattened target tile indices.
    :param size: Target image width.
    :param tile: Output tile width.
    :param halo: Additional target pixels on each edge.
    :return: Bilinearly sampled tile patches.
    """
    offsets = torch.arange(-halo, tile + halo, device=feature.device, dtype=torch.float32)
    rows = torch.div(indices, size // tile, rounding_mode="floor") * tile
    columns = indices.remainder(size // tile) * tile
    y = (rows[:, None] + offsets[None, :] + 0.5) * (2.0 / size) - 1.0
    x = (columns[:, None] + offsets[None, :] + 0.5) * (2.0 / size) - 1.0
    width = offsets.numel()
    grid = torch.stack(
        (x[:, None, :].expand(-1, width, -1), y[:, :, None].expand(-1, -1, width)),
        dim=-1,
    )
    if feature.dtype == torch.float16 and not torch.is_autocast_enabled():
        grid = grid.to(dtype=feature.dtype)
    return F.grid_sample(
        feature.expand(indices.numel(), -1, -1, -1),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )


def refinement_patches(
    model: SparseBoundarySegmenter,
    rgb: torch.Tensor,
    inherited: torch.Tensor,
    semantic: torch.Tensor,
    context: torch.Tensor,
    selected: torch.Tensor,
    size: int,
) -> torch.Tensor:
    """Assemble recurrent refiner inputs for a bounded batch of selected tiles.

    :param model: Model supplying the frozen detail stem and tile geometry.
    :param rgb: Normalized RGB at the working resolution, batch size one.
    :param inherited: Upsampled logits from the preceding pass.
    :param semantic: Cached projected decoder features.
    :param context: Cached projected bottleneck features.
    :param selected: Flattened working-resolution tile indices.
    :param size: Working square resolution.
    :return: Detail, logits, semantic, and context patches with halos.
    """
    tile = model.config.output_tile_size
    halo = model.config.refine_halo
    # Two 3x3 stem convolutions require two extra pixels of image context.
    rgb_patches = sample_patches(rgb, selected, size, tile, halo + 2)
    detail = model.detail_stem(rgb_patches)[:, :, 2:-2, 2:-2]
    logit_patches = sample_patches(inherited, selected, size, tile, halo)
    semantic_patches = sample_patches(semantic, selected, size, tile, halo)
    context_rows = torch.div(selected, size // tile, rounding_mode="floor")
    context_columns = selected.remainder(size // tile)
    context_rows = (context_rows * context.shape[-2]) // (size // tile)
    context_columns = (context_columns * context.shape[-1]) // (size // tile)
    context_patches = context[0, :, context_rows, context_columns].transpose(0, 1)
    context_patches = context_patches[:, :, None, None].expand(
        -1, -1, tile + 2 * halo, tile + 2 * halo
    )
    patches = torch.cat((detail, logit_patches, semantic_patches, context_patches), dim=1)
    return patches


def refine_resolution(
    model: SparseBoundarySegmenter,
    image: torch.Tensor,
    previous_logits: torch.Tensor,
    semantic: torch.Tensor,
    context: torch.Tensor,
    router: torch.Tensor,
    size: int,
    fraction: float,
    batch_size: int,
    routing_masks: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, int]:
    """Apply one frozen sparse refinement pass using the preceding prediction.

    :param model: Unmodified checkpoint model.
    :param image: Normalized original RGB image, batch size one.
    :param previous_logits: Prediction from the preceding resolution.
    :param semantic: Cached projected decoder features.
    :param context: Cached projected encoder bottleneck.
    :param router: Cached core routing logits.
    :param size: New square image resolution.
    :param fraction: Fraction of target tiles to refine, in [0, 1].
    :param batch_size: Maximum selected tiles per refiner call.
    :param routing_masks: Optional destination for the current pass's selected tile mask.
    :return: Updated logits and selected tile count.
    """
    if not 0.0 <= fraction <= 1.0 or batch_size < 1:
        raise ValueError("fraction must be in [0, 1] and batch_size must be positive")
    tile = model.config.output_tile_size
    halo = model.config.refine_halo
    if size % tile:
        raise ValueError("target resolution must be divisible by tile size")
    inherited = F.interpolate(
        previous_logits, size=(size, size), mode="bilinear", align_corners=False
    )
    count = math.ceil((size // tile) ** 2 * fraction)
    if routing_masks is not None:
        routing_masks["selected_tile_mask"] = torch.zeros(
            1, size // tile, size // tile, dtype=torch.bool, device=inherited.device
        )
    if count == 0:
        return inherited, 0
    scores = -F.avg_pool2d(inherited.abs(), tile, tile)
    scores = scores + F.interpolate(
        router, size=scores.shape[-2:], mode="bilinear", align_corners=False
    )
    indices = scores.flatten().topk(count, sorted=False).indices
    if routing_masks is not None:
        routing_masks["selected_tile_mask"].view(-1)[indices] = True
    rgb = image if image.shape[-2:] == (size, size) else F.interpolate(
        image, size=(size, size), mode="bilinear", align_corners=False
    )
    updated = inherited.clone()
    for selected in indices.split(batch_size):
        patches = refinement_patches(
            model, rgb, inherited, semantic, context, selected, size
        )
        corrections = model.refiner(patches, halo)
        grid = size // tile
        rows = torch.div(selected, grid, rounding_mode="floor")
        columns = selected.remainder(grid)
        canvas = updated.view(1, 1, grid, tile, grid, tile)
        canvas[0, 0, rows, :, columns, :] += corrections[:, 0]
    return updated, count


def recurrent_core(
    model: SparseBoundarySegmenter,
    core: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run the core once and prepare cached features for later passes.

    :param model: Segmentation model supplying the encoder, decoder, and refiner.
    :param core: Normalized RGB at the checkpoint resolution.
    :return: Logits, side logits, semantic features, context, router, and selected tile count.
    """
    features = model.encoder(core)
    side_logits, coarse, router, decoded, _ = model.decoder(
        features, model.config.output_tile_size // model.config.patch_stride
    )
    logits, _, indices, _ = model._refine(
        model.detail_stem(core), decoded, features[-1], coarse, router, None
    )
    semantic = model.semantic_proj(decoded)
    context = model.context_proj(features[-1])
    return logits, side_logits, semantic, context, router, indices.numel()


def predict_recurrent(
    model: SparseBoundarySegmenter,
    image: Image.Image,
    device: torch.device,
    *,
    core_size: int,
    output_size: int,
    steps: int,
    fraction: float,
    batch_size: int,
    use_amp: bool,
) -> RecurrentPrediction:
    """Run the core once and retain outputs for evaluation and visual inspection.

    :param model: Evaluation checkpoint model.
    :param image: Original RGB image.
    :param device: Model device.
    :param core_size: Checkpoint core resolution.
    :param output_size: Final refinement resolution.
    :param steps: Number of additional resolution passes.
    :param fraction: Fraction of tiles refined at each additional resolution.
    :param batch_size: Maximum tiles per refiner call.
    :param use_amp: Whether to use bfloat16 autocasting.
    :return: Final logits, core side logits, final-pass routing mask, and tile counts.
    """
    if model.config.image_size != core_size:
        raise ValueError(f"experiment requires a {core_size}-pixel core checkpoint")
    sizes = resolution_sizes(core_size, output_size, steps, model.config.output_tile_size)
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
    ):
        rgb = torch.from_numpy(np.array(image.convert("RGB")))
        rgb = rgb.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        mean = rgb.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = rgb.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
        core = F.interpolate(
            rgb, size=(core_size, core_size), mode="bilinear", align_corners=False
        ).to(device=device)
        core = (core - mean.to(device=device)) / std.to(device=device)
        logits, side_logits, semantic, context, router, count = recurrent_core(model, core)
        del core
        tile_counts = {f"selected_tiles_{core_size}": count}
        routing_masks: dict[str, torch.Tensor] = {}
        rgb.sub_(mean).div_(std)
        for size in sizes:
            normalized = F.interpolate(
                rgb, size=(size, size), mode="bilinear", align_corners=False
            ).to(device=device)
            logits, count = refine_resolution(
                model, normalized, logits, semantic, context, router,
                size, fraction, batch_size, routing_masks,
            )
            tile_counts[f"selected_tiles_{size}"] = count
            del normalized
    return RecurrentPrediction(
        logits, side_logits, routing_masks["selected_tile_mask"], tile_counts
    )


def inference(
    model: SparseBoundarySegmenter,
    image: Image.Image,
    device: torch.device,
    routing_diagnostic_sums: dict[str, float] | None = None,
) -> np.ndarray:
    """Run recurrent refinement and resize the binary prediction to the original image.

    :param model: Evaluation checkpoint model.
    :param image: Original RGB image.
    :param device: Model device.
    :param routing_diagnostic_sums: Optional per-pass selected-tile accumulator.
    :return: Uint8 prediction at the original image dimensions.
    """
    result = predict_recurrent(
        model, image, device, core_size=CORE_IMAGE_SIZE, output_size=OUTPUT_IMAGE_SIZE,
        steps=RESOLUTION_STEPS, fraction=MAX_REFINE_FRACTION, batch_size=TILE_BATCH_SIZE,
        use_amp=USE_AMP,
    )
    if routing_diagnostic_sums is not None:
        for name, count in result.tile_counts.items():
            routing_diagnostic_sums[name] = routing_diagnostic_sums.get(name, 0.0) + count
    with torch.inference_mode():
        prediction = (
            (result.logits[0, 0].sigmoid() > 0.5).to(torch.uint8).mul(255).cpu().numpy()
        )
    return cv2.resize(prediction, image.size, interpolation=cv2.INTER_LANCZOS4)


def main() -> None:
    """Evaluate the same checkpoint, datasets, and metrics as evaluate.py."""
    if DIS_VALIDATION:
        pairs = baseline.paired_files(
            "/home/samuel/ai_data/DIS5K/DIS-VD/im",
            "/home/samuel/ai_data/DIS5K/DIS-VD/gt",
        )
    elif baseline.SKIN_DS:
        pairs = baseline.skin_evaluation_pairs(
            "/home/samuel/da/skindataset/images", "/home/samuel/da/skindataset/masks",
            validation=baseline.SKIN_VALIDATION,
        )
    else:
        folds = [baseline.DIS_FOLD] if baseline.DIS_QUICK else list(range(1, 5))
        if any(fold not in range(1, 5) for fold in folds):
            raise ValueError("DIS_FOLD must be in [1, 4]")
        pairs = []
        for fold in folds:
            directory = Path(f"/home/samuel/ai_data/DIS5K/DIS-TE{fold}")
            pairs.extend(baseline.paired_files(directory / "im", directory / "gt"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        baseline.configure_cuda()
    model = baseline.load_checkpoint_model(Path(baseline.CHECKPOINT_DIR) / "best.pt")
    # model = baseline.load_checkpoint_model(Path(baseline.CHECKPOINT_DIR) / "baseline_dis" / "best.pt")
    model = model.to(device).eval()
    if baseline.COMPILE_MODEL:
        model = torch.compile(model)
    sizes = resolution_sizes(
        CORE_IMAGE_SIZE, OUTPUT_IMAGE_SIZE, RESOLUTION_STEPS, model.config.output_tile_size
    )
    print(f"Resolutions: {[CORE_IMAGE_SIZE, *sizes]}; refine fraction: {MAX_REFINE_FRACTION}")
    pool = baseline.MetricProcessPool(include_hce=baseline.DO_HCE)
    diagnostics: dict[str, float] = {}
    start = time.perf_counter()
    inference_time = 0.0
    try:
        for image_path, mask_path in tqdm(pairs, desc="Recurrent inference"):
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"could not read mask: {mask_path}")
            with Image.open(image_path) as image:
                inference_start = time.perf_counter()
                prediction = inference(model, image, device, diagnostics)
                inference_time += time.perf_counter() - inference_start
            pool.submit(prediction, mask)
        results = pool.finish()
    except BaseException:
        pool.terminate()
        raise
    end = time.perf_counter()
    s_result = float(results["s_measure"])
    f_result = results["f_measure"]
    weighted_f_result = float(results["weighted_f_measure"])
    e_result = results["e_measure"]
    mae_result = float(results["mae"])
    hce_result = float(results["hce"]) if baseline.DO_HCE else float("nan")

    print(f"mIoU:     {float(results['iou']):.8f}\n"
          f"mIoU@{baseline.IOU_AT:.1f}: {float(results['iou_at']):.8f}\n"
          f"S-measure: {s_result:.8f}\n"
          f"F-measure (adaptive/mean/max): {f_result['adp']:.8f} / "
          f"{np.mean(f_result['curve']):.8f} / {np.max(f_result['curve']):.8f}\n"
          f"Weighted F-measure: {weighted_f_result:.8f}\n"
          f"E-measure (adaptive/mean/max): {e_result['adp']:.8f} / "
          f"{np.mean(e_result['curve']):.8f} / {np.max(e_result['curve']):.8f}\n"
          f"MAE:      {mae_result:.8f}\n"
          f"HCE:      {hce_result:.1f}\n")
    print(f"Time: {end - start:.2f}s")
    print(f"Inference time: {inference_time:.4f}s")
    print("Routing: " + " ".join(
        f"{name}={total / len(pairs):.1f}" for name, total in diagnostics.items()
    ))


if __name__ == "__main__":
    main()
