"""Evaluate explicit P256 coverage tiles with a per-image refinement budget."""
from __future__ import annotations

import json
from pathlib import Path
import statistics

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

import evaluate as baseline
from data import IMAGENET_MEAN, IMAGENET_STD
from model import SparseBoundarySegmenter
from evaluate_recurrent import refinement_patches, resolution_sizes

RECURRENT: bool = True
OUTPUT_IMAGE_SIZE: int = 4096
RESOLUTION_STEPS: int = 1
MODE: str = "positive"  # "edges" or "positive"
# MODE: str = "edges"
PROJECT_ROOT: Path = Path(__file__).resolve().parent
FLOP_LOOKUP: Path = PROJECT_ROOT / "artifacts/dynamic_budget_flops.json"


CHECKPOINT_DIR: str = "./checkpoints/"
SKIN_DS: bool = True
SKIN_VALIDATION: bool = True
DIS_VALIDATION: bool = False  # Overrides skin and DIS test settings.
DIS_QUICK: bool = False
DIS_FOLD: int = 1
TILE_BATCH_SIZE: int = 192


def evaluation_pairs() -> list[tuple[Path, Path]]:
    """Select dataset pairs using this evaluator's global dataset settings."""
    if DIS_VALIDATION:
        directory = Path("/home/samuel/ai_data/DIS5K/DIS-VD")
        return baseline.paired_files(directory / "im", directory / "gt")
    if SKIN_DS:
        return baseline.skin_evaluation_pairs(
            "/home/samuel/da/skindataset/images", "/home/samuel/da/skindataset/masks",
            validation=SKIN_VALIDATION,
        )
    folds = [DIS_FOLD] if DIS_QUICK else list(range(1, 5))
    if any(fold not in range(1, 5) for fold in folds):
        raise ValueError("DIS_FOLD must be in [1, 4]")
    pairs: list[tuple[Path, Path]] = []
    for fold in folds:
        directory = Path(f"/home/samuel/ai_data/DIS5K/DIS-TE{fold}")
        pairs.extend(baseline.paired_files(directory / "im", directory / "gt"))
    return pairs


def select_tiles(coarse: torch.Tensor, grid: int, mode: str) -> torch.Tensor:
    """Select every tile intersecting positive pixels or their inner boundary.

    :param coarse: P256 logits for one image.
    :param grid: Refinement grid width.
    :param mode: Coverage policy.
    :return: Row-major tile indices, including an empty selection when appropriate.
    """
    positive = (coarse > 0).float()
    if mode == "edges":
        padded = F.pad(positive, (1, 1, 1, 1), value=0)
        eroded = -F.max_pool2d(-padded, 3, stride=1)
        positive = positive - eroded
    elif mode != "positive":
        raise ValueError("MODE must be 'edges' or 'positive'")
    coverage = F.adaptive_max_pool2d(positive, (grid, grid))
    return coverage.flatten(1).nonzero(as_tuple=True)[1].view(1, -1)


@torch.inference_mode()
def predict(model: SparseBoundarySegmenter, rgb: torch.Tensor,
            indices: torch.Tensor | None = None,
            cache: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, int]:
    """Run dense prediction and chunked refinement of explicit coverage tiles.

    :param model: Evaluation model.
    :param rgb: Normalized input batch of size one.
    :param indices: Optional explicit selection for the FLOP sweep.
    :return: Final logits and selected tile count.
    """
    config = model.config
    tile = config.output_tile_size
    grid = config.image_size // tile
    features = model.encoder(rgb)
    _, coarse, _, decoded, _ = model.decoder(features, tile // config.patch_stride)
    if cache is not None:
        cache["semantic"] = model.semantic_proj(decoded)
        cache["context"] = model.context_proj(features[-1])
    if indices is None:
        indices = select_tiles(coarse, grid, MODE)
    base = F.interpolate(coarse, config.image_size, mode="bilinear", align_corners=False)
    if indices.numel():
        detail = model.detail_stem(rgb)
        columns = base.new_zeros(1, tile * tile, grid * grid)
        for chunk in indices.split(TILE_BATCH_SIZE, dim=1):
            corrections = model._tile_corrections(detail, decoded, features[-1], coarse, chunk)
            columns.scatter_(2, chunk[:, None].expand(-1, tile * tile, -1),
                             corrections.to(columns.dtype))
        base = base + F.fold(columns, (config.image_size, config.image_size), tile, stride=tile)
    return base, indices.shape[1]


@torch.inference_mode()
def recurrent_pass(
    model: SparseBoundarySegmenter, rgb: torch.Tensor, previous: torch.Tensor,
    cache: dict[str, torch.Tensor], size: int,
) -> tuple[torch.Tensor, int]:
    """Reallocate tiles from inherited logits and refine at the next resolution.

    :param model: Frozen evaluation model.
    :param rgb: Original normalized image.
    :param previous: Preceding pass logits.
    :param cache: Projected core semantic and context features.
    :param size: Target square resolution.
    :return: Updated logits and dynamically allocated tile count.
    """
    tile = model.config.output_tile_size
    grid = size // tile
    inherited = F.interpolate(previous, size, mode="bilinear", align_corners=False)
    indices = select_tiles(inherited, grid, MODE).flatten()
    rgb = F.interpolate(rgb, size, mode="bilinear", align_corners=False)
    updated = inherited.clone()
    for selected in indices.split(TILE_BATCH_SIZE):
        patches = refinement_patches(
            model, rgb, inherited, cache["semantic"], cache["context"], selected, size
        )
        corrections = model.refiner(patches, model.config.refine_halo)
        rows = torch.div(selected, grid, rounding_mode="floor")
        columns = selected.remainder(grid)
        updated.view(1, 1, grid, tile, grid, tile)[0, 0, rows, :, columns, :] += corrections[:, 0]
    return updated, indices.numel()



def recurrent_flops(model: SparseBoundarySegmenter) -> tuple[int, int]:
    """Count extra cached projections and per-tile recurrent arithmetic on meta.

    :param model: Model providing architecture and projection shapes.
    :return: Once-per-image projection FLOPs and per-tile stem/refiner FLOPs.
    """
    import copy
    from torch.utils.flop_counter import FlopCounterMode

    profile = copy.deepcopy(model).to("meta")
    size = profile.config.image_size
    with torch.inference_mode():
        features = profile.encoder(torch.empty(1, 3, size, size, device="meta"))
        _, _, _, decoded, _ = profile.decoder(
            features, profile.config.output_tile_size // profile.config.patch_stride
        )
        with FlopCounterMode(display=False) as counter:
            profile.semantic_proj(decoded)
            profile.context_proj(features[-1])
        overhead = counter.get_total_flops()
        tile = profile.config.output_tile_size
        halo = profile.config.refine_halo
        width = tile + 2 * halo
        channels = (profile.config.detail_dim + 1 + profile.config.semantic_refine_dim
                    + profile.config.context_refine_dim)
        with FlopCounterMode(display=False) as counter:
            profile.detail_stem(torch.empty(1, 3, width + 4, width + 4, device="meta"))
            profile.refiner(torch.empty(1, channels, width, width, device="meta"), halo)
        return overhead, counter.get_total_flops()


def main() -> None:
    """Report baseline quality metrics and per-image arithmetic FLOP statistics."""
    lookup = json.loads(FLOP_LOOKUP.read_text())
    # model = baseline.load_checkpoint_model(Path(CHECKPOINT_DIR) / "baseline_dis" / "best.pt").eval()
    model = baseline.load_checkpoint_model(Path(CHECKPOINT_DIR) / "best.pt").eval()
    if lookup["config"] != repr(model.config) or lookup["tile_batch_size"] != TILE_BATCH_SIZE:
        raise ValueError("FLOP lookup configuration differs; rerun scripts/count_dynamic_flops.py")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    pairs = evaluation_pairs()
    if not pairs:
        raise ValueError("evaluation dataset is empty")
    sizes = resolution_sizes(
        model.config.image_size, OUTPUT_IMAGE_SIZE, RESOLUTION_STEPS,
        model.config.output_tile_size,
    ) if RECURRENT else []
    recurrent_counts: list[int] = []
    budgets: list[int] = []
    pool = baseline.MetricProcessPool(include_hce=baseline.DO_HCE, iou_threshold=baseline.IOU_AT)
    try:
        for image_path, mask_path in tqdm(pairs, desc=MODE):
            with Image.open(image_path) as image:
                size = image.size
                rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
            rgb = rgb[None].float() / 255
            mean = rgb.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
            std = rgb.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=baseline.USE_AMP):
                normalized = ((rgb - mean) / std).to(device)
                core = F.interpolate(normalized, model.config.image_size, mode="bilinear",
                                     align_corners=False)
                cache: dict[str, torch.Tensor] | None = {} if RECURRENT else None
                logits, count = predict(model, core, cache=cache)
                extra_tiles = 0
                for resolution in sizes:
                    logits, selected = recurrent_pass(model, normalized, logits, cache, resolution)
                    extra_tiles += selected
                recurrent_counts.append(extra_tiles)
            budgets.append(count)
            prediction = (logits[0, 0].float().sigmoid() > 0.5).cpu().numpy().astype(np.uint8)
            prediction = cv2.resize(prediction * 255, size, interpolation=cv2.INTER_LANCZOS4)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"could not read mask: {mask_path}")
            pool.submit(prediction, mask)
        results = pool.finish()
    except BaseException:
        pool.terminate()
        raise
    f_result = results["f_measure"]
    e_result = results["e_measure"]
    hce_result = float(results["hce"]) if baseline.DO_HCE else float("nan")
    print(f"mIoU:     {float(results['iou']):.8f}\n"
          f"mIoU@{baseline.IOU_AT:.1f}: {float(results['iou_at']):.8f}\n"
          f"S-measure: {float(results['s_measure']):.8f}\n"
          f"F-measure (adaptive/mean/max): {f_result['adp']:.8f} / "
          f"{np.mean(f_result['curve']):.8f} / {np.max(f_result['curve']):.8f}\n"
          f"Weighted F-measure: {float(results['weighted_f_measure']):.8f}\n"
          f"E-measure (adaptive/mean/max): {e_result['adp']:.8f} / "
          f"{np.mean(e_result['curve']):.8f} / {np.max(e_result['curve']):.8f}\n"
          f"MAE:      {float(results['mae']):.8f}\n"
          f"HCE:      {hce_result:.1f}\n")
    values = [lookup["flops_by_k"][str(k)] for k in budgets]
    if RECURRENT:
        overhead, per_tile = recurrent_flops(model)
        values = [value + overhead + count * per_tile
                  for value, count in zip(values, recurrent_counts)]
    modes = " / ".join(f"{value:,}" for value in statistics.multimode(values))
    print(f"Mode: {MODE}\n"
          f"FLOPs mean:   {statistics.mean(values):,.2f}\n"
          f"FLOPs median: {statistics.median(values):,.2f}\n"
          f"FLOPs mode:   {modes}\n"
          f"FLOPs min:    {min(values):,}\n"
          f"FLOPs max:    {max(values):,}")
    print("FLOPs are per image, PyTorch-supported arithmetic counts (MAC=2).")


if __name__ == "__main__":
    main()
