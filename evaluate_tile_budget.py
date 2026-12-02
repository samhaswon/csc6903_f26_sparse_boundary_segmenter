"""Evaluate fixed refinement budgets and print a Markdown results table."""

from __future__ import annotations

from pathlib import Path
import time
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

import evaluate as baseline
from data import IMAGENET_MEAN, IMAGENET_STD
from model import SparseBoundarySegmenter


BUDGETS: tuple[int, ...] = (0, 48, 64, 80, 96, 112, 128, 160, 192, 384, 1024)
DIS_VALIDATION: bool = False
USE_AMP: bool = baseline.USE_AMP
TILE_BATCH_SIZE: int = 192


def evaluation_pairs() -> list[tuple[Path, Path]]:
    """Select validation by default, otherwise use the baseline dataset settings."""
    if DIS_VALIDATION:
        directory = Path("/home/samuel/ai_data/DIS5K/DIS-VD")
        return baseline.paired_files(directory / "im", directory / "gt")
    if baseline.SKIN_DS:
        return baseline.skin_evaluation_pairs(
            "/home/samuel/da/skindataset/images", "/home/samuel/da/skindataset/masks",
            validation=baseline.SKIN_VALIDATION,
        )
    folds = [baseline.DIS_FOLD] if baseline.DIS_QUICK else list(range(1, 5))
    if any(fold not in range(1, 5) for fold in folds):
        raise ValueError("DIS_FOLD must be in [1, 4]")
    pairs: list[tuple[Path, Path]] = []
    for fold in folds:
        directory = Path(f"/home/samuel/ai_data/DIS5K/DIS-TE{fold}")
        pairs.extend(baseline.paired_files(directory / "im", directory / "gt"))
    return pairs


@torch.inference_mode()
def cache_image(
    model: SparseBoundarySegmenter,
    image: Image.Image,
    device: torch.device,
    destination: Path,
) -> None:
    """Cache coarse logits, corrections, and budget selections for one image.

    :param model: Uncompiled checkpoint model in evaluation mode.
    :param image: Source RGB image.
    :param device: Model device.
    :param destination: Temporary NumPy archive path.
    """
    rgb = torch.from_numpy(np.array(image.convert("RGB"))).float().permute(2, 0, 1)[None]
    size = model.config.image_size
    tile = model.config.output_tile_size
    grid = size // tile
    rgb = F.interpolate(rgb, size, mode="bilinear").div(255.0)
    mean = rgb.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = rgb.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    rgb = ((rgb - mean) / std).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=USE_AMP):
        features = model.encoder(rgb)
        _, coarse, router, decoded, _ = model.decoder(
            features, tile // model.config.patch_stride
        )
        base = F.interpolate(coarse, size, mode="bilinear", align_corners=False)
        selections = torch.zeros(len(BUDGETS), grid * grid, dtype=torch.bool, device=device)
        for index, budget in enumerate(BUDGETS):
            if budget:
                indices, _ = model._route_tiles(coarse, router, None, budget)
                selections[index, indices.flatten()] = True
        needed = selections.any(dim=0).nonzero().flatten().view(1, -1)
        columns = base.new_zeros(1, tile * tile, grid * grid)
        if needed.numel():
            detail = model.detail_stem(rgb)
            for indices in needed.split(TILE_BATCH_SIZE, dim=1):
                corrections = model._tile_corrections(
                    detail, decoded, features[-1], coarse, indices
                )
                columns.scatter_(2, indices[:, None].expand(-1, tile * tile, -1),
                                 corrections.to(columns.dtype))
        correction = F.fold(columns, (size, size), kernel_size=tile, stride=tile)
    np.savez(destination, base=base[0, 0].float().cpu().numpy(),
             correction=correction[0, 0].float().cpu().numpy(),
             selections=selections.view(len(BUDGETS), grid, grid).cpu().numpy())


def cached_prediction(cache_path: Path, budget_index: int, size: tuple[int, int]) -> np.ndarray:
    """Reconstruct a budget prediction from a temporary per-image cache.

    :param cache_path: NumPy archive containing logits and tile selections.
    :param budget_index: Index into the configured budgets.
    :param size: Original image width and height.
    :return: Uint8 prediction using the baseline source-resolution resize.
    """
    with np.load(cache_path, allow_pickle=False) as cached:
        base = cached["base"]
        selected = cached["selections"][budget_index]
        tile = base.shape[0] // selected.shape[0]
        canvas = selected.repeat(tile, axis=0).repeat(tile, axis=1)
        logits = base + np.where(canvas, cached["correction"], 0.0)
    prediction = (torch.from_numpy(logits).sigmoid() > 0.5).numpy().astype(np.uint8) * 255
    return cv2.resize(prediction, size, interpolation=cv2.INTER_LANCZOS4)


def result_cells(results: dict[str, object]) -> list[str]:
    """Format the baseline quality metrics as Markdown table cells.

    :param results: Aggregates returned by the baseline metric pool.
    :return: Formatted metric values in table column order.
    """
    cells = [f"{float(results[name]):.8f}" for name in ("iou", "iou_at", "s_measure")]
    for name in ("f_measure", "weighted_f_measure", "e_measure", "mae"):
        value = results[name]
        if name in ("f_measure", "e_measure"):
            cells.extend(f"{float(item):.8f}" for item in (
                value["adp"], np.mean(value["curve"]), np.max(value["curve"])
            ))
        else:
            cells.append(f"{float(value):.8f}")
    cells.append(f"{float(results['hce']):.1f}" if baseline.DO_HCE else "N/A")
    return cells


def main() -> None:
    """Evaluate budgets with a temporary cache removed on completion or failure."""
    pairs = evaluation_pairs()
    if not pairs:
        raise ValueError("evaluation dataset is empty")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        baseline.configure_cuda()
    model = baseline.load_checkpoint_model(Path(baseline.CHECKPOINT_DIR) / "best.pt")
    # model = baseline.load_checkpoint_model(Path(baseline.CHECKPOINT_DIR) / "baseline_dis" / "best.pt")
    model = model.to(device).eval()
    tile_count = (model.config.image_size // model.config.output_tile_size) ** 2
    if not BUDGETS or any(budget < 0 or budget > tile_count for budget in BUDGETS):
        raise ValueError(f"BUDGETS must contain tile counts in [0, {tile_count}]")
    if TILE_BATCH_SIZE < 1:
        raise ValueError("TILE_BATCH_SIZE must be positive")
    with TemporaryDirectory(prefix="tile-budget-") as cache_directory:
        cache_root = Path(cache_directory)
        sizes: list[tuple[int, int]] = []
        start = time.perf_counter()
        for index, (image_path, _) in enumerate(tqdm(pairs, desc="Cache tile corrections")):
            with Image.open(image_path) as image:
                sizes.append(image.size)
                cache_image(model, image, device, cache_root / f"{index}.npz")
        print(f"Shared inference/cache time: {time.perf_counter() - start:.2f}s", flush=True)
        print("Per-K times include cache reads and metrics, not independent inference.", flush=True)
        headers = [
            "K", "Tile coverage", "mIoU", f"mIoU@{baseline.IOU_AT:.1f}", "S-measure",
            "F adaptive", "F mean", "F max", "Weighted F", "E adaptive", "E mean", "E max",
            "MAE", "HCE", "Evaluation (s)",
        ]
        print("| " + " | ".join(headers) + " |", flush=True)
        print("| " + " | ".join(["---:"] * len(headers)) + " |", flush=True)
        for budget_index, budget in enumerate(BUDGETS):
            start = time.perf_counter()
            pool = baseline.MetricProcessPool(
                include_hce=baseline.DO_HCE, iou_threshold=baseline.IOU_AT
            )
            try:
                for index, (_, mask_path) in enumerate(tqdm(pairs, desc=f"K={budget}")):
                    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                    if mask is None:
                        raise ValueError(f"could not read mask: {mask_path}")
                    prediction = cached_prediction(
                        cache_root / f"{index}.npz", budget_index, sizes[index]
                    )
                    pool.submit(prediction, mask)
                results = pool.finish()
            except BaseException:
                pool.terminate()
                raise
            cells = [str(budget), f"{100 * budget / tile_count:.2f}%", *result_cells(results),
                     f"{time.perf_counter() - start:.2f}"]
            print("| " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
