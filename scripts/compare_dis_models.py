"""Compare IS-Net and SparseBoundarySegmenter on the curated DIS test images.

Edit OUR_CHECKPOINTS to replace the Ours-none placeholder when training finishes.
Our model always runs fresh; only IS-Net predictions may be read from disk.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from evaluate import load_checkpoint_model
from data import IMAGENET_MEAN, IMAGENET_STD
from scripts.compare_isnet_leave_one_out import (
    SELECTIONS as ABLATION_SELECTIONS,
    ZOOM_REGIONS as ABLATION_ZOOM_REGIONS,
    draw_row,
)
import evaluate_isnet as isnet
import evaluate_recurrent as recurrent

SELECTIONS: tuple[tuple[str, str], ...] = (
    *ABLATION_SELECTIONS,
    ("/home/samuel/ai_data/DIS5K/DIS-TE1/im/"
     "1#Accessories#4#Helmet#6024120333_62441a36ae_o.jpg",
     "Helmet vents, interior padding, and narrow straps against a wooden background."),
)
ZOOM_REGIONS: tuple[tuple[float, float, float, float], ...] = (
    *ABLATION_ZOOM_REGIONS,
    (0.24, 0.24, 0.61, 0.57),
)

OUR_CHECKPOINTS: list[tuple[Path, str, bool]] = [
    (PROJECT_ROOT / "checkpoints/augmented_dis/best.pt", "Ours-none", False),
    (PROJECT_ROOT / "checkpoints/augmented_recurrent_dis/best.pt", "Ours-none, trained recurrent", True),
    (PROJECT_ROOT / "checkpoints/baseline_dis/best.pt", "Ours-all", False),
]
ISNET_CHECKPOINTS: list[tuple[Path, str]] = [
    (PROJECT_ROOT / "DIS/saved_models/IS-Net-DIS/isnet.pth", "IS-Net-none"),
    (PROJECT_ROOT / "DIS/saved_models/IS-Net-all/isnet.pth", "IS-Net-all"),
]


def predict_ours(
    model: nn.Module, image: Image.Image, device: torch.device, *, use_recurrent: bool = False,
) -> np.ndarray:
    """Return native-resolution continuous uint8 probabilities from final logits.

    :param model: Evaluation model with its saved configuration and weights.
    :param image: Source image, converted to RGB before preprocessing.
    :param device: Device holding the model.
    :param use_recurrent: Apply the existing recurrent resolution refinement.
    :return: Sigmoid probabilities resized before uint8 quantization, without min-max scaling.
    """
    with torch.inference_mode():
        if use_recurrent:
            logits = recurrent.predict_recurrent(
                model, image, device, core_size=model.config.image_size,
                output_size=recurrent.OUTPUT_IMAGE_SIZE, steps=recurrent.RESOLUTION_STEPS,
                fraction=recurrent.MAX_REFINE_FRACTION, batch_size=recurrent.TILE_BATCH_SIZE,
                use_amp=False,
            ).logits
        else:
            rgb = np.array(image.convert("RGB"))
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float()
            tensor = F.interpolate(tensor, size=(model.config.image_size, model.config.image_size),
                                   mode="bilinear", align_corners=False).div(255)
            mean = tensor.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
            std = tensor.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
            tensor = ((tensor - mean) / std).to(device)
            logits = model(tensor)["logits"]
        probabilities = logits.sigmoid()
        if probabilities.ndim != 4 or probabilities.shape[:2] != (1, 1):
            raise ValueError("Expected final logits with shape [1, 1, height, width]")
        prediction = F.interpolate(probabilities, size=(image.height, image.width), mode="bilinear",
                                   align_corners=False)[0, 0]
        if not torch.isfinite(prediction).all():
            raise ValueError("Nonfinite model prediction")
        return prediction.mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()


def isnet_masks(
    checkpoint: Path,
    selections: list[dict[str, str]],
    cache_dir: Path,
    device: torch.device,
) -> tuple[list[np.ndarray], list[str]]:
    """Reuse validated legacy IS-Net cache entries or infer missing masks.

    :param checkpoint: Actual IS-Net checkpoint path.
    :param selections: Exact source images and ground-truth paths.
    :param cache_dir: Cache directory used by the IS-Net ablation script.
    :param device: Inference device for cache misses.
    :return: Predictions and a cache-hit/inferred status for each image.
    """
    manifest_path = cache_dir / "manifest.json"
    legacy: dict = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    sidecar_path = cache_dir / "dis_comparison_cache.json"
    sidecar: dict = json.loads(sidecar_path.read_text()) if sidecar_path.is_file() else {}
    folder = checkpoint.parent.name
    predictions: list[np.ndarray] = []
    statuses: list[str] = []
    model: nn.Module | None = None
    try:
        for selection in selections:
            cache_path = cache_dir / "masks" / folder / f"{selection['id']}.png"
            key = f"{folder}/{selection['id']}"
            identity = {"image": selection["image"], "checkpoint": str(checkpoint),
                        "checkpoint_size": checkpoint.stat().st_size,
                        "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
                        "image_mtime_ns": Path(selection["image"]).stat().st_mtime_ns}
            legacy_match = (
                legacy.get("input_size") == 1024 and legacy.get("precision") == "FP32"
                and legacy.get("checkpoints", {}).get(folder) == str(checkpoint)
                and any(all(saved.get(field) == selection[field]
                            for field in ("id", "image", "ground_truth"))
                        for saved in legacy.get("selections", []))
            )
            valid = sidecar.get(key) == identity or (key not in sidecar and legacy_match)
            if cache_path.is_file() and valid:
                with Image.open(cache_path) as source:
                    if source.mode != "L":
                        raise ValueError(f"Expected grayscale cache mask: {cache_path}")
                    prediction = np.array(source)
                statuses.append("cache")
            else:
                if model is None:
                    model = isnet.load_checkpoint_model(checkpoint).to(device)
                with Image.open(selection["image"]) as source:
                    prediction = isnet.inference(model, source, device)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(prediction).save(cache_path)
                statuses.append("inferred")
            with Image.open(selection["image"]) as source:
                if prediction.shape != (source.height, source.width):
                    raise ValueError(f"Cached mask dimensions differ from image: {cache_path}")
            predictions.append(prediction)
            sidecar[key] = identity
    finally:
        del model
    sidecar_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return predictions, statuses


def main() -> None:
    """Run fresh model inference and save full-image and zoom comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/home/samuel/ai_data/DIS5K"))
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "figures/DIS5K/model_comparison")
    parser.add_argument("--isnet-cache-dir", type=Path,
                        default=PROJECT_ROOT / "figures/isnet_leave_one_out/predictions")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not OUR_CHECKPOINTS:
        parser.error("OUR_CHECKPOINTS must contain at least one checkpoint")
    labels = [name for _, name in ISNET_CHECKPOINTS]
    labels.extend(name for _, name, _ in OUR_CHECKPOINTS)
    if len(set(labels)) != len(labels):
        parser.error("Model display names must be unique")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    for checkpoint, *_ in ISNET_CHECKPOINTS + OUR_CHECKPOINTS:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    selections: list[dict[str, str]] = []
    for index, (relative, reason) in enumerate(SELECTIONS, start=1):
        image_path = args.data_root / relative
        mask_path = image_path.parent.parent / "gt" / f"{image_path.stem}.png"
        for path in (image_path, mask_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        selections.append({"id": f"{index:02d}_{image_path.parts[-3]}_"
                           f"{image_path.name.split('#')[3]}", "image": str(image_path),
                           "ground_truth": str(mask_path), "reason": reason})
    predictions: dict[str, list[np.ndarray]] = {}
    provenance: list[dict] = []
    isnet.IMAGE_SIZE, isnet.USE_AMP, isnet.BINARIZE_PREDICTION = 1024, False, False
    for checkpoint, name in ISNET_CHECKPOINTS:
        masks, statuses = isnet_masks(checkpoint, selections, args.isnet_cache_dir, device)
        predictions[name] = masks
        provenance.append({"name": name, "checkpoint": str(checkpoint), "sources": statuses})
        print(f"{name}: {statuses.count('cache')} cached, {statuses.count('inferred')} inferred",
              flush=True)
    for checkpoint, label, use_recurrent in OUR_CHECKPOINTS:
        model = load_checkpoint_model(checkpoint).to(device).eval()
        masks = []
        for selection in selections:
            with Image.open(selection["image"]) as source:
                masks.append(predict_ours(model, source, device, use_recurrent=use_recurrent))
            print(f"{label}: fresh inference {selection['id']}", flush=True)
        predictions[label] = masks
        provenance.append({"name": label, "checkpoint": str(checkpoint),
                           "sources": ["fresh inference"] * len(selections),
                           "input_size": model.config.image_size,
                           "recurrent": use_recurrent,
                           "output_size": recurrent.OUTPUT_IMAGE_SIZE if use_recurrent
                           else model.config.image_size})
        del model
    columns = 2 + len(labels)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use('ggplot')
    overview, overview_axes = plt.subplots(
        len(selections) * 2, columns, figsize=(3 * columns, 45), layout="constrained",
        gridspec_kw={"height_ratios": [1.0, 0.65] * len(selections)},
    )
    records: list[dict[str, str | float]] = []
    try:
        for index, selection in enumerate(selections):
            with Image.open(selection["image"]) as source:
                rgb = np.array(source.convert("RGB"))
            with Image.open(selection["ground_truth"]) as source:
                target = np.array(source.convert("L"))
            panels = [rgb, target]
            titles = [selection["id"], "Ground truth"]
            for name in labels:
                prediction = predictions[name][index]
                if prediction.shape != target.shape or prediction.dtype != np.uint8:
                    raise ValueError(f"Invalid prediction: {name}, {selection['id']}")
                foreground, truth = prediction > 127, target > 127
                union = np.logical_or(foreground, truth).sum()
                iou = float(np.logical_and(foreground, truth).sum() / union) if union else 1.0
                mae = float(np.abs(prediction.astype(np.float32) / 255 - truth).mean())
                records.append({"id": selection["id"], "model": name,
                                "iou_at_0_5": iou, "mae": mae})
                panels.append(prediction)
                titles.append(f"{name}\nIoU {iou:.3f}, MAE {mae:.3f}")
            region = ZOOM_REGIONS[index]
            draw_row(overview_axes[2 * index], overview_axes[2 * index + 1],
                     panels, titles, region)
            figure, axes = plt.subplots(
                2, columns, figsize=(3 * columns, 6), layout="constrained",
                gridspec_kw={"height_ratios": [1.0, 0.65]},
            )
            try:
                draw_row(axes[0], axes[1], panels, titles, region)
                figure.suptitle(selection["reason"], fontsize=11)
                figure.savefig(args.output_dir / f"{selection['id']}.png", dpi=180)
            finally:
                plt.close(figure)
        overview.savefig(args.output_dir / "overview.jpg", dpi=140)
    finally:
        plt.close(overview)
    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    duplicate_groups = {
        str(path): [label for other, label, _ in OUR_CHECKPOINTS
                    if other.resolve() == path.resolve()]
        for path, _, _ in OUR_CHECKPOINTS
    }
    duplicate_groups = {path: names for path, names in duplicate_groups.items() if len(names) > 1}
    manifest = {"selections": selections, "models": provenance, "device": str(device),
                "precision": "FP32", "our_predictions_cached": False,
                "zoom_regions": dict(zip((s["id"] for s in selections), ZOOM_REGIONS)),
                "our_postprocessing": "sigmoid, bilinear native resize, uint8; no min-max",
                "isnet_postprocessing": "evaluate_isnet.inference; per-image min-max scaling",
                "duplicate_checkpoint_entries": duplicate_groups}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output_dir / "README.md").write_text(
        "# DIS model comparison\n\n"
        "Columns: image, GT, IS-Net-none, IS-Net-all, then the OUR_CHECKPOINTS entries. "
        "Only Ours-none has a recurrent column. Recurrent inference uses the "
        "resolution and refinement settings from evaluate_recurrent.py. "
        "Suffixes identify augmentations ablated. Any entries sharing a checkpoint are "
        "duplicates, not separate trained variants. Duplicate paths are recorded in the "
        "manifest. The default Ours-none column is explicitly labeled as a placeholder. "
        "Edit the (Path, display name, recurrent flag) entries in OUR_CHECKPOINTS "
        "in scripts/compare_dis_models.py when training finishes.\n\n"
        "The original images and red detail crops match the IS-Net ablation comparison. "
        "The additional helmet image is configured in SELECTIONS in this script. "
        "Our predictions are recomputed for every entry on every invocation, retained only "
        "in memory, and never read from or written to a prediction cache. Figures, metrics, "
        "and provenance are overwritten each run. IS-Net alone reuses the previous mask cache. "
        "Legacy cache imports validate paths and dimensions; the old manifest has no weight "
        "hashes. Subsequent cache reuse also checks checkpoint size/mtime and image mtime.\n\n"
        "FP32 eager inference uses saved model configuration and ImageNet normalization. "
        "Our final logits use sigmoid and bilinear resizing before uint8 quantization, "
        "without min-max normalization or thresholding. This differs from evaluate.py's "
        "current threshold-before-resize visualization. IS-Net retains its original "
        "per-image min-max normalization. IoU@0.5 and MAE describe these displayed masks; "
        "these hand-picked images do not establish dataset-wide rankings.\n\n"
        "```sh\n.venv/bin/python scripts/compare_dis_models.py --device cpu\n```\n",
        encoding="utf-8",
    )
    print(f"Saved comparisons to {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
