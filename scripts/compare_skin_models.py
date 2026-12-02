"""Compare IS-Net-Skin and our model on editable skin image/mask pairs.

Run .venv/bin/python scripts/compare_skin_models.py --device cpu.
Use --images filename.png ... or edit IMAGE_FILENAMES to change the selection.
All predictions run fresh. Ours recurrent uses a separate skin checkpoint.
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
import cv2
import numpy as np
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from evaluate import load_checkpoint_model
from scripts.compare_dis_models import predict_ours
from scripts.compare_isnet_leave_one_out import draw_row
import evaluate_isnet as isnet
import evaluate_recurrent as recurrent

IMAGE_FILENAMES: list[str] = [
    "01389.png", "01345.png", "01315.png", "01174.png", "01148.png",
    "00915.png", "00476.png", "01404.png",
]
ISNET_CHECKPOINT: tuple[Path, str] = (
    PROJECT_ROOT / "DIS/saved_models/IS-Net-Skin-2/isnet.pth", "IS-Net-Skin",
)
OUR_CHECKPOINT: tuple[Path, str] = (
    PROJECT_ROOT / "checkpoints/skin/best.pt", "Ours",
)
OUR_RECURRENT_CHECKPOINT: tuple[Path, str] = (
    PROJECT_ROOT / "checkpoints/skin_recurrent/best.pt", "Ours recurrent",
)
ZOOM_REGIONS: dict[str, tuple[float, float, float, float]] = {}


def boundary_region(target: np.ndarray) -> tuple[float, float, float, float]:
    """Choose a crop around the densest ground-truth boundary, independent of predictions.

    :param target: Native-resolution grayscale skin mask.
    :return: Normalized left, top, right, bottom coordinates for a shared detail crop.
    """
    small = np.array(Image.fromarray(target).resize((128, 128), Image.Resampling.NEAREST))
    foreground = (small > 127).astype(np.uint8)
    boundary = cv2.morphologyEx(foreground, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    scores = cv2.boxFilter(boundary.astype(np.float32), -1, (37, 37), normalize=False,
                           borderType=cv2.BORDER_CONSTANT)
    centers = scores[18:110, 18:110]
    if centers.max() == 0:
        return (0.35, 0.35, 0.65, 0.65)
    row, column = np.unravel_index(centers.argmax(), centers.shape)
    left, top = int(column), int(row)
    return left / 128, top / 128, (left + 37) / 128, (top + 37) / 128


def main() -> None:
    """Run all inference modes and write skin comparison panels, metrics, and provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/home/samuel/da/skindataset"))
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "figures/skin/model_comparison")
    parser.add_argument("--images", nargs="+", default=IMAGE_FILENAMES,
                        help="Paired filenames in images/ and masks/, in display order.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if len(set(args.images)) != len(args.images):
        parser.error("--images must contain unique filenames")
    if any(Path(name).name != name or name in (".", "..") for name in args.images):
        parser.error("--images must contain filenames without directory components")
    checkpoint_specs = [
        (*ISNET_CHECKPOINT, False),
        (*OUR_CHECKPOINT, False),
        (*OUR_RECURRENT_CHECKPOINT, True),
    ]
    labels = [label for _, label, _ in checkpoint_specs]
    if len(set(labels)) != len(labels):
        parser.error("Model display names must be unique")
    for checkpoint, _, _ in checkpoint_specs:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    selections: list[dict[str, str]] = []
    regions: list[tuple[float, float, float, float]] = []
    for filename in args.images:
        image_path = args.data_root / "images" / filename
        mask_path = args.data_root / "masks" / filename
        for path in (image_path, mask_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        with Image.open(image_path) as source:
            size = source.size
        with Image.open(mask_path) as source:
            if source.size != size:
                raise ValueError(f"Image/mask dimensions differ for {filename}")
            target = np.array(source.convert("L"))
        region = ZOOM_REGIONS.get(filename)
        if region is None:
            region = boundary_region(target)
        left, top, right, bottom = region
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError(f"Invalid zoom coordinates for {filename}: {region}")
        regions.append(region)
        selections.append({"filename": filename, "image": str(image_path),
                           "ground_truth": str(mask_path)})
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    isnet.IMAGE_SIZE, isnet.USE_AMP, isnet.BINARIZE_PREDICTION = 1024, False, False
    predictions: dict[str, list[np.ndarray]] = {}
    provenance: list[dict[str, str | int | bool]] = []
    for index, (checkpoint, label, use_recurrent) in enumerate(checkpoint_specs):
        loader = isnet.load_checkpoint_model if index == 0 else load_checkpoint_model
        model = loader(checkpoint).to(device).eval()
        masks: list[np.ndarray] = []
        for selection in selections:
            with Image.open(selection["image"]) as source:
                rgb = source.convert("RGB")
                if index == 0:
                    prediction = isnet.inference(model, rgb, device)
                else:
                    prediction = predict_ours(model, rgb, device, use_recurrent=use_recurrent)
            masks.append(prediction)
            print(f"{label}: fresh inference {selection['filename']}", flush=True)
        predictions[label] = masks
        input_size = 1024 if index == 0 else model.config.image_size
        provenance.append({"name": label, "checkpoint": str(checkpoint),
                           "checkpoint_size": checkpoint.stat().st_size,
                           "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
                           "input_size": input_size, "recurrent": use_recurrent,
                           "output_size": recurrent.OUTPUT_IMAGE_SIZE if use_recurrent
                           else input_size})
        del model
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use('ggplot')
    count = len(selections)
    column_count = 2 + len(labels)
    overview, overview_axes = plt.subplots(
        count * 2, column_count, figsize=(3 * column_count, 4.5 * count), layout="constrained",
        gridspec_kw={"height_ratios": [1.0, 0.65] * count},
    )
    records: list[dict[str, str | float]] = []
    try:
        for index, selection in enumerate(selections):
            with Image.open(selection["image"]) as source:
                rgb = np.array(source.convert("RGB"))
            with Image.open(selection["ground_truth"]) as source:
                target = np.array(source.convert("L"))
            panels = [rgb, target]
            titles = [selection["filename"], "Ground truth"]
            for name in labels:
                prediction = predictions[name][index]
                if prediction.shape != target.shape or prediction.dtype != np.uint8:
                    raise ValueError(f"Invalid prediction for {name}: {selection['filename']}")
                foreground, truth = prediction > 127, target > 127
                union = np.logical_or(foreground, truth).sum()
                iou = float(np.logical_and(foreground, truth).sum() / union) if union else 1.0
                mae = float(np.abs(prediction.astype(np.float32) / 255 - truth).mean())
                records.append({"filename": selection["filename"], "model": name,
                                "iou_at_0_5": iou, "mae": mae})
                panels.append(prediction)
                titles.append(f"{name}\nIoU {iou:.3f}, MAE {mae:.3f}")
            draw_row(overview_axes[2 * index], overview_axes[2 * index + 1],
                     panels, titles, regions[index])
            figure, axes = plt.subplots(
                2, column_count, figsize=(3 * column_count, 6), layout="constrained",
                gridspec_kw={"height_ratios": [1.0, 0.65]},
            )
            try:
                draw_row(axes[0], axes[1], panels, titles, regions[index])
                figure.savefig(output_dir / f"{selection['filename']}_comparison.png", dpi=180)
            finally:
                plt.close(figure)
            print(f"Rendered {selection['filename']}", flush=True)
        overview.savefig(output_dir / "overview.jpg", dpi=140)
    finally:
        plt.close(overview)
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    manifest = {
        "selections": selections, "models": provenance, "device": str(device),
        "precision": "FP32", "predictions_cached": False,
        "zoom_regions": dict(zip(args.images, regions, strict=True)),
        "zoom_coordinates": "Normalized left, top, right, bottom; shared across columns",
        "zoom_method": "Ground-truth boundary density, unless overridden in ZOOM_REGIONS",
        "our_postprocessing": "sigmoid, bilinear native resize, uint8; no min-max",
        "isnet_postprocessing": "evaluate_isnet.inference; per-image min-max scaling",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output_dir / "README.md").write_text(
        "# Skin segmentation comparison\n\n"
        "Columns: image, ground truth, IS-Net-Skin, our model, and its recurrent version. "
        "Ours uses OUR_CHECKPOINT. Ours recurrent uses OUR_RECURRENT_CHECKPOINT, "
        "which defaults to checkpoints/skin_recurrent/best.pt. The recurrent column uses "
        "the resolution and refinement settings from evaluate_recurrent.py.\n\n"
        "Edit IMAGE_FILENAMES or pass --images filename.png ... to change the examples. "
        "Each filename is paired in images/ and masks/. Red boxes mark a common region "
        "enlarged below every column. Regions default to dense ground-truth boundaries, "
        "independent of model predictions; optional normalized overrides in ZOOM_REGIONS "
        "are keyed by filename, so reordering images does not move their overrides. "
        "Manifest coordinates record the regions used. The overview and metrics contain "
        "only the current selection; older per-image panels may remain after changing it.\n\n"
        "All inference modes run fresh in eager FP32 on every invocation. Predictions remain in "
        "memory; no prediction cache is read or written. Our final logits use sigmoid and "
        "native-size bilinear probability resizing before uint8 quantization, without "
        "min-max normalization. IS-Net uses its established per-image min-max normalization. "
        "IoU@0.5 and MAE describe these continuous displayed masks for the selected images.\n\n"
        "```sh\n.venv/bin/python scripts/compare_skin_models.py --device cpu\n"
        ".venv/bin/python scripts/compare_skin_models.py --images 01389.png 00476.png\n```\n",
        encoding="utf-8",
    )
    print(f"Saved comparisons to {output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
