"""Compare six DIS augmentation checkpoints on ten curated DIS-TE1--4 images.

Run with .venv/bin/python scripts/compare_isnet_leave_one_out.py --device cpu.
The explicit checkpoint allowlist excludes Skin models. Outputs include native-size
continuous masks, per-image panels, an overview, metrics, and selection provenance.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import evaluate_isnet as isnet

CHECKPOINTS: tuple[str, ...] = (
    "IS-Net-DIS", "IS-Net-no-HSV", "IS-Net-no-saturation",
    "IS-Net-brightness-contrast", "IS-Net-no-sepia", "IS-Net-all",
)
SELECTIONS: tuple[tuple[str, str], ...] = (
    ("DIS-TE1/im/4#Architecture#5#GasStation#2274063636_b99c4eba90_o.jpg",
     "Fuel-pump edges, signage, and a thin curved hose against textured paving."),
    ("DIS-TE1/im/4#Architecture#18#WindTurbine#6834903986_2fb096a74e_o.jpg",
     "Slender turbine blades and towers against a pale, low-contrast sky."),
    ("DIS-TE1/im/13#Insect#10#Mosquito#1570856967_cc0403172d_o.jpg",
     "Thin legs and translucent wings against similarly colored vegetation."),
    ("DIS-TE2/im/1#Accessories#3#Eyeglasses#51176712006_834b60edfd_o.jpg",
     "Fine frame, transparent lenses, and low-contrast book background."),
    ("DIS-TE2/im/16#Music Instrument#2#Harp#19134663154_6c474e4402_o.jpg",
     "Dense strings, enclosed spaces, and an overlapping person."),
    ("DIS-TE3/im/17#Non-motor Vehicle#12#Wheel#45907459955_da650c9117_o.jpg",
     "Spokes and rim enclose background regions at multiple scales."),
    ("DIS-TE3/im/3#Aquatic#1#Lobster#15500956453_8888b1bde1_o.jpg",
     "Antennae and legs blend into a textured underwater background."),
    ("DIS-TE4/im/4#Architecture#2#Bridge#31191108073_24890d215a_o.jpg",
     "Fine suspension cables and structural openings above the water."),
    ("DIS-TE4/im/4#Architecture#19#Windmill#5875104012_6f05305918_o.jpg",
     "Radial windmill blades, thin support rods, and narrow gaps against the sky."),
    ("DIS-TE4/im/18#Plant#1#Bonsai#2971292349_ea45bb60d7_o.jpg",
     "Small leaves, branching structure, and many internal background gaps."),
)


LABELS: dict[str, str] = {name: name for name in CHECKPOINTS}
LABELS["IS-Net-DIS"] = "IS-Net-none"
ZOOM_REGIONS: tuple[tuple[float, float, float, float], ...] = (
    (0.44, 0.44, 0.70, 0.80),
    (0.135, 0.745, 0.245, 0.945),
    (0.32, 0.32, 0.64, 0.65),
    (0.29, 0.24, 0.61, 0.60),
    (0.25, 0.38, 0.57, 0.73),
    (0.10, 0.13, 0.43, 0.46),
    (0.30, 0.41, 0.64, 0.75),
    (0.67, 0.18, 0.89, 0.55),
    (0.52, 0.24, 0.83, 0.57),
    (0.15, 0.22, 0.48, 0.55),
)


def draw_row(
    axes: Iterable[Axes],
    zoom_axes: Iterable[Axes],
    panels: list[np.ndarray],
    titles: list[str],
    region: tuple[float, float, float, float],
) -> None:
    """Draw aligned full panels and enlarged crops with matching red outlines.

    :param axes: Axes receiving the full panels.
    :param zoom_axes: Axes receiving crops directly below the full panels.
    :param panels: Source, ground truth, and prediction arrays at native resolution.
    :param titles: Column labels, including prediction metrics.
    :param region: Shared normalized left, top, right, bottom crop coordinates.
    """
    for axis, zoom_axis, panel, title in zip(axes, zoom_axes, panels, titles, strict=True):
        height, width = panel.shape[:2]
        left, top, right, bottom = (
            round(region[0] * width), round(region[1] * height),
            round(region[2] * width), round(region[3] * height),
        )
        crop = panel[top:bottom, left:right]
        if crop.size == 0:
            raise ValueError("Empty zoom region")
        display = Image.fromarray(panel)
        display.thumbnail((800, 800), Image.Resampling.LANCZOS)
        axis.imshow(display, cmap="gray", vmin=0, vmax=255, interpolation="nearest",
                    extent=(-0.5, width - 0.5, height - 0.5, -0.5))
        axis.add_patch(Rectangle((left - 0.5, top - 0.5), right - left, bottom - top,
                                 fill=False, edgecolor="red", linewidth=1.3))
        axis.set_title(title, fontsize=9)
        axis.axis("off")
        zoom_axis.imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        zoom_axis.set_xticks([])
        zoom_axis.set_yticks([])
        zoom_axis.grid(False)
        for spine in zoom_axis.spines.values():
            spine.set_visible(True)
            spine.set_color("red")
            spine.set_linewidth(1.3)


def main() -> None:
    """Run sequential FP32 inference and save reproducible visual comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/home/samuel/ai_data/DIS5K"))
    parser.add_argument("--checkpoint-root", type=Path, default=PROJECT_ROOT / "DIS/saved_models")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "figures/isnet_leave_one_out/predictions")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--render-only", action="store_true",
                        help="Regenerate figures from saved masks and metrics, without inference.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    isnet.IMAGE_SIZE = 1024
    isnet.USE_AMP = False
    isnet.BINARIZE_PREDICTION = False
    selections: list[dict[str, str]] = []
    for index, (relative, reason) in enumerate(SELECTIONS, start=1):
        image_path = args.data_root / relative
        mask_path = image_path.parent.parent / "gt" / f"{image_path.stem}.png"
        for path in (image_path, mask_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        selections.append({"id": f"{index:02d}_{image_path.parts[-3]}_"
                           f"{image_path.name.split('#')[3]}",
                           "image": str(image_path), "ground_truth": str(mask_path),
                           "reason": reason})
    checkpoint_paths = {name: args.checkpoint_root / name / "isnet.pth" for name in CHECKPOINTS}
    for path in checkpoint_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, str | float]] = []
    if args.render_only:
        previous = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        if previous["checkpoints"] != {name: str(path) for name, path in checkpoint_paths.items()}:
            raise ValueError("Saved checkpoint paths differ from requested checkpoints")
        for current, saved in zip(selections, previous["selections"], strict=True):
            if any(current[key] != saved[key] for key in ("id", "image", "ground_truth")):
                raise ValueError("Saved selections differ from requested images")
        with (output_dir / "metrics.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                records.append({**row, "iou_at_0_5": float(row["iou_at_0_5"]),
                                "mae": float(row["mae"])})
        expected = {(selection["id"], name) for selection in selections for name in CHECKPOINTS}
        actual = {(row["id"], row["checkpoint"]) for row in records}
        if actual != expected or len(records) != len(expected):
            raise ValueError("Saved metrics must contain exactly the 60 expected predictions")
    else:
        for name, checkpoint_path in checkpoint_paths.items():
            model = isnet.load_checkpoint_model(checkpoint_path).to(device)
            mask_dir = output_dir / "masks" / name
            mask_dir.mkdir(parents=True, exist_ok=True)
            for selection in selections:
                with Image.open(selection["image"]) as source:
                    prediction = isnet.inference(model, source, device)
                with Image.open(selection["ground_truth"]) as source:
                    target = np.asarray(source.convert("L")) > 127
                if prediction.shape != target.shape or not np.isfinite(prediction).all():
                    raise ValueError(f"Invalid prediction for {selection['image']}")
                foreground = prediction > 127
                union = np.logical_or(foreground, target).sum()
                iou = float(np.logical_and(foreground, target).sum() / union) if union else 1.0
                mae = float(np.abs(prediction.astype(np.float32) / 255 - target).mean())
                Image.fromarray(prediction).save(mask_dir / f"{selection['id']}.png")
                records.append({"id": selection["id"], "checkpoint": name, "iou_at_0_5": iou,
                                "mae": mae})
                print(f"{name}: {selection['id']}, IoU@0.5={iou:.4f}, MAE={mae:.4f}",
                      flush=True)
            del model
        with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    plt.style.use('ggplot')
    overview, overview_axes = plt.subplots(
        20, 8, figsize=(24, 45), layout="constrained",
        gridspec_kw={"height_ratios": [1.0, 0.65] * 10},
    )
    try:
        for index, selection in enumerate(selections):
            panels: list[np.ndarray] = []
            for key in ("image", "ground_truth"):
                with Image.open(selection[key]) as source:
                    panels.append(np.array(source.convert("RGB" if key == "image" else "L")))
            titles = [selection["id"], "Ground truth"]
            for name in CHECKPOINTS:
                with Image.open(output_dir / "masks" / name / f"{selection['id']}.png") as mask:
                    prediction = np.array(mask)
                    if prediction.shape != panels[1].shape or prediction.dtype != np.uint8:
                        raise ValueError(f"Invalid saved mask for {selection['id']}: {name}")
                    panels.append(prediction)
                record = next(row for row in records if row["id"] == selection["id"]
                              and row["checkpoint"] == name)
                titles.append(f"{LABELS[name]}\nIoU {record['iou_at_0_5']:.3f}, "
                              f"MAE {record['mae']:.3f}")
            region = ZOOM_REGIONS[index]
            draw_row(overview_axes[2 * index], overview_axes[2 * index + 1],
                     panels, titles, region)
            figure, axes = plt.subplots(
                4, 4, figsize=(16, 12), layout="constrained",
                gridspec_kw={"height_ratios": [1.0, 0.65, 1.0, 0.65]},
            )
            try:
                draw_row(axes[0], axes[1], panels[:4], titles[:4], region)
                draw_row(axes[2], axes[3], panels[4:], titles[4:], region)
                figure.suptitle(selection["reason"], fontsize=11)
                figure.savefig(output_dir / f"{selection['id']}.png", dpi=180)
            finally:
                plt.close(figure)
        overview.savefig(output_dir / "overview.jpg", dpi=140)
    finally:
        plt.close(overview)
    manifest = {"selections": selections,
                "checkpoints": {name: str(path) for name, path in checkpoint_paths.items()},
                "labels": LABELS,
                "label_meaning": "Suffix names the withheld augmentation; none first, all last",
                "zoom_regions": {selection["id"]: region for selection, region
                                 in zip(selections, ZOOM_REGIONS, strict=True)},
                "zoom_coordinates": "Normalized left, top, right, bottom; shared across columns",
                "device": previous["device"] if args.render_only else str(device),
                "input_size": 1024, "precision": "FP32",
                "normalization": "evaluate_isnet.inference: RGB / 255 - 0.5; min-max output",
                "metrics": "IoU at 0.5 and MAE on saved uint8 masks; GT threshold 127",
                "selection_method": "Visual selection for structural variety, before inference"}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output_dir / "README.md").write_text(
        "# IS-Net leave-one-out prediction comparison\n\n"
        "Ten hand-picked DIS-TE1–4 examples, including the four supplied architecture images. "
        "Selection reasons and exact paths are in manifest.json. These are qualitative examples, "
        "not a representative benchmark or evidence of an overall ranking.\n\n"
        "Each numbered PNG contains image, ground truth, and six continuous predictions. "
        "overview.jpg combines all ten. Native-resolution uint8 predictions are in masks/. "
        "metrics.csv records per-image IoU@0.5 and MAE from those saved masks. "
        "IS-Net-none is the display label for IS-Net-DIS, with no augmentation ablated. "
        "It appears first; IS-Net-all (all augmentations ablated) appears last. "
        "Checkpoint folder names and metric keys remain unchanged. "
        "Red rectangles mark the same region in every column, enlarged directly below. "
        "Normalized crop coordinates are recorded in manifest.json. "
        "Only the explicit six-model allowlist is loaded; both Skin checkpoints are excluded.\n\n"
        "Inference reuses evaluate_isnet.py at 1024×1024 in FP32 without compilation or AMP. "
        "Masks use per-image min-max normalization, matching existing evaluation. "
        "Displayed masks are continuous, with identical 0–255 display ranges.\n\n"
        "Reproduce from the repository root:\n\n"
        "```sh\n.venv/bin/python scripts/compare_isnet_leave_one_out.py --device cpu\n```\n\n"
        "Regenerate figures without inference:\n\n"
        "```sh\n.venv/bin/python scripts/compare_isnet_leave_one_out.py --render-only\n```\n",
        encoding="utf-8",
    )
    print(f"Saved comparisons to {output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
