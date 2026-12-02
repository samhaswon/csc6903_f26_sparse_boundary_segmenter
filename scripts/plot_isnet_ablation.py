"""Plot the non-binarized IS-Net augmentation ablation table from RESULTS.md.

Run ``python3 scripts/plot_isnet_ablation.py`` from the repository root.
Default paths resolve relative to the repository. Outputs are PNG and PDF.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FOLDS = ("TE1", "TE2", "TE3", "TE4", "TE1-4", "VD")
AUGMENTATIONS = ("none", "Hue rotation", "Saturation", "Brightness/contrast", "Sepia", "All")
METRICS = (
    ("mIoU", "miou"),
    ("mIoU@0.5", "miou_at_0_5"),
    (r"$S_{m}$", "s_measure"),
    (r"$F^{max}_\beta$", "f_max"),
    (r"$F^\omega_\beta$", "f_weighted"),
    (r"$E_\phi^m$", "e_mean"),
    ("MAE", "mae"),
    ("HCE", "hce"),
)
Results = dict[str, dict[str, tuple[float, ...]]]


def read_results(path: Path) -> Results:
    """Read and validate only the non-binarized ablation table.

    :param path: Markdown file containing the tabularized IS-Net ablation.
    :return: Metric values indexed by augmentation withheld and fold.
    :raises ValueError: If the table is missing, malformed, or incomplete.
    """
    section = "## IS-Net Augmentation Leave-One-Out Ablation (Tabularized)"
    text = path.read_text(encoding="utf-8")
    if section not in text:
        raise ValueError(f"Missing IS-Net ablation section in {path}")
    lines = text.split(section, 1)[1].splitlines()
    in_table = False
    header_found = False
    results: Results = {augmentation: {} for augmentation in AUGMENTATIONS}
    expected_header = ["Ablated augmentation", "Fold", *[label for label, _ in METRICS]]
    for line in lines:
        stripped = line.strip()
        if stripped == "### Binarize = False":
            in_table = True
            continue
        if in_table and stripped.startswith("#"):
            break
        if not in_table or not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if not header_found:
            if cells != expected_header:
                raise ValueError(f"Unexpected non-binarized table header: {cells}")
            header_found = True
            continue
        if all(cell and set(cell) <= set(":- ") for cell in cells):
            continue
        if len(cells) != len(expected_header):
            raise ValueError(f"Unexpected table row: {line}")
        augmentation, fold = cells[:2]
        if augmentation not in results or fold not in FOLDS:
            raise ValueError(f"Unexpected augmentation or fold: {augmentation}, {fold}")
        if fold in results[augmentation]:
            raise ValueError(f"Duplicate row for {augmentation}, {fold}")
        values = tuple(float(cell) for cell in cells[2:])
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite metric for {augmentation}, {fold}")
        results[augmentation][fold] = values
    for augmentation, folds in results.items():
        if set(folds) != set(FOLDS):
            missing = set(FOLDS) - folds.keys()
            raise ValueError(f"Missing non-binarized folds for {augmentation}: {missing}")
    return results


def plot_results(results: Results, output_dir: Path) -> None:
    """Save one absolute and one baseline-relative figure per metric.

    :param results: Validated non-binarized table values.
    :param output_dir: Directory receiving PNG and PDF figures.
    """
    plt.style.use('ggplot')
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = ("#222222", "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")
    markers = ("o", "s", "^", "D", "v", "X")
    for metric_index, (metric_label, filename) in enumerate(METRICS):
        direction = "lower is better" if filename in ("mae", "hce") else "higher is better"
        for delta in (False, True):
            figure, axis = plt.subplots(figsize=(10, 6), layout="constrained")
            try:
                for augmentation, color, marker in zip(AUGMENTATIONS, colors, markers):
                    values = [results[augmentation][fold][metric_index] for fold in FOLDS]
                    if delta:
                        values = [
                            value - results["none"][fold][metric_index]
                            for fold, value in zip(FOLDS, values)
                        ]
                    axis.plot(
                        FOLDS, values, label=augmentation, color=color, marker=marker,
                        linewidth=1.7, markersize=6,
                        linestyle="--" if augmentation == "none" else "-",
                    )
                if delta:
                    axis.axhline(0, color="#555555", linewidth=0.8, zorder=0)
                variant = "delta" if delta else "absolute"
                axis.set_title(f"IS-Net augmentation ablation: {metric_label}")
                axis.set_xlabel("Fold")
                label = f"{metric_label} relative to none" if delta else metric_label
                axis.set_ylabel(f"{label} ({direction})")
                formatter = ScalarFormatter(useOffset=False)
                formatter.set_scientific(False)
                axis.yaxis.set_major_formatter(formatter)
                axis.margins(x=0.04, y=0.12)
                axis.legend(
                    title="Augmentation withheld (none = all enabled)",
                    loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3,
                )
                for extension in ("png", "pdf"):
                    figure.savefig(output_dir / f"{filename}_{variant}.{extension}", dpi=200)
            finally:
                plt.close(figure)


def main() -> None:
    """Parse command-line paths and save the IS-Net ablation plots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=PROJECT_ROOT / "RESULTS.md",
        help="Source Markdown file (default: repository RESULTS.md).",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "figures" / "isnet_leave_one_out",
        help="Figure destination (default: figures/isnet_leave_one_out/).",
    )
    args = parser.parse_args()
    plot_results(read_results(args.results), args.output_dir)
    print(f"Saved {2 * len(METRICS)} plots in PNG and PDF to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
