"""Plot losses and validation quality for the newest logged training run.

Run ``.venv/bin/python scripts/plot_training.py`` from any directory.
Use ``--run-dir`` for a particular run or ``--output-dir`` to choose the figures directory.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
Metrics = dict[str, list[float]]


def select_run(log_dir: Path, run_dir: Path | None) -> Path:
    """Select a run explicitly or by its logger-generated UTC timestamp name.

    :param log_dir: Parent directory containing timestamped run folders.
    :param run_dir: Optional explicit run directory.
    :return: Selected run directory.
    """
    if run_dir is not None:
        if not (run_dir / "metrics.csv").is_file():
            raise FileNotFoundError(f"No metrics.csv in {run_dir}")
        return run_dir
    candidates = sorted(log_dir.glob("*/metrics.csv"), key=lambda path: path.parent.name)
    if not candidates:
        raise FileNotFoundError(f"No training runs with metrics.csv in {log_dir}")
    return candidates[-1].parent


def read_metrics(path: Path) -> Metrics:
    """Read epoch metrics, preserving missing/nonfinite values as plot gaps.

    :param path: Training metrics CSV.
    :return: Columns of numeric values sorted by logged epoch.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if not fields or "epoch" not in fields:
            raise ValueError(f"Missing epoch column in {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No completed epochs in {path}")
    metrics: Metrics = {field: [] for field in fields}
    for row_number, row in enumerate(rows, start=2):
        if None in row:
            raise ValueError(f"Extra CSV fields at {path}:{row_number}")
        for field in fields:
            raw = row[field]
            try:
                value = float(raw) if raw and raw.strip() else math.nan
            except ValueError as error:
                raise ValueError(f"Invalid {field} at {path}:{row_number}: {raw!r}") from error
            metrics[field].append(value if math.isfinite(value) else math.nan)
    if any(not math.isfinite(epoch) for epoch in metrics["epoch"]):
        raise ValueError(f"Missing or nonfinite epoch in {path}")
    order = sorted(range(len(rows)), key=metrics["epoch"].__getitem__)
    return {field: [values[index] for index in order] for field, values in metrics.items()}


def plot_panel(axis: Axes, metrics: Metrics, title: str, ylabel: str,
               series: tuple[tuple[str, str], ...]) -> None:
    """Plot available series without inventing missing metrics.

    :param axis: Destination subplot.
    :param metrics: Numeric CSV columns.
    :param title: Subplot title.
    :param ylabel: Vertical axis label.
    :param series: CSV column names and readable labels.
    """
    epochs = [epoch + 1 for epoch in metrics["epoch"]]
    for key, label in series:
        values = metrics.get(key)
        if values is not None and any(math.isfinite(value) for value in values):
            axis.plot(epochs, values, label=label, linewidth=1.6,
                      marker="o" if len(epochs) == 1 else None)
    axis.set(title=title, xlabel="Epoch (1-based)", ylabel=ylabel)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    if axis.lines:
        axis.legend(fontsize=8)
    else:
        axis.text(0.5, 0.5, "No matching metrics logged", ha="center", va="center",
                  transform=axis.transAxes)


def plot_training(run_dir: Path, output_dir: Path) -> None:
    """Save each loss and segmentation-quality plot as a separate figure.

    :param run_dir: Directory containing metrics.csv.
    :param output_dir: Destination directory for the six PNG figures.
    """
    metrics = read_metrics(run_dir / "metrics.csv")
    plt.style.use("ggplot")
    panels = (
        ("Overall losses", "Loss", (
            ("train_total", "Training total"), ("eval_loss", "Validation loss"))),
        ("Final prediction loss terms", "Loss", (
            ("train_final_bce", "BCE"), ("train_final_iou", "IoU loss"),
            ("train_final_ssim", "SSIM loss"), ("train_final_loss", "Final loss"))),
        ("Intermediate prediction losses", "Loss", (
            ("train_side_0", "P32"), ("train_side_1", "P64"),
            ("train_side_2", "P128"), ("train_side_3", "P256"))),
        ("Refinement and router losses", "Loss", (
            ("train_refinement_loss", "Primary refinement"),
            ("train_auxiliary_refinement_loss", "Auxiliary refinement"),
            ("train_auxiliary_refinement_contribution", "Weighted auxiliary contribution"),
            ("train_router", "Router"))),
        ("Validation segmentation quality", "Score", (
            ("eval_iou", "IoU"), ("eval_dice", "Dice"))),
        ("Validation IoU by prediction stage", "IoU", (
            ("eval_iou32", "P32"), ("eval_iou64", "P64"),
            ("eval_iou128", "P128"), ("eval_iou256", "P256"),
            ("eval_ioufinal", "Final"))),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for title, ylabel, series in panels:
        figure, axis = plt.subplots(figsize=(10, 6), layout="constrained")
        try:
            plot_panel(axis, metrics, title, ylabel, series)
            if ylabel in ("Score", "IoU"):
                axis.set_ylim(0, 1)
            # figure.suptitle(f"Training run: {run_dir.name}", fontsize=11)
            if title == "Overall losses":
                figure.supxlabel(
                    "Training and validation losses can use different objectives.", fontsize=9)
            output = output_dir / f"{title.lower().replace(' ', '_')}.png"
            figure.savefig(output, dpi=160)
        finally:
            plt.close(figure)
        print(f"Saved: {output}")
    print(f"Run: {run_dir} ({len(metrics['epoch'])} completed epochs)")


def main() -> None:
    """Parse CLI options and plot the selected training run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=PROJECT_ROOT / "logs",
                        help="Parent of timestamped training runs (default: project logs).")
    parser.add_argument("--run-dir", type=Path, help="Explicit run directory instead of newest.")
    parser.add_argument("--output-dir", "--output", type=Path,
                        help="Figure directory (default: RUN_DIR/training_curves).")
    args = parser.parse_args()
    try:
        run_dir = select_run(args.log_dir, args.run_dir)
        plot_training(run_dir, args.output_dir or run_dir / "training_curves")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
