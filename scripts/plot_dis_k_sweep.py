"""Plot the DIS5K TE1-4 segmentation metric sweeps with published reference marks."""

from itertools import takewhile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "figures" / "DIS5K" / "k_sweep"
METHOD_SECTIONS = {
    "Baseline": "DIS5K Unaugmented",
    "Augmented": "DIS5K Augmented",
    "Trained Recurrent": "DIS5K Augmented, Trained Recurrent",
}
METRICS = {
    "miou": ("mIoU", "mIoU", "higher"),
    "miou_at_0_5": ("mIoU@0.5", "mIoU@0.5", "higher"),
    "s_measure": ("S-measure", r"$S_m$", "higher"),
    "f_adaptive": ("F adaptive", r"$F^{\mathrm{adaptive}}$", "higher"),
    "f_mean": ("F mean", r"$F^{\mathrm{mean}}$", "higher"),
    "f_max": ("F max", r"$F^{\max}$", "higher"),
    "f_weighted": ("Weighted F", r"$F^\omega$", "higher"),
    "e_adaptive": ("E adaptive", r"$E^{\mathrm{adaptive}}$", "higher"),
    "e_mean": ("E mean", r"$E^m$", "higher"),
    "e_max": ("E max", r"$E^{\max}$", "higher"),
    "mae": ("MAE", "MAE", "lower"),
    "hce": ("HCE", r"$\mathrm{HCE}_{\gamma}$", "lower"),
}
HIGH_MARK_LABELS = (r"BiRefNet$_{\mathrm{SwinT}}$", r"BiRefNet$_{\mathrm{SwinL}}$")
REFERENCE_COLORS = ("#555555", "#745199", "#825321")
# The four extra F/E variants come from the authors' DIS-TEs evaluation logs.
# SwinT: https://drive.google.com/file/d/1P4to_PEuibK6oSnWvgbu5omiYymjv6bl/view
# SwinL: https://drive.google.com/file/d/1mi8HdocTlj1ZyJPJcZ9M0_hsx3djuQzU/view
HIGH_MARKS = {
    "f_adaptive": (0.842, 0.866),
    "f_mean": (0.853, 0.881),
    "e_adaptive": (0.916, 0.929),
    "e_max": (0.925, 0.943),
    "s_measure": (0.877, 0.901),
    "f_max": (0.866, 0.896),
    "f_weighted": (0.822, 0.858),
    "e_mean": (0.916, 0.934),
    "mae": (0.045, 0.035),
    "hce": (980, 916),
}

# Best non-BiRefNet scores in the DIS-TE (1-4) columns of the BiRefNet paper.
# https://arxiv.org/html/2401.03407
BASELINE_MARKS = {
    "s_measure": ("FP-DIS", 0.847),
    "f_max": ("UDUN / FP-DIS", 0.831),
    "f_weighted": ("UDUN", 0.772),
    "e_mean": ("FP-DIS", 0.895),
    "mae": ("FP-DIS", 0.047),
    "hce": ("UDUN", 977),
}


def read_sweep(results: str, section_name: str) -> tuple[list[int], dict[str, list[float]]]:
    """Read a method's combined test split sweep from the results report.

    :param results: Markdown results report.
    :param section_name: Heading for the method's section.
    :return: Tile budgets and metric values keyed by table column.
    """
    _, heading, section = results.partition(f"\n## {section_name}\n")
    section = section.split("\n## ", 1)[0]
    _, sweep_heading, table = section.partition("\nDIS-TE1-4 K Sweep")
    if not heading or not sweep_heading:
        raise ValueError(f"Missing DIS-TE1-4 K Sweep in {section_name}")

    table_lines = takewhile(str.strip, table.split("\n\n", 1)[1].splitlines())
    header, _, *rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")] for line in table_lines
    ]
    columns = dict(zip(header, zip(*rows, strict=True), strict=True))
    budgets = [int(value) for value in columns["K"]]
    metrics = {
        column: [float(value) for value in columns[column]]
        for column, _, _ in METRICS.values()
    }
    return budgets, metrics


def main() -> None:
    """Save one PNG figure per segmentation metric."""
    results = (PROJECT_ROOT / "RESULTS.md").read_text(encoding="utf-8")
    sweeps = {method: read_sweep(results, section) for method, section in METHOD_SECTIONS.items()}
    plt.style.use('ggplot')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for metric, (column, label, direction) in METRICS.items():
        figure, axes = plt.subplots(figsize=(9, 5.5), layout="constrained")
        markers = ("o", "s", "^")
        for (method, (budgets, values)), marker in zip(sweeps.items(), markers, strict=True):
            axes.plot(budgets, values[column], marker=marker, markersize=4, label=method)

        references = []
        if metric in BASELINE_MARKS:
            method, value = BASELINE_MARKS[metric]
            references.append((f"{method} baseline", REFERENCE_COLORS[0], value))
        if metric in HIGH_MARKS:
            references.extend(
                zip(HIGH_MARK_LABELS, REFERENCE_COLORS[1:], HIGH_MARKS[metric], strict=True)
            )

        value_format = ".0f" if metric == "hce" else ".3f"
        for method, color, value in references:
            axes.axhline(
                value, color=color, linestyle="--", linewidth=1.1,
                label=f"{method} ({value:{value_format}})", zorder=1.8,
            )

        axes.set(
            title=f"DIS5K TE1-4, {label} K-Sweep",
            xlabel="Tile budget K",
            ylabel=f"{label} ({direction} is better)",
            xticks=(0, 96, 192, 384, 640, 832, 1024),
        )
        axes.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=3,
            columnspacing=1.5, facecolor="white",
        )
        figure.savefig(OUTPUT_DIR / f"{metric}.png", dpi=200)
        plt.close(figure)


if __name__ == "__main__":
    main()
