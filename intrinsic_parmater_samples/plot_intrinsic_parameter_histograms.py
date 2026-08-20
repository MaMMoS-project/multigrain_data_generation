"""Plot distributions of intrinsic material parameters from a MaMMoS CSV file."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_INPUT = Path(__file__).with_name("single_grain_cube_50nm_aligned.csv")
DEFAULT_OUTPUT = Path(__file__).with_name("intrinsic_parameter_histograms.png")

plt.rcParams.update({"font.size": 14})


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Create a three-panel histogram of intrinsic Ms, A, and K1 samples."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input MaMMoS CSV file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output PNG file.")
    parser.add_argument("--bins", type=int, default=50, help="Number of histogram bins per parameter.")
    return parser.parse_args()


def load_intrinsic_parameters(csv_path: Path) -> dict[str, np.ndarray]:
    """Load the intrinsic Ms, A, and K1 columns from a MaMMoS CSV file.

    Args:
        csv_path: Path to the MaMMoS CSV file.

    Returns:
        Mapping from parameter names to one-dimensional finite-value arrays.

    Raises:
        FileNotFoundError: If the input CSV does not exist.
        ValueError: If required columns or finite intrinsic values are missing.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    values: dict[str, list[float]] = {"Ms": [], "A": [], "K1": []}
    with csv_path.open(encoding="utf-8", newline="") as stream:
        data_lines = (line for line in stream if not line.startswith("#"))
        reader = csv.DictReader(data_lines)
        required_columns = set(values)
        available_columns = set(reader.fieldnames or [])
        missing_columns = required_columns - available_columns
        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

        for row_number, row in enumerate(reader, start=2):
            for parameter in values:
                raw_value = row.get(parameter, "")
                try:
                    value = float(raw_value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid {parameter} value at data row {row_number}: {raw_value!r}"
                    ) from exc
                if not np.isfinite(value):
                    raise ValueError(f"Non-finite {parameter} value at data row {row_number}: {value}")
                values[parameter].append(value)

    samples = {parameter: np.asarray(parameter_values, dtype=np.float64) for parameter, parameter_values in values.items()}
    sample_counts = {parameter: array.size for parameter, array in samples.items()}
    if not sample_counts or len(set(sample_counts.values())) != 1:
        raise ValueError(f"Intrinsic parameter columns have inconsistent lengths: {sample_counts}")
    if next(iter(sample_counts.values()), 0) == 0:
        raise ValueError("Input CSV contains no intrinsic parameter samples.")
    return samples


def plot_histograms(
    samples: dict[str, np.ndarray],
    output_path: Path,
    source_name: str,
    bins: int,
) -> None:
    """Create and save a three-panel intrinsic-parameter histogram.

    Args:
        samples: Mapping containing the Ms, A, and K1 arrays in SI units.
        output_path: Destination path for the PNG image.
        source_name: Name of the source CSV shown in the figure metadata.
        bins: Number of histogram bins per panel.

    Raises:
        ValueError: If the number of bins is smaller than one.
    """
    if bins < 1:
        raise ValueError("The number of histogram bins must be at least one.")

    sample_count = samples["Ms"].size
    panel_specs = (
        ("Ms", 1e-6, r"$M_s$ (MA/m)", "#2C6E9F", "//"),
        ("A", 1e12, r"$A$ (pJ/m)", "#D97928", "\\\\"),
        ("K1", 1e-6, r"$K_1$ (MJ/m$^3$)", "#3A8B62", ".."),
    )

    figure, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    figure.subplots_adjust(left=0.065, right=0.985, bottom=0.21, top=0.76, wspace=0.28)
    figure.suptitle("Intrinsic material parameter samples", fontsize=20, fontweight="semibold", y=0.96)
    figure.text(
        0.5,
        0.875,
        f"BSW single-grain dataset | N = {sample_count:,} complete intrinsic triples | {bins} bins",
        ha="center",
        va="center",
    )

    for panel_index, (parameter, scale, x_label, color, hatch) in enumerate(panel_specs):
        axis = axes[panel_index]
        display_values = samples[parameter] * scale
        minimum = float(np.min(display_values))
        maximum = float(np.max(display_values))
        median = float(np.median(display_values))

        axis.hist(
            display_values,
            bins=bins,
            color=color,
            alpha=0.78,
            edgecolor="#202020",
            linewidth=0.55,
            hatch=hatch,
        )
        axis.axvline(median, color="#202020", linestyle="--", linewidth=2.0)
        axis.text(
            0.03,
            0.96,
            f"({chr(97 + panel_index)})  Range: {minimum:.3g}–{maximum:.3g}\nMedian: {median:.3g}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontweight="medium",
        )
        axis.set_xlabel(x_label)
        axis.set_ylabel("Sample count")
        axis.grid(axis="y", color="#B0B0B0", linestyle=":", linewidth=0.8, alpha=0.7)
        axis.set_axisbelow(True)

    figure.text(
        0.5,
        0.055,
        f"Source: {source_name} | Intrinsic columns only; no filtering by extrinsic simulation outcome",
        ha="center",
        va="center",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def print_summary(samples: dict[str, np.ndarray]) -> None:
    """Print sample counts and SI-unit ranges.

    Args:
        samples: Mapping containing the Ms, A, and K1 arrays in SI units.
    """
    print(f"Complete intrinsic samples: {samples['Ms'].size}")
    print(f"Ms [A/m]: {samples['Ms'].min():.10g} .. {samples['Ms'].max():.10g}")
    print(f"A [J/m]: {samples['A'].min():.10g} .. {samples['A'].max():.10g}")
    print(f"K1 [J/m^3]: {samples['K1'].min():.10g} .. {samples['K1'].max():.10g}")


def main() -> None:
    """Load intrinsic samples, print their summary, and save the histogram figure."""
    args = parse_args()
    samples = load_intrinsic_parameters(args.input)
    print_summary(samples)
    plot_histograms(samples, args.output, args.input.name, args.bins)
    print(f"Wrote histogram PNG: {args.output}")


if __name__ == "__main__":
    main()
