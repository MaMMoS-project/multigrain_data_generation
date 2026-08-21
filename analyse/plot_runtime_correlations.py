"""Plot runtime correlations for completed BSW multigrain material points."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({"font.size": 14})

MU0 = 4.0e-7 * np.pi


@dataclass(frozen=True)
class RuntimeRecord:
    """Material parameters and aggregate runtime for one material point."""

    sample_id: str
    Ms_A_per_m: float
    A_J_per_m: float
    K1_J_per_m3: float
    exchange_length_nm: float
    anisotropy_length_nm: float
    anisotropy_field_T: float
    effective_anisotropy_J_per_m3: float
    absolute_effective_anisotropy_J_per_m3: float
    runtime_minutes: float


@dataclass(frozen=True)
class PanelDefinition:
    """Metadata required to draw one parameter panel."""

    key: str
    label: str
    panel_label: str
    regression_mode: str


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Create six runtime-versus-material-parameter scatter panels."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=project_root / "outputs" / "bsw_tom50",
        help="Directory containing bsw_*/run_metadata.json files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "runtime_parameter_scatter.png",
        help="Destination PNG file.",
    )
    return parser.parse_args()


def load_records(input_root: Path) -> list[RuntimeRecord]:
    """Load completed ten-structure material points.

    Args:
        input_root: Directory containing one subdirectory per material point.

    Returns:
        Completed material-point records ordered by sample identifier.

    Raises:
        FileNotFoundError: If the input directory does not exist.
        ValueError: If no valid completed ten-structure records are found.
    """
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_root}")

    records: list[RuntimeRecord] = []
    for metadata_path in sorted(input_root.glob("bsw_*/run_metadata.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("status") != "completed":
            continue

        structures = metadata.get("structures", {})
        completed_structures = [
            structure
            for structure in structures.values()
            if structure.get("status") == "completed"
        ]
        if metadata.get("structure_count") != 10 or len(completed_structures) != 10:
            continue

        runtime_minutes = sum(
            float(structure["elapsed_seconds"]) for structure in completed_structures
        ) / 60.0
        sample = metadata["sample"]
        field_sweep = metadata["field_sweep"]
        effective_anisotropy = float(sample["K1_J_per_m3"]) - (
            MU0 * float(sample["Ms_A_per_m"]) ** 2 / 6.0
        )
        records.append(
            RuntimeRecord(
                sample_id=str(sample["sample_id"]),
                Ms_A_per_m=float(sample["Ms_A_per_m"]),
                A_J_per_m=float(sample["A_J_per_m"]),
                K1_J_per_m3=float(sample["K1_J_per_m3"]),
                exchange_length_nm=float(sample["exchange_length_nm"]),
                anisotropy_length_nm=float(sample["anisotropy_length_nm"]),
                anisotropy_field_T=float(field_sweep["anisotropy_field_T"]),
                effective_anisotropy_J_per_m3=effective_anisotropy,
                absolute_effective_anisotropy_J_per_m3=abs(effective_anisotropy),
                runtime_minutes=runtime_minutes,
            )
        )

    if not records:
        raise ValueError(f"No completed ten-structure records found below {input_root}")
    return records


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Assign one-based average ranks, including tied observations.

    Args:
        values: One-dimensional numeric observations.

    Returns:
        One-dimensional array containing average ranks.
    """
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        average_rank = 0.5 * (start + stop - 1) + 1.0
        ranks[order[start:stop]] = average_rank
        start = stop
    return ranks


def pearson_correlation(x_values: np.ndarray, y_values: np.ndarray) -> float:
    """Calculate the Pearson correlation coefficient.

    Args:
        x_values: First one-dimensional numeric series.
        y_values: Second one-dimensional numeric series.

    Returns:
        Pearson correlation coefficient.

    Raises:
        ValueError: If either input series is constant.
    """
    if np.ptp(x_values) == 0.0 or np.ptp(y_values) == 0.0:
        raise ValueError("Correlation is undefined for a constant series.")
    return float(np.corrcoef(x_values, y_values)[0, 1])


def log_linear_regression(
    x_values: np.ndarray, y_values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit runtime as a linear function of the base-ten logarithm of x.

    Args:
        x_values: Positive parameter values.
        y_values: Runtime observations in minutes.

    Returns:
        Smooth x values, fitted runtime values, and coefficient of determination.

    Raises:
        ValueError: If any x value is non-positive.
    """
    if np.any(x_values <= 0.0):
        raise ValueError("Log-linear regression requires strictly positive x values.")

    log_x = np.log10(x_values)
    slope, intercept = np.polyfit(log_x, y_values, deg=1)
    fitted_observations = slope * log_x + intercept
    residual_sum = float(np.sum((y_values - fitted_observations) ** 2))
    total_sum = float(np.sum((y_values - np.mean(y_values)) ** 2))
    r_squared = 1.0 - residual_sum / total_sum

    smooth_x = np.geomspace(float(np.min(x_values)), float(np.max(x_values)), 200)
    smooth_y = slope * np.log10(smooth_x) + intercept
    return smooth_x, smooth_y, r_squared


def linear_regression(
    x_values: np.ndarray, y_values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit runtime as a linear function of x.

    Args:
        x_values: Parameter values.
        y_values: Runtime observations in minutes.

    Returns:
        Smooth x values, fitted runtime values, and coefficient of determination.
    """
    slope, intercept = np.polyfit(x_values, y_values, deg=1)
    fitted_observations = slope * x_values + intercept
    residual_sum = float(np.sum((y_values - fitted_observations) ** 2))
    total_sum = float(np.sum((y_values - np.mean(y_values)) ** 2))
    r_squared = 1.0 - residual_sum / total_sum

    smooth_x = np.linspace(float(np.min(x_values)), float(np.max(x_values)), 200)
    smooth_y = slope * smooth_x + intercept
    return smooth_x, smooth_y, r_squared


def record_values(records: list[RuntimeRecord], key: str) -> np.ndarray:
    """Extract one numeric record attribute as a NumPy array.

    Args:
        records: Material-point records.
        key: RuntimeRecord attribute name.

    Returns:
        Numeric values for the requested attribute.
    """
    return np.asarray([float(getattr(record, key)) for record in records], dtype=float)


def create_plot(records: list[RuntimeRecord], output_path: Path) -> None:
    """Create and save the six-panel runtime correlation figure.

    Args:
        records: Completed material-point records.
        output_path: Destination PNG file.
    """
    panels = (
        PanelDefinition("Ms_A_per_m", r"$M_s$ (A m$^{-1}$)", "(a)", "log"),
        PanelDefinition("A_J_per_m", r"$A$ (J m$^{-1}$)", "(b)", "log"),
        PanelDefinition("K1_J_per_m3", r"$K_1$ (J m$^{-3}$)", "(c)", "log"),
        PanelDefinition("exchange_length_nm", r"$\ell_A$ (nm)", "(d)", "log"),
        PanelDefinition("anisotropy_length_nm", r"$\ell_K$ (nm)", "(e)", "log"),
        PanelDefinition("anisotropy_field_T", r"$\mu_0 H_K$ (T)", "(f)", "log"),
        PanelDefinition(
            "effective_anisotropy_J_per_m3",
            r"$f$ (J m$^{-3}$)",
            "(g)",
            "linear",
        ),
        PanelDefinition(
            "absolute_effective_anisotropy_J_per_m3",
            r"$|f|$ (J m$^{-3}$)",
            "(h)",
            "log",
        ),
    )
    runtime = record_values(records, "runtime_minutes")
    y_padding = 0.07 * float(np.ptp(runtime))
    y_limits = (float(np.min(runtime) - y_padding), float(np.max(runtime) + y_padding))

    panel_metrics: dict[str, tuple[float, float]] = {}
    for panel in panels:
        x_values = record_values(records, panel.key)
        if panel.regression_mode == "log":
            _, _, r_squared = log_linear_regression(x_values, runtime)
        elif panel.regression_mode == "linear":
            _, _, r_squared = linear_regression(x_values, runtime)
        else:
            raise ValueError(f"Unknown regression mode: {panel.regression_mode}")
        spearman_rho = pearson_correlation(average_ranks(x_values), average_ranks(runtime))
        panel_metrics[panel.key] = (spearman_rho, r_squared)

    strongest_panel_key = max(
        panels,
        key=lambda panel: (
            abs(panel_metrics[panel.key][0]),
            panel_metrics[panel.key][1],
        ),
    ).key

    figure, axes = plt.subplots(2, 4, figsize=(20, 9.5), sharey=True, constrained_layout=False)
    scatter_handle = None
    regression_handle = None

    for axis, panel in zip(axes.flat, panels, strict=True):
        x_values = record_values(records, panel.key)
        if panel.key == strongest_panel_key:
            axis.set_facecolor("#edf7ed")
        if panel.regression_mode == "log":
            smooth_x, smooth_y, r_squared = log_linear_regression(x_values, runtime)
            fit_subscript = "log"
        elif panel.regression_mode == "linear":
            smooth_x, smooth_y, r_squared = linear_regression(x_values, runtime)
            fit_subscript = "lin"
        else:
            raise ValueError(f"Unknown regression mode: {panel.regression_mode}")
        spearman_rho = pearson_correlation(average_ranks(x_values), average_ranks(runtime))

        scatter_handle = axis.scatter(
            x_values,
            runtime,
            s=54,
            marker="o",
            color="#2166ac",
            edgecolor="#0b2d4d",
            linewidth=0.7,
            alpha=0.82,
            zorder=3,
        )
        (regression_handle,) = axis.plot(
            smooth_x,
            smooth_y,
            color="#b2182b",
            linestyle="--",
            linewidth=2.2,
            zorder=2,
        )
        if panel.regression_mode == "log":
            axis.set_xscale("log")
        axis.set_ylim(y_limits)
        axis.set_xlabel(panel.label)
        axis.grid(True, which="major", color="#c8c8c8", linewidth=0.7, alpha=0.7)
        axis.grid(True, which="minor", color="#dddddd", linewidth=0.5, alpha=0.45)
        axis.text(
            0.03,
            0.96,
            panel.panel_label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )
        axis.text(
            0.97,
            0.96,
            rf"$\rho_s={spearman_rho:+.2f}$"
            + "\n"
            + rf"$R^2_{{\mathrm{{{fit_subscript}}}}}={r_squared:.2f}$",
            transform=axis.transAxes,
            ha="right",
            va="top",
            bbox={"facecolor": "white", "edgecolor": "#888888", "alpha": 0.88, "pad": 4.0},
        )

    axes[0, 0].set_ylabel("Runtime for 10 structures (min)")
    axes[1, 0].set_ylabel("Runtime for 10 structures (min)")
    if scatter_handle is None or regression_handle is None:
        raise RuntimeError("No plot handles were generated.")

    figure.legend(
        [scatter_handle, regression_handle],
        ["Completed material point", "Panel-specific least-squares fit"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=False,
    )
    figure.text(
        0.5,
        0.018,
        (
            f"n = {len(records)} completed material points; runtime is the sum of ten recorded structure runs. "
            r"$f=K_1-\mu_0M_s^2/6$. Annotations show Spearman $\rho_s$ and linear or log-linear $R^2$."
        ),
        ha="center",
        va="bottom",
        fontsize=12,
    )
    figure.subplots_adjust(left=0.065, right=0.99, bottom=0.105, top=0.91, wspace=0.2, hspace=0.31)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Load completed records and write the runtime correlation figure."""
    args = parse_args()
    records = load_records(args.input_root.resolve())
    create_plot(records, args.output.resolve())
    print(f"Wrote {args.output.resolve()} using {len(records)} completed material points.")


if __name__ == "__main__":
    main()
