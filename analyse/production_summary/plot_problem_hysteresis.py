"""Plot the four field-protocol failure cases from the 1,000-point H2 run."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({"font.size": 14})

DEMAG_FACTOR = 1.0 / 3.0
PROBLEM_SAMPLE_IDS = ("bsw_000093", "bsw_000395", "bsw_000677", "bsw_000851")


@dataclass(frozen=True)
class ProblemCurve:
    """Averaged and structure-specific curves for one material point."""

    sample_id: str
    field_T: np.ndarray
    polarization_stack_T: np.ndarray
    mean_polarization_T: np.ndarray
    mean_internal_field_T: np.ndarray
    mean_flux_density_T: np.ndarray
    external_remanence_T: float


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Plot the four production points without an internal-field crossing."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=project_root / "outputs" / "bsw_full12012_h2_tom",
        help="Directory containing the bsw_*/structure_* result trees.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory for the two PNG files.",
    )
    return parser.parse_args()


def load_mh(path: Path) -> np.ndarray:
    """Load external field and parallel polarization from one ``isotrop.mh`` file.

    Args:
        path: Path to a Tommos hysteresis history.

    Returns:
        Two-column array containing external field and parallel polarization in tesla.

    Raises:
        ValueError: If the loaded curve is malformed or non-finite.
    """
    curve = np.loadtxt(path, comments="#", usecols=(0, 1), dtype=np.float64)
    curve = np.atleast_2d(curve)
    if curve.ndim != 2 or curve.shape[1] != 2 or curve.shape[0] < 2:
        raise ValueError(f"Malformed hysteresis curve: {path}")
    if not np.all(np.isfinite(curve)):
        raise ValueError(f"Non-finite hysteresis curve: {path}")
    return curve


def common_grid_stack(curves: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate descending curves onto the overlapping grid of the first curve.

    Args:
        curves: Structure-specific two-column hysteresis arrays.

    Returns:
        Common external-field grid and stacked polarization values.

    Raises:
        ValueError: If curves are missing or have insufficient overlap.
    """
    if not curves:
        raise ValueError("At least one curve is required.")
    common_minimum = max(float(np.min(curve[:, 0])) for curve in curves)
    common_maximum = min(float(np.max(curve[:, 0])) for curve in curves)
    reference = curves[0][:, 0]
    field_T = reference[
        (reference >= common_minimum) & (reference <= common_maximum)
    ]
    if field_T.size < 2:
        raise ValueError("The curves do not share a sufficient external-field grid.")

    interpolated = []
    for curve in curves:
        ascending_order = np.argsort(curve[:, 0])
        polarization_T = np.interp(
            field_T[::-1],
            curve[ascending_order, 0],
            curve[ascending_order, 1],
        )[::-1]
        interpolated.append(polarization_T)
    return field_T, np.stack(interpolated, axis=0)


def interpolate_at_zero(coordinate: np.ndarray, values: np.ndarray) -> float:
    """Interpolate a value where a monotone coordinate crosses zero.

    Args:
        coordinate: Coordinate values in curve order.
        values: Values corresponding to the coordinate.

    Returns:
        Interpolated value at zero coordinate.

    Raises:
        ValueError: If zero is outside the coordinate range.
    """
    if float(np.min(coordinate)) > 0.0 or float(np.max(coordinate)) < 0.0:
        raise ValueError("Coordinate does not bracket zero.")
    ascending_order = np.argsort(coordinate)
    return float(np.interp(0.0, coordinate[ascending_order], values[ascending_order]))


def load_problem_curve(input_root: Path, sample_id: str) -> ProblemCurve:
    """Load and average the ten structure curves for a failure case.

    Args:
        input_root: Root directory of the production outputs.
        sample_id: Material-point identifier.

    Returns:
        Structure-specific and averaged curve data.

    Raises:
        ValueError: If the expected ten curves are not present.
    """
    paths = sorted(
        (input_root / sample_id).glob("structure_*/hyst_isotrop/isotrop.mh")
    )
    if len(paths) != 10:
        raise ValueError(f"Expected 10 curves for {sample_id}, found {len(paths)}.")
    curves = [load_mh(path) for path in paths]
    field_T, polarization_stack_T = common_grid_stack(curves)
    mean_polarization_T = np.mean(polarization_stack_T, axis=0)
    mean_internal_field_T = field_T - DEMAG_FACTOR * mean_polarization_T
    mean_flux_density_T = mean_internal_field_T + mean_polarization_T
    external_remanence_T = interpolate_at_zero(field_T, mean_polarization_T)
    return ProblemCurve(
        sample_id=sample_id,
        field_T=field_T,
        polarization_stack_T=polarization_stack_T,
        mean_polarization_T=mean_polarization_T,
        mean_internal_field_T=mean_internal_field_T,
        mean_flux_density_T=mean_flux_density_T,
        external_remanence_T=external_remanence_T,
    )


def structure_style(index: int) -> tuple[str, str]:
    """Return a reproducible colour and line style for a structure curve.

    Args:
        index: Zero-based structure index.

    Returns:
        Matplotlib colour and line-style strings.
    """
    colours = plt.get_cmap("tab10").colors
    line_styles = ("-", "--", "-.", ":")
    return colours[index % len(colours)], line_styles[index % len(line_styles)]


def plot_external_curves(records: list[ProblemCurve], output_path: Path) -> None:
    """Plot structure-specific and averaged descending external-field curves.

    Args:
        records: Four problem-curve records.
        output_path: Destination PNG file.
    """
    figure, axes = plt.subplots(2, 2, figsize=(14.0, 10.5), constrained_layout=True)
    panel_labels = ("(a)", "(b)", "(c)", "(d)")
    for panel_index, (axis, record) in enumerate(zip(axes.flat, records, strict=True)):
        for structure_index, polarization_T in enumerate(record.polarization_stack_T):
            colour, line_style = structure_style(structure_index)
            axis.plot(
                record.field_T * 1.0e3,
                polarization_T,
                color=colour,
                linestyle=line_style,
                linewidth=1.25,
                alpha=0.78,
                label="Structure-specific curves" if structure_index == 0 else None,
            )
        axis.plot(
            record.field_T * 1.0e3,
            record.mean_polarization_T,
            color="black",
            linestyle="-",
            linewidth=3.0,
            label="Ensemble mean",
            zorder=5,
        )
        axis.axvline(
            0.0,
            color="#636363",
            linestyle=":",
            linewidth=2.2,
            label=r"$\mu_0H_{\mathrm{ext}}=0$",
        )
        axis.scatter(
            [0.0],
            [record.external_remanence_T],
            color="#cb181d",
            edgecolor="black",
            marker="s",
            s=65,
            linewidth=0.8,
            label="External remanence",
            zorder=6,
        )
        internal_min_mT = float(np.min(record.mean_internal_field_T) * 1.0e3)
        internal_max_mT = float(np.max(record.mean_internal_field_T) * 1.0e3)
        annotation = (
            f"{panel_labels[panel_index]} {record.sample_id}\n"
            rf"$J_{{r,\mathrm{{ext}}}}$ = {record.external_remanence_T:.3f} T"
            "\n"
            rf"$\mu_0H_{{\mathrm{{int}}}}$ = "
            f"[{internal_min_mT:.2f}, {internal_max_mT:.2f}] mT"
        )
        axis.text(
            0.03,
            0.96,
            annotation,
            transform=axis.transAxes,
            ha="left",
            va="top",
            bbox={"facecolor": "white", "edgecolor": "#777777", "alpha": 0.9},
        )
        axis.set_xlabel(r"$\mu_0H_{\mathrm{ext}}$ (mT)")
        axis.set_ylabel(r"$J_{\parallel}$ (T)")
        axis.grid(color="#d9d9d9", linewidth=0.8, alpha=0.75)
        axis.set_axisbelow(True)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=4,
        frameon=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_internal_bh_curves(records: list[ProblemCurve], output_path: Path) -> None:
    """Plot internal ``B(H)`` coverage for the four failure cases.

    Args:
        records: Four problem-curve records.
        output_path: Destination PNG file.
    """
    figure, axes = plt.subplots(2, 2, figsize=(14.0, 10.5), constrained_layout=True)
    panel_labels = ("(a)", "(b)", "(c)", "(d)")
    for panel_index, (axis, record) in enumerate(zip(axes.flat, records, strict=True)):
        all_internal_T = []
        for structure_index, polarization_T in enumerate(record.polarization_stack_T):
            internal_field_T = record.field_T - DEMAG_FACTOR * polarization_T
            flux_density_T = internal_field_T + polarization_T
            all_internal_T.append(internal_field_T)
            colour, line_style = structure_style(structure_index)
            axis.plot(
                internal_field_T * 1.0e3,
                flux_density_T,
                color=colour,
                linestyle=line_style,
                linewidth=1.25,
                alpha=0.78,
                label="Structure-specific curves" if structure_index == 0 else None,
            )
        axis.plot(
            record.mean_internal_field_T * 1.0e3,
            record.mean_flux_density_T,
            color="black",
            linestyle="-",
            linewidth=3.0,
            label="Ensemble mean",
            zorder=5,
        )
        all_internal_values_T = np.concatenate(all_internal_T)
        minimum_mT = min(-5.0, float(np.min(all_internal_values_T) * 1.0e3) - 2.0)
        maximum_mT = float(np.max(all_internal_values_T) * 1.0e3) + 2.0
        axis.axvspan(
            minimum_mT,
            0.0,
            color="#fee0d2",
            alpha=0.75,
            label=r"Required $\mu_0H_{\mathrm{int}}\leq0$ domain",
        )
        axis.axvline(0.0, color="#cb181d", linestyle="--", linewidth=2.2)
        axis.axhline(0.0, color="#636363", linestyle=":", linewidth=1.8)
        annotation = (
            f"{panel_labels[panel_index]} {record.sample_id}\n"
            rf"mean $\mu_0H_{{\mathrm{{int}},\min}}$ = "
            f"{np.min(record.mean_internal_field_T) * 1.0e3:.2f} mT\n"
            r"$M_{r,\mathrm{int}}$ and $BH_{\max}$ unavailable"
        )
        axis.text(
            0.03,
            0.96,
            annotation,
            transform=axis.transAxes,
            ha="left",
            va="top",
            bbox={"facecolor": "white", "edgecolor": "#777777", "alpha": 0.9},
        )
        axis.set_xlim(minimum_mT, maximum_mT)
        axis.set_xlabel(r"$\mu_0H_{\mathrm{int}}$ (mT)")
        axis.set_ylabel(r"$B$ (T)")
        axis.grid(color="#d9d9d9", linewidth=0.8, alpha=0.75)
        axis.set_axisbelow(True)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=3,
        frameon=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Load the four failure cases and create two diagnostic figures."""
    args = parse_args()
    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()
    records = [
        load_problem_curve(input_root, sample_id)
        for sample_id in PROBLEM_SAMPLE_IDS
    ]
    external_output = output_dir / "field_protocol_failure_hysteresis.png"
    internal_output = output_dir / "field_protocol_failure_internal_bh.png"
    plot_external_curves(records, external_output)
    plot_internal_bh_curves(records, internal_output)
    print(f"Wrote {external_output}")
    print(f"Wrote {internal_output}")


if __name__ == "__main__":
    main()
