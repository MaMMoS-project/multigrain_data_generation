"""Create BSW-style property maps for the 1,000-point H2 production test."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
import numpy as np


plt.rcParams.update({"font.size": 14})

EXPECTED_SAMPLE_COUNT = 1000


@dataclass(frozen=True)
class ProductionRecord:
    """Intrinsic and optional extrinsic values for one material point."""

    sample_id: str
    Ms_A_per_m: float
    A_J_per_m: float
    K1_J_per_m3: float
    mu0_Hc_external_T: float
    J_remanence_external_T: float
    Hc_internal_A_per_m: float
    Mr_internal_A_per_m: float
    BHmax_J_per_m3: float
    analysis_status: str


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Create production property maps and scalar distributions."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=project_root / "outputs" / "bsw_full12012_h2_tom",
        help="Directory containing bsw_*/summary.csv and run_metadata.json files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory for PNG and CSV outputs.",
    )
    return parser.parse_args()


def finite_float(value: str, field_name: str, sample_id: str) -> float:
    """Parse and validate a finite floating-point CSV value.

    Args:
        value: Text value from a CSV field.
        field_name: Column name used in error messages.
        sample_id: Material-point identifier used in error messages.

    Returns:
        Parsed finite value.

    Raises:
        ValueError: If the value is non-finite.
    """
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite {field_name} for {sample_id}.")
    return parsed


def load_complete_record(summary_path: Path) -> ProductionRecord:
    """Load one fully analysed production summary.

    Args:
        summary_path: Path to a material-point summary CSV.

    Returns:
        Complete production record.

    Raises:
        ValueError: If the summary does not contain exactly one row.
    """
    with summary_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f"Expected one summary row: {summary_path}")
    row = rows[0]
    sample_id = row["sample_id"]
    return ProductionRecord(
        sample_id=sample_id,
        Ms_A_per_m=finite_float(row["Ms_A_per_m"], "Ms_A_per_m", sample_id),
        A_J_per_m=finite_float(row["A_J_per_m"], "A_J_per_m", sample_id),
        K1_J_per_m3=finite_float(row["K1_J_per_m3"], "K1_J_per_m3", sample_id),
        mu0_Hc_external_T=finite_float(
            row["mu0_Hc_external_T"], "mu0_Hc_external_T", sample_id
        ),
        J_remanence_external_T=finite_float(
            row["J_remanence_external_T"], "J_remanence_external_T", sample_id
        ),
        Hc_internal_A_per_m=finite_float(
            row["Hc_internal_A_per_m"], "Hc_internal_A_per_m", sample_id
        ),
        Mr_internal_A_per_m=finite_float(
            row["Mr_internal_A_per_m"], "Mr_internal_A_per_m", sample_id
        ),
        BHmax_J_per_m3=finite_float(
            row["BHmax_J_per_m3"], "BHmax_J_per_m3", sample_id
        ),
        analysis_status="complete",
    )


def load_incomplete_record(metadata_path: Path) -> ProductionRecord:
    """Load intrinsic values for a material point without a final summary.

    Args:
        metadata_path: Path to run metadata.

    Returns:
        Record with intrinsic values and unavailable extrinsic values.
    """
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sample = metadata["sample"]
    return ProductionRecord(
        sample_id=str(sample["sample_id"]),
        Ms_A_per_m=float(sample["Ms_A_per_m"]),
        A_J_per_m=float(sample["A_J_per_m"]),
        K1_J_per_m3=float(sample["K1_J_per_m3"]),
        mu0_Hc_external_T=math.nan,
        J_remanence_external_T=math.nan,
        Hc_internal_A_per_m=math.nan,
        Mr_internal_A_per_m=math.nan,
        BHmax_J_per_m3=math.nan,
        analysis_status="field_protocol_invalid",
    )


def load_records(input_root: Path) -> list[ProductionRecord]:
    """Load all material points from a production result tree.

    Args:
        input_root: Directory containing material-point subdirectories.

    Returns:
        Records sorted by sample identifier.

    Raises:
        ValueError: If the expected number of records is not available.
    """
    records = []
    for sample_directory in sorted(input_root.glob("bsw_*")):
        summary_path = sample_directory / "summary.csv"
        metadata_path = sample_directory / "run_metadata.json"
        if summary_path.is_file():
            records.append(load_complete_record(summary_path))
        elif metadata_path.is_file():
            records.append(load_incomplete_record(metadata_path))
    if len(records) != EXPECTED_SAMPLE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLE_COUNT} material points, found {len(records)}."
        )
    return sorted(records, key=lambda record: record.sample_id)


def record_array(
    records: list[ProductionRecord], attribute: str, scale: float = 1.0
) -> np.ndarray:
    """Extract a scaled numeric attribute from production records.

    Args:
        records: Material-point records.
        attribute: Dataclass attribute name.
        scale: Divisor applied to extracted values.

    Returns:
        Floating-point NumPy array.
    """
    return np.asarray(
        [float(getattr(record, attribute)) / scale for record in records],
        dtype=np.float64,
    )


def write_quality_audit(records: list[ProductionRecord], output_path: Path) -> None:
    """Write a row-level quality and completeness audit.

    Args:
        records: All production records.
        output_path: Destination CSV file.
    """
    fieldnames = [
        "sample_id",
        "analysis_status",
        "Ms_A_per_m",
        "A_J_per_m",
        "K1_J_per_m3",
        "mu0_Hc_external_T",
        "J_remanence_external_T",
        "Hc_internal_A_per_m",
        "Mr_internal_A_per_m",
        "BHmax_J_per_m3",
        "negative_external_remanence",
        "negative_internal_remanence",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            values = {
                "sample_id": record.sample_id,
                "analysis_status": record.analysis_status,
                "Ms_A_per_m": f"{record.Ms_A_per_m:.17g}",
                "A_J_per_m": f"{record.A_J_per_m:.17g}",
                "K1_J_per_m3": f"{record.K1_J_per_m3:.17g}",
                "mu0_Hc_external_T": (
                    ""
                    if not math.isfinite(record.mu0_Hc_external_T)
                    else f"{record.mu0_Hc_external_T:.17g}"
                ),
                "J_remanence_external_T": (
                    ""
                    if not math.isfinite(record.J_remanence_external_T)
                    else f"{record.J_remanence_external_T:.17g}"
                ),
                "Hc_internal_A_per_m": (
                    ""
                    if not math.isfinite(record.Hc_internal_A_per_m)
                    else f"{record.Hc_internal_A_per_m:.17g}"
                ),
                "Mr_internal_A_per_m": (
                    ""
                    if not math.isfinite(record.Mr_internal_A_per_m)
                    else f"{record.Mr_internal_A_per_m:.17g}"
                ),
                "BHmax_J_per_m3": (
                    ""
                    if not math.isfinite(record.BHmax_J_per_m3)
                    else f"{record.BHmax_J_per_m3:.17g}"
                ),
                "negative_external_remanence": (
                    math.isfinite(record.J_remanence_external_T)
                    and record.J_remanence_external_T < 0.0
                ),
                "negative_internal_remanence": (
                    math.isfinite(record.Mr_internal_A_per_m)
                    and record.Mr_internal_A_per_m < 0.0
                ),
            }
            writer.writerow(values)


def property_norm(values: np.ndarray, diverging: bool) -> LogNorm | TwoSlopeNorm:
    """Create a colour normalization for one extrinsic property.

    Args:
        values: Finite property values.
        diverging: Whether zero is a meaningful colour centre.

    Returns:
        Matplotlib colour normalization.

    Raises:
        ValueError: If a logarithmic property is not strictly positive.
    """
    if diverging:
        maximum_absolute = float(np.max(np.abs(values)))
        return TwoSlopeNorm(
            vmin=-maximum_absolute,
            vcenter=0.0,
            vmax=maximum_absolute,
        )
    if np.any(values <= 0.0):
        raise ValueError("Logarithmic colour values must be strictly positive.")
    return LogNorm(vmin=float(np.min(values)), vmax=float(np.max(values)))


def plot_property_maps(records: list[ProductionRecord], output_path: Path) -> None:
    """Create the BSW-style intrinsic-to-extrinsic property-map panel.

    Args:
        records: Complete and incomplete material-point records.
        output_path: Destination PNG file.
    """
    complete = [record for record in records if record.analysis_status == "complete"]
    incomplete = [record for record in records if record.analysis_status != "complete"]
    axes_data = [
        ("Ms_A_per_m", 1.0e6, r"$M_s$ (MA/m)"),
        ("K1_J_per_m3", 1.0e6, r"$K_1$ (MJ/m$^3$)"),
        ("A_J_per_m", 1.0e-12, r"$A$ (pJ/m)"),
    ]
    pairs = ((0, 1), (0, 2), (1, 2))
    properties = [
        (
            "Hc_internal_A_per_m",
            1.0e6,
            r"$H_{c,\mathrm{int}}$ (MA/m)",
            "viridis",
            False,
        ),
        (
            "Mr_internal_A_per_m",
            1.0e6,
            r"$M_{r,\mathrm{int}}$ (MA/m)",
            "coolwarm",
            True,
        ),
        (
            "BHmax_J_per_m3",
            1.0e3,
            r"$BH_{\max}$ (kJ/m$^3$)",
            "plasma",
            False,
        ),
    ]
    figure, axes = plt.subplots(3, 3, figsize=(15.5, 13.5), constrained_layout=True)
    panel_index = 0
    for row_index, (attribute, scale, colour_label, colour_map, diverging) in enumerate(
        properties
    ):
        colour_values = record_array(complete, attribute, scale)
        normalization = property_norm(colour_values, diverging)
        row_scatter = None
        for column_index, (x_index, y_index) in enumerate(pairs):
            axis = axes[row_index, column_index]
            x_attribute, x_scale, x_label = axes_data[x_index]
            y_attribute, y_scale, y_label = axes_data[y_index]
            row_scatter = axis.scatter(
                record_array(complete, x_attribute, x_scale),
                record_array(complete, y_attribute, y_scale),
                c=colour_values,
                cmap=colour_map,
                norm=normalization,
                marker="o",
                s=19,
                alpha=0.78,
                edgecolors="none",
                label="Analysed points",
            )
            axis.scatter(
                record_array(incomplete, x_attribute, x_scale),
                record_array(incomplete, y_attribute, y_scale),
                color="#cb181d",
                marker="x",
                s=85,
                linewidth=2.2,
                label="Field-protocol failures",
                zorder=5,
            )
            panel_label = f"({chr(ord('a') + panel_index)})"
            axis.text(
                0.03,
                0.96,
                panel_label,
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78},
            )
            axis.set_xlabel(x_label)
            axis.set_ylabel(y_label)
            axis.grid(color="#d9d9d9", linewidth=0.7, alpha=0.65)
            axis.set_axisbelow(True)
            panel_index += 1
        if row_scatter is None:
            raise RuntimeError("Property-map row did not create a scatter plot.")
        colour_bar = figure.colorbar(row_scatter, ax=axes[row_index, :], shrink=0.92)
        colour_bar.set_label(colour_label)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=2,
        frameon=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_property_distributions(
    records: list[ProductionRecord], output_path: Path
) -> None:
    """Create parameter-independent distributions of the three target properties.

    Args:
        records: Complete and incomplete material-point records.
        output_path: Destination PNG file.
    """
    complete = [record for record in records if record.analysis_status == "complete"]
    hc_MA_per_m = record_array(complete, "Hc_internal_A_per_m", 1.0e6)
    mr_MA_per_m = record_array(complete, "Mr_internal_A_per_m", 1.0e6)
    bhmax_kJ_per_m3 = record_array(complete, "BHmax_J_per_m3", 1.0e3)
    properties = (
        (hc_MA_per_m, r"$H_{c,\mathrm{int}}$ (MA/m)", "#3182bd", True),
        (mr_MA_per_m, r"$M_{r,\mathrm{int}}$ (MA/m)", "#756bb1", False),
        (bhmax_kJ_per_m3, r"$BH_{\max}$ (kJ/m$^3$)", "#e6550d", True),
    )
    figure, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), constrained_layout=True)
    panel_labels = ("(a)", "(b)", "(c)")
    for axis, panel_label, (values, x_label, colour, logarithmic) in zip(
        axes, panel_labels, properties, strict=True
    ):
        if logarithmic:
            bins = np.geomspace(float(np.min(values)), float(np.max(values)), 35)
        else:
            bins = np.linspace(float(np.min(values)), float(np.max(values)), 35)
        axis.hist(
            values,
            bins=bins,
            color=colour,
            edgecolor="#252525",
            linewidth=0.8,
            alpha=0.82,
        )
        if logarithmic:
            axis.set_xscale("log")
        axis.axvline(
            float(np.median(values)),
            color="black",
            linestyle="--",
            linewidth=2.2,
            label="Median",
        )
        if np.min(values) < 0.0:
            axis.axvline(
                0.0,
                color="#cb181d",
                linestyle=":",
                linewidth=2.2,
                label="Zero",
            )
        statistics = (
            f"{panel_label} n = {values.size}\n"
            f"median = {np.median(values):.3g}\n"
            f"range = [{np.min(values):.3g}, {np.max(values):.3g}]"
        )
        axis.text(
            0.96,
            0.96,
            statistics,
            transform=axis.transAxes,
            ha="right",
            va="top",
            bbox={"facecolor": "white", "edgecolor": "#777777", "alpha": 0.9},
        )
        axis.set_xlabel(x_label)
        axis.set_ylabel("Material points per bin")
        axis.grid(axis="y", color="#d9d9d9", linewidth=0.8, alpha=0.7)
        axis.set_axisbelow(True)
        axis.legend(loc="upper left", frameon=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Load the production test and create the property-summary artifacts."""
    args = parse_args()
    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()
    records = load_records(input_root)
    complete_count = sum(record.analysis_status == "complete" for record in records)
    incomplete_count = len(records) - complete_count
    negative_external = sum(
        math.isfinite(record.J_remanence_external_T)
        and record.J_remanence_external_T < 0.0
        for record in records
    )
    negative_internal = sum(
        math.isfinite(record.Mr_internal_A_per_m)
        and record.Mr_internal_A_per_m < 0.0
        for record in records
    )

    audit_output = output_dir / "production_quality_audit.csv"
    maps_output = output_dir / "bsw_style_intrinsic_extrinsic_maps.png"
    distributions_output = output_dir / "production_property_distributions.png"
    write_quality_audit(records, audit_output)
    plot_property_maps(records, maps_output)
    plot_property_distributions(records, distributions_output)
    print(
        f"Loaded {len(records)} material points: {complete_count} complete, "
        f"{incomplete_count} field-protocol failures."
    )
    print(
        f"Negative remanence counts among complete summaries: "
        f"external={negative_external}, internal={negative_internal}."
    )
    print(f"Wrote {audit_output}")
    print(f"Wrote {maps_output}")
    print(f"Wrote {distributions_output}")


if __name__ == "__main__":
    main()
