"""Export the complete multigrain campaign as a compact MaMMoS CSV file."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import mammos_entity as me
import numpy as np

from analyze_bsw_material_point import MU0, interpolate_at, load_mh, maximum_energy_product


RESULT_KEYS = ("Hc", "Hc_std", "Mr", "Mr_std", "BHmax", "BHmax_std")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Export the multigrain production campaign as MaMMoS CSV v3."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("intrinsic_parmater_samples/bsw_intrinsic_manifest.csv"),
        help="Complete BSW input manifest in the desired output order.",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("outputs/bsw_full12012_h2_tom"),
        help="Directory containing one multigrain result directory per sample.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/multigrain_cube_80nm_8grains_h2.csv"),
        help="Destination MaMMoS CSV file.",
    )
    parser.add_argument(
        "--expected-structures",
        type=int,
        default=10,
        help="Number of independent grain structures required for each spread.",
    )
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into dictionaries.

    Args:
        path: CSV input path.

    Returns:
        Data rows in file order.

    Raises:
        FileNotFoundError: If the input file is absent.
        ValueError: If the CSV has no header.
    """
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {path}")
        return list(reader)


def read_summary(path: Path, expected_sample_id: str) -> dict[str, str] | None:
    """Read one material-point summary when it exists.

    Args:
        path: Summary CSV path.
        expected_sample_id: Sample identifier expected in the summary.

    Returns:
        The single summary row, or ``None`` when the file is absent.

    Raises:
        ValueError: If the file has an unexpected row count or sample identifier.
    """
    if not path.is_file():
        return None
    rows = read_csv_rows(path)
    if len(rows) != 1:
        raise ValueError(f"Expected one row in {path}, found {len(rows)}")
    if rows[0].get("sample_id") != expected_sample_id:
        raise ValueError(
            f"Sample ID mismatch in {path}: expected {expected_sample_id}, "
            f"found {rows[0].get('sample_id')!r}"
        )
    return rows[0]


def metric_standard_deviation(values: list[float], expected_count: int) -> float:
    """Return a population standard deviation for a complete finite ensemble.

    Args:
        values: Scalar values obtained from individual structure curves.
        expected_count: Required number of finite structure values.

    Returns:
        Population standard deviation, or NaN for an incomplete ensemble.
    """
    data = np.asarray(values, dtype=np.float64)
    if data.size != expected_count or not np.all(np.isfinite(data)):
        return math.nan
    return float(np.std(data, ddof=0))


def structure_metric_spreads(
    run_directory: Path,
    demag_factor: float,
    expected_count: int,
) -> dict[str, float]:
    """Compute scalar-property spreads across individual structure curves.

    Args:
        run_directory: Material-point result directory.
        demag_factor: Effective scalar demagnetization factor.
        expected_count: Required number of structure curves.

    Returns:
        Population standard deviations for external coercivity, external remanence,
        and maximum energy product. A spread is NaN if any required structure value
        cannot be evaluated.
    """
    curve_paths = sorted(run_directory.glob("structure_*/hyst_isotrop/isotrop.mh"))
    if len(curve_paths) != expected_count:
        return {"Hc_std": math.nan, "Mr_std": math.nan, "BHmax_std": math.nan}

    coercivities_A_per_m: list[float] = []
    remanences_A_per_m: list[float] = []
    energy_products_J_per_m3: list[float] = []

    for curve_path in curve_paths:
        curve = load_mh(curve_path)
        field_T = curve[:, 0]
        polarization_T = curve[:, 1]

        try:
            coercivity_T = abs(interpolate_at(polarization_T, field_T, 0.0))
            coercivities_A_per_m.append(coercivity_T / MU0)
        except ValueError:
            coercivities_A_per_m.append(math.nan)

        try:
            remanence_T = interpolate_at(field_T, polarization_T, 0.0)
            remanences_A_per_m.append(remanence_T / MU0)
        except ValueError:
            remanences_A_per_m.append(math.nan)

        internal_field_T = field_T - demag_factor * polarization_T
        internal_field_A_per_m = internal_field_T / MU0
        magnetic_flux_density_T = internal_field_T + polarization_T
        try:
            energy_products_J_per_m3.append(
                maximum_energy_product(
                    internal_field_A_per_m,
                    magnetic_flux_density_T,
                )
            )
        except ValueError:
            energy_products_J_per_m3.append(math.nan)

    return {
        "Hc_std": metric_standard_deviation(
            coercivities_A_per_m, expected_count
        ),
        "Mr_std": metric_standard_deviation(remanences_A_per_m, expected_count),
        "BHmax_std": metric_standard_deviation(
            energy_products_J_per_m3, expected_count
        ),
    }


def collect_export_columns(
    manifest_rows: list[dict[str, str]],
    runs_root: Path,
    expected_structures: int,
) -> tuple[dict[str, list[str] | list[float]], int]:
    """Collect inputs, ensemble properties, and structure-level spreads.

    Args:
        manifest_rows: Complete ordered input manifest.
        runs_root: Directory containing material-point results.
        expected_structures: Required number of structures per material point.

    Returns:
        Column-oriented export data and number of missing ensemble analyses.
    """
    columns: dict[str, list[str] | list[float]] = {
        "sample_id": [],
        "Ms": [],
        "A": [],
        "K1": [],
        **{key: [] for key in RESULT_KEYS},
    }
    missing_analyses = 0

    for manifest_row in manifest_rows:
        sample_id = manifest_row["sample_id"]
        run_directory = runs_root / sample_id
        summary = read_summary(run_directory / "summary.csv", sample_id)

        columns["sample_id"].append(sample_id)
        columns["Ms"].append(float(manifest_row["Ms_A_per_m"]))
        columns["A"].append(float(manifest_row["A_J_per_m"]))
        columns["K1"].append(float(manifest_row["K1_J_per_m3"]))

        if summary is None:
            missing_analyses += 1
            for key in RESULT_KEYS:
                columns[key].append(math.nan)
            continue

        demag_factor = float(summary["demag_factor"])
        columns["Hc"].append(float(summary["mu0_Hc_external_T"]) / MU0)
        columns["Mr"].append(float(summary["J_remanence_external_T"]) / MU0)
        columns["BHmax"].append(float(summary["BHmax_J_per_m3"]))
        spreads = structure_metric_spreads(
            run_directory,
            demag_factor,
            expected_structures,
        )
        columns["Hc_std"].append(spreads["Hc_std"])
        columns["Mr_std"].append(spreads["Mr_std"])
        columns["BHmax_std"].append(spreads["BHmax_std"])

    return columns, missing_analyses


def write_mammos_csv(
    output_path: Path,
    columns: dict[str, list[str] | list[float]],
    missing_analyses: int,
    expected_structures: int,
) -> None:
    """Write the compact campaign table in MaMMoS CSV v3 format.

    Args:
        output_path: Destination file path.
        columns: Column-oriented export data.
        missing_analyses: Number of rows without derived output properties.
        expected_structures: Number of structures in each ensemble.
    """
    sample_count = len(columns["sample_id"])
    analyzed_mask = np.isfinite(np.asarray(columns["Hc"], dtype=np.float64))
    unavailable_spreads = {
        key: int(
            np.count_nonzero(
                analyzed_mask
                & ~np.isfinite(np.asarray(columns[key], dtype=np.float64))
            )
        )
        for key in ("Hc_std", "Mr_std", "BHmax_std")
    }
    description = (
        "Micromagnetic descending-branch simulations of an 80 nm multigrain cube "
        "with eight grains on the H2 mesh. Each material point uses "
        f"{expected_structures} fixed grain structures. Hc and Mr use the external-"
        "field convention. BHmax is evaluated from the internal B(H) curve with "
        "demagnetization factor 1/3. Central outputs are derived from the ensemble-"
        "mean hysteresis curve; *_std columns are population standard deviations "
        "of the corresponding scalar property across the individual structures "
        f"(ddof=0). The table contains {sample_count} input points; "
        f"{missing_analyses} non-analyzable points retain their inputs and use NaN "
        "for all output properties. Among otherwise analyzable points, an individual "
        "spread remains NaN unless all structure curves provide that scalar property: "
        f"Hc_std={unavailable_spreads['Hc_std']}, "
        f"Mr_std={unavailable_spreads['Mr_std']}, and "
        f"BHmax_std={unavailable_spreads['BHmax_std']} unavailable rows."
    )
    collection = me.EntityCollection(
        description=description,
        sample_id=np.asarray(columns["sample_id"], dtype=str),
        Ms=me.Ms(np.asarray(columns["Ms"], dtype=np.float64), unit="A / m"),
        A=me.A(np.asarray(columns["A"], dtype=np.float64), unit="J / m"),
        K1=me.K1(np.asarray(columns["K1"], dtype=np.float64), unit="J / m3"),
        Hc=me.Hc(
            np.asarray(columns["Hc"], dtype=np.float64),
            unit="A / m",
            description="External coercive field of the ensemble-mean curve.",
        ),
        Hc_std=me.Hc(
            np.asarray(columns["Hc_std"], dtype=np.float64),
            unit="A / m",
            description=(
                "Population standard deviation of external coercivity across "
                "the individual structure curves."
            ),
        ),
        Mr=me.Mr(
            np.asarray(columns["Mr"], dtype=np.float64),
            unit="A / m",
            description="Signed external remanence of the ensemble-mean curve.",
        ),
        Mr_std=me.Mr(
            np.asarray(columns["Mr_std"], dtype=np.float64),
            unit="A / m",
            description=(
                "Population standard deviation of signed external remanence across "
                "the individual structure curves."
            ),
        ),
        BHmax=me.BHmax(
            np.asarray(columns["BHmax"], dtype=np.float64),
            unit="J / m3",
            description="Maximum energy product of the ensemble-mean curve.",
        ),
        BHmax_std=me.BHmax(
            np.asarray(columns["BHmax_std"], dtype=np.float64),
            unit="J / m3",
            description=(
                "Population standard deviation of maximum energy product across "
                "the individual structure curves."
            ),
        ),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    collection.to_csv(output_path)


def main() -> None:
    """Build and write the complete MaMMoS campaign export."""
    args = parse_args()
    if args.expected_structures < 1:
        raise ValueError("--expected-structures must be at least one.")

    manifest_rows = read_csv_rows(args.manifest)
    sample_ids = [row["sample_id"] for row in manifest_rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Manifest contains duplicate sample IDs.")

    columns, missing_analyses = collect_export_columns(
        manifest_rows,
        args.runs_root,
        args.expected_structures,
    )
    write_mammos_csv(
        args.output,
        columns,
        missing_analyses,
        args.expected_structures,
    )
    print(f"Input rows: {len(manifest_rows)}")
    print(f"Analyzed rows: {len(manifest_rows) - missing_analyses}")
    print(f"Rows with NaN outputs: {missing_analyses}")
    for key in ("Hc_std", "Mr_std", "BHmax_std"):
        unavailable = int(
            np.count_nonzero(~np.isfinite(np.asarray(columns[key], dtype=np.float64)))
        )
        print(f"Rows with unavailable {key}: {unavailable}")
    print(f"MaMMoS CSV: {args.output.resolve()}")


if __name__ == "__main__":
    main()
