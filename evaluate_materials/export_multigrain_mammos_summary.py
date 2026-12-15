"""Export the complete multigrain campaign as a compact MaMMoS CSV file."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import mammos_entity as me
import numpy as np

from analyze_bsw_material_point import MU0


RESULT_KEYS = ("Hc", "Mr", "BHmax")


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
        help="Number of independent grain structures used for each ensemble.",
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


def collect_export_columns(
    manifest_rows: list[dict[str, str]],
    runs_root: Path,
) -> tuple[dict[str, list[str] | list[float]], int]:
    """Collect inputs and ensemble properties.

    Args:
        manifest_rows: Complete ordered input manifest.
        runs_root: Directory containing material-point results.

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

        columns["Hc"].append(float(summary["mu0_Hc_external_T"]) / MU0)
        columns["Mr"].append(float(summary["J_remanence_external_T"]) / MU0)
        columns["BHmax"].append(float(summary["BHmax_J_per_m3"]))

    return columns, missing_analyses


def write_mammos_csv(
    output_path: Path,
    columns: dict[str, list[str] | list[float]],
    expected_structures: int,
) -> None:
    """Write the compact campaign table in MaMMoS CSV v3 format.

    Args:
        output_path: Destination file path.
        columns: Column-oriented export data.
        expected_structures: Number of structures in each ensemble.
    """
    description = (
        "Micromagnetic descending-branch simulations of an 80 nm multigrain cube "
        "with eight grains and BSW-sampled Ms, A, and K1. Each material point uses "
        f"{expected_structures} fixed H2-mesh structures. Hc and Mr use the external-"
        "field convention. Source: "
        "https://github.com/MaMMoS-project/multigrain_data_generation/"
        "tree/40d1cb0efdfbd0cbaeef32b448cf7ebbbea4eebe"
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
        Mr=me.Mr(
            np.asarray(columns["Mr"], dtype=np.float64),
            unit="A / m",
            description="Signed external remanence of the ensemble-mean curve.",
        ),
        BHmax=me.BHmax(
            np.asarray(columns["BHmax"], dtype=np.float64),
            unit="J / m3",
            description="Maximum energy product of the ensemble-mean curve.",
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
    )
    write_mammos_csv(
        args.output,
        columns,
        args.expected_structures,
    )
    print(f"Input rows: {len(manifest_rows)}")
    print(f"Analyzed rows: {len(manifest_rows) - missing_analyses}")
    print(f"Rows with NaN outputs: {missing_analyses}")
    print(f"MaMMoS CSV: {args.output.resolve()}")


if __name__ == "__main__":
    main()
