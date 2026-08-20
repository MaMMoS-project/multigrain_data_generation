"""Create a simulation-ready manifest from the intrinsic BSW samples."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import TextIO


MU0 = 4.0e-7 * math.pi
DEFAULT_INPUT = Path(__file__).with_name("single_grain_cube_50nm_aligned.csv")
DEFAULT_OUTPUT = Path(__file__).with_name("bsw_intrinsic_manifest.csv")
OUTPUT_FIELDS = (
    "sample_id",
    "source_index",
    "Ms_A_per_m",
    "Js_T",
    "A_J_per_m",
    "K1_J_per_m3",
    "exchange_length_nm",
    "anisotropy_length_nm",
    "passes_1nm",
    "passes_mesh_scale",
    "mesh_scale_nm",
    "source_filepath",
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Convert intrinsic BSW samples into a deterministic multigrain simulation manifest."
    )
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT, help="Input MaMMoS CSV file."
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="Output manifest CSV file."
    )
    parser.add_argument(
        "--mesh-scale-nm",
        type=float,
        default=2.0,
        help="Reference mesh scale used only to annotate resolution flags (default: 2.0 nm).",
    )
    return parser.parse_args()


def iter_data_lines(stream: TextIO):
    """Yield non-comment lines from a MaMMoS CSV stream.

    Args:
        stream: Open text stream containing a MaMMoS CSV file.

    Yields:
        Lines that are not MaMMoS metadata comments.
    """
    for line in stream:
        if not line.startswith("#"):
            yield line


def parse_positive_float(row: dict[str, str], column: str, source_index: int) -> float:
    """Parse and validate one positive finite material parameter.

    Args:
        row: Source CSV row.
        column: Column to parse.
        source_index: One-based index of the source data row.

    Returns:
        Parsed finite positive value.

    Raises:
        ValueError: If the column is absent or contains an invalid value.
    """
    raw_value = row.get(column, "")
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid {column} at source data row {source_index}: {raw_value!r}"
        ) from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"Expected positive finite {column} at source data row {source_index}, got {value!r}"
        )
    return value


def manifest_row(
    row: dict[str, str], source_index: int, mesh_scale_nm: float
) -> dict[str, str | int]:
    """Convert one BSW row into simulation-ready SI quantities.

    Args:
        row: Source CSV row.
        source_index: One-based index of the source data row.
        mesh_scale_nm: Reference mesh scale for the resolution annotation.

    Returns:
        Manifest row containing material values, derived lengths, and provenance.
    """
    saturation_magnetization = parse_positive_float(row, "Ms", source_index)
    exchange_stiffness = parse_positive_float(row, "A", source_index)
    anisotropy_constant = parse_positive_float(row, "K1", source_index)

    saturation_polarization = MU0 * saturation_magnetization
    exchange_length_nm = (
        math.sqrt(2.0 * exchange_stiffness / (MU0 * saturation_magnetization**2))
        * 1.0e9
    )
    anisotropy_length_nm = math.sqrt(exchange_stiffness / anisotropy_constant) * 1.0e9
    minimum_length_nm = min(exchange_length_nm, anisotropy_length_nm)

    return {
        "sample_id": f"bsw_{source_index:06d}",
        "source_index": source_index,
        "Ms_A_per_m": format(saturation_magnetization, ".17g"),
        "Js_T": format(saturation_polarization, ".17g"),
        "A_J_per_m": format(exchange_stiffness, ".17g"),
        "K1_J_per_m3": format(anisotropy_constant, ".17g"),
        "exchange_length_nm": format(exchange_length_nm, ".12g"),
        "anisotropy_length_nm": format(anisotropy_length_nm, ".12g"),
        "passes_1nm": int(minimum_length_nm >= 1.0),
        "passes_mesh_scale": int(minimum_length_nm >= mesh_scale_nm),
        "mesh_scale_nm": format(mesh_scale_nm, ".12g"),
        "source_filepath": row.get("filepath", ""),
    }


def create_manifest(
    input_path: Path, output_path: Path, mesh_scale_nm: float
) -> tuple[int, int]:
    """Create the complete BSW intrinsic manifest.

    Args:
        input_path: MaMMoS source CSV.
        output_path: Destination manifest CSV.
        mesh_scale_nm: Positive reference mesh scale for annotations.

    Returns:
        Total number of samples and number passing the reference mesh scale.

    Raises:
        FileNotFoundError: If the source CSV does not exist.
        ValueError: If input columns or parameter values are invalid.
    """
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")
    if not math.isfinite(mesh_scale_nm) or mesh_scale_nm <= 0.0:
        raise ValueError(
            f"Mesh scale must be positive and finite, got {mesh_scale_nm!r}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample_count = 0
    passing_count = 0
    with (
        input_path.open(encoding="utf-8", newline="") as input_stream,
        output_path.open("w", encoding="utf-8", newline="") as output_stream,
    ):
        reader = csv.DictReader(iter_data_lines(input_stream))
        required_columns = {"Ms", "A", "K1"}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

        writer = csv.DictWriter(output_stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for source_index, source_row in enumerate(reader, start=1):
            output_row = manifest_row(source_row, source_index, mesh_scale_nm)
            writer.writerow(output_row)
            sample_count += 1
            passing_count += int(output_row["passes_mesh_scale"])

    return sample_count, passing_count


def main() -> None:
    """Create the manifest and print a concise summary."""
    args = parse_args()
    sample_count, passing_count = create_manifest(
        args.input, args.output, args.mesh_scale_nm
    )
    print(f"Wrote manifest: {args.output}")
    print(f"Samples: {sample_count}")
    print(f"Passing {args.mesh_scale_nm:g} nm length-scale annotation: {passing_count}")
    print("No samples were removed or selected.")


if __name__ == "__main__":
    main()
