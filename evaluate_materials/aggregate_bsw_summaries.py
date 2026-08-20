"""Aggregate isolated BSW material-point summaries after Slurm tasks finish."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Aggregate completed BSW material-point summary files."
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        required=True,
        help="Directory containing sample run directories.",
    )
    parser.add_argument(
        "--selection",
        type=Path,
        required=True,
        help="Selection CSV used for the Slurm array.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Aggregated summary CSV."
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Write a partial aggregate instead of failing when selected samples are missing.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV file and preserve its field order.

    Args:
        path: CSV input path.

    Returns:
        Field names and data rows.

    Raises:
        FileNotFoundError: If the input path does not exist.
        ValueError: If the CSV has no header.
    """
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise ValueError(f"CSV file has no header: {path}")
        return fieldnames, list(reader)


def aggregate_summaries(
    runs_root: Path,
    selection_path: Path,
    output_path: Path,
    allow_missing: bool = False,
) -> tuple[int, int]:
    """Collect one summary per selected sample in deterministic selection order.

    Args:
        runs_root: Directory containing one subdirectory per sample.
        selection_path: Selection CSV used for the simulations.
        output_path: Destination aggregated summary CSV.
        allow_missing: Permit a deliberate partial aggregate.

    Returns:
        Counts of completed and missing selected samples.

    Raises:
        RuntimeError: If selected samples are missing and partial output is disabled.
        ValueError: If summaries or selection rows are inconsistent.
    """
    _, selection_rows = read_csv(selection_path)
    selected_ids = [row["sample_id"] for row in selection_rows]
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError("Selection contains duplicate sample IDs.")

    summaries: dict[str, dict[str, str]] = {}
    summary_fields: list[str] | None = None
    for summary_path in sorted(runs_root.glob("*/summary.csv")):
        fields, rows = read_csv(summary_path)
        if len(rows) != 1:
            raise ValueError(
                f"Expected exactly one summary row in {summary_path}, got {len(rows)}"
            )
        sample_id = rows[0].get("sample_id", "")
        if not sample_id:
            raise ValueError(f"Summary does not contain a sample_id: {summary_path}")
        if sample_id in summaries:
            raise ValueError(f"Duplicate completed summary for sample ID: {sample_id}")
        if summary_fields is None:
            summary_fields = fields
        elif fields != summary_fields:
            raise ValueError(
                f"Summary columns differ from earlier files: {summary_path}"
            )
        summaries[sample_id] = rows[0]

    missing_ids = [
        sample_id for sample_id in selected_ids if sample_id not in summaries
    ]
    unexpected_ids = sorted(set(summaries) - set(selected_ids))
    if unexpected_ids:
        raise ValueError(
            f"Runs root contains summaries outside the selection: {unexpected_ids[:10]}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    missing_path = output_path.with_name(f"{output_path.stem}_missing.txt")
    missing_path.write_text(
        "".join(f"{sample_id}\n" for sample_id in missing_ids), encoding="utf-8"
    )

    if summary_fields is None:
        raise ValueError(f"No completed summary files found under {runs_root}")
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        for sample_id in selected_ids:
            if sample_id in summaries:
                writer.writerow(summaries[sample_id])

    print(f"Selected samples: {len(selected_ids)}")
    print(f"Completed summaries: {len(summaries)}")
    print(f"Missing summaries: {len(missing_ids)}")
    print(f"Aggregated output: {output_path}")
    print(f"Missing-ID report: {missing_path}")
    if missing_ids and not allow_missing:
        raise RuntimeError(
            "Aggregation is incomplete; rerun with --allow-missing only for deliberate partial output."
        )
    return len(summaries), len(missing_ids)


def main() -> None:
    """Parse arguments and aggregate completed summaries."""
    args = parse_args()
    aggregate_summaries(args.runs_root, args.selection, args.output, args.allow_missing)


if __name__ == "__main__":
    main()
