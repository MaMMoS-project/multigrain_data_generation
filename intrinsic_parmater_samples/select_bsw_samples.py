"""Create a deterministic simulation selection from the complete BSW manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


DEFAULT_MANIFEST = Path(__file__).with_name("bsw_intrinsic_manifest.csv")
DEFAULT_OUTPUT = Path(__file__).with_name("bsw_selection.csv")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Select a deterministic subset of BSW intrinsic samples."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Complete BSW manifest CSV.",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="Selection CSV output."
    )
    parser.add_argument(
        "--count", type=int, required=True, help="Number of material points to select."
    )
    parser.add_argument(
        "--policy",
        choices=("all", "mesh-scale"),
        required=True,
        help="Use all samples or only rows whose manifest mesh-scale flag is true.",
    )
    parser.add_argument(
        "--seed",
        default="multigrain-bsw-v1",
        help="Text seed used for stable SHA-256 ranking.",
    )
    return parser.parse_args()


def stable_rank(sample_id: str, seed: str) -> str:
    """Return a cross-platform deterministic rank key.

    Args:
        sample_id: Stable BSW sample identifier.
        seed: User-selected ranking seed.

    Returns:
        SHA-256 hexadecimal digest used as a sort key.
    """
    return hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()


def create_selection(
    manifest_path: Path, output_path: Path, count: int, policy: str, seed: str
) -> int:
    """Select and write a deterministic subset of manifest rows.

    Args:
        manifest_path: Complete manifest CSV.
        output_path: Destination selection CSV.
        count: Number of rows to select.
        policy: Either ``all`` or ``mesh-scale``.
        seed: Text seed for deterministic ranking.

    Returns:
        Number of eligible rows before selection.

    Raises:
        FileNotFoundError: If the manifest is missing.
        ValueError: If the policy, count, or manifest is invalid.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if count < 1:
        raise ValueError("Selection count must be at least one.")
    if policy not in {"all", "mesh-scale"}:
        raise ValueError(f"Unsupported selection policy: {policy}")

    with manifest_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        if "sample_id" not in fieldnames or "passes_mesh_scale" not in fieldnames:
            raise ValueError(
                "Manifest must contain sample_id and passes_mesh_scale columns."
            )
        rows = list(reader)

    sample_ids = [row["sample_id"] for row in rows]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Manifest contains duplicate sample IDs.")
    eligible = (
        rows
        if policy == "all"
        else [row for row in rows if row["passes_mesh_scale"] == "1"]
    )
    if count > len(eligible):
        raise ValueError(
            f"Requested {count} samples, but policy {policy!r} provides only {len(eligible)}."
        )

    selected = sorted(eligible, key=lambda row: stable_rank(row["sample_id"], seed))[
        :count
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_fields = [
        "sample_id",
        "selection_rank",
        "selection_policy",
        "selection_seed",
    ] + [field for field in fieldnames if field != "sample_id"]
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output_fields)
        writer.writeheader()
        for selection_rank, row in enumerate(selected, start=1):
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "selection_rank": selection_rank,
                    "selection_policy": policy,
                    "selection_seed": seed,
                    **{
                        field: row[field]
                        for field in fieldnames
                        if field != "sample_id"
                    },
                }
            )
    return len(eligible)


def main() -> None:
    """Create the requested deterministic selection."""
    args = parse_args()
    eligible_count = create_selection(
        args.manifest, args.output, args.count, args.policy, args.seed
    )
    print(f"Wrote selection: {args.output}")
    print(f"Policy: {args.policy}")
    print(f"Eligible samples: {eligible_count}")
    print(f"Selected samples: {args.count}")
    print(f"Seed: {args.seed}")


if __name__ == "__main__":
    main()
