"""Prepare deterministic selections for fixed-field soft-magnet reruns."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CURATED_DATASET = (
    REPOSITORY_ROOT / "curated_0.95_multigrain_cube_80nm_8grains_h2.csv"
)
DEFAULT_MANIFEST = (
    REPOSITORY_ROOT / "intrinsic_parmater_samples/bsw_intrinsic_manifest.csv"
)
DEFAULT_AUDIT = (
    REPOSITORY_ROOT
    / "analyse/full_campaign_quality/full_campaign_material_point_audit.csv"
)
DEFAULT_RUNS_ROOT = REPOSITORY_ROOT / "outputs/bsw_full12012_h2_tom"
DEFAULT_CANDIDATE_OUTPUT = (
    REPOSITORY_ROOT
    / "intrinsic_parmater_samples/bsw_rj_below_0p95_sample_ids.csv"
)
DEFAULT_PILOT_OUTPUT = (
    REPOSITORY_ROOT / "intrinsic_parmater_samples/bsw_rj_below_0p95_pilot56.csv"
)
PILOT_GROUP_ORDER = (
    "missing_summary",
    "negative_external_ensemble_remanence",
    "negative_internal_only",
    "other_below_0p95",
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Prepare all r_J < 0.95 candidates and a deterministic 56-point "
            "fixed-field pilot selection."
        )
    )
    parser.add_argument("--curated-dataset", type=Path, default=DEFAULT_CURATED_DATASET)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument(
        "--candidate-output", type=Path, default=DEFAULT_CANDIDATE_OUTPUT
    )
    parser.add_argument("--pilot-output", type=Path, default=DEFAULT_PILOT_OUTPUT)
    parser.add_argument("--per-group", type=int, default=14)
    return parser.parse_args()


def read_mammos_rows(path: Path) -> list[dict[str, str]]:
    """Read data rows from a MaMMoS CSV file.

    Args:
        path: MaMMoS CSV path containing a ``sample_id`` header.

    Returns:
        Parsed data rows.

    Raises:
        ValueError: If the data header cannot be found.
    """

    lines = path.read_text(encoding="utf-8").splitlines()
    header_index = next(
        (index for index, line in enumerate(lines) if line.startswith("sample_id,")),
        None,
    )
    if header_index is None:
        raise ValueError(f"No sample_id header found in {path}.")
    return list(csv.DictReader(lines[header_index:]))


def read_standard_rows(path: Path) -> list[dict[str, str]]:
    """Read rows from a conventional CSV file.

    Args:
        path: CSV path with its header on the first line.

    Returns:
        Parsed data rows.
    """

    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def reconstruct_ensemble_curve(sample_directory: Path) -> np.ndarray:
    """Reconstruct an ensemble-mean curve from ten structure curves.

    Args:
        sample_directory: Material-point output directory.

    Returns:
        Two-column array containing field and ensemble-mean polarization.

    Raises:
        ValueError: If ten compatible structure curves are not available.
    """

    curve_paths = sorted(
        sample_directory.glob("structure_*/hyst_isotrop/isotrop.mh")
    )
    if len(curve_paths) != 10:
        raise ValueError(
            f"Expected ten structure curves in {sample_directory}, "
            f"found {len(curve_paths)}."
        )
    curves = [np.loadtxt(path, comments="#") for path in curve_paths]
    reference = curves[0]
    if not all(
        curve.shape == reference.shape
        and np.allclose(curve[:, 0], reference[:, 0], rtol=0.0, atol=1.0e-10)
        for curve in curves[1:]
    ):
        raise ValueError(f"Incompatible structure curves in {sample_directory}.")
    return np.column_stack(
        (reference[:, 0], np.mean(np.stack([curve[:, 1] for curve in curves]), axis=0))
    )


def calculate_max_j_over_js(sample_directory: Path, js_t: float) -> float:
    """Calculate the maximum ensemble polarization relative to ``Js``.

    Args:
        sample_directory: Material-point output directory.
        js_t: Saturation polarization in tesla.

    Returns:
        Maximum signed ensemble polarization divided by ``Js``.
    """

    ensemble_path = sample_directory / "ensemble_curve.csv"
    if ensemble_path.is_file():
        ensemble_curve = np.genfromtxt(ensemble_path, delimiter=",", names=True)
        maximum_j_t = float(np.max(ensemble_curve["J_mean_T"]))
    else:
        ensemble_curve = reconstruct_ensemble_curve(sample_directory)
        maximum_j_t = float(np.max(ensemble_curve[:, 1]))
    return maximum_j_t / js_t


def classify_candidate(audit_row: dict[str, str]) -> str:
    """Assign a candidate to one disjoint diagnostic group.

    Args:
        audit_row: Full-campaign material-point audit row.

    Returns:
        Diagnostic group label.
    """

    if audit_row["analysis_status"] != "complete":
        return "missing_summary"
    if audit_row["ensemble_external_remanence_negative"] == "True":
        return "negative_external_ensemble_remanence"
    if audit_row["ensemble_internal_remanence_negative"] == "True":
        return "negative_internal_only"
    return "other_below_0p95"


def evenly_spaced_records(
    records: list[dict[str, str]], count: int
) -> list[dict[str, str]]:
    """Select deterministic records spanning the sorted ratio range.

    Args:
        records: Candidate records from one diagnostic group.
        count: Number of records to select.

    Returns:
        Records selected at evenly spaced sorted positions.

    Raises:
        ValueError: If the group contains fewer records than requested.
    """

    ordered = sorted(
        records,
        key=lambda row: (float(row["old_max_J_over_Js"]), row["sample_id"]),
    )
    if len(ordered) < count:
        raise ValueError(
            f"Group {ordered[0]['selection_group'] if ordered else '<empty>'} "
            f"contains {len(ordered)} records; {count} requested."
        )
    if count == 1:
        return [ordered[len(ordered) // 2]]
    indices = [index * (len(ordered) - 1) // (count - 1) for index in range(count)]
    return [ordered[index] for index in indices]


def write_rows(
    path: Path, rows: list[dict[str, str]], fieldnames: list[str]
) -> None:
    """Write selection rows as a conventional CSV file.

    Args:
        path: Destination CSV path.
        rows: Selection rows to write.
        fieldnames: Ordered CSV field names.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Prepare and validate candidate and pilot selection files."""

    args = parse_args()
    if args.per_group < 1:
        raise ValueError("--per-group must be positive.")

    curated_rows = read_mammos_rows(args.curated_dataset)
    candidate_ids = {
        row["sample_id"]
        for row in curated_rows
        if not row["Hc"] and not row["Mr"] and not row["BHmax"]
    }
    inconsistent_mask_rows = [
        row["sample_id"]
        for row in curated_rows
        if len({bool(row["Hc"]), bool(row["Mr"]), bool(row["BHmax"])}) != 1
    ]
    if inconsistent_mask_rows:
        raise ValueError(
            "Curated output mask is inconsistent for: "
            + ", ".join(inconsistent_mask_rows[:10])
        )
    if len(candidate_ids) != 2433:
        raise ValueError(f"Expected 2433 candidates, found {len(candidate_ids)}.")

    manifest = {
        row["sample_id"]: row for row in read_standard_rows(args.manifest)
    }
    audit = {row["sample_id"]: row for row in read_standard_rows(args.audit)}
    missing_manifest = sorted(candidate_ids - manifest.keys())
    missing_audit = sorted(candidate_ids - audit.keys())
    if missing_manifest or missing_audit:
        raise ValueError(
            f"Missing manifest IDs: {missing_manifest[:10]}; "
            f"missing audit IDs: {missing_audit[:10]}."
        )

    candidate_rows = []
    for sample_id in sorted(candidate_ids):
        ratio = calculate_max_j_over_js(
            args.runs_root / sample_id,
            float(manifest[sample_id]["Js_T"]),
        )
        if not np.isfinite(ratio) or ratio >= 0.95:
            raise ValueError(f"Unexpected ratio {ratio} for {sample_id}.")
        candidate_rows.append(
            {
                "sample_id": sample_id,
                "old_max_J_over_Js": f"{ratio:.17g}",
                "selection_group": classify_candidate(audit[sample_id]),
                "analysis_status": audit[sample_id]["analysis_status"],
            }
        )

    pilot_rows = []
    for group in PILOT_GROUP_ORDER:
        group_records = [
            row for row in candidate_rows if row["selection_group"] == group
        ]
        for record in evenly_spaced_records(group_records, args.per_group):
            pilot_rows.append(
                {
                    "sample_id": record["sample_id"],
                    "pilot_rank": str(len(pilot_rows) + 1),
                    "pilot_group": group,
                    "old_max_J_over_Js": record["old_max_J_over_Js"],
                }
            )

    if len({row["sample_id"] for row in pilot_rows}) != len(pilot_rows):
        raise ValueError("Pilot selection contains duplicate sample IDs.")

    write_rows(
        args.candidate_output,
        candidate_rows,
        [
            "sample_id",
            "old_max_J_over_Js",
            "selection_group",
            "analysis_status",
        ],
    )
    write_rows(
        args.pilot_output,
        pilot_rows,
        ["sample_id", "pilot_rank", "pilot_group", "old_max_J_over_Js"],
    )

    print(f"Candidates: {len(candidate_rows)}")
    for group in PILOT_GROUP_ORDER:
        candidate_count = sum(
            row["selection_group"] == group for row in candidate_rows
        )
        pilot_count = sum(row["pilot_group"] == group for row in pilot_rows)
        print(f"{group}: candidates={candidate_count}, pilot={pilot_count}")
    print(f"Pilot total: {len(pilot_rows)}")
    print(f"Candidate output: {args.candidate_output}")
    print(f"Pilot output: {args.pilot_output}")


if __name__ == "__main__":
    main()
