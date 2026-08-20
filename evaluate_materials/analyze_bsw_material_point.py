"""Analyze one BSW material point after all multigrain simulations finish."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


MU0 = 4.0e-7 * math.pi


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Average and analyze one completed multigrain material-point run."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Material-point directory created by the runner.",
    )
    parser.add_argument(
        "--demag-factor",
        type=float,
        default=1.0 / 3.0,
        help="Effective demagnetization factor used for internal-field properties.",
    )
    return parser.parse_args()


def load_mh(path: Path) -> np.ndarray:
    """Load the external field and parallel polarization from a tommos MH file.

    Args:
        path: Magnetization-history file.

    Returns:
        Finite array with columns ``B_ext_T`` and ``J_parallel_T``.

    Raises:
        FileNotFoundError: If the result file is absent.
        ValueError: If the result does not contain a usable descending branch.
    """
    if not path.is_file():
        raise FileNotFoundError(f"MH result not found: {path}")
    raw_data = np.loadtxt(path, skiprows=1, ndmin=2)
    if raw_data.shape[0] < 2 or raw_data.shape[1] < 2:
        raise ValueError(
            f"Expected at least two rows and two columns in {path}, got {raw_data.shape}"
        )
    data = np.asarray(raw_data[:, :2], dtype=np.float64)
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite field or polarization values in {path}")
    return collapse_duplicate_fields(data)


def collapse_duplicate_fields(data: np.ndarray) -> np.ndarray:
    """Average repeated field entries and return a descending field sequence.

    Args:
        data: Two-column field and polarization array.

    Returns:
        Array with unique external-field values in descending order.
    """
    order = np.argsort(data[:, 0])
    fields_ascending = data[order, 0]
    polarization_ascending = data[order, 1]
    unique_fields, inverse = np.unique(fields_ascending, return_inverse=True)
    sums = np.zeros(unique_fields.shape, dtype=np.float64)
    counts = np.zeros(unique_fields.shape, dtype=np.int64)
    np.add.at(sums, inverse, polarization_ascending)
    np.add.at(counts, inverse, 1)
    unique_polarization = sums / counts
    return np.column_stack((unique_fields[::-1], unique_polarization[::-1]))


def common_grid_stack(curves: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate descending curves onto their shared external-field grid.

    Args:
        curves: Individual two-column field-polarization curves.

    Returns:
        Common descending field grid and stacked polarization arrays.

    Raises:
        ValueError: If fewer than one curve or no common field interval exists.
    """
    if not curves:
        raise ValueError("At least one curve is required for averaging.")
    common_minimum = max(float(np.min(curve[:, 0])) for curve in curves)
    common_maximum = min(float(np.max(curve[:, 0])) for curve in curves)
    if common_minimum >= common_maximum:
        raise ValueError(
            "The structure curves have no overlapping external-field interval."
        )

    reference = curves[0][:, 0]
    common_field = reference[
        (reference >= common_minimum) & (reference <= common_maximum)
    ]
    if common_field.size < 2:
        raise ValueError(
            "The shared external-field grid contains fewer than two points."
        )

    interpolated = []
    for curve in curves:
        ascending_order = np.argsort(curve[:, 0])
        polarization = np.interp(
            common_field[::-1], curve[ascending_order, 0], curve[ascending_order, 1]
        )[::-1]
        interpolated.append(polarization)
    return common_field, np.stack(interpolated, axis=0)


def interpolate_at(coordinate: np.ndarray, values: np.ndarray, target: float) -> float:
    """Linearly interpolate a value at the first crossing of a coordinate.

    Args:
        coordinate: Sampled coordinate values in curve order.
        values: Values corresponding to the coordinate samples.
        target: Coordinate value at which to interpolate.

    Returns:
        Interpolated value.

    Raises:
        ValueError: If the target is not crossed by the sampled curve.
    """
    exact = np.flatnonzero(np.isclose(coordinate, target, rtol=0.0, atol=1.0e-14))
    if exact.size:
        return float(values[exact[0]])

    shifted = coordinate - target
    crossing = np.flatnonzero(shifted[:-1] * shifted[1:] < 0.0)
    if not crossing.size:
        raise ValueError(f"Curve does not cross interpolation target {target:g}.")
    index = int(crossing[0])
    fraction = (target - coordinate[index]) / (
        coordinate[index + 1] - coordinate[index]
    )
    return float(values[index] + fraction * (values[index + 1] - values[index]))


def maximum_energy_product(H_A_per_m: np.ndarray, B_T: np.ndarray) -> float:
    """Compute the maximum ``-H*B`` product in the second quadrant.

    Piecewise-linear interpolation of ``H`` and ``B`` is used within every sampled
    segment, including the exact stationary point of the resulting quadratic product.

    Args:
        H_A_per_m: Internal magnetic field in ampere per metre.
        B_T: Magnetic flux density in tesla.

    Returns:
        Maximum energy product in joule per cubic metre.

    Raises:
        ValueError: If the curve does not enter the second quadrant.
    """
    maximum = -math.inf
    for index in range(H_A_per_m.size - 1):
        h0 = float(H_A_per_m[index])
        b0 = float(B_T[index])
        dh = float(H_A_per_m[index + 1] - H_A_per_m[index])
        db = float(B_T[index + 1] - B_T[index])
        candidates = [0.0, 1.0]
        if dh != 0.0:
            candidates.append(-h0 / dh)
        if db != 0.0:
            candidates.append(-b0 / db)
        denominator = 2.0 * dh * db
        if denominator != 0.0:
            candidates.append(-(dh * b0 + db * h0) / denominator)

        for fraction in candidates:
            if fraction < 0.0 or fraction > 1.0:
                continue
            field = h0 + fraction * dh
            flux_density = b0 + fraction * db
            if field <= 0.0 and flux_density >= 0.0:
                maximum = max(maximum, -field * flux_density)

    if not math.isfinite(maximum):
        raise ValueError(
            "The averaged curve does not contain a second-quadrant B(H) segment."
        )
    return maximum


def compute_properties(
    field_T: np.ndarray, polarization_T: np.ndarray, demag_factor: float
) -> dict[str, float]:
    """Compute external, internal, and energy-product properties from an average curve.

    Args:
        field_T: External applied field represented as ``mu0*H_ext`` in tesla.
        polarization_T: Parallel magnetic polarization in tesla.
        demag_factor: Effective scalar demagnetization factor.

    Returns:
        Scalar property mapping in SI units.

    Raises:
        ValueError: If the demagnetization factor or curve crossings are invalid.
    """
    if not math.isfinite(demag_factor) or demag_factor < 0.0 or demag_factor > 1.0:
        raise ValueError("Demagnetization factor must lie in the interval [0, 1].")

    coercive_field_external_T = abs(interpolate_at(polarization_T, field_T, 0.0))
    remanent_polarization_external_T = interpolate_at(field_T, polarization_T, 0.0)

    internal_field_T = field_T - demag_factor * polarization_T
    internal_field_A_per_m = internal_field_T / MU0
    magnetization_A_per_m = polarization_T / MU0
    coercive_field_internal_A_per_m = abs(
        interpolate_at(magnetization_A_per_m, internal_field_A_per_m, 0.0)
    )
    remanent_magnetization_internal_A_per_m = interpolate_at(
        internal_field_A_per_m, magnetization_A_per_m, 0.0
    )

    magnetic_flux_density_T = internal_field_T + polarization_T
    bhmax_J_per_m3 = maximum_energy_product(
        internal_field_A_per_m, magnetic_flux_density_T
    )
    return {
        "mu0_Hc_external_T": coercive_field_external_T,
        "J_remanence_external_T": remanent_polarization_external_T,
        "Hc_internal_A_per_m": coercive_field_internal_A_per_m,
        "Mr_internal_A_per_m": remanent_magnetization_internal_A_per_m,
        "BHmax_J_per_m3": bhmax_J_per_m3,
    }


def write_curve_statistics(
    path: Path,
    field_T: np.ndarray,
    polarization_stack_T: np.ndarray,
) -> None:
    """Write the ensemble mean and spread on the common field grid.

    Args:
        path: Destination CSV path.
        field_T: Common external-field grid.
        polarization_stack_T: Polarization array with one row per structure.
    """
    mean = np.mean(polarization_stack_T, axis=0)
    standard_deviation = np.std(polarization_stack_T, axis=0, ddof=0)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("B_ext_T", "J_mean_T", "J_std_T", "structure_count"))
        for field, average, spread in zip(
            field_T, mean, standard_deviation, strict=True
        ):
            writer.writerow(
                (
                    f"{field:.17g}",
                    f"{average:.17g}",
                    f"{spread:.17g}",
                    polarization_stack_T.shape[0],
                )
            )


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    """Write one self-contained material-point summary row.

    Args:
        path: Destination CSV path.
        summary: Ordered scalar and provenance mapping.
    """
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)


def main() -> None:
    """Average structure curves and write isolated material-point results."""
    args = parse_args()
    run_directory = args.run_dir.resolve()
    metadata_path = run_directory / "run_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Run metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    curve_paths = sorted(run_directory.glob("structure_*/hyst_isotrop/isotrop.mh"))
    expected_count = int(metadata["structure_count"])
    if len(curve_paths) != expected_count:
        raise ValueError(
            f"Found {len(curve_paths)} completed curves, expected {expected_count}."
        )

    curves = [load_mh(path) for path in curve_paths]
    common_field_T, polarization_stack_T = common_grid_stack(curves)
    average_polarization_T = np.mean(polarization_stack_T, axis=0)
    properties = compute_properties(
        common_field_T, average_polarization_T, args.demag_factor
    )

    curve_output = run_directory / "ensemble_curve.csv"
    summary_output = run_directory / "summary.csv"
    analysis_metadata_output = run_directory / "analysis_metadata.json"
    write_curve_statistics(curve_output, common_field_T, polarization_stack_T)

    sample = metadata["sample"]
    summary: dict[str, Any] = {
        "sample_id": sample["sample_id"],
        "source_index": sample["source_index"],
        "Ms_A_per_m": f"{sample['Ms_A_per_m']:.17g}",
        "Js_T": f"{sample['Js_T']:.17g}",
        "A_J_per_m": f"{sample['A_J_per_m']:.17g}",
        "K1_J_per_m3": f"{sample['K1_J_per_m3']:.17g}",
        "structure_count": len(curves),
        "field_point_count": common_field_T.size,
        "demag_factor": f"{args.demag_factor:.17g}",
        **{key: f"{value:.17g}" for key, value in properties.items()},
        "workflow_commit": metadata.get("workflow_commit") or "",
        "solver_commit": metadata.get("solver_commit") or "",
        "slurm_job_id": metadata.get("slurm_job_id") or "",
        "slurm_array_task_id": metadata.get("slurm_array_task_id") or "",
    }
    write_summary(summary_output, summary)

    analysis_metadata = {
        "schema_version": 1,
        "sample_id": sample["sample_id"],
        "curve_inputs": [str(path) for path in curve_paths],
        "curve_output": str(curve_output),
        "summary_output": str(summary_output),
        "structure_count": len(curves),
        "common_field_point_count": int(common_field_T.size),
        "demag_factor": args.demag_factor,
        "averaging": "linear interpolation onto the first curve's unique overlapping external-field grid",
        "bhmax": "piecewise-linear internal B(H), maximum -H*B where H <= 0 and B >= 0",
    }
    analysis_metadata_output.write_text(
        json.dumps(analysis_metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Analyzed material point: {sample['sample_id']}")
    print(f"Structures: {len(curves)}")
    print(f"Common field points: {common_field_T.size}")
    print(f"Summary: {summary_output}")


if __name__ == "__main__":
    main()
