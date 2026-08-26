"""Project production compute from the completed-point runtime distribution."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from plot_runtime_correlations import load_records, record_values


@dataclass(frozen=True)
class RuntimeBin:
    """One interpretable aggregate-runtime interval."""

    label: str
    lower_minutes: float
    upper_minutes: float


@dataclass(frozen=True)
class BinProjection:
    """Observed and projected quantities for one runtime interval."""

    runtime_bin: RuntimeBin
    observed_count: int
    observed_probability: float
    observed_mean_minutes: float | None
    projected_count: float
    projected_gpu_hours: float


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Project the 8,008-point linear BSW batch from runtime bins."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=project_root / "outputs" / "bsw_full12012_h2_tom",
        help="Directory containing bsw_*/run_metadata.json files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent
        / "runtime_projection_linear8008_interim.csv",
        help="Destination CSV file.",
    )
    parser.add_argument(
        "--target-points",
        type=int,
        default=8008,
        help="Number of points in the linear-uniform BSW batch.",
    )
    parser.add_argument(
        "--log-points",
        type=int,
        default=4004,
        help="Number of points in the unobserved log-uniform BSW batch.",
    )
    parser.add_argument(
        "--gpus",
        type=int,
        default=56,
        help="GPU count used for the ideal work-conserving walltime conversion.",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=10_000,
        help="Number of non-parametric bootstrap replicates.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20_260_823,
        help="Random seed for reproducible bootstrap resampling.",
    )
    return parser.parse_args()


def runtime_bins() -> tuple[RuntimeBin, ...]:
    """Return the fixed, human-readable runtime intervals.

    Returns:
        Runtime intervals covering all non-negative runtimes.
    """
    return (
        RuntimeBin("very_fast", 0.0, 30.0),
        RuntimeBin("fast", 30.0, 60.0),
        RuntimeBin("medium", 60.0, 120.0),
        RuntimeBin("slow", 120.0, 180.0),
        RuntimeBin("very_slow", 180.0, 240.0),
        RuntimeBin("resume_range", 240.0, float("inf")),
    )


def validate_inputs(
    runtime_minutes: np.ndarray,
    target_points: int,
    log_points: int,
    gpu_count: int,
    bootstrap_replicates: int,
) -> None:
    """Validate projection inputs.

    Args:
        runtime_minutes: Completed-point runtimes in minutes.
        target_points: Size of the observed-proposal target batch.
        log_points: Size of the unobserved log-proposal batch.
        gpu_count: GPU count used for ideal walltime conversion.
        bootstrap_replicates: Number of bootstrap replicates.

    Raises:
        ValueError: If an input is empty, invalid, or non-positive where required.
    """
    if runtime_minutes.size == 0:
        raise ValueError("At least one completed runtime is required.")
    if not np.all(np.isfinite(runtime_minutes)) or np.any(runtime_minutes < 0.0):
        raise ValueError("Runtime observations must be finite and non-negative.")
    if target_points <= 0 or log_points <= 0:
        raise ValueError("Target batch sizes must be positive.")
    if gpu_count <= 0:
        raise ValueError("GPU count must be positive.")
    if bootstrap_replicates <= 0:
        raise ValueError("Bootstrap replicate count must be positive.")


def project_bins(
    runtime_minutes: np.ndarray,
    target_points: int,
) -> list[BinProjection]:
    """Project fixed runtime bins to a target batch size.

    Args:
        runtime_minutes: Completed-point runtimes in minutes.
        target_points: Number of target material points.

    Returns:
        Observed and projected quantities for every runtime interval.
    """
    projections: list[BinProjection] = []
    for runtime_bin in runtime_bins():
        in_bin = (runtime_minutes >= runtime_bin.lower_minutes) & (
            runtime_minutes < runtime_bin.upper_minutes
        )
        bin_values = runtime_minutes[in_bin]
        observed_count = int(bin_values.size)
        probability = observed_count / runtime_minutes.size
        mean_minutes = float(np.mean(bin_values)) if observed_count else None
        projected_count = target_points * probability
        projected_gpu_hours = (
            projected_count * mean_minutes / 60.0
            if mean_minutes is not None
            else 0.0
        )
        projections.append(
            BinProjection(
                runtime_bin=runtime_bin,
                observed_count=observed_count,
                observed_probability=probability,
                observed_mean_minutes=mean_minutes,
                projected_count=projected_count,
                projected_gpu_hours=projected_gpu_hours,
            )
        )
    return projections


def bootstrap_gpu_hours(
    runtime_minutes: np.ndarray,
    target_points: int,
    replicate_count: int,
    seed: int,
    chunk_size: int = 250,
) -> np.ndarray:
    """Bootstrap projected GPU-hours without allocating all resamples at once.

    Args:
        runtime_minutes: Completed-point runtimes in minutes.
        target_points: Number of target material points.
        replicate_count: Number of bootstrap replicates.
        seed: Reproducible random-number seed.
        chunk_size: Maximum number of resamples held in one temporary array.

    Returns:
        Projected GPU-hours for each bootstrap replicate.

    Raises:
        ValueError: If the chunk size is non-positive.
    """
    if chunk_size <= 0:
        raise ValueError("Bootstrap chunk size must be positive.")

    generator = np.random.default_rng(seed)
    projected_gpu_hours = np.empty(replicate_count, dtype=float)
    for start in range(0, replicate_count, chunk_size):
        stop = min(start + chunk_size, replicate_count)
        indices = generator.integers(
            0,
            runtime_minutes.size,
            size=(stop - start, runtime_minutes.size),
        )
        resampled_means = np.mean(runtime_minutes[indices], axis=1)
        projected_gpu_hours[start:stop] = target_points * resampled_means / 60.0
    return projected_gpu_hours


def format_optional(value: float | None, digits: int = 6) -> str:
    """Format an optional floating-point value for CSV output.

    Args:
        value: Numeric value or None.
        digits: Number of decimal places.

    Returns:
        Formatted value, or an empty string for None.
    """
    return "" if value is None else f"{value:.{digits}f}"


def write_projection_csv(
    output_path: Path,
    runtime_minutes: np.ndarray,
    projections: list[BinProjection],
    target_points: int,
    log_points: int,
    gpu_count: int,
    bootstrap_replicates: int,
    bootstrap_seed: int,
    bootstrap_values: np.ndarray,
) -> None:
    """Write classwise and aggregate projection results.

    Args:
        output_path: Destination CSV file.
        runtime_minutes: Completed-point runtimes in minutes.
        projections: Runtime-bin projections.
        target_points: Size of the linear-uniform target batch.
        log_points: Size of the unobserved log-uniform batch.
        gpu_count: GPU count used for ideal walltime conversion.
        bootstrap_replicates: Number of bootstrap replicates.
        bootstrap_seed: Bootstrap random-number seed.
        bootstrap_values: Bootstrap distribution of projected GPU-hours.
    """
    point_gpu_hours = target_points * float(np.mean(runtime_minutes)) / 60.0
    percentiles = np.quantile(bootstrap_values, [0.05, 0.5, 0.95])
    ideal_days = percentiles / gpu_count / 24.0
    fields = (
        "row_type",
        "class_label",
        "lower_minutes",
        "upper_minutes",
        "observed_count",
        "observed_probability",
        "observed_mean_minutes",
        "projected_count",
        "projected_gpu_hours",
        "bootstrap_p05_gpu_hours",
        "bootstrap_p50_gpu_hours",
        "bootstrap_p95_gpu_hours",
        "ideal_p05_days_at_56_gpus",
        "ideal_p50_days_at_56_gpus",
        "ideal_p95_days_at_56_gpus",
        "bootstrap_replicates",
        "bootstrap_seed",
        "note",
    )

    rows: list[dict[str, str | int]] = []
    for projection in projections:
        upper_minutes = (
            None
            if not np.isfinite(projection.runtime_bin.upper_minutes)
            else projection.runtime_bin.upper_minutes
        )
        rows.append(
            {
                "row_type": "runtime_class",
                "class_label": projection.runtime_bin.label,
                "lower_minutes": format_optional(
                    projection.runtime_bin.lower_minutes, 1
                ),
                "upper_minutes": format_optional(upper_minutes, 1),
                "observed_count": projection.observed_count,
                "observed_probability": f"{projection.observed_probability:.9f}",
                "observed_mean_minutes": format_optional(
                    projection.observed_mean_minutes
                ),
                "projected_count": f"{projection.projected_count:.6f}",
                "projected_gpu_hours": f"{projection.projected_gpu_hours:.6f}",
                "note": "Half-open interval [lower, upper); final interval is open-ended.",
            }
        )

    rows.extend(
        [
            {
                "row_type": "linear_batch_total",
                "class_label": "accepted_linear_uniform_batch",
                "observed_count": int(runtime_minutes.size),
                "observed_probability": "1.000000000",
                "observed_mean_minutes": f"{np.mean(runtime_minutes):.6f}",
                "projected_count": f"{target_points:.6f}",
                "projected_gpu_hours": f"{point_gpu_hours:.6f}",
                "bootstrap_p05_gpu_hours": f"{percentiles[0]:.6f}",
                "bootstrap_p50_gpu_hours": f"{percentiles[1]:.6f}",
                "bootstrap_p95_gpu_hours": f"{percentiles[2]:.6f}",
                "ideal_p05_days_at_56_gpus": f"{ideal_days[0]:.6f}",
                "ideal_p50_days_at_56_gpus": f"{ideal_days[1]:.6f}",
                "ideal_p95_days_at_56_gpus": f"{ideal_days[2]:.6f}",
                "bootstrap_replicates": bootstrap_replicates,
                "bootstrap_seed": bootstrap_seed,
                "note": (
                    "Interim completed-case projection; timeout and resume censoring "
                    "is not corrected."
                ),
            },
            {
                "row_type": "unresolved_log_batch",
                "class_label": "accepted_log_uniform_batch",
                "projected_count": f"{log_points:.6f}",
                "note": (
                    "No numerical runtime projection: current completed production "
                    "cohort represents the ordered linear-uniform batch."
                ),
            },
            {
                "row_type": "full_campaign",
                "class_label": "mixed_12012_point_campaign",
                "projected_count": f"{target_points + log_points:.6f}",
                "note": (
                    "Total GPU-hours remain G_linear + G_log; G_log is unresolved."
                ),
            },
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Load runtimes, calculate the projection, and write the result table."""
    args = parse_args()
    records = load_records(args.input_root.resolve())
    runtime_minutes = record_values(records, "runtime_minutes")
    validate_inputs(
        runtime_minutes,
        args.target_points,
        args.log_points,
        args.gpus,
        args.bootstrap_replicates,
    )
    projections = project_bins(runtime_minutes, args.target_points)
    bootstrap_values = bootstrap_gpu_hours(
        runtime_minutes,
        args.target_points,
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    write_projection_csv(
        args.output.resolve(),
        runtime_minutes,
        projections,
        args.target_points,
        args.log_points,
        args.gpus,
        args.bootstrap_replicates,
        args.bootstrap_seed,
        bootstrap_values,
    )

    point_gpu_hours = args.target_points * float(np.mean(runtime_minutes)) / 60.0
    percentiles = np.quantile(bootstrap_values, [0.05, 0.5, 0.95])
    ideal_days = percentiles / args.gpus / 24.0
    print(f"Completed observations: {runtime_minutes.size}")
    print(f"Projected linear-batch GPU-hours: {point_gpu_hours:.3f}")
    print(
        "Bootstrap 90% GPU-hour interval: "
        f"{percentiles[0]:.3f}--{percentiles[2]:.3f}"
    )
    print(
        f"Ideal {args.gpus}-GPU duration, bootstrap median: "
        f"{ideal_days[1]:.3f} days"
    )
    print(f"Wrote projection: {args.output.resolve()}")


if __name__ == "__main__":
    main()
