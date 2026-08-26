"""Plot the parameter-independent runtime distribution for production points."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 14})

EXPECTED_SAMPLE_COUNT = 1000
RESUME_1_START = datetime(2026, 8, 23, tzinfo=UTC)
RESUME_2_START = datetime(2026, 8, 23, 20, tzinfo=UTC)
RESUME_3_START = datetime(2026, 8, 24, tzinfo=UTC)
STAGE_ORDER = ("initial", "resume_1", "resume_2", "resume_3")
STAGE_LABELS = {
    "initial": "Last invocation: initial run",
    "resume_1": "Last invocation: resume 1",
    "resume_2": "Last invocation: resume 2",
    "resume_3": "Last invocation: resume 3",
}
STAGE_PRIOR_MINUTES = {
    "initial": 0.0,
    "resume_1": 240.0,
    "resume_2": 360.0,
    "resume_3": 600.0,
}
STAGE_COLOURS = ("#6baed6", "#fd8d3c", "#9e9ac8", "#de2d26")
STAGE_HATCHES = ("", "//", "xx", "\\\\")
ELAPSED_PATTERN = re.compile(
    r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s+(\S+)"
)


@dataclass(frozen=True)
class HistoricalRuntimeRecord:
    """One material point's last invocation and historical runtime proxy."""

    sample_id: str
    stage: str
    last_attempt_minutes: float
    assumed_prior_minutes: float
    historical_proxy_minutes: float


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Create a histogram of completed ten-structure runtimes."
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
        / "runtime_histogram_production_historical_proxy.png",
        help="Destination PNG file.",
    )
    return parser.parse_args()


def parse_elapsed_minutes(path: Path) -> float:
    """Parse the GNU-time elapsed wall-clock field.

    Args:
        path: Path to one ``runner_time.txt`` file.

    Returns:
        Last invocation wall-clock duration in minutes.

    Raises:
        ValueError: If the elapsed field is missing or malformed.
    """
    match = ELAPSED_PATTERN.search(path.read_text(encoding="utf-8"))
    if match is None:
        raise ValueError(f"Missing elapsed wall-clock field: {path}")
    fields = match.group(1).split(":")
    if len(fields) == 2:
        hours = 0.0
        minutes, seconds = fields
    elif len(fields) == 3:
        hours, minutes, seconds = fields
    else:
        raise ValueError(f"Malformed elapsed wall-clock field: {path}")
    elapsed_minutes = float(hours) * 60.0 + float(minutes) + float(seconds) / 60.0
    if not np.isfinite(elapsed_minutes) or elapsed_minutes < 0.0:
        raise ValueError(f"Invalid elapsed wall-clock field: {path}")
    return elapsed_minutes


def invocation_stage(started_at_utc: str) -> str:
    """Classify the last invocation in the documented production sequence.

    Args:
        started_at_utc: ISO-8601 timestamp from ``run_metadata.json``.

    Returns:
        Campaign-specific invocation-stage label.
    """
    started_at = datetime.fromisoformat(started_at_utc)
    if started_at < RESUME_1_START:
        return "initial"
    if started_at < RESUME_2_START:
        return "resume_1"
    if started_at < RESUME_3_START:
        return "resume_2"
    return "resume_3"


def load_historical_runtime_records(input_root: Path) -> list[HistoricalRuntimeRecord]:
    """Load last-attempt timings and construct the historical wall-clock proxy.

    Args:
        input_root: Directory containing one subdirectory per material point.

    Returns:
        Records sorted by material-point identifier.

    Raises:
        ValueError: If the expected 1,000-point production snapshot is incomplete.
    """
    records = []
    for sample_directory in sorted(input_root.glob("bsw_*")):
        metadata_path = sample_directory / "run_metadata.json"
        runner_time_path = sample_directory / "runner_time.txt"
        if not metadata_path.is_file() or not runner_time_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        sample_id = str(metadata["sample"]["sample_id"])
        stage = invocation_stage(str(metadata["started_at_utc"]))
        last_attempt_minutes = parse_elapsed_minutes(runner_time_path)
        assumed_prior_minutes = STAGE_PRIOR_MINUTES[stage]
        records.append(
            HistoricalRuntimeRecord(
                sample_id=sample_id,
                stage=stage,
                last_attempt_minutes=last_attempt_minutes,
                assumed_prior_minutes=assumed_prior_minutes,
                historical_proxy_minutes=(
                    assumed_prior_minutes + last_attempt_minutes
                ),
            )
        )
    if len(records) != EXPECTED_SAMPLE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLE_COUNT} runtime records, found {len(records)}."
        )
    return records


def create_histogram(
    records: list[HistoricalRuntimeRecord], output_path: Path
) -> None:
    """Create the parameter-independent historical wall-clock histogram.

    Args:
        records: Material-point wall-clock proxy records.
        output_path: Destination PNG file.

    Raises:
        ValueError: If reconstructed runtime values are empty or invalid.
    """
    runtime_minutes = np.asarray(
        [record.historical_proxy_minutes for record in records], dtype=np.float64
    )
    if runtime_minutes.size == 0:
        raise ValueError("At least one runtime observation is required.")
    if not np.all(np.isfinite(runtime_minutes)) or np.any(runtime_minutes < 0.0):
        raise ValueError("Runtime observations must be finite and non-negative.")

    minimum, first_quartile, median, third_quartile, maximum = np.quantile(
        runtime_minutes, [0.0, 0.25, 0.5, 0.75, 1.0]
    )
    mean = float(np.mean(runtime_minutes))

    figure, axis = plt.subplots(figsize=(11.5, 6.8), constrained_layout=True)
    stage_values = [
        np.asarray(
            [
                record.historical_proxy_minutes
                for record in records
                if record.stage == stage
            ],
            dtype=np.float64,
        )
        for stage in STAGE_ORDER
    ]
    bins = np.linspace(0.0, max(720.0, float(maximum) * 1.03), 37)
    _, _, containers = axis.hist(
        stage_values,
        bins=bins,
        stacked=True,
        color=STAGE_COLOURS,
        edgecolor="#08306b",
        linewidth=0.9,
        alpha=0.84,
        label=[
            f"{STAGE_LABELS[stage]} (n={values.size})"
            for stage, values in zip(STAGE_ORDER, stage_values, strict=True)
        ],
    )
    for container, hatch in zip(containers, STAGE_HATCHES, strict=True):
        for patch in container.patches:
            patch.set_hatch(hatch)
    axis.axvline(
        median,
        color="#252525",
        linestyle="-",
        linewidth=2.6,
        label=f"Median: {median:.1f} min",
    )
    axis.axvline(
        mean,
        color="#252525",
        linestyle="--",
        linewidth=2.6,
        label=f"Mean: {mean:.1f} min",
    )
    boundaries = (
        (240.0, "Initial cap: 240 min", "#2171b5", ":", "right"),
        (360.0, "After resume 1: 360 min", "#e6550d", "--", "left"),
        (600.0, "After resume 2: 600 min", "#756bb1", "-.", "center"),
    )
    for boundary, label, colour, line_style, alignment in boundaries:
        axis.axvline(
            boundary,
            color=colour,
            linestyle=line_style,
            linewidth=2.5,
        )
        axis.text(
            boundary,
            1.015,
            label,
            transform=axis.get_xaxis_transform(),
            color=colour,
            ha=alignment,
            va="bottom",
            fontweight="bold",
            fontsize=11,
        )
    axis.set_xlabel("Estimated historically consumed wall-clock time (min)")
    axis.set_ylabel("Material points per bin")
    axis.set_xlim(left=0.0, right=bins[-1])
    axis.grid(axis="y", color="#c8c8c8", linewidth=0.8, alpha=0.7)
    axis.set_axisbelow(True)
    axis.legend(loc="upper right", ncol=2, frameon=True, fontsize=11)

    statistics = (
        f"n = {runtime_minutes.size}\n"
        f"min = {minimum:.1f} min\n"
        f"Q1 = {first_quartile:.1f} min\n"
        f"median = {median:.1f} min\n"
        f"mean = {mean:.1f} min\n"
        f"Q3 = {third_quartile:.1f} min\n"
        f"max = {maximum:.1f} min"
    )
    axis.text(
        0.98,
        0.67,
        statistics,
        transform=axis.transAxes,
        ha="right",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "#777777", "alpha": 0.92},
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Load the terminal production snapshot and write the runtime histogram."""
    args = parse_args()
    records = load_historical_runtime_records(args.input_root.resolve())
    create_histogram(records, args.output.resolve())
    stage_counts = {
        stage: sum(record.stage == stage for record in records) for stage in STAGE_ORDER
    }
    print(
        f"Wrote {args.output.resolve()} using {len(records)} material points."
    )
    print(
        "Last-invocation stages: "
        + ", ".join(
            f"{stage}={stage_counts[stage]}" for stage in STAGE_ORDER
        )
    )


if __name__ == "__main__":
    main()
