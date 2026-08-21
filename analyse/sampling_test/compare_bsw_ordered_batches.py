"""Test ordered BSW batches against linear- and log-uniform proposals."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import compare_linear_and_log_uniform_sampling as mixed_test  # noqa: E402
import test_bsw_sampling_distribution as linear_test  # noqa: E402


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent
LINEAR_SAMPLE_COUNT = 8_008
LOG_SAMPLE_COUNT = 4_004
EXPECTED_BATCHES = ("346982", "347431", "348612")

plt.rcParams.update({"font.size": 14})


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Split the ordered BSW dataset into its first 8,008 and final "
            "4,004 rows and compare each subset with accepted linear- and "
            "log-uniform reference samples."
        )
    )
    parser.add_argument("--input", type=Path, default=linear_test.DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--permutations", type=int, default=99)
    parser.add_argument("--directions", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


def load_batch_ids(csv_path: Path) -> np.ndarray:
    """Load Slurm batch identifiers in the stored CSV row order.

    Args:
        csv_path: Path to the collected BSW CSV file.

    Returns:
        One batch identifier per data row.

    Raises:
        ValueError: If a filepath does not encode a batch identifier.
    """
    reader = csv.DictReader(linear_test.iter_data_lines(csv_path))
    if "filepath" not in (reader.fieldnames or []):
        raise ValueError("The BSW CSV does not contain a filepath column.")

    batch_ids: list[str] = []
    for row_number, row in enumerate(reader, start=1):
        filepath = row.get("filepath", "")
        path_parts = Path(filepath).parts
        if len(path_parts) < 2 or "_" not in path_parts[1]:
            raise ValueError(
                f"Cannot extract a batch identifier from row {row_number}: "
                f"{filepath!r}"
            )
        batch_ids.append(path_parts[1].split("_", maxsplit=1)[0])
    return np.asarray(batch_ids, dtype=str)


def validate_ordered_batches(batch_ids: np.ndarray) -> None:
    """Validate the expected 4,004 + 4,004 + 4,004 row ordering.

    Args:
        batch_ids: Batch identifier for every stored BSW row.

    Raises:
        ValueError: If counts, order, or identifiers differ from expectations.
    """
    expected_total = LINEAR_SAMPLE_COUNT + LOG_SAMPLE_COUNT
    if batch_ids.size != expected_total:
        raise ValueError(
            f"Expected {expected_total} BSW rows, found {batch_ids.size}."
        )

    expected = np.concatenate(
        (
            np.full(LOG_SAMPLE_COUNT, EXPECTED_BATCHES[0]),
            np.full(LOG_SAMPLE_COUNT, EXPECTED_BATCHES[1]),
            np.full(LOG_SAMPLE_COUNT, EXPECTED_BATCHES[2]),
        )
    )
    mismatch_indices = np.flatnonzero(batch_ids != expected)
    if mismatch_indices.size:
        first_mismatch = int(mismatch_indices[0])
        raise ValueError(
            "Unexpected BSW batch ordering at one-based row "
            f"{first_mismatch + 1}: expected {expected[first_mismatch]}, "
            f"found {batch_ids[first_mismatch]}."
        )


def slice_samples(
    samples: dict[str, np.ndarray],
    start: int,
    stop: int,
) -> dict[str, np.ndarray]:
    """Return the same row slice for every sample quantity.

    Args:
        samples: Mapping of sample quantities to equally sized arrays.
        start: Inclusive zero-based start index.
        stop: Exclusive zero-based stop index.

    Returns:
        Mapping containing sliced sample arrays.
    """
    return {quantity: values[start:stop] for quantity, values in samples.items()}


def comparison_results(
    subset_name: str,
    row_start: int,
    row_stop: int,
    expected_model: str,
    observed: dict[str, np.ndarray],
    model_name: str,
    reference: dict[str, np.ndarray],
    proposal_seed: int,
    proposal_count: int,
    alpha: float,
    permutation_count: int,
    direction_count: int,
) -> dict[str, object]:
    """Calculate marginal and joint tests for one subset-model pairing.

    Args:
        subset_name: Human-readable BSW subset identifier.
        row_start: First one-based CSV row in the subset.
        row_stop: Last one-based CSV row in the subset.
        expected_model: Proposal law inferred from BSW provenance.
        observed: BSW subset arrays.
        model_name: Reference proposal law being tested.
        reference: Accepted synthetic reference arrays.
        proposal_seed: Seed used to generate the reference.
        proposal_count: Number of proposals consumed by rejection sampling.
        alpha: Family-wise significance level.
        permutation_count: Number of random label permutations.
        direction_count: Number of sliced-Wasserstein directions.

    Returns:
        Mapping containing marginal and joint statistical results.
    """
    marginal = linear_test.calculate_marginal_tests(observed, reference, alpha)
    joint = linear_test.calculate_global_permutation_test(
        observed,
        reference,
        proposal_seed + 10_000,
        permutation_count,
        direction_count,
    )
    return {
        "subset": subset_name,
        "row_start": row_start,
        "row_stop": row_stop,
        "expected_model": expected_model,
        "model": model_name,
        "sample_count": observed["Ms"].size,
        "proposal_seed": proposal_seed,
        "proposal_count": proposal_count,
        "acceptance_rate": observed["Ms"].size / proposal_count,
        "marginal": marginal,
        "joint_statistic": joint[0],
        "joint_p_value": joint[1],
        "joint_reject": int(joint[1] < alpha),
    }


def write_results_csv(
    output_path: Path,
    results: list[dict[str, object]],
    alpha: float,
    permutation_count: int,
    direction_count: int,
) -> None:
    """Write all ordered-batch statistical comparisons to one CSV file.

    Args:
        output_path: Destination CSV path.
        results: Subset-model comparison results.
        alpha: Family-wise significance level.
        permutation_count: Number of label permutations.
        direction_count: Number of sliced-Wasserstein directions.
    """
    fieldnames = (
        "subset",
        "row_start",
        "row_stop",
        "expected_model",
        "reference_model",
        "sample_count",
        "proposal_seed",
        "proposal_count",
        "acceptance_rate",
        "section",
        "quantity",
        "metric",
        "statistic",
        "p_value",
        "p_value_holm",
        "reject_at_alpha",
        "notes",
    )
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            common = {
                "subset": result["subset"],
                "row_start": result["row_start"],
                "row_stop": result["row_stop"],
                "expected_model": result["expected_model"],
                "reference_model": result["model"],
                "sample_count": result["sample_count"],
                "proposal_seed": result["proposal_seed"],
                "proposal_count": result["proposal_count"],
                "acceptance_rate": result["acceptance_rate"],
            }
            marginal = result["marginal"]
            if not isinstance(marginal, list):
                raise TypeError("Expected marginal results to be a list.")
            for marginal_result in marginal:
                writer.writerow(
                    {
                        **common,
                        "section": "marginal_ks",
                        "quantity": marginal_result["quantity"],
                        "metric": "two_sample_KS",
                        "statistic": marginal_result["statistic"],
                        "p_value": marginal_result["p_value"],
                        "p_value_holm": marginal_result["p_value_holm"],
                        "reject_at_alpha": marginal_result["reject_at_alpha"],
                        "notes": (
                            f"alpha={alpha:g}; Holm correction across five tests"
                        ),
                    }
                )
            writer.writerow(
                {
                    **common,
                    "section": "joint_distribution",
                    "quantity": "Js:A:K1",
                    "metric": "sliced_wasserstein_permutation",
                    "statistic": result["joint_statistic"],
                    "p_value": result["joint_p_value"],
                    "reject_at_alpha": result["joint_reject"],
                    "notes": (
                        f"alpha={alpha:g}; permutations={permutation_count}; "
                        f"directions={direction_count}"
                    ),
                }
            )


def index_marginal_results(
    result: dict[str, object],
) -> dict[str, dict[str, float | str | int]]:
    """Index one comparison's marginal tests by quantity.

    Args:
        result: Subset-model comparison result.

    Returns:
        Mapping from quantity to its marginal test result.

    Raises:
        TypeError: If the stored marginal result has an unexpected type.
    """
    marginal = result["marginal"]
    if not isinstance(marginal, list):
        raise TypeError("Expected marginal results to be a list.")
    return {
        str(item["quantity"]): item
        for item in marginal
        if isinstance(item, dict)
    }


def plot_ordered_comparison(
    output_path: Path,
    complete_sample: dict[str, np.ndarray],
    linear_subset: dict[str, np.ndarray],
    log_subset: dict[str, np.ndarray],
    references: dict[str, dict[str, np.ndarray]],
    results: list[dict[str, object]],
) -> None:
    """Plot intrinsic ECDFs for both ordered BSW subsets and reference laws.

    Args:
        output_path: Destination PNG path.
        complete_sample: Complete 12,012-row BSW sample.
        linear_subset: First 8,008 BSW rows.
        log_subset: Final 4,004 BSW rows.
        references: Synthetic reference arrays indexed by subset and model.
        results: Statistical results for plot annotations.
    """
    panels = (
        ("Ms", 1.0e-6, r"$M_s$ (MA/m)"),
        ("A", 1.0e12, r"$A$ (pJ/m)"),
        ("K1", 1.0e-6, r"$K_1$ (MJ/m$^3$)"),
    )
    subset_specs = (
        (
            "first_8008",
            linear_subset,
            "BSW rows 1–8,008 | batches 346982 + 347431 | expected linear",
        ),
        (
            "last_4004",
            log_subset,
            "BSW rows 8,009–12,012 | batch 348612 | expected log",
        ),
    )
    result_index = {
        (str(result["subset"]), str(result["model"])): result
        for result in results
    }

    figure, axes = plt.subplots(2, 3, figsize=(16, 9.5), sharey=True)
    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.115,
        top=0.75,
        hspace=0.50,
        wspace=0.24,
    )
    figure.suptitle(
        "Ordered BSW batches recover their separate proposal laws",
        fontsize=20,
        fontweight="semibold",
        y=0.97,
    )
    figure.text(
        0.5,
        0.905,
        (
            "Observed subsets compared with independent accepted references "
            r"using identical bounds and $l_A,l_K \geq 1$ nm"
        ),
        ha="center",
    )

    for row_index, (subset_name, observed, row_caption) in enumerate(subset_specs):
        figure.text(
            0.075,
            0.785 - row_index * 0.38,
            row_caption,
            fontweight="semibold",
        )
        for column_index, (quantity, scale, x_label) in enumerate(panels):
            axis = axes[row_index, column_index]
            series = (
                (observed, "BSW subset", "#202020", "-", 2.6),
                (
                    complete_sample,
                    "All BSW rows",
                    "#C43D3D",
                    "-.",
                    2.4,
                ),
                (
                    references[f"{subset_name}_linear"],
                    "Linear reference",
                    "#D97928",
                    "--",
                    2.2,
                ),
                (
                    references[f"{subset_name}_log"],
                    "Log reference",
                    "#3A8B62",
                    ":",
                    2.4,
                ),
            )
            for samples, label, color, line_style, line_width in series:
                x_values, y_values = linear_test.empirical_cdf(
                    samples[quantity] * scale
                )
                axis.plot(
                    x_values,
                    y_values,
                    color=color,
                    linestyle=line_style,
                    linewidth=line_width,
                    label=label,
                )

            linear_result = index_marginal_results(
                result_index[(subset_name, "linear")]
            )[quantity]
            log_result = index_marginal_results(
                result_index[(subset_name, "log")]
            )[quantity]
            axis.text(
                0.025,
                0.965,
                (
                    f"linear: D={float(linear_result['statistic']):.3f}, "
                    f"Holm p={linear_test.format_p_value(float(linear_result['p_value_holm']))}\n"
                    f"log: D={float(log_result['statistic']):.3f}, "
                    f"Holm p={linear_test.format_p_value(float(log_result['p_value_holm']))}"
                ),
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=12.5,
            )
            axis.set_xlabel(x_label)
            axis.set_ylabel("Empirical cumulative probability")
            axis.set_ylim(0.0, 1.02)
            axis.grid(color="#B0B0B0", linestyle=":", linewidth=0.8, alpha=0.7)
            axis.set_axisbelow(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.845),
    )
    figure.text(
        0.5,
        0.025,
        (
            "Smaller KS D indicates closer marginal agreement; Holm p-values "
            "control the five tests within each subset-model comparison."
        ),
        ha="center",
        fontsize=12.5,
    )
    figure.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def print_summary(results: list[dict[str, object]]) -> None:
    """Print a compact comparison summary.

    Args:
        results: Subset-model comparison results.
    """
    for result in results:
        marginal = result["marginal"]
        if not isinstance(marginal, list):
            raise TypeError("Expected marginal results to be a list.")
        rejection_count = sum(
            int(item["reject_at_alpha"])
            for item in marginal
            if isinstance(item, dict)
        )
        print(
            f"{result['subset']} vs {result['model']}: "
            f"marginal_rejections={rejection_count}/5; "
            f"joint_SW={float(result['joint_statistic']):.8f}; "
            f"joint_p={float(result['joint_p_value']):.6g}"
        )


def main() -> None:
    """Run ordered-batch provenance tests and write their outputs."""
    args = parse_args()
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one.")

    observed = linear_test.load_bsw_samples(args.input)
    linear_test.validate_bsw_samples(observed)
    batch_ids = load_batch_ids(args.input)
    validate_ordered_batches(batch_ids)

    linear_subset = slice_samples(observed, 0, LINEAR_SAMPLE_COUNT)
    log_subset = slice_samples(observed, LINEAR_SAMPLE_COUNT, batch_ids.size)
    subset_specs = (
        ("first_8008", 1, LINEAR_SAMPLE_COUNT, "linear", linear_subset),
        (
            "last_4004",
            LINEAR_SAMPLE_COUNT + 1,
            LINEAR_SAMPLE_COUNT + LOG_SAMPLE_COUNT,
            "log",
            log_subset,
        ),
    )

    references: dict[str, dict[str, np.ndarray]] = {}
    results: list[dict[str, object]] = []
    for subset_index, (
        subset_name,
        row_start,
        row_stop,
        expected_model,
        subset,
    ) in enumerate(subset_specs):
        linear_seed = args.seed + 2 * subset_index
        log_seed = linear_seed + 1
        linear_reference, linear_proposals = (
            linear_test.sample_conditioned_distribution(
                subset["Ms"].size,
                linear_seed,
                args.batch_size,
            )
        )
        log_reference, log_proposals = (
            mixed_test.sample_log_uniform_conditioned_distribution(
                subset["Ms"].size,
                log_seed,
                args.batch_size,
            )
        )
        references[f"{subset_name}_linear"] = linear_reference
        references[f"{subset_name}_log"] = log_reference
        results.append(
            comparison_results(
                subset_name,
                row_start,
                row_stop,
                expected_model,
                subset,
                "linear",
                linear_reference,
                linear_seed,
                linear_proposals,
                args.alpha,
                args.permutations,
                args.directions,
            )
        )
        results.append(
            comparison_results(
                subset_name,
                row_start,
                row_stop,
                expected_model,
                subset,
                "log",
                log_reference,
                log_seed,
                log_proposals,
                args.alpha,
                args.permutations,
                args.directions,
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "bsw_ordered_batch_distribution_test.csv"
    png_path = args.output_dir / "bsw_ordered_batch_ecdf_comparison.png"
    write_results_csv(
        csv_path,
        results,
        args.alpha,
        args.permutations,
        args.directions,
    )
    plot_ordered_comparison(
        png_path,
        observed,
        linear_subset,
        log_subset,
        references,
        results,
    )

    print("Validated ordered batches: 346982 (4004), 347431 (4004), 348612 (4004)")
    print_summary(results)
    print(f"Wrote statistical results: {csv_path}")
    print(f"Wrote ECDF comparison: {png_path}")


if __name__ == "__main__":
    main()
