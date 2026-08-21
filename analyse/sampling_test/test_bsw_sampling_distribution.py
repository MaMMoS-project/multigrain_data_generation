"""Validate the BSW rejection-sampling rule against the collected dataset."""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Iterator
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


MU0 = 4.0e-7 * math.pi
THRESHOLD_NM = 1.0
JS_BOUNDS_T = (0.1, 5.0)
A_BOUNDS_J_PER_M = (1.0e-13, 1.0e-11)
K1_BOUNDS_J_PER_M3 = (1.0e4, 1.0e7)
DEFAULT_INPUT = (
    Path(__file__).resolve().parents[2]
    / "intrinsic_parmater_samples"
    / "single_grain_cube_50nm_aligned.csv"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent

plt.rcParams.update({"font.size": 14})


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Compare the collected BSW intrinsic samples with an independent "
            "reproduction of the documented uniform proposal and rejection rule."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--permutations", type=int, default=99)
    parser.add_argument("--directions", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


def iter_data_lines(csv_path: Path) -> Iterator[str]:
    """Yield non-comment lines from a MaMMoS CSV file.

    Args:
        csv_path: Path to the MaMMoS CSV file.

    Yields:
        CSV lines that are not metadata comments.
    """
    with csv_path.open(encoding="utf-8", newline="") as stream:
        for line in stream:
            if not line.startswith("#"):
                yield line


def derived_quantities(
    saturation_magnetization: np.ndarray,
    exchange_stiffness: np.ndarray,
    anisotropy_constant: np.ndarray,
) -> dict[str, np.ndarray]:
    """Calculate saturation polarization and characteristic lengths.

    Args:
        saturation_magnetization: Saturation magnetization in A/m.
        exchange_stiffness: Exchange stiffness in J/m.
        anisotropy_constant: Uniaxial anisotropy constant in J/m^3.

    Returns:
        Derived arrays for saturation polarization and both lengths.
    """
    saturation_polarization = MU0 * saturation_magnetization
    exchange_length_nm = (
        np.sqrt(
            2.0
            * exchange_stiffness
            / (MU0 * saturation_magnetization**2)
        )
        * 1.0e9
    )
    anisotropy_length_nm = (
        np.sqrt(exchange_stiffness / anisotropy_constant) * 1.0e9
    )
    return {
        "Js": saturation_polarization,
        "l_A": exchange_length_nm,
        "l_K": anisotropy_length_nm,
    }


def load_bsw_samples(csv_path: Path) -> dict[str, np.ndarray]:
    """Load complete intrinsic triples from the collected BSW CSV file.

    Args:
        csv_path: Path to the collected MaMMoS CSV file.

    Returns:
        Mapping containing intrinsic and derived arrays.

    Raises:
        FileNotFoundError: If the source CSV is missing.
        ValueError: If required columns or valid values are missing.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    columns: dict[str, list[float]] = {"Ms": [], "A": [], "K1": []}
    reader = csv.DictReader(iter_data_lines(csv_path))
    missing_columns = set(columns) - set(reader.fieldnames or [])
    if missing_columns:
        raise ValueError(f"Missing intrinsic columns: {sorted(missing_columns)}")

    for row_number, row in enumerate(reader, start=2):
        for column in columns:
            raw_value = row.get(column, "")
            try:
                value = float(raw_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid {column} at data row {row_number}: {raw_value!r}"
                ) from exc
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"Expected positive finite {column} at data row {row_number}, "
                    f"got {value!r}"
                )
            columns[column].append(value)

    samples = {
        column: np.asarray(values, dtype=np.float64)
        for column, values in columns.items()
    }
    sample_counts = {column: values.size for column, values in samples.items()}
    if not sample_counts or len(set(sample_counts.values())) != 1:
        raise ValueError(f"Inconsistent intrinsic column lengths: {sample_counts}")
    if samples["Ms"].size == 0:
        raise ValueError("The BSW CSV contains no complete intrinsic samples.")

    samples.update(derived_quantities(samples["Ms"], samples["A"], samples["K1"]))
    return samples


def validate_bsw_samples(samples: dict[str, np.ndarray]) -> None:
    """Validate BSW samples against proposal bounds and acceptance constraints.

    Args:
        samples: Mapping containing intrinsic and derived BSW arrays.

    Raises:
        ValueError: If any sample violates a documented bound or constraint.
    """
    bounded_values = {
        "Js": (samples["Js"], JS_BOUNDS_T),
        "A": (samples["A"], A_BOUNDS_J_PER_M),
        "K1": (samples["K1"], K1_BOUNDS_J_PER_M3),
    }
    for quantity, (values, bounds) in bounded_values.items():
        lower, upper = bounds
        tolerance = max(abs(lower), abs(upper)) * 1.0e-12
        if np.any(values < lower - tolerance) or np.any(values > upper + tolerance):
            raise ValueError(
                f"Observed {quantity} values fall outside documented bounds {bounds}."
            )

    if np.any(samples["l_A"] < THRESHOLD_NM - 1.0e-10):
        raise ValueError("Observed BSW data contain l_A values below 1 nm.")
    if np.any(samples["l_K"] < THRESHOLD_NM - 1.0e-10):
        raise ValueError("Observed BSW data contain l_K values below 1 nm.")


def sample_conditioned_distribution(
    sample_count: int,
    seed: int,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], int]:
    """Reproduce uniform proposals and retain samples passing the BSW rule.

    Args:
        sample_count: Number of accepted samples to return.
        seed: Seed for NumPy's random number generator.
        batch_size: Maximum proposal batch size.

    Returns:
        Accepted intrinsic and derived arrays, plus proposals consumed.

    Raises:
        ValueError: If the requested counts are invalid.
    """
    if sample_count < 1:
        raise ValueError("sample_count must be at least one.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least one.")

    random_generator = np.random.default_rng(seed)
    accepted_blocks: dict[str, list[np.ndarray]] = {
        quantity: [] for quantity in ("Ms", "Js", "A", "K1", "l_A", "l_K")
    }
    accepted_count = 0
    proposal_count = 0

    while accepted_count < sample_count:
        proposals_in_batch = max(batch_size, sample_count - accepted_count)
        saturation_polarization = random_generator.uniform(
            *JS_BOUNDS_T, size=proposals_in_batch
        )
        exchange_stiffness = random_generator.uniform(
            *A_BOUNDS_J_PER_M, size=proposals_in_batch
        )
        anisotropy_constant = random_generator.uniform(
            *K1_BOUNDS_J_PER_M3, size=proposals_in_batch
        )
        saturation_magnetization = saturation_polarization / MU0
        derived = derived_quantities(
            saturation_magnetization,
            exchange_stiffness,
            anisotropy_constant,
        )
        accepted_indices = np.flatnonzero(
            (derived["l_A"] >= THRESHOLD_NM)
            & (derived["l_K"] >= THRESHOLD_NM)
        )
        required_count = sample_count - accepted_count

        if accepted_indices.size >= required_count:
            retained_indices = accepted_indices[:required_count]
            proposal_count += int(retained_indices[-1]) + 1
        else:
            retained_indices = accepted_indices
            proposal_count += proposals_in_batch

        batch_values = {
            "Ms": saturation_magnetization,
            "Js": saturation_polarization,
            "A": exchange_stiffness,
            "K1": anisotropy_constant,
            "l_A": derived["l_A"],
            "l_K": derived["l_K"],
        }
        for quantity, values in batch_values.items():
            accepted_blocks[quantity].append(values[retained_indices])
        accepted_count += retained_indices.size

    accepted_samples = {
        quantity: np.concatenate(blocks)[:sample_count]
        for quantity, blocks in accepted_blocks.items()
    }
    return accepted_samples, proposal_count


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Apply Holm's step-down correction to a vector of p-values.

    Args:
        p_values: One-dimensional array of unadjusted p-values.

    Returns:
        P-values adjusted for family-wise error control.
    """
    order = np.argsort(p_values)
    adjusted_sorted = np.empty_like(p_values, dtype=np.float64)
    running_maximum = 0.0
    test_count = p_values.size
    for sorted_index, original_index in enumerate(order):
        candidate = (test_count - sorted_index) * float(p_values[original_index])
        running_maximum = max(running_maximum, candidate)
        adjusted_sorted[sorted_index] = min(running_maximum, 1.0)

    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


def calculate_marginal_tests(
    observed: dict[str, np.ndarray],
    resampled: dict[str, np.ndarray],
    alpha: float,
) -> list[dict[str, float | str | int]]:
    """Calculate Holm-adjusted two-sample KS tests for five quantities.

    Args:
        observed: Arrays from the collected BSW dataset.
        resampled: Arrays from the reproduced conditional distribution.
        alpha: Family-wise significance level.

    Returns:
        One result mapping per tested quantity.
    """
    quantities = ("Ms", "A", "K1", "l_A", "l_K")
    raw_results = [
        stats.ks_2samp(
            observed[quantity],
            resampled[quantity],
            alternative="two-sided",
            method="auto",
        )
        for quantity in quantities
    ]
    adjusted_p_values = holm_adjust(
        np.asarray([result.pvalue for result in raw_results], dtype=np.float64)
    )

    return [
        {
            "quantity": quantity,
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "p_value_holm": float(adjusted_p_value),
            "reject_at_alpha": int(adjusted_p_value < alpha),
        }
        for quantity, result, adjusted_p_value in zip(
            quantities, raw_results, adjusted_p_values, strict=True
        )
    ]


def normalized_intrinsic_matrix(samples: dict[str, np.ndarray]) -> np.ndarray:
    """Map intrinsic triples to dimensionless proposal coordinates.

    Args:
        samples: Mapping containing Js, A, and K1 arrays.

    Returns:
        Matrix with each proposal coordinate scaled to the interval [0, 1].
    """
    quantities_and_bounds = (
        ("Js", JS_BOUNDS_T),
        ("A", A_BOUNDS_J_PER_M),
        ("K1", K1_BOUNDS_J_PER_M3),
    )
    columns = []
    for quantity, (lower, upper) in quantities_and_bounds:
        columns.append((samples[quantity] - lower) / (upper - lower))
    return np.column_stack(columns)


def sliced_wasserstein_distance(
    first: np.ndarray,
    second: np.ndarray,
    directions: np.ndarray,
) -> float:
    """Calculate mean one-dimensional Wasserstein distance over projections.

    Args:
        first: First sample matrix with observations in rows.
        second: Second sample matrix with observations in rows.
        directions: Unit projection directions in rows.

    Returns:
        Mean projected Wasserstein distance.

    Raises:
        ValueError: If the samples do not have equal sizes.
    """
    if first.shape != second.shape:
        raise ValueError(
            "Sliced Wasserstein implementation requires equally shaped samples."
        )
    projected_first = first @ directions.T
    projected_second = second @ directions.T
    sorted_first = np.sort(projected_first, axis=0)
    sorted_second = np.sort(projected_second, axis=0)
    return float(np.mean(np.abs(sorted_first - sorted_second)))


def calculate_global_permutation_test(
    observed: dict[str, np.ndarray],
    resampled: dict[str, np.ndarray],
    seed: int,
    permutation_count: int,
    direction_count: int,
) -> tuple[float, float]:
    """Test the joint intrinsic distribution using sliced Wasserstein distance.

    Args:
        observed: Arrays from the collected BSW dataset.
        resampled: Arrays from the reproduced conditional distribution.
        seed: Seed for directions and label permutations.
        permutation_count: Number of random label permutations.
        direction_count: Number of random projection directions.

    Returns:
        Observed distance and finite-sample permutation p-value.

    Raises:
        ValueError: If permutation or direction counts are invalid.
    """
    if permutation_count < 1:
        raise ValueError("permutation_count must be at least one.")
    if direction_count < 1:
        raise ValueError("direction_count must be at least one.")

    random_generator = np.random.default_rng(seed)
    directions = random_generator.normal(size=(direction_count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    observed_matrix = normalized_intrinsic_matrix(observed)
    resampled_matrix = normalized_intrinsic_matrix(resampled)
    observed_distance = sliced_wasserstein_distance(
        observed_matrix, resampled_matrix, directions
    )

    combined = np.vstack((observed_matrix, resampled_matrix))
    sample_count = observed_matrix.shape[0]
    exceedance_count = 0
    for _ in range(permutation_count):
        shuffled_indices = random_generator.permutation(combined.shape[0])
        permuted_first = combined[shuffled_indices[:sample_count]]
        permuted_second = combined[shuffled_indices[sample_count:]]
        permuted_distance = sliced_wasserstein_distance(
            permuted_first, permuted_second, directions
        )
        exceedance_count += int(permuted_distance >= observed_distance)

    p_value = (exceedance_count + 1.0) / (permutation_count + 1.0)
    return observed_distance, p_value


def calculate_spearman_comparison(
    observed: dict[str, np.ndarray],
    resampled: dict[str, np.ndarray],
) -> list[dict[str, float | str]]:
    """Compare pairwise Spearman correlations induced by rejection sampling.

    Args:
        observed: Arrays from the collected BSW dataset.
        resampled: Arrays from the reproduced conditional distribution.

    Returns:
        Correlation values and absolute differences for three parameter pairs.
    """
    quantities = ("Js", "A", "K1")
    observed_matrix = np.column_stack([observed[name] for name in quantities])
    resampled_matrix = np.column_stack([resampled[name] for name in quantities])
    observed_correlation = np.asarray(
        stats.spearmanr(observed_matrix, axis=0).statistic,
        dtype=np.float64,
    )
    resampled_correlation = np.asarray(
        stats.spearmanr(resampled_matrix, axis=0).statistic,
        dtype=np.float64,
    )

    comparisons: list[dict[str, float | str]] = []
    for first_index, second_index in ((0, 1), (0, 2), (1, 2)):
        observed_value = float(observed_correlation[first_index, second_index])
        resampled_value = float(resampled_correlation[first_index, second_index])
        comparisons.append(
            {
                "quantity": f"{quantities[first_index]}:{quantities[second_index]}",
                "bsw_value": observed_value,
                "resampled_value": resampled_value,
                "absolute_difference": abs(observed_value - resampled_value),
            }
        )
    return comparisons


def write_resampled_csv(
    output_path: Path,
    samples: dict[str, np.ndarray],
    seed: int,
) -> None:
    """Write accepted synthetic samples with derived quantities.

    Args:
        output_path: Destination CSV path.
        samples: Accepted synthetic sample arrays.
        seed: Proposal-generator seed recorded for provenance.
    """
    fieldnames = (
        "sample_id",
        "proposal_seed",
        "Ms_A_per_m",
        "Js_T",
        "A_J_per_m",
        "K1_J_per_m3",
        "exchange_length_nm",
        "anisotropy_length_nm",
    )
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for sample_index in range(samples["Ms"].size):
            writer.writerow(
                {
                    "sample_id": f"synthetic_{sample_index + 1:06d}",
                    "proposal_seed": seed,
                    "Ms_A_per_m": format(samples["Ms"][sample_index], ".17g"),
                    "Js_T": format(samples["Js"][sample_index], ".17g"),
                    "A_J_per_m": format(samples["A"][sample_index], ".17g"),
                    "K1_J_per_m3": format(samples["K1"][sample_index], ".17g"),
                    "exchange_length_nm": format(
                        samples["l_A"][sample_index], ".12g"
                    ),
                    "anisotropy_length_nm": format(
                        samples["l_K"][sample_index], ".12g"
                    ),
                }
            )


def write_test_results(
    output_path: Path,
    marginal_results: list[dict[str, float | str | int]],
    global_statistic: float,
    global_p_value: float,
    correlation_results: list[dict[str, float | str]],
    sample_count: int,
    proposal_count: int,
    alpha: float,
    seed: int,
    permutation_count: int,
    direction_count: int,
) -> None:
    """Write sampling diagnostics and statistical test results to CSV.

    Args:
        output_path: Destination CSV path.
        marginal_results: Holm-adjusted KS test results.
        global_statistic: Observed sliced Wasserstein distance.
        global_p_value: Permutation p-value for the joint test.
        correlation_results: Pairwise Spearman correlation comparisons.
        sample_count: Number of samples in each compared dataset.
        proposal_count: Number of synthetic proposals consumed.
        alpha: Significance level used for decisions.
        seed: Proposal-generator seed.
        permutation_count: Number of label permutations.
        direction_count: Number of projection directions.
    """
    fieldnames = (
        "section",
        "quantity",
        "metric",
        "bsw_value",
        "resampled_value",
        "statistic",
        "p_value",
        "p_value_holm",
        "reject_at_alpha",
        "absolute_difference",
        "notes",
    )
    acceptance_rate = sample_count / proposal_count
    rows: list[dict[str, str | float | int]] = [
        {
            "section": "sampling",
            "quantity": "accepted_samples",
            "metric": "count",
            "bsw_value": sample_count,
            "resampled_value": sample_count,
            "notes": f"proposal_seed={seed}",
        },
        {
            "section": "sampling",
            "quantity": "synthetic_proposals",
            "metric": "count",
            "resampled_value": proposal_count,
            "notes": f"acceptance_rate={acceptance_rate:.12g}",
        },
    ]
    for result in marginal_results:
        rows.append(
            {
                "section": "marginal_ks",
                "quantity": result["quantity"],
                "metric": "two_sample_KS",
                "statistic": result["statistic"],
                "p_value": result["p_value"],
                "p_value_holm": result["p_value_holm"],
                "reject_at_alpha": result["reject_at_alpha"],
                "notes": f"alpha={alpha:g}; Holm correction across five tests",
            }
        )
    rows.append(
        {
            "section": "joint_distribution",
            "quantity": "Js:A:K1",
            "metric": "sliced_wasserstein_permutation",
            "statistic": global_statistic,
            "p_value": global_p_value,
            "reject_at_alpha": int(global_p_value < alpha),
            "notes": (
                f"alpha={alpha:g}; permutations={permutation_count}; "
                f"directions={direction_count}"
            ),
        }
    )
    for result in correlation_results:
        rows.append(
            {
                "section": "spearman_correlation",
                "quantity": result["quantity"],
                "metric": "rho",
                "bsw_value": result["bsw_value"],
                "resampled_value": result["resampled_value"],
                "absolute_difference": result["absolute_difference"],
                "notes": "Descriptive comparison; no separate hypothesis test",
            }
        )

    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def empirical_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted values and empirical cumulative probabilities.

    Args:
        values: One-dimensional sample array.

    Returns:
        Sorted values and matching cumulative probabilities.
    """
    sorted_values = np.sort(values)
    probabilities = np.arange(1, sorted_values.size + 1) / sorted_values.size
    return sorted_values, probabilities


def format_p_value(value: float) -> str:
    """Format a p-value compactly for plot annotations.

    Args:
        value: P-value to format.

    Returns:
        Compact decimal or scientific-notation representation.
    """
    return f"{value:.3f}" if value >= 0.001 else f"{value:.2e}"


def plot_comparison(
    output_path: Path,
    observed: dict[str, np.ndarray],
    resampled: dict[str, np.ndarray],
    marginal_results: list[dict[str, float | str | int]],
    global_statistic: float,
    global_p_value: float,
    correlation_results: list[dict[str, float | str]],
    proposal_count: int,
    alpha: float,
    seed: int,
) -> None:
    """Plot ECDF comparisons and a compact statistical summary.

    Args:
        output_path: Destination PNG path.
        observed: Arrays from the collected BSW dataset.
        resampled: Arrays from the reproduced conditional distribution.
        marginal_results: Holm-adjusted KS test results.
        global_statistic: Observed sliced Wasserstein distance.
        global_p_value: Permutation p-value for the joint test.
        correlation_results: Pairwise Spearman comparisons.
        proposal_count: Number of synthetic proposals consumed.
        alpha: Significance level used for decisions.
        seed: Proposal-generator seed.
    """
    panel_specs = (
        ("Ms", 1.0e-6, r"$M_s$ (MA/m)"),
        ("A", 1.0e12, r"$A$ (pJ/m)"),
        ("K1", 1.0e-6, r"$K_1$ (MJ/m$^3$)"),
        ("l_A", 1.0, r"$l_A$ (nm)"),
        ("l_K", 1.0, r"$l_K$ (nm)"),
    )
    result_by_quantity = {
        str(result["quantity"]): result for result in marginal_results
    }
    figure, axes = plt.subplots(2, 3, figsize=(16, 10))
    figure.subplots_adjust(
        left=0.07,
        right=0.98,
        bottom=0.12,
        top=0.80,
        hspace=0.38,
        wspace=0.28,
    )
    figure.suptitle(
        "BSW sampling-rule validation",
        fontsize=20,
        fontweight="semibold",
        y=0.96,
    )
    figure.text(
        0.5,
        0.90,
        (
            f"Collected BSW sample versus independent accepted sample | "
            f"N = {observed['Ms'].size:,} each | proposal seed = {seed}"
        ),
        ha="center",
    )

    for panel_index, (quantity, scale, x_label) in enumerate(panel_specs):
        axis = axes.flat[panel_index]
        observed_x, observed_y = empirical_cdf(observed[quantity] * scale)
        resampled_x, resampled_y = empirical_cdf(resampled[quantity] * scale)
        result = result_by_quantity[quantity]
        axis.plot(
            observed_x,
            observed_y,
            color="#2C6E9F",
            linestyle="-",
            linewidth=2.2,
            label="Collected BSW",
        )
        axis.plot(
            resampled_x,
            resampled_y,
            color="#D97928",
            linestyle="--",
            linewidth=2.2,
            label="Independent reproduction",
        )
        axis.text(
            0.02,
            0.96,
            (
                f"({chr(97 + panel_index)}) {x_label}\n"
                f"KS D = {float(result['statistic']):.3f}, "
                f"Holm p = {format_p_value(float(result['p_value_holm']))}"
            ),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontweight="medium",
        )
        axis.set_xlabel(x_label)
        axis.set_ylabel("Empirical cumulative probability")
        axis.set_ylim(0.0, 1.02)
        axis.grid(color="#B0B0B0", linestyle=":", linewidth=0.8, alpha=0.7)
        axis.set_axisbelow(True)

    summary_axis = axes.flat[-1]
    summary_axis.axis("off")
    acceptance_rate = observed["Ms"].size / proposal_count
    maximum_correlation_difference = max(
        float(result["absolute_difference"]) for result in correlation_results
    )
    marginal_rejections = sum(
        int(result["reject_at_alpha"]) for result in marginal_results
    )
    global_rejection = global_p_value < alpha
    if marginal_rejections == 0 and not global_rejection:
        interpretation = f"No discrepancy detected at α = {alpha:g}"
    else:
        interpretation = f"Difference detected at α = {alpha:g}"

    summary_axis.text(
        0.02,
        0.98,
        "(f) Statistical summary",
        transform=summary_axis.transAxes,
        ha="left",
        va="top",
        fontsize=16,
        fontweight="semibold",
    )
    summary_axis.text(
        0.02,
        0.83,
        (
            f"Accepted synthetic points: {observed['Ms'].size:,}\n"
            f"Proposals consumed: {proposal_count:,}\n"
            f"Acceptance rate: {acceptance_rate:.1%}\n\n"
            f"Marginal KS rejections after Holm: {marginal_rejections}/5\n"
            f"Joint sliced-Wasserstein distance: {global_statistic:.4f}\n"
            f"Joint permutation p: {format_p_value(global_p_value)}\n"
            f"Max |Δ Spearman ρ|: {maximum_correlation_difference:.3f}\n\n"
            f"{interpretation}"
        ),
        transform=summary_axis.transAxes,
        ha="left",
        va="top",
        linespacing=1.35,
    )

    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.865),
    )
    figure.text(
        0.5,
        0.018,
        (
            "Uniform proposals use the documented BSW bounds; acceptance requires "
            r"$l_A,l_K \geq 1$ nm. Equality is not proven by non-rejection."
        ),
        ha="center",
        fontsize=12,
    )
    figure.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Run the complete deterministic BSW sampling-rule validation."""
    args = parse_args()
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one.")

    observed = load_bsw_samples(args.input)
    validate_bsw_samples(observed)
    sample_count = observed["Ms"].size
    resampled, proposal_count = sample_conditioned_distribution(
        sample_count,
        args.seed,
        args.batch_size,
    )
    marginal_results = calculate_marginal_tests(observed, resampled, args.alpha)
    global_statistic, global_p_value = calculate_global_permutation_test(
        observed,
        resampled,
        args.seed + 1,
        args.permutations,
        args.directions,
    )
    correlation_results = calculate_spearman_comparison(observed, resampled)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    resampled_path = args.output_dir / "bsw_resampled_accepted.csv"
    results_path = args.output_dir / "bsw_sampling_distribution_test.csv"
    figure_path = args.output_dir / "bsw_sampling_distribution_comparison.png"
    write_resampled_csv(resampled_path, resampled, args.seed)
    write_test_results(
        results_path,
        marginal_results,
        global_statistic,
        global_p_value,
        correlation_results,
        sample_count,
        proposal_count,
        args.alpha,
        args.seed,
        args.permutations,
        args.directions,
    )
    plot_comparison(
        figure_path,
        observed,
        resampled,
        marginal_results,
        global_statistic,
        global_p_value,
        correlation_results,
        proposal_count,
        args.alpha,
        args.seed,
    )

    print(f"Observed BSW samples: {sample_count}")
    print(f"Synthetic proposals consumed: {proposal_count}")
    print(f"Synthetic acceptance rate: {sample_count / proposal_count:.6f}")
    for result in marginal_results:
        print(
            f"KS {result['quantity']}: D={float(result['statistic']):.6f}, "
            f"p={float(result['p_value']):.6g}, "
            f"Holm p={float(result['p_value_holm']):.6g}, "
            f"reject={int(result['reject_at_alpha'])}"
        )
    print(
        f"Joint sliced-Wasserstein: statistic={global_statistic:.8f}, "
        f"permutation p={global_p_value:.6g}"
    )
    for result in correlation_results:
        print(
            f"Spearman {result['quantity']}: "
            f"BSW={float(result['bsw_value']):.6f}, "
            f"synthetic={float(result['resampled_value']):.6f}, "
            f"abs_diff={float(result['absolute_difference']):.6f}"
        )
    print(f"Wrote accepted sample: {resampled_path}")
    print(f"Wrote test results: {results_path}")
    print(f"Wrote comparison figure: {figure_path}")


if __name__ == "__main__":
    main()
