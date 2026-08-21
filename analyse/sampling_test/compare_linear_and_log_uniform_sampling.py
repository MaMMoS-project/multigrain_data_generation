"""Compare linear- and log-uniform BSW proposal models."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import test_bsw_sampling_distribution as linear_test  # noqa: E402


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent

plt.rcParams.update({"font.size": 14})


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Compare collected BSW parameters with conditionally accepted "
            "linear- and log-uniform proposal samples."
        )
    )
    parser.add_argument("--input", type=Path, default=linear_test.DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--linear-seed", type=int, default=20260821)
    parser.add_argument("--log-seed", type=int, default=20260822)
    parser.add_argument("--permutations", type=int, default=99)
    parser.add_argument("--directions", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


def sample_log_uniform_conditioned_distribution(
    sample_count: int,
    seed: int,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], int]:
    """Draw log-uniform proposals and apply the documented BSW rejection rule.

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
        quantity: []
        for quantity in ("Ms", "Js", "A", "K1", "l_A", "l_K")
    }
    accepted_count = 0
    proposal_count = 0

    logarithmic_bounds = {
        "Js": np.log(np.asarray(linear_test.JS_BOUNDS_T, dtype=np.float64)),
        "A": np.log(
            np.asarray(linear_test.A_BOUNDS_J_PER_M, dtype=np.float64)
        ),
        "K1": np.log(
            np.asarray(linear_test.K1_BOUNDS_J_PER_M3, dtype=np.float64)
        ),
    }

    while accepted_count < sample_count:
        proposals_in_batch = max(batch_size, sample_count - accepted_count)
        saturation_polarization = np.exp(
            random_generator.uniform(
                *logarithmic_bounds["Js"], size=proposals_in_batch
            )
        )
        exchange_stiffness = np.exp(
            random_generator.uniform(
                *logarithmic_bounds["A"], size=proposals_in_batch
            )
        )
        anisotropy_constant = np.exp(
            random_generator.uniform(
                *logarithmic_bounds["K1"], size=proposals_in_batch
            )
        )
        saturation_magnetization = saturation_polarization / linear_test.MU0
        derived = linear_test.derived_quantities(
            saturation_magnetization,
            exchange_stiffness,
            anisotropy_constant,
        )
        accepted_indices = np.flatnonzero(
            (derived["l_A"] >= linear_test.THRESHOLD_NM)
            & (derived["l_K"] >= linear_test.THRESHOLD_NM)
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


def index_results(
    results: list[dict[str, float | str | int]],
) -> dict[str, dict[str, float | str | int]]:
    """Index marginal test results by quantity.

    Args:
        results: Marginal test result mappings.

    Returns:
        Mapping from quantity name to its test result.
    """
    return {str(result["quantity"]): result for result in results}


def plot_three_way_comparison(
    output_path: Path,
    observed: dict[str, np.ndarray],
    linear_samples: dict[str, np.ndarray],
    log_samples: dict[str, np.ndarray],
    linear_marginal: list[dict[str, float | str | int]],
    log_marginal: list[dict[str, float | str | int]],
    linear_global: tuple[float, float],
    log_global: tuple[float, float],
    linear_proposal_count: int,
    log_proposal_count: int,
    alpha: float,
    linear_seed: int,
    log_seed: int,
) -> None:
    """Plot BSW, linear-uniform, and log-uniform empirical distributions.

    Args:
        output_path: Destination PNG path.
        observed: Arrays from the collected BSW dataset.
        linear_samples: Conditionally accepted linear-uniform sample.
        log_samples: Conditionally accepted log-uniform sample.
        linear_marginal: Holm-adjusted KS results for the linear model.
        log_marginal: Holm-adjusted KS results for the log model.
        linear_global: Joint statistic and permutation p-value for linear sampling.
        log_global: Joint statistic and permutation p-value for log sampling.
        linear_proposal_count: Linear proposals consumed.
        log_proposal_count: Log-uniform proposals consumed.
        alpha: Significance level used for decisions.
        linear_seed: Seed used for linear-uniform proposals.
        log_seed: Seed used for log-uniform proposals.
    """
    panel_specs = (
        ("Ms", 1.0e-6, r"$M_s$ (MA/m)"),
        ("A", 1.0e12, r"$A$ (pJ/m)"),
        ("K1", 1.0e-6, r"$K_1$ (MJ/m$^3$)"),
        ("l_A", 1.0, r"$l_A$ (nm)"),
        ("l_K", 1.0, r"$l_K$ (nm)"),
    )
    linear_by_quantity = index_results(linear_marginal)
    log_by_quantity = index_results(log_marginal)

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
        "Linear- versus log-uniform BSW proposal models",
        fontsize=20,
        fontweight="semibold",
        y=0.96,
    )
    figure.text(
        0.5,
        0.91,
        (
            f"Collected BSW and two independent accepted samples | "
            f"N = {observed['Ms'].size:,} each | seeds = "
            f"{linear_seed} / {log_seed}"
        ),
        ha="center",
    )

    line_specs = (
        (observed, "Collected BSW", "#2C6E9F", "-"),
        (linear_samples, "Linear-uniform", "#D97928", "--"),
        (log_samples, "Log-uniform", "#3A8B62", ":"),
    )
    for panel_index, (quantity, scale, x_label) in enumerate(panel_specs):
        axis = axes.flat[panel_index]
        for samples, label, color, line_style in line_specs:
            x_values, y_values = linear_test.empirical_cdf(samples[quantity] * scale)
            axis.plot(
                x_values,
                y_values,
                color=color,
                linestyle=line_style,
                linewidth=2.2,
                label=label,
            )

        linear_result = linear_by_quantity[quantity]
        log_result = log_by_quantity[quantity]
        axis.text(
            0.02,
            0.96,
            (
                f"({chr(97 + panel_index)}) {x_label}\n"
                f"linear: D={float(linear_result['statistic']):.3f}, "
                f"Holm p={linear_test.format_p_value(float(linear_result['p_value_holm']))}\n"
                f"log: D={float(log_result['statistic']):.3f}, "
                f"Holm p={linear_test.format_p_value(float(log_result['p_value_holm']))}"
            ),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=12.5,
            fontweight="medium",
        )
        axis.set_xlabel(x_label)
        axis.set_ylabel("Empirical cumulative probability")
        axis.set_ylim(0.0, 1.02)
        axis.grid(color="#B0B0B0", linestyle=":", linewidth=0.8, alpha=0.7)
        axis.set_axisbelow(True)

    linear_rejections = sum(
        int(result["reject_at_alpha"]) for result in linear_marginal
    )
    log_rejections = sum(int(result["reject_at_alpha"]) for result in log_marginal)
    linear_acceptance = observed["Ms"].size / linear_proposal_count
    log_acceptance = observed["Ms"].size / log_proposal_count
    closer_model = "linear-uniform" if linear_global[0] < log_global[0] else "log-uniform"

    summary_axis = axes.flat[-1]
    summary_axis.axis("off")
    summary_axis.text(
        0.02,
        0.98,
        "(f) Model comparison",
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
            "Linear-uniform after rejection\n"
            f"  acceptance: {linear_acceptance:.1%}\n"
            f"  marginal rejections: {linear_rejections}/5\n"
            f"  joint SW: {linear_global[0]:.4f}, "
            f"p={linear_test.format_p_value(linear_global[1])}\n\n"
            "Log-uniform after rejection\n"
            f"  acceptance: {log_acceptance:.1%}\n"
            f"  marginal rejections: {log_rejections}/5\n"
            f"  joint SW: {log_global[0]:.4f}, "
            f"p={linear_test.format_p_value(log_global[1])}\n\n"
            f"Smaller joint distance: {closer_model}\n"
            f"Decision threshold: α = {alpha:g}"
        ),
        transform=summary_axis.transAxes,
        ha="left",
        va="top",
        linespacing=1.3,
    )

    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.865),
    )
    figure.text(
        0.5,
        0.018,
        (
            r"All models use identical bounds and require $l_A,l_K \geq 1$ nm; "
            "smaller KS D and sliced-Wasserstein distance indicate closer agreement."
        ),
        ha="center",
        fontsize=12,
    )
    figure.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Run and save the linear-versus-log-uniform comparison."""
    args = parse_args()
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one.")

    observed = linear_test.load_bsw_samples(args.input)
    linear_test.validate_bsw_samples(observed)
    sample_count = observed["Ms"].size
    linear_samples, linear_proposal_count = (
        linear_test.sample_conditioned_distribution(
            sample_count,
            args.linear_seed,
            args.batch_size,
        )
    )
    log_samples, log_proposal_count = sample_log_uniform_conditioned_distribution(
        sample_count,
        args.log_seed,
        args.batch_size,
    )

    linear_marginal = linear_test.calculate_marginal_tests(
        observed, linear_samples, args.alpha
    )
    log_marginal = linear_test.calculate_marginal_tests(
        observed, log_samples, args.alpha
    )
    linear_global = linear_test.calculate_global_permutation_test(
        observed,
        linear_samples,
        args.linear_seed + 1,
        args.permutations,
        args.directions,
    )
    log_global = linear_test.calculate_global_permutation_test(
        observed,
        log_samples,
        args.log_seed + 1,
        args.permutations,
        args.directions,
    )
    log_correlations = linear_test.calculate_spearman_comparison(
        observed, log_samples
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_sample_path = args.output_dir / "bsw_resampled_log_uniform_accepted.csv"
    log_results_path = args.output_dir / "bsw_log_uniform_distribution_test.csv"
    comparison_path = args.output_dir / "bsw_linear_vs_log_uniform_comparison.png"
    linear_test.write_resampled_csv(log_sample_path, log_samples, args.log_seed)
    linear_test.write_test_results(
        log_results_path,
        log_marginal,
        log_global[0],
        log_global[1],
        log_correlations,
        sample_count,
        log_proposal_count,
        args.alpha,
        args.log_seed,
        args.permutations,
        args.directions,
    )
    plot_three_way_comparison(
        comparison_path,
        observed,
        linear_samples,
        log_samples,
        linear_marginal,
        log_marginal,
        linear_global,
        log_global,
        linear_proposal_count,
        log_proposal_count,
        args.alpha,
        args.linear_seed,
        args.log_seed,
    )

    print(f"Observed BSW samples: {sample_count}")
    print(
        f"Linear proposals: {linear_proposal_count}; "
        f"acceptance={sample_count / linear_proposal_count:.6f}"
    )
    print(
        f"Log-uniform proposals: {log_proposal_count}; "
        f"acceptance={sample_count / log_proposal_count:.6f}"
    )
    print("Marginal comparisons against collected BSW:")
    linear_by_quantity = index_results(linear_marginal)
    log_by_quantity = index_results(log_marginal)
    for quantity in ("Ms", "A", "K1", "l_A", "l_K"):
        linear_result = linear_by_quantity[quantity]
        log_result = log_by_quantity[quantity]
        print(
            f"  {quantity}: linear D={float(linear_result['statistic']):.6f}, "
            f"Holm p={float(linear_result['p_value_holm']):.6g}; "
            f"log D={float(log_result['statistic']):.6f}, "
            f"Holm p={float(log_result['p_value_holm']):.6g}"
        )
    print(
        f"Joint linear: SW={linear_global[0]:.8f}, p={linear_global[1]:.6g}"
    )
    print(f"Joint log: SW={log_global[0]:.8f}, p={log_global[1]:.6g}")
    closer_model = "linear-uniform" if linear_global[0] < log_global[0] else "log-uniform"
    print(f"Smaller joint distance: {closer_model}")
    print(f"Wrote log-uniform sample: {log_sample_path}")
    print(f"Wrote log-uniform test results: {log_results_path}")
    print(f"Wrote three-way comparison: {comparison_path}")


if __name__ == "__main__":
    main()
