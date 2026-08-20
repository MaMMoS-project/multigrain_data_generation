"""Lightweight tests for the BSW multigrain data-generation workflow."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "evaluate_materials"))
sys.path.insert(0, str(REPOSITORY_ROOT / "intrinsic_parmater_samples"))

from aggregate_bsw_summaries import aggregate_summaries  # noqa: E402
from analyze_bsw_material_point import common_grid_stack, maximum_energy_product  # noqa: E402
from prepare_bsw_manifest import MU0, create_manifest  # noqa: E402
from select_bsw_samples import create_selection  # noqa: E402


class WorkflowTests(unittest.TestCase):
    """Verify deterministic data preparation and numerical post-processing."""

    def test_manifest_conversion_and_selection_are_deterministic(self) -> None:
        """Convert Ms to Js and reproduce a seeded selection byte for byte."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source.csv"
            source.write_text(
                "# metadata\n"
                "Ms,A,K1,filepath\n"
                "1000000,4e-12,1000000,data/one.yaml\n"
                "2000000,8e-12,2000000,data/two.yaml\n"
                "3000000,9e-12,3000000,data/three.yaml\n",
                encoding="utf-8",
            )
            manifest = root / "manifest.csv"
            sample_count, _ = create_manifest(source, manifest, mesh_scale_nm=2.0)
            self.assertEqual(sample_count, 3)
            with manifest.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertAlmostEqual(float(rows[0]["Js_T"]), MU0 * 1_000_000.0)
            self.assertEqual(rows[0]["sample_id"], "bsw_000001")

            first_selection = root / "selection_one.csv"
            second_selection = root / "selection_two.csv"
            create_selection(
                manifest, first_selection, count=2, policy="all", seed="test-seed"
            )
            create_selection(
                manifest, second_selection, count=2, policy="all", seed="test-seed"
            )
            self.assertEqual(
                first_selection.read_bytes(), second_selection.read_bytes()
            )

    def test_common_grid_interpolation(self) -> None:
        """Interpolate structure curves onto the first overlapping field grid."""
        first = np.array([[2.0, 2.0], [1.0, 1.0], [0.0, 0.0], [-1.0, -1.0]])
        second = np.array([[2.0, 4.0], [0.5, 1.0], [-1.0, -2.0]])
        field, stack = common_grid_stack([first, second])
        np.testing.assert_allclose(field, [2.0, 1.0, 0.0, -1.0])
        np.testing.assert_allclose(stack[1], [4.0, 2.0, 0.0, -2.0])

    def test_maximum_energy_product_uses_segment_stationary_point(self) -> None:
        """Recover the analytical maximum of a linear second-quadrant B(H) segment."""
        internal_field = np.array([0.0, -1_000_000.0])
        flux_density = np.array([1.0, 0.0])
        self.assertAlmostEqual(
            maximum_energy_product(internal_field, flux_density), 250_000.0
        )

    def test_aggregation_follows_selection_order_and_reports_missing(self) -> None:
        """Aggregate isolated summaries without relying on directory ordering."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runs_root = root / "runs"
            selection = root / "selection.csv"
            selection.write_text(
                "sample_id,selection_rank\nbsw_000002,1\nbsw_000001,2\nbsw_000003,3\n",
                encoding="utf-8",
            )
            for sample_id, value in (("bsw_000001", "1.0"), ("bsw_000002", "2.0")):
                sample_directory = runs_root / sample_id
                sample_directory.mkdir(parents=True)
                (sample_directory / "summary.csv").write_text(
                    f"sample_id,BHmax_J_per_m3\n{sample_id},{value}\n", encoding="utf-8"
                )

            output = root / "aggregate.csv"
            completed, missing = aggregate_summaries(
                runs_root, selection, output, allow_missing=True
            )
            self.assertEqual((completed, missing), (2, 1))
            with output.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(
                [row["sample_id"] for row in rows], ["bsw_000002", "bsw_000001"]
            )
            self.assertEqual(
                (root / "aggregate_missing.txt").read_text(encoding="utf-8"),
                "bsw_000003\n",
            )


if __name__ == "__main__":
    unittest.main()
