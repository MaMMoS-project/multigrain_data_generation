"""Run one BSW intrinsic material point over the fixed multigrain ensemble."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any


MU0 = 4.0e-7 * math.pi
SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
DEFAULT_MANIFEST = (
    REPOSITORY_ROOT / "intrinsic_parmater_samples" / "bsw_intrinsic_manifest.csv"
)
DEFAULT_STRUCTURES = SCRIPT_DIR / "base_structures_h2"
DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT / "runs"


@dataclass(frozen=True)
class MaterialSample:
    """Intrinsic material point loaded from the BSW manifest."""

    sample_id: str
    source_index: int
    Ms_A_per_m: float
    Js_T: float
    A_J_per_m: float
    K1_J_per_m3: float
    exchange_length_nm: float
    anisotropy_length_nm: float
    passes_1nm: bool
    passes_mesh_scale: bool
    mesh_scale_nm: float
    source_filepath: str


@dataclass(frozen=True)
class FieldSweep:
    """Descending applied-field sweep in tesla."""

    hstart_T: float
    hfinal_T: float
    hstep_T: float
    source: str
    anisotropy_field_T: float


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Run one manifest-selected BSW material point over fixed multigrain structures."
    )
    parser.add_argument(
        "--sample-id", required=True, help="Stable sample ID from the BSW manifest."
    )
    parser.add_argument(
        "--manifest", type=Path, default=DEFAULT_MANIFEST, help="BSW manifest CSV."
    )
    parser.add_argument(
        "--structures-dir",
        type=Path,
        default=DEFAULT_STRUCTURES,
        help="Fixed structure ensemble.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Parent directory for sample runs.",
    )
    parser.add_argument(
        "--field-factor",
        type=float,
        default=1.5,
        help="Sweep magnitude relative to the anisotropy field when explicit bounds are omitted.",
    )
    parser.add_argument(
        "--field-steps",
        type=int,
        default=400,
        help="Number of intervals in the derived descending field sweep.",
    )
    parser.add_argument(
        "--hstart", type=float, default=None, help="Explicit start field in tesla."
    )
    parser.add_argument(
        "--hfinal", type=float, default=None, help="Explicit final field in tesla."
    )
    parser.add_argument(
        "--hstep",
        type=float,
        default=None,
        help="Explicit signed field increment in tesla.",
    )
    parser.add_argument(
        "--max-structures",
        type=int,
        default=None,
        help="Limit the sorted structure ensemble for a pilot; default uses every structure.",
    )
    parser.add_argument(
        "--tommos-executable", default="tommos", help="Tommos CLI executable."
    )
    parser.add_argument(
        "--solver-repo",
        type=Path,
        default=None,
        help="Solver repository used for provenance.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip structures with an existing isotrop.mh result.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare inputs and metadata without launching tommos.",
    )
    return parser.parse_args()


def parse_float(row: dict[str, str], column: str, sample_id: str) -> float:
    """Parse one finite manifest value.

    Args:
        row: Manifest row.
        column: Column name.
        sample_id: Sample identifier used in error messages.

    Returns:
        Parsed finite floating-point value.

    Raises:
        ValueError: If the value is absent or non-finite.
    """
    raw_value = row.get(column, "")
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {column} for {sample_id}: {raw_value!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {column} for {sample_id}: {value!r}")
    return value


def load_sample(manifest_path: Path, sample_id: str) -> MaterialSample:
    """Load exactly one material point from a generated BSW manifest.

    Args:
        manifest_path: Manifest CSV path.
        sample_id: Stable sample identifier.

    Returns:
        Matching material sample.

    Raises:
        FileNotFoundError: If the manifest does not exist.
        ValueError: If the sample is absent, duplicated, or invalid.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    matches: list[dict[str, str]] = []
    with manifest_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("sample_id") == sample_id:
                matches.append(row)

    if not matches:
        raise ValueError(f"Sample ID not found in manifest: {sample_id}")
    if len(matches) != 1:
        raise ValueError(
            f"Sample ID occurs {len(matches)} times in manifest: {sample_id}"
        )

    row = matches[0]
    return MaterialSample(
        sample_id=sample_id,
        source_index=int(row["source_index"]),
        Ms_A_per_m=parse_float(row, "Ms_A_per_m", sample_id),
        Js_T=parse_float(row, "Js_T", sample_id),
        A_J_per_m=parse_float(row, "A_J_per_m", sample_id),
        K1_J_per_m3=parse_float(row, "K1_J_per_m3", sample_id),
        exchange_length_nm=parse_float(row, "exchange_length_nm", sample_id),
        anisotropy_length_nm=parse_float(row, "anisotropy_length_nm", sample_id),
        passes_1nm=row.get("passes_1nm") == "1",
        passes_mesh_scale=row.get("passes_mesh_scale") == "1",
        mesh_scale_nm=parse_float(row, "mesh_scale_nm", sample_id),
        source_filepath=row.get("source_filepath", ""),
    )


def make_field_sweep(args: argparse.Namespace, sample: MaterialSample) -> FieldSweep:
    """Build an explicit or anisotropy-scaled descending field sweep.

    Args:
        args: Parsed command-line arguments.
        sample: Selected intrinsic material point.

    Returns:
        Validated field-sweep parameters.

    Raises:
        ValueError: If explicit parameters are incomplete or the sweep is invalid.
    """
    anisotropy_field_T = 2.0 * MU0 * sample.K1_J_per_m3 / sample.Js_T
    explicit_values = (args.hstart, args.hfinal, args.hstep)
    explicit_count = sum(value is not None for value in explicit_values)
    if explicit_count not in (0, 3):
        raise ValueError(
            "Provide all of --hstart, --hfinal, and --hstep, or omit all three."
        )

    if explicit_count == 3:
        hstart, hfinal, hstep = (float(value) for value in explicit_values)
        source = "explicit"
    else:
        if not math.isfinite(args.field_factor) or args.field_factor <= 0.0:
            raise ValueError("--field-factor must be positive and finite.")
        if args.field_steps < 1:
            raise ValueError("--field-steps must be at least one.")
        magnitude = args.field_factor * anisotropy_field_T
        hstart = magnitude
        hfinal = -magnitude
        hstep = (hfinal - hstart) / args.field_steps
        source = "anisotropy_scaled"

    if not all(math.isfinite(value) for value in (hstart, hfinal, hstep)):
        raise ValueError("Field parameters must be finite.")
    if hstart <= hfinal or hstep >= 0.0:
        raise ValueError(
            "Expected a descending sweep with hstart > hfinal and hstep < 0."
        )
    return FieldSweep(hstart, hfinal, hstep, source, anisotropy_field_T)


def discover_structures(structures_dir: Path, max_structures: int | None) -> list[Path]:
    """Find and validate the fixed structure ensemble.

    Args:
        structures_dir: Parent directory containing structure directories.
        max_structures: Optional positive pilot limit.

    Returns:
        Sorted structure directories.

    Raises:
        FileNotFoundError: If required structure files are missing.
        ValueError: If no structures are found or the limit is invalid.
    """
    structures = sorted(
        path for path in structures_dir.glob("structure_*") if path.is_dir()
    )
    if not structures:
        raise ValueError(f"No structure directories found in {structures_dir}")
    if max_structures is not None:
        if max_structures < 1:
            raise ValueError("--max-structures must be at least one.")
        structures = structures[:max_structures]

    for structure in structures:
        for filename in ("isotrop.npz", "isotrop.krn"):
            required_path = structure / filename
            if not required_path.is_file():
                raise FileNotFoundError(f"Missing structure input: {required_path}")
    return structures


def write_p2(path: Path, field_sweep: FieldSweep) -> None:
    """Write the tommos configuration for one descending field sweep.

    Args:
        path: Destination configuration file.
        field_sweep: Applied-field parameters.
    """
    content = f"""[mesh]
format = "npz"

[material]
exchange = "A"
anisotropy = "K1"
magnetization = "Js"
krn_file = "isotrop.krn"

[initial state]
mx = 0.0
my = 0.0
mz = 1.0

[field]
direction = [0, 0.01745, 0.99984]
hstart = {field_sweep.hstart_T:.17g}
hfinal = {field_sweep.hfinal_T:.17g}
hstep = {field_sweep.hstep_T:.17g}
mstep = 10000

[minimizer]
method = pcohen_hs
tol_fun = 1e-8
"""
    path.write_text(content, encoding="utf-8")


def write_material_krn(source: Path, destination: Path, sample: MaterialSample) -> None:
    """Copy fixed easy axes while replacing the global intrinsic parameters.

    Args:
        source: Base-structure KRN file.
        destination: Material-specific KRN file.
        sample: Intrinsic material values to insert.

    Raises:
        ValueError: If a non-comment KRN row has an unexpected format.
    """
    output_lines: list[str] = []
    for line_number, line in enumerate(
        source.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line or line.startswith("#"):
            output_lines.append(line)
            continue
        columns = line.split()
        if len(columns) < 6:
            raise ValueError(
                f"Expected at least six KRN columns at {source}:{line_number}"
            )
        columns[2] = f"{sample.K1_J_per_m3:.17g}"
        columns[4] = f"{sample.Js_T:.17g}"
        columns[5] = f"{sample.A_J_per_m:.17g}"
        output_lines.append(" ".join(columns))
    destination.write_text("\n".join(output_lines) + "\n", encoding="utf-8")


def ensure_mesh_link(source: Path, destination: Path) -> None:
    """Create or validate a symlink to a fixed mesh.

    Args:
        source: Existing mesh file.
        destination: Symlink location in the run directory.

    Raises:
        FileExistsError: If the destination exists but does not reference the source.
    """
    source_resolved = source.resolve()
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() and destination.resolve() == source_resolved:
            return
        raise FileExistsError(
            f"Run mesh path already exists with a different target: {destination}"
        )
    destination.symlink_to(source_resolved)


def git_commit(repository: Path | None) -> str | None:
    """Return a repository HEAD for provenance when available.

    Args:
        repository: Candidate Git repository.

    Returns:
        Full commit hash or ``None`` when it cannot be resolved.
    """
    if repository is None:
        return None
    result = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def solver_revision(solver_repo: Path | None, executable: str) -> str | None:
    """Get the source commit for an explicit checkout or this environment's Tommos."""
    if solver_repo is not None:
        return git_commit(solver_repo.resolve())

    cli = shutil.which(executable)
    local_cli = Path(sys.executable).with_name("tommos")
    if cli is None or Path(cli).resolve() != local_cli.resolve():
        return None

    try:
        direct_url = distribution("tommos").read_text("direct_url.json")
        return json.loads(direct_url or "{}").get("vcs_info", {}).get("commit_id")
    except (PackageNotFoundError, OSError, json.JSONDecodeError):
        return None


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON metadata.

    Args:
        path: Destination JSON path.
        payload: JSON-compatible content.
    """
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_path.replace(path)


def prepare_structure_run(
    structure: Path, run_directory: Path, sample: MaterialSample, sweep: FieldSweep
) -> None:
    """Prepare mesh, material, and solver configuration for one structure.

    Args:
        structure: Fixed base-structure directory.
        run_directory: Material-specific structure run directory.
        sample: Intrinsic material values.
        sweep: Applied-field sweep.
    """
    run_directory.mkdir(parents=True, exist_ok=True)
    ensure_mesh_link(structure / "isotrop.npz", run_directory / "isotrop.npz")
    write_material_krn(structure / "isotrop.krn", run_directory / "isotrop.krn", sample)
    write_p2(run_directory / "isotrop.p2", sweep)


def main() -> None:
    """Prepare and optionally execute one complete material-point ensemble."""
    args = parse_args()
    sample = load_sample(args.manifest.resolve(), args.sample_id)
    sweep = make_field_sweep(args, sample)
    structures = discover_structures(args.structures_dir.resolve(), args.max_structures)
    output_directory = args.output_root.resolve() / sample.sample_id
    output_directory.mkdir(parents=True, exist_ok=True)

    command = [
        args.tommos_executable,
        "loop",
        "isotrop",
        "--mesh",
        "isotrop.npz",
        "--add-shell",
        "--out-dir",
        "hyst_isotrop",
        "--snapshot-every",
        "0",
    ]
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "status": "preparing",
        "sample": asdict(sample),
        "field_sweep": asdict(sweep),
        "manifest": str(args.manifest.resolve()),
        "structures_directory": str(args.structures_dir.resolve()),
        "output_directory": str(output_directory),
        "structure_count": len(structures),
        "structure_names": [structure.name for structure in structures],
        "tommos_command": command,
        "snapshot_every": 0,
        "workflow_commit": git_commit(REPOSITORY_ROOT),
        "solver_commit": solver_revision(args.solver_repo, args.tommos_executable),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "structures": {},
    }
    metadata_path = output_directory / "run_metadata.json"

    for structure in structures:
        structure_run = output_directory / structure.name
        prepare_structure_run(structure, structure_run, sample, sweep)
        result_path = structure_run / "hyst_isotrop" / "isotrop.mh"
        structure_metadata = metadata["structures"].setdefault(structure.name, {})
        structure_metadata["run_directory"] = str(structure_run)
        structure_metadata["result"] = str(result_path)

        if result_path.is_file():
            if args.resume:
                structure_metadata["status"] = "skipped_existing"
                print(f"[{structure.name}] existing result retained")
                continue
            raise FileExistsError(
                f"Result already exists; use --resume or a different output root: {result_path}"
            )
        if args.dry_run:
            structure_metadata["status"] = "prepared"
            print(f"[{structure.name}] prepared dry run")
            continue

        executable = shutil.which(args.tommos_executable)
        if executable is None:
            raise FileNotFoundError(
                f"Tommos executable not found: {args.tommos_executable}"
            )
        structure_metadata["status"] = "running"
        write_json_atomic(metadata_path, metadata)
        started = time.monotonic()
        log_path = structure_run / "solver.log"
        print(f"[{structure.name}] starting tommos")
        try:
            with log_path.open("w", encoding="utf-8") as log_stream:
                subprocess.run(
                    command,
                    cwd=structure_run,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        except subprocess.CalledProcessError:
            structure_metadata["status"] = "failed"
            structure_metadata["elapsed_seconds"] = time.monotonic() - started
            metadata["status"] = "failed"
            write_json_atomic(metadata_path, metadata)
            raise

        if not result_path.is_file():
            structure_metadata["status"] = "failed_missing_result"
            metadata["status"] = "failed"
            write_json_atomic(metadata_path, metadata)
            raise FileNotFoundError(
                f"Tommos completed without expected result: {result_path}"
            )
        structure_metadata["status"] = "completed"
        structure_metadata["elapsed_seconds"] = time.monotonic() - started
        print(
            f"[{structure.name}] completed in {structure_metadata['elapsed_seconds']:.1f} s"
        )

    metadata["status"] = "prepared" if args.dry_run else "completed"
    metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json_atomic(metadata_path, metadata)
    print(f"Material point {sample.sample_id}: {metadata['status']}")
    print(f"Run metadata: {metadata_path}")


if __name__ == "__main__":
    main()
