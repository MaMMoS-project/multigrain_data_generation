#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/../.." && pwd)"
solver_repo="${SOLVER_REPO:-$(dirname -- "$repo_dir")/tommos}"
sample_id=bsw_008116
manifest="$repo_dir/intrinsic_parmater_samples/bsw_intrinsic_manifest.csv"

if [[ ! -x "$solver_repo/.pixi/envs/cuda/bin/python" ]]; then
    echo "Install the CUDA environment in the Tommos checkout at $solver_repo first." >&2
    exit 2
fi

mkdir -p "$repo_dir/runs"
pilot_dir="$(mktemp -d "$repo_dir/runs/pilot.XXXXXX")"
# The Slurm job and the submitting user both need access to these files.
selection_file="$pilot_dir/bsw_selection.csv"

if ! awk -F, -v id="$sample_id" '
    NR == 1 { print }
    $1 == id { print; matches++ }
    END { if (matches != 1) exit 1 }
' "$manifest" > "$selection_file"; then
    echo "Expected exactly one row for $sample_id in $manifest" >&2
    exit 1
fi

ARRAY_SPEC=1 \
    SELECTION_FILE="$selection_file" \
    RUNS_ROOT="$pilot_dir/scaled" \
    LOG_DIR="$pilot_dir/logs" \
    SOLVER_REPO="$solver_repo" \
    "$script_dir/submit_bsw_array_mpsd.sh"

echo "Pilot directory: $pilot_dir"
