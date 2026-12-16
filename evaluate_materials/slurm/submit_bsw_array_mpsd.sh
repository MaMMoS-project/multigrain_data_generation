#!/usr/bin/env bash
set -euo pipefail

# GPU partition, GPU type, CPUs, and memory are defined in
# run_bsw_array_mpsd.slurm. This wrapper defines only the campaign submission.
# ARRAY_SPEC indexes rows of SELECTION_FILE, excluding its header row.
#
# Example:
# ARRAY_SPEC='1-4004%56' \
# SELECTION_FILE="$HOME/wf5/multigrain_runs/configs/bsw_log4004_rows8009_12012.csv" \
# RUNS_ROOT="$HOME/wf5/multigrain_runs/bsw_full12012_h2_tom" \
# LOG_DIR="$HOME/wf5/multigrain_runs/logs/bsw_log_batch" \
# ./evaluate_materials/slurm/submit_bsw_array_mpsd.sh

: "${ARRAY_SPEC:?Set ARRAY_SPEC, for example 1-1000%56.}"
: "${SELECTION_FILE:?Set SELECTION_FILE to the campaign CSV.}"
: "${RUNS_ROOT:?Set RUNS_ROOT to the shared result directory.}"
: "${LOG_DIR:?Set LOG_DIR to the Slurm log directory.}"

WALLTIME="${WALLTIME:-12:00:00}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKFLOW_REPO="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PROJECT_PARENT="$(dirname -- "${WORKFLOW_REPO}")"
SOLVER_REPO="${SOLVER_REPO:-${PROJECT_PARENT}/mumag_matrixfree2}"
SLURM_SCRIPT="${SCRIPT_DIR}/run_bsw_array_mpsd.slurm"

if [[ ! -f "${SELECTION_FILE}" ]]; then
    echo "Selection file not found: ${SELECTION_FILE}" >&2
    exit 2
fi
if [[ ! -d "${SOLVER_REPO}" ]]; then
    echo "Solver repository not found: ${SOLVER_REPO}" >&2
    exit 2
fi

mkdir -p "${LOG_DIR}"

SOLVER_REPO="${SOLVER_REPO}" \
WORKFLOW_REPO="${WORKFLOW_REPO}" \
SELECTION_FILE="${SELECTION_FILE}" \
RUNS_ROOT="${RUNS_ROOT}" \
sbatch \
    --array="${ARRAY_SPEC}" \
    --time="${WALLTIME}" \
    --output="${LOG_DIR}/bsw_%A_%a.out" \
    --error="${LOG_DIR}/bsw_%A_%a.err" \
    "${SLURM_SCRIPT}"
