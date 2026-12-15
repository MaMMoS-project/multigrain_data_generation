#!/bin/bash
#SBATCH --job-name=tommos_soft
#SBATCH --partition=gpu-v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=bsw_soft_%A_%a.out
#SBATCH --error=bsw_soft_%A_%a.err

set -euo pipefail

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "Submit this script with an explicit array, for example --array=1-56%56." >&2
    exit 2
fi

SOLVER_REPO=${SOLVER_REPO:-}
if [[ -z "${SOLVER_REPO}" && -z "${WORKFLOW_REPO:-}" ]] &&
   [[ ! -f "${SLURM_SUBMIT_DIR}/evaluate_materials/run_bsw_material_point.py" ]]; then
    SOLVER_REPO=${SLURM_SUBMIT_DIR}
fi
if [[ -n "${SOLVER_REPO}" ]]; then
    PROJECT_PARENT=${PROJECT_PARENT:-$(dirname "${SOLVER_REPO}")}
    WORKFLOW_REPO=${WORKFLOW_REPO:-${PROJECT_PARENT}/multigrain_data_generation}
else
    WORKFLOW_REPO=${WORKFLOW_REPO:-${SLURM_SUBMIT_DIR}}
    PROJECT_PARENT=${PROJECT_PARENT:-$(dirname "${WORKFLOW_REPO}")}
fi
SELECTION_FILE=${SELECTION_FILE:-${WORKFLOW_REPO}/intrinsic_parmater_samples/bsw_rj_below_0p95_pilot56.csv}
SELECTION_NAME=$(basename "${SELECTION_FILE}" .csv)
RUNS_ROOT=${RUNS_ROOT:-${PROJECT_PARENT}/multigrain_runs/bsw_soft_magnets_fixed5T/${SELECTION_NAME}}
if [[ -z "${STRUCTURES_DIR:-}" ]]; then
    if [[ -d "${WORKFLOW_REPO}/evaluate_materials/base_structures_h2" ]]; then
        STRUCTURES_DIR=${WORKFLOW_REPO}/evaluate_materials/base_structures_h2
    else
        STRUCTURES_DIR=${WORKFLOW_REPO}/evaluate_materials/base_structures
    fi
fi

if [[ -n "${SOLVER_REPO}" && ! -d "${SOLVER_REPO}" ]]; then
    echo "Solver repository not found: ${SOLVER_REPO}" >&2
    exit 2
fi
if [[ ! -d "${WORKFLOW_REPO}" ]]; then
    echo "Workflow repository not found: ${WORKFLOW_REPO}" >&2
    exit 2
fi
if [[ ! -f "${SELECTION_FILE}" ]]; then
    echo "Selection file not found: ${SELECTION_FILE}" >&2
    exit 2
fi
if [[ ! -d "${STRUCTURES_DIR}" ]]; then
    echo "H2 structures not found: ${STRUCTURES_DIR}" >&2
    exit 2
fi

SAMPLE_ID=$(awk -F',' -v task="${SLURM_ARRAY_TASK_ID}" 'NR == task + 1 {gsub(/\r/, "", $1); print $1}' "${SELECTION_FILE}")
if [[ -z "${SAMPLE_ID}" ]]; then
    echo "No selection row for array task ${SLURM_ARRAY_TASK_ID}." >&2
    exit 2
fi

SAMPLE_RUN_DIR=${RUNS_ROOT}/${SAMPLE_ID}
mkdir -p "${SAMPLE_RUN_DIR}"

export PYTHONNOUSERSITE=1
export JAX_ENABLE_X64=True
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
CUDA_PYTHON=(pixi run --locked -e cuda python)
if [[ -n "${SOLVER_REPO}" || -n "${PYTHON_BIN:-}" ]]; then
    PYTHON_BIN=${PYTHON_BIN:-${SOLVER_REPO}/.pixi/envs/cuda/bin/python}
    if [[ ! -x "${PYTHON_BIN}" ]]; then
        echo "CUDA Python interpreter not found or not executable: ${PYTHON_BIN}" >&2
        exit 2
    fi
    export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
    if ! command -v tommos >/dev/null 2>&1; then
        echo "tommos not found in CUDA environment PATH." >&2
        exit 2
    fi
    CUDA_PYTHON=("${PYTHON_BIN}")
fi

echo "=== BSW soft-magnet fixed-field material point ==="
echo "Job: ${SLURM_JOB_ID}"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
echo "Node: $(hostname)"
echo "Sample: ${SAMPLE_ID}"
if [[ -n "${SOLVER_REPO}" ]]; then
    echo "Solver repository: ${SOLVER_REPO}"
fi
echo "Workflow repository: ${WORKFLOW_REPO}"
echo "Selection: ${SELECTION_FILE}"
echo "Runs root: ${RUNS_ROOT}"
echo "H2 structures: ${STRUCTURES_DIR}"
echo "Field protocol: +5 T to -5 T in -0.005 T steps (2001 points)"

cd "${SOLVER_REPO:-${WORKFLOW_REPO}}"
RUNNER_ARGS=(--sample-id "${SAMPLE_ID}")
if [[ -n "${SOLVER_REPO}" ]]; then
    git rev-parse HEAD
    RUNNER_ARGS+=(--solver-repo "${SOLVER_REPO}")
fi
"${CUDA_PYTHON[@]}" --version
"${CUDA_PYTHON[@]}" -c '
import shutil
import sys

import jax

print("Python interpreter:", sys.executable)
print("Tommos executable:", shutil.which("tommos"))
print("JAX devices:", jax.devices())
'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

GPU_LOG=${SAMPLE_RUN_DIR}/gpu_samples.csv
nvidia-smi \
    --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu,power.draw \
    --format=csv \
    -l 5 > "${GPU_LOG}" &
GPU_MONITOR_PID=$!

cleanup_gpu_monitor() {
    kill "${GPU_MONITOR_PID}" 2>/dev/null || true
    wait "${GPU_MONITOR_PID}" 2>/dev/null || true
}
trap cleanup_gpu_monitor EXIT

/usr/bin/time -v -o "${SAMPLE_RUN_DIR}/runner_time.txt" \
    "${CUDA_PYTHON[@]}" "${WORKFLOW_REPO}/evaluate_materials/run_bsw_material_point.py" \
    "${RUNNER_ARGS[@]}" \
    --manifest "${WORKFLOW_REPO}/intrinsic_parmater_samples/bsw_intrinsic_manifest.csv" \
    --structures-dir "${STRUCTURES_DIR}" \
    --output-root "${RUNS_ROOT}" \
    --hstart 5.0 \
    --hfinal -5.0 \
    --hstep -0.005 \
    --resume

/usr/bin/time -v -o "${SAMPLE_RUN_DIR}/analysis_time.txt" \
    "${CUDA_PYTHON[@]}" "${WORKFLOW_REPO}/evaluate_materials/analyze_bsw_material_point.py" \
    --run-dir "${SAMPLE_RUN_DIR}" \
    --demag-factor 0.3333333333333333

cleanup_gpu_monitor
trap - EXIT

echo "=== Completed ${SAMPLE_ID} ==="
ls -lh "${SAMPLE_RUN_DIR}/ensemble_curve.csv" "${SAMPLE_RUN_DIR}/summary.csv"
