#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Internal usage: $0 PARAMETERIZATION OBJECTIVE [PROBLEM] [DEGREE] [EXTRA_ARGS...]" >&2
    exit 2
fi

parameterization=$1
objective=$2
shift 2

problem="${1:-${PROBLEM:-AMD/G3_circuit}}"
if [[ $# -gt 0 ]]; then
    shift
fi
degree="${1:-${DEGREE:-11}}"
if [[ $# -gt 0 ]]; then
    shift
fi

script_dir=$(dirname "$(realpath "$0")")
experiment_dir=$(realpath "${script_dir}/..")
src_dir=$(realpath "${experiment_dir}/..")
repo_dir=$(realpath "${src_dir}/..")

suitesparse_location="${SUITESPARSE_LOCATION:-${repo_dir}/data/SuiteSparse/ssget/mat}"
out_path="${OUT_PATH:-${repo_dir}/checkpoints/per_instance_polynomial_fitting}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="${PYTHON_BIN}"
elif python -c "import mat73, numpy, pyamg, scipy, ssgetpy, torch" >/dev/null 2>&1; then
    python_bin=$(command -v python)
elif command -v conda >/dev/null 2>&1; then
    conda_base=$(conda info --base)
    source "${conda_base}/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-autospec}"
    python_bin="${CONDA_PREFIX}/bin/python"
else
    echo "Could not find a Python environment with the AutoSpec dependencies." >&2
    echo "Set PYTHON_BIN or activate the autospec environment." >&2
    exit 1
fi

export PYTHONPATH="${src_dir}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

command=(
    "${python_bin}"
    "${experiment_dir}/run_experiment.py"
    --parameterization "${parameterization}"
    --objective "${objective}"
    --problem "${problem}"
    --degree "${degree}"
    --direct_basis "${DIRECT_BASIS:-shifted_chebyshev}"
    --location "${suitesparse_location}"
    --out_path "${out_path}"
    --rhs "${RHS:-b_randn}"
    --diagonal_scaling "${DIAGONAL_SCALING:-False}"
    --ichol_preprocessing "${ICHOL_PREPROCESSING:-False}"
    --autospec_B "${AUTOSPEC_B:-jacobi}"
    --seed "${SEED:-0}"
    --device "${DEVICE:-auto}"
    --probe_iters "${PROBE_ITERS:-50}"
    --probe_k "${PROBE_K:-20}"
    --values_per_end "${VALUES_PER_END:-20}"
    --interpolation_points "${INTERPOLATION_POINTS:-64}"
    --interpolation_strategy "${INTERPOLATION_STRATEGY:-linear}"
    --residual_mode "${RESIDUAL_MODE:-ignore}"
    --scaling_multiplier "${SCALING_MULTIPLIER:-1.5}"
    --dense_grid_points "${DENSE_GRID_POINTS:-4096}"
    --positive_floor_ratio "${POSITIVE_FLOOR_RATIO:-1e-12}"
    --minimax_positivity_margin "${MINIMAX_POSITIVITY_MARGIN:-0.0}"
    --minimax_exchange_iterations "${MINIMAX_EXCHANGE_ITERATIONS:-0}"
    --minimax_exchange_tolerance "${MINIMAX_EXCHANGE_TOLERANCE:-1e-8}"
    --recurrence_num_coeffs "${RECURRENCE_NUM_COEFFS:-5}"
    --recurrence_ls_max_nfev "${RECURRENCE_LS_MAX_NFEV:-5000}"
    --recurrence_minimax_maxiter "${RECURRENCE_MINIMAX_MAXITER:-2000}"
    --optimizer_ftol "${OPTIMIZER_FTOL:-1e-12}"
    --optimizer_xtol "${OPTIMIZER_XTOL:-1e-12}"
    --optimizer_gtol "${OPTIMIZER_GTOL:-1e-12}"
    --block_size "${BLOCK_SIZE:-32}"
)

if [[ -n "${LEAST_SQUARES_RCOND:-}" ]]; then
    command+=(--least_squares_rcond "${LEAST_SQUARES_RCOND}")
fi
if [[ -n "${FILL_FACTOR:-}" ]]; then
    command+=(--fill_factor "${FILL_FACTOR}")
fi
if [[ -n "${ILU_FACTORS_FILE:-}" ]]; then
    command+=(--ilu_factors_file "${ILU_FACTORS_FILE}")
fi
if [[ -n "${BJAC_LU_FACTORS_FILE:-}" ]]; then
    command+=(--bjac_lu_factors_file "${BJAC_LU_FACTORS_FILE}")
fi
if [[ "${SAVE_ILU_FACTORS:-False}" == "True" ]]; then
    command+=(--save_ilu_factors)
fi
if [[ "${SAVE_BJAC_LU_FACTORS:-False}" == "True" ]]; then
    command+=(--save_bjac_lu_factors)
fi
if [[ "${ICHOL_FALLBACK_ILU:-True}" == "False" ]]; then
    command+=(--no-ichol_fallback_ilu)
fi
if [[ "${OVERWRITE:-False}" == "True" ]]; then
    command+=(--overwrite)
fi
if [[ $# -gt 0 ]]; then
    command+=("$@")
fi

echo "Python interpreter: ${python_bin}"
echo "Experiment: ${parameterization}/${objective}"
echo "Problem: ${problem}"
echo "Polynomial degree: ${degree}"
if [[ "${parameterization}" == "direct" ]]; then
    echo "Direct polynomial basis: ${DIRECT_BASIS:-shifted_chebyshev}"
fi
echo "Output root: ${out_path}"

"${command[@]}"
