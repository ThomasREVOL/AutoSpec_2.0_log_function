#!/bin/bash

SCRIPT_DIR=$(dirname "$(realpath "$0")")
echo "Script directory: ${SCRIPT_DIR}"

AUTOSPEC_DIR=${SCRIPT_DIR}/../..
SUITESPARSE=${AUTOSPEC_DIR}/data/SuiteSparse
SRC_DIR=${SCRIPT_DIR}/../evaluation/evaluation_python

mkdir -p ${SUITESPARSE}

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export SUITESPARSE=${AUTOSPEC_DIR}/data/SuiteSparse
export PYTHONPATH=${AUTOSPEC_DIR}/src:${PYTHONPATH}
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH=${AUTOSPEC_INFERENCE_CHECKPOINT_PATH:-${AUTOSPEC_DIR}/checkpoints/linsolve_model_10_layer.pth}

conda activate autospec

# matrix examples
# Wissgott/parabolic_fem, Janna/Emilia_923, DNVS/shipsec5, Schmid/thermal1, UTEP/Dubcova2, AMD/G2_circuit, AMD/G3_circuit, Janna/Flan_1565, Oberwolfach/gyro_m

problem=$1
diag_scaling=False
autospec_source=infer
autospec_B=$2 # identity, diag_inv, amg, ichol, bjacobi
autospec_probe_iters=$3 # 50, 200
max_iters=$4
seed=$5

autospec_num_coeffs="${EVAL_NUM_COEFFS:-5}"
autospec_backbone_input_dim="${EVAL_BACKBONE_INPUT_DIM:-5}"
autospec_model_degree="${EVAL_MODEL_DEGREE:-10}"

# Chebyshev's residual polynomial must be ODD-degree: above the probe interval, it grows with sign (-1)^degree, so an even degree makes the preconditioner indefinite. AutoSpec costs autospec_model_degree+1 matvecs; the nearest safe Chebyshev degrees give one fewer (+1) or one more (+3).
chebyshev_degree="${EVAL_CHEB_DEGREE:-$((autospec_model_degree + 1))}"
cg_restart="${EVAL_CG_RESTART:-none}"
rhs="${EVAL_RHS:-b_randn}"

out_path=${AUTOSPEC_EVAL_OUT:-${AUTOSPEC_DIR}/checkpoints/suitesparse_eval}
mkdir -p ${out_path}

cd ${SRC_DIR}

python ./run_suitesparse_evaluation.py \
    --location ${SUITESPARSE}/ssget/mat \
    --problem ${problem} \
    --solver cg \
    --preconditioners autospec chebyshev \
    --diagonal_scaling ${diag_scaling} \
    --rhs ${rhs} \
    --cg_restart ${cg_restart} \
    --autospec_source ${autospec_source} \
    --seed ${seed} \
    --autospec_B ${autospec_B} \
    --autospec_probe_iters ${autospec_probe_iters} \
    --max_iters ${max_iters} \
    --chebyshev_degree ${chebyshev_degree} \
    --autospec_model_degree ${autospec_model_degree} \
    --autospec_num_coeffs ${autospec_num_coeffs} \
    --autospec_backbone_input_dim ${autospec_backbone_input_dim} \
    --out_path ${out_path} \
    --no-skip_if_output_exists
