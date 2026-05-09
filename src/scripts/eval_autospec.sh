#!/bin/bash

SCRIPT_DIR=$(dirname "$(realpath "$0")")
echo "Script directory: ${SCRIPT_DIR}"

AUTOSPEC_DIR=${SCRIPT_DIR}/../..
SUITESPARSE=${AUTOSPEC_DIR}/data/SuiteSparse
SRC_DIR=${SCRIPT_DIR}/../GNP/examples

mkdir -p ${SUITESPARSE}

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export SUITESPARSE=${AUTOSPEC_DIR}/data/SuiteSparse
export PYTHONPATH=${AUTOSPEC_DIR}/src/GNP:${PYTHONPATH}
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH=<enter/the/checkpoints/path/for/trained/model>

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

autospec_num_coeffs=5
autospec_model_degree=10
chebyshev_degree=$((autospec_model_degree + 1))

out_path=${AUTOSPEC_DIR}/checkpoints/suitesparse_eval
mkdir -p ${out_path}

cd ${SRC_DIR}

python ./all_in_one.py \
    --location ${SUITESPARSE}/ssget/mat \
    --problem ${problem} \
    --solver cg \
    --preconditioners autospec chebyshev \
    --diagonal_scaling ${diag_scaling} \
    --cg_restart none \
    --autospec_source ${autospec_source} \
    --seed ${seed} \
    --autospec_B ${autospec_B} \
    --autospec_probe_iters ${autospec_probe_iters} \
    --max_iters ${max_iters} \
    --chebyshev_degree ${chebyshev_degree} \
    --autospec_model_degree ${autospec_model_degree} \
    --autospec_num_coeffs ${autospec_num_coeffs} \
    --out_path ${out_path} \
    --no-skip_if_output_exists
