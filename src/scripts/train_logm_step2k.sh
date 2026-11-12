#!/bin/bash
# Step 2 on the realistic mix with a wider network and/or the generator's condition numbers (src/train_logm_step2k.py;
# phase1_logm/results/step2_mix_and_width.md). Extra options: REALISTIC_SHARE (0.5), INPUT_MODE (interval), MOMENTS (0),
# HID_DIM (16; 64 for the wide arms), KAPPA_MATCH (empty; 1 for the generator's kappa distribution in the realistic half).
# The settled configuration otherwise: exact state with the true scale, log input, penalty weight 0.3, scaling eps 0.5,
# 1300 epochs with the 130-epoch warm-up, the range hinge off. Activate the environment first.
# Width: the step 2 block relu_mlp_norm ignores hid_dim (its hidden layer is 11 wide, state_dim; found 5 November), so
# any HID_DIM other than 16 selects relu_mlp_norm_hid, which uses it. MLP_BLOCK overrides the choice.
if [ -z "${MLP_BLOCK}" ]; then
    if [ "${HID_DIM:-16}" = 16 ]; then MLP_BLOCK=relu_mlp_norm; else MLP_BLOCK=relu_mlp_norm_hid; fi
fi

SCRIPT_DIR=$(dirname "$(realpath "$0")")
AUTOSPEC_DIR=${SCRIPT_DIR}/../..
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export CKPT_SRC_DIR=${AUTOSPEC_DIR}/checkpoints/randnla/logm_step2
mkdir -p ${CKPT_SRC_DIR}

cd ${AUTOSPEC_DIR}/src
python ./train_logm_step2k.py \
    --transition "${TRANSITION:-quadratic}" \
    --seed "${STEP2_SEED:-8000}" \
    --epochs "${STEP2_EPOCHS:-1300}" \
    --warmup "${WARMUP:-0.1}" \
    --lr "${STEP2_LR:-0.0005}" \
    --weight_decay 0.01 \
    --dataset_size 10000 \
    --bs 500 \
    --eval_dim 1000 \
    --T "${STEP2_T:-10}" \
    --hid_dim "${HID_DIM:-16}" \
    --input_dim 5 \
    --mlp_block "${MLP_BLOCK}" \
    --input_transform "${INPUT_TRANSFORM:-log}" \
    --penalty_weight "${PENALTY_WEIGHT:-0.3}" \
    --scale_eps "${SCALE_EPS:-0.5}" \
    --range_hinge_weight "${RANGE_HINGE_WEIGHT:-0}" \
    --range_tau "${RANGE_TAU:-12}" \
    --range_quantile "${RANGE_QUANTILE:-0.1}" \
    --collapse_share 0.01 \
    --dtype single \
    --data_dir "${DATA_DIR:-../data/logm_step2}" \
    --realistic_share "${REALISTIC_SHARE:-0.5}" \
    --input_mode "${INPUT_MODE:-interval}" \
    --moments "${MOMENTS:-0}" \
    ${KAPPA_MATCH:+--kappa_match} \
    ${STOP_AFTER:+--stop_after ${STOP_AFTER}}
