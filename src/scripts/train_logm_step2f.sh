#!/bin/bash
# Step 2 with a spectral feature input (src/train_logm_step2f.py: quantiles or Ritz values; phase1_logm/results/step2_feature_inputs.md).
# Extra options: REALISTIC_SHARE (0.5), INPUT_MODE (interval), FEATURES (quantiles, ritz or moments), MOMENTS (8, the number of features).
# The settled configuration by default: exact state with the true scale, log input, penalty weight 0.3, scaling eps 0.5,
# 1300 epochs with the 130-epoch warm-up, the range hinge off. Activate the environment first.

SCRIPT_DIR=$(dirname "$(realpath "$0")")
AUTOSPEC_DIR=${SCRIPT_DIR}/../..
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export CKPT_SRC_DIR=${AUTOSPEC_DIR}/checkpoints/randnla/logm_step2
mkdir -p ${CKPT_SRC_DIR}

cd ${AUTOSPEC_DIR}/src
python ./train_logm_step2f.py \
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
    --hid_dim 16 \
    --input_dim 5 \
    --mlp_block relu_mlp_norm \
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
    --moments "${MOMENTS:-8}" \
    --features "${FEATURES:-quantiles}" \
    ${STOP_AFTER:+--stop_after ${STOP_AFTER}}
