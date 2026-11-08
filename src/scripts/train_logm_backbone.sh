#!/bin/bash
# Step 1 of Phase 1 (T59): the quadratic transition with nothing else changed. Every setting is the
# linear backbone's (train_linsolve_backbone.sh) except the model. Activate the environment first.

SCRIPT_DIR=$(dirname "$(realpath "$0")")
echo "Script directory: ${SCRIPT_DIR}"

AUTOSPEC_DIR=${SCRIPT_DIR}/../..
SRC_DIR=${AUTOSPEC_DIR}/src

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export CKPT_SRC_DIR=${AUTOSPEC_DIR}/checkpoints/randnla/logm_backbone
mkdir -p ${CKPT_SRC_DIR}

T="${BACKBONE_LAYERS:-10}"
num_layers=${T}
shift_ratio=0.0
spike_ratio="${SPIKE_RATIO:-0.0}"
spike_mode="${SPIKE_MODE:-gap}"

norm=aq_2_randperm

lr="${BACKBONE_LR:-0.0005}"
epochs="${BACKBONE_EPOCHS:-1300}"
loss="${BACKBONE_LOSS:-log_ratio_exp_cond_8}"

input_dim="${BACKBONE_INPUT_DIM:-5}"
input_coeffs=False
normalize=max
cond_eps=1e-8
cond_relative=True

seed="${BACKBONE_SEED:-6000}"
mlp_block="${MLP_BLOCK:-relu_mlp_norm}"
transition="${TRANSITION:-quadratic}"
state_norm="${STATE_NORM:-rms}"
data_dir="${DATA_DIR:-../data/randnla/linsolve_train_datasets}"
hid_dim="${HID_DIM:-16}"
max_kappa="${MAX_KAPPA:-}"     # empty: no condition-number filter
coeff_base="${COEFF_BASE:-none}"             # comp_2x6: start at the 2 x 6 composition
input_transform="${INPUT_TRANSFORM:-none}"   # log: the network reads the logs of the eigenvalues
warmup="${WARMUP:-0.1}"                      # the warm-up's share of the epochs (0.1: 130 of 1300)

wd=0.01

cd ${SRC_DIR}

python ./train_logm_backbone.py \
    --d 1000 \
    --eval_dim 1000 \
    --T ${T} \
    --sketch_dim 10 \
    --input_id True \
    --lr_schedule cosine \
    --loss ${loss} \
    --dataset_size 10000 \
    --bs 500 \
    --epochs ${epochs} \
    --lr ${lr} \
    --optim adamw \
    --seed ${seed} \
    --norm ${norm} \
    --warmup ${warmup} \
    --weight_decay ${wd} \
    --hid_dim ${hid_dim} \
    --input_dim ${input_dim} \
    --num_layers ${num_layers} \
    --mlp_block ${mlp_block} \
    --input_values ori_svals \
    --shift_ratio ${shift_ratio} \
    --spike_ratio ${spike_ratio} \
    --spike_mode ${spike_mode} \
    --train_data_type mixed \
    --dtype single \
    --continue_from_ckpt False \
    --input_coeffs ${input_coeffs} \
    --normalize ${normalize} \
    --cond_eps ${cond_eps} \
    --cond_relative ${cond_relative} \
    --transition ${transition} \
    --state_norm ${state_norm} \
    --coeff_base ${coeff_base} \
    --input_transform ${input_transform} \
    --data_dir ${data_dir} ${max_kappa:+--max_kappa ${max_kappa}}
