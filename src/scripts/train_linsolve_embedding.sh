#!/bin/bash

SCRIPT_DIR=$(dirname "$(realpath "$0")")
echo "Script directory: ${SCRIPT_DIR}"

AUTOSPEC_DIR=${SCRIPT_DIR}/../..
SRC_DIR=${AUTOSPEC_DIR}/src

mkdir -p ${SUITESPARSE}

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export CKPT_SRC_DIR=${AUTOSPEC_DIR}/checkpoints/randnla/preconditioned_richardson_iteration
mkdir -p ${CKPT_SRC_DIR}

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

conda init
conda activate autospec

T="${BACKBONE_LAYERS:-15}"
num_layers=${T}
shift_ratio=0.0
spike_ratio="${SPIKE_RATIO:-0.0}"
spike_mode="${SPIKE_MODE:-gap}"
head_spike_ratio="${HEAD_SPIKE_RATIO:--1.0}"
head_warmup_epochs="${HEAD_WARMUP_EPOCHS:-0}"
actual_iters=${T}
num_coeffs=5

normalize=max
input_coeffs=False

seed="${BACKBONE_SEED:-6000}"
head_seed="${HEAD_SEED:-42}"
mlp_block="${MLP_BLOCK:-relu_mlp_norm}"

lr="${BACKBONE_LR:-0.0002}"
epochs="${BACKBONE_EPOCHS:-1500}"
loss="${BACKBONE_LOSS:-log_ratio_exp_cond_16}"
backbone_ckpt="${BACKBONE_CKPT:-best}"

head_lr="${HEAD_LR:-0.001}"
head_epochs="${HEAD_EPOCHS:-500}"
head_input_dim="${HEAD_INPUT_DIM:-20}"
head_shift_ratio=0.0
wd=0.01

head_loss="${HEAD_LOSS:-log_ratio_exp_cond_4}"

cond_eps=1e-8
cond_relative=True
cond_relative_head=True

cd ${SRC_DIR}

python ./train_linsolve_embedding.py \
    --d 1000 \
    --eval_dim 1000 \
    --T ${T} \
    --sketch_dim 10 \
    --num_coeffs ${num_coeffs} \
    --input_id True \
    --lr_schedule cosine \
    --loss ${loss} \
    --dataset_size 10000 \
    --bs 500 \
    --epochs ${epochs} \
    --lr ${lr} \
    --optim adamw \
    --seed ${seed} \
    --norm aq_2_randperm \
    --warmup 0.1 \
    --weight_decay ${wd} \
    --hid_dim 16 \
    --input_dim "${BACKBONE_INPUT_DIM:-5}" \
    --num_layers ${num_layers} \
    --mlp_block ${mlp_block} \
    --input_values ori_svals \
    --train_data_type mixed \
    --shift_ratio ${shift_ratio} \
    --spike_ratio ${spike_ratio} \
    --spike_mode ${spike_mode} \
    --head_spike_ratio ${head_spike_ratio} \
    --head_warmup_epochs ${head_warmup_epochs} \
    --data_used failure \
    --finetune_input_values subspace_iter \
    --objective subspace \
    --approx_tol 1e-4 \
    --head_loss ${head_loss} \
    --head_lr ${head_lr} \
    --head_optim adamw \
    --head_seed ${head_seed} \
    --head_shift_ratio ${head_shift_ratio} \
    --head_epochs ${head_epochs} \
    --actual_iters ${actual_iters} \
    --input_coeffs ${input_coeffs} \
    --head_input_dim ${head_input_dim} \
    --normalize ${normalize} \
    --cond_eps ${cond_eps} \
    --cond_relative ${cond_relative} \
    --cond_relative_head ${cond_relative_head} \
    --backbone_ckpt ${backbone_ckpt} \