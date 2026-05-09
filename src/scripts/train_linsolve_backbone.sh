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

conda init
conda activate sparseml

T=10
num_layers=${T}
shift_ratio=0.0

norm=aq_2_randperm

lr=0.001
epochs=1250
loss=log_ratio_exp_cond_4

input_dim=5
num_coeffs=5
input_coeffs=False
normalize=max
cond_eps=1e-8
cond_relative=True

wd=0.01

cd ${SRC_DIR}

python ./train_linsolve_backbone.py \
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
    --seed 6000 \
    --norm ${norm} \
    --warmup 0.1 \
    --weight_decay ${wd} \
    --hid_dim 16 \
    --input_dim ${input_dim} \
    --num_layers ${num_layers} \
    --mlp_block mlp_norm \
    --input_values ori_svals \
    --shift_ratio ${shift_ratio} \
    --init_process False \
    --train_data_type mixed \
    --dtype single \
    --recurr_len 0 \
    --recurr_coeff_reg False \
    --recurr_reg_lambda 1 \
    --recurr_type none \
    --start_idx -1 \
    --continue_from_ckpt False \
    --input_coeffs ${input_coeffs} \
    --normalize ${normalize} \
    --cond_eps ${cond_eps} \
    --cond_relative ${cond_relative} \
