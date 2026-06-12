#!/bin/bash

SCRIPT_DIR=$(dirname "$(realpath "$0")")
echo "Script directory: ${SCRIPT_DIR}"

AUTOSPEC_DIR=${SCRIPT_DIR}/../..
SRC_DIR=${AUTOSPEC_DIR}/src

mkdir -p ${SUITESPARSE}

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export CKPT_SRC_DIR=${AUTOSPEC_DIR}/checkpoints/randnla/eigenvalue_problem
mkdir -p ${CKPT_SRC_DIR}

conda init
conda activate autospec

T=10
num_layers=${T}
shift_ratio=0.8

norm=aq_2_randperm
default_freeze_layers=0

lr=0.001
epochs=1500
loss=grad_layer_ratio
append_layers_from_ckpt=False
if [ "$append_layers_from_ckpt" = "False" ] ; then
    freeze_layers=0
else
    freeze_layers=${default_freeze_layers}
fi

mlp_block=linear_norm

num_coeffs=4
continue_from_ckpt=False

input_dim=5
wd=0.01

cd ${SRC_DIR}

python ./train_eigs_backbone.py \
    --d 1000 \
    --eval_dim 1000 \
    --T ${T} \
    --sketch_dim 10 \
    --num_coeffs ${num_coeffs} \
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
    --mlp_block ${mlp_block} \
    --input_values ori_svals \
    --shift_ratio ${shift_ratio} \
    --train_data_type mixed \
    --dtype single \
    --continue_from_ckpt ${continue_from_ckpt} \
    --append_layers_from_ckpt ${append_layers_from_ckpt} \
    --freeze_layers ${freeze_layers}
