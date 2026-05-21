#!/bin/bash

SCRIPT_DIR=$(dirname "$(realpath "$0")")
echo "Script directory: ${SCRIPT_DIR}"

AUTOSPEC_DIR=${SCRIPT_DIR}/../..
SRC_DIR=${AUTOSPEC_DIR}/src

if [ -n "${SUITESPARSE:-}" ] ; then
    mkdir -p ${SUITESPARSE}
fi

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export CKPT_SRC_DIR=${AUTOSPEC_DIR}/checkpoints/randnla/eigenvalue_problem
mkdir -p ${CKPT_SRC_DIR}

conda init
conda activate autospec

T=10
num_layers=${T}
shift_ratio=0.8

num_coeffs=4
norm=aq_2_randperm

lr=0.001
epochs=1500
loss=${1:-grad_layer_ratio}

append_layers_from_ckpt=False
default_freeze_layers=12
if [ "$append_layers_from_ckpt" = "False" ] ; then
    freeze_layers=0
else
    freeze_layers=${default_freeze_layers}
fi

finetune_shift_ratio=1.0
finetune_dataset_size=200
finetune_wd=0.01

head_lr=0.001
head_epochs=500
head_bs=50
head_shift_ratio=1.0
l1_lambda=0.0
l1_lambda_2=${l1_lambda}

actual_iters=${T}
embedding_input_dim=20

cd ${SRC_DIR}

python ./train_eigs_embedding.py \
    --d 1000 \
    --eval_dim 250 \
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
    --weight_decay ${finetune_wd} \
    --hid_dim 16 \
    --input_dim 5 \
    --num_layers ${num_layers} \
    --mlp_block mlp_norm \
    --input_values ori_svals \
    --train_data_type mixed \
    --recurr_len 0 \
    --recurr_coeff_reg False \
    --init_with_ckpt False \
    --recurr_reg_lambda 1 \
    --recurr_type none \
    --start_idx -1 \
    --append_layers_from_ckpt ${append_layers_from_ckpt} \
    --freeze_layers ${freeze_layers} \
    --finetune_loss log_ratio_exp \
    --finetune_dataset_size ${finetune_dataset_size} \
    --finetune_lr_schedule cosine \
    --finetune_wd ${finetune_wd} \
    --finetune_warmup 0.05 \
    --shift_ratio ${shift_ratio} \
    --data_used failure \
    --finetune_shift_ratio ${finetune_shift_ratio} \
    --num_unfreeze_layers 2 \
    --finetune_input_values subspace_iter \
    --objective subspace \
    --approx_tol 1e-4 \
    --head_bs ${head_bs} \
    --head_optim adamw \
    --head_seed 42 \
    --head_l1_lambda ${l1_lambda} \
    --head_l1_lambda_2 ${l1_lambda_2} \
    --head_shift_ratio ${head_shift_ratio} \
    --ft_head_lr ${head_lr} \
    --ft_head_epochs ${head_epochs} \
    --head_ft_actual_iters ${actual_iters} \
    --embedding_input_dim ${embedding_input_dim} \
    --augment_train_data False \
    --dtype single

