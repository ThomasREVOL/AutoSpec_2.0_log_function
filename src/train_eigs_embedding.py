import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
import sys
import argparse
import math

from utils.generate_eigenspectrum import generate_eigs
from torch.optim.lr_scheduler import LambdaLR


from utils.train_utils import extend_tensor_rows_nonuniform, set_seed, compute_eigs_loss, compute_grad_norm, subspace_iteration_diag, get_input_eigs, load_augment_dataset, get_target_eigs
from model.model import EigsBackbone, EigsEmbedding, aq_norm

# use cuda if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

import math
from torch.optim.lr_scheduler import LambdaLR

def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps,
    num_training_steps,
    eta_min=1e-5,
    last_epoch=-1,
    verbose=False
):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        return eta_min + (1.0 - eta_min) * cosine_decay

    return LambdaLR(
        optimizer,
        lr_lambda=lr_lambda,
        last_epoch=last_epoch,
        verbose=verbose
    )


def chebyshev_polynomial(x, p):
    """
    Compute the Chebyshev polynomial of degree p for input x.
    
    Parameters:
    x (torch.Tensor): Input tensor of values.
    p (int): Degree of the Chebyshev polynomial.

    Returns:
    torch.Tensor: Evaluated Chebyshev polynomial of degree p at x.
    """
    if p == 0:
        return torch.ones_like(x), None
    elif p == 1:
        return x, None
    else:
        all_iters = []
        T_prev = torch.ones_like(x)  # T_0(x) = 1
        T_curr = x                   # T_1(x) = x
        for _ in range(2, p + 1):
            T_next = 2 * x * T_curr - T_prev  # Recurrence relation: T_p(x) = 2x T_{p-1}(x) - T_{p-2}(x)
            T_prev, T_curr = T_curr, T_next
            all_iters.append(T_curr)
        return T_curr, torch.stack(all_iters)


def set_seed(seed=42):
    print(f"=====> Set the random seed as {seed}")
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def parse_args():
    parser = argparse.ArgumentParser(description='Deep Unrolled Model')
    parser.add_argument('--d', type=int, default=50, help='Dimension of the matrix')
    parser.add_argument('--eval_dim', type=int, default=50, help='Dimension of the matrix')
    parser.add_argument('--T', type=int, default=10, help='Number of iterations')
    parser.add_argument('--sketch_dim', type=int, default=20, help='Number of iterations')
    parser.add_argument('--dataset_size', type=int, default=20000)
    parser.add_argument('--input_id', type=str, default='False')
    parser.add_argument('--latent_dim', type=int, default=64, help='Dimension of the latent representation')
    parser.add_argument('--num_coeffs', type=int, default=3, help='Number of coefficients to output per iteration')
    parser.add_argument('--bs', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=200, help='Number of epochs')
    parser.add_argument('--lr_schedule', type=str, default='cosine')
    parser.add_argument('--lr', type=float, default=1e-1, help='Random seed')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay for optimizer')
    parser.add_argument('--warmup', type=float, default=0.0, help='Warmup ratio for learning rate')
    parser.add_argument('--loss', type=str, default='ratio', help='Loss function to use')
    parser.add_argument('--optim', type=str, default='sgd', help='optimizer')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--norm', type=str, default='sketch_fro', help='Type of norm to use for normalization')
    parser.add_argument('--hid_dim', type=int, default=64, help='Hidden dimension of the MLP')
    parser.add_argument('--input_dim', type=int, default=10, help='input dimension of the diagonal matrix')
    parser.add_argument('--num_layers', type=int, default=3, help='Number of layers in the MLP')
    parser.add_argument('--data_dir', type=str, default='../data/randnla/eigs_train_datasets', help='Directory to save the data')
    parser.add_argument('--mlp_block', type=str, default='mlp', help='Type of MLP block to use')
    parser.add_argument('--input_values', type=str, default='ori_svals', help='Type of input values to use, default to original singular values')
    parser.add_argument('--train_data_type', type=str, default='fixed', help='Type of training data to use, fixed or mixed')

    parser.add_argument('--shift_ratio', type=float, default=0.0, help='Shift ratio for the input matrix')
    parser.add_argument('--dtype', type=str, default='single', help='Data type to use for training')

    parser.add_argument('--recurr_len', type=int, default=2, help='Number of recurrent modules to apply')
    parser.add_argument('--recurr_coeff_reg', type=str, default='False', help='Whether to use regularize coefficients to achieve recurrence')
    parser.add_argument('--recurr_reg_lambda', type=int, default=1, help='Regularization lambda for recurrent coefficient regularization')
    parser.add_argument('--init_with_ckpt', type=str, default='False', help='Whether to initialize the model with a pre-trained checkpoint')
    parser.add_argument('--recurr_type', type=str, default='repeat', help='Method of recurring the layers during training')
    parser.add_argument('--start_idx', type=int, default=-1, help='Starting index for recurrence')

    parser.add_argument('--append_layers_from_ckpt', type=str, default='False', help='Whether to append layers when loading from checkpoint')
    parser.add_argument('--freeze_layers', type=int, default=10, help='Number of layers to freeze if appending from checkpoint')
    parser.add_argument('--num_unfreeze_layers', type=int, default=2, help='Number of layers to unfreeze during finetuning')

    # data arguments
    parser.add_argument('--finetune_input_values', type=str, default='ori_svals', help='Type of input values to use for finetuning')
    parser.add_argument('--finetune_dataset_size', type=int, default=200, help='Number of data samples for finetuning')
    parser.add_argument('--head_loss', type=str, default='log_ratio_exp', help='Loss function to use for finetuning')
    parser.add_argument('--head_lr_schedule', type=str, default='cosine', help='Learning rate schedule for finetuning')
    parser.add_argument('--head_wd', type=float, default=0.01, help='Weight decay for finetuning')
    parser.add_argument('--head_warmup', type=float, default=0.05, help='Warmup ratio for finetuning')

    # power iteration or subspace iteration
    parser.add_argument('--objective', type=str, default='power', help='Objective for the optimization, power or subspace')
    parser.add_argument('--k_idx', type=int, default=10, help='k for subspace iteration')
    parser.add_argument('--l_idx', type=int, default=100, help='l for subspace iteration')
    parser.add_argument('--approx_tol', type=float, default=1e-2, help='Tolerance for approximating the eigenvalues using Krylov method')

    parser.add_argument('--head_lr', type=float, default=1e-4, help='Learning rate for the decision head')
    parser.add_argument('--l1_lambda', type=float, default=0.0, help='L1 regularization lambda for the decision head')
    parser.add_argument('--l1_lambda_2', type=float, default=0.0, help='L1 regularization lambda for the decision head')
    parser.add_argument('--head_seed', type=int, default=0, help='Random seed for the decision head')
    parser.add_argument('--head_bs', type=int, default=200, help='Batch size for the decision head')
    parser.add_argument('--head_shift_ratio', type=float, default=1.0, help='Shift ratio for the decision head')
    parser.add_argument('--head_optim', type=str, default='adamw', help='Optimizer for the decision head')
    parser.add_argument('--head_epochs', type=int, default=500, help='Number of epochs for training the decision head')
    parser.add_argument('--head_dtype', type=str, default='single', help='Data type to use for training the decision head')

    parser.add_argument('--head_l1_lambda', type=float, default=0.0, help='L1 regularization lambda for the decision head')
    parser.add_argument('--head_l1_lambda_2', type=float, default=0.0, help='L1 regularization lambda for the decision head')

    parser.add_argument('--actual_iters', type=int, default=10, help='Actual number of iterations to run during inference')
    parser.add_argument('--head_ft_actual_iters', type=int, default=10, help='Actual number of iterations to run during inference')
    parser.add_argument('--ft_head_lr', type=float, default=1e-4, help='Learning rate for fine-tuning the decision head')
    parser.add_argument('--ft_head_epochs', type=int, default=300, help='Number of epochs for fine-tuning the decision head')

    parser.add_argument('--embedding_input_dim', type=int, default=20, help='Input dimension for the embedding layer of the decision head')

    parser.add_argument('--distill_lr', type=float, default=1e-4, help='Learning rate for distillation')
    parser.add_argument('--augment_train_data', type=str, default='False', help='Whether to augment the real part of the eigenvalues for training the decision head')
    parser.add_argument('--model_type', type=str, default='combinator', help='Type of model to use, adapter or combinator')
    
    args = parser.parse_args()
    return args

def get_dataset(args, dir_1, dir_2=None, shift_ratio=1.0, num_steps_per_epoch=100, train_dim=500, device='cpu'):
    if shift_ratio in [1.0, 0.0]:
        shift_ratio_1 = shift_ratio
    else:
        shift_ratio_1, shift_ratio_2 = 1.0, 0.0
    if os.path.exists(dir_1):
        train_dataset_1 = torch.load(dir_1).to(device)
        print(f"subset dim: {train_dataset_1.shape[-1]}, shape: {train_dataset_1.shape}")
    else:
        os.makedirs(os.path.dirname(dir_1), exist_ok=True)
        train_dataset_1 = generate_eigs(num_batches=num_steps_per_epoch, batch_size=args.head_bs, dim=train_dim, device=device, shift_ratio=shift_ratio_1)
        print(f"Generated training dataset with shift ratio {shift_ratio_1} shape: {train_dataset_1.shape}.")

    num_batches, batch_size, data_dim = train_dataset_1.shape

    if not dir_2:
        train_dataset = train_dataset_1
    else:
        if train_dataset_1.dim() > 2:
            train_dataset_1 = train_dataset_1.reshape(-1, train_dataset_1.shape[-1])
        rand_indices = torch.randperm(train_dataset_1.shape[0], device=device)
        train_dataset_1 = train_dataset_1[rand_indices]
        if os.path.exists(dir_2):
            train_dataset_2 = torch.load(dir_2).to(device)
            if train_dataset_2.dim() > 2:
                train_dataset_2 = train_dataset_2.reshape(-1, train_dataset_2.shape[-1])
            print(f"subset dim: {train_dataset_2.shape[-1]}, shape: {train_dataset_2.shape}")
        else:
            os.makedirs(os.path.dirname(dir_2), exist_ok=True)
            train_dataset_2 = generate_eigs(num_batches=num_steps_per_epoch, batch_size=args.head_bs, dim=train_dim, device=device, shift_ratio=shift_ratio_2)
            print(f"Generated training dataset with shift ratio {shift_ratio_2} shape: {train_dataset_2.shape}.")

        if train_dataset_2.dim() > 2:
            train_dataset_2 = train_dataset_2.reshape(-1, train_dataset_2.shape[-1])
        rand_indices = torch.randperm(train_dataset_2.shape[0], device=device)
        train_dataset_2 = train_dataset_2[rand_indices]

        # combine two datasets
        num_samples = train_dataset_1.shape[0]
        num_1, num_2 = int(num_samples * shift_ratio), num_samples - int(num_samples * shift_ratio)
        train_dataset = torch.cat([train_dataset_1[:num_1], train_dataset_2[:num_2]], dim=0)

        rand_indices = torch.randperm(train_dataset.shape[0], device=device)
        train_dataset = train_dataset[rand_indices].reshape(num_batches, batch_size, data_dim).to(device)

    return train_dataset

def truncate_spectral_probes(eigvals, residuals, final_dim=20, k=10, l=20):
    # this function truncate the eigenvalue approximation from index range [0, l + 4] to two regions covering k and l
    probe_dim = eigvals.shape[1]
    r_len = final_dim // 2
    k_region_left, l_region_right = max(k - r_len // 2, 0), min(l + r_len // 2, probe_dim - 1)
    k_region_right, l_region_left = k_region_left + r_len, l_region_right - r_len

    eigvals_trunc = torch.concat([eigvals[:, k_region_left: k_region_right], eigvals[:, l_region_left: l_region_right]], dim=-1)
    residuals_trunc = torch.concat([residuals[:, k_region_left: k_region_right], residuals[:, l_region_left: l_region_right]], dim=-1)

    return eigvals_trunc, residuals_trunc

def train_model():
    args = parse_args()
    set_seed(args.head_seed)
    d = args.d  # Dimension
    T = args.head_ft_actual_iters
    num_coeffs = args.num_coeffs
    bs = args.bs
    num_steps_per_epoch = args.finetune_dataset_size // args.head_bs
    total_steps = num_steps_per_epoch * args.ft_head_epochs

    sketch_dim = args.sketch_dim
    num_epochs = args.epochs

    if args.dtype == 'single':
        model_dtype = torch.float32
    elif args.dtype == 'double':
        model_dtype = torch.float64
    else:
        raise ValueError(f"Unknown dtype: {args.dtype}")
    
    if args.train_data_type == 'fixed':
        train_dim_str = f"{args.d}"
    elif args.train_data_type == 'mixed':
        train_dim_str = f"mixed"

    default_ckpt_src_dir = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            '..',
            'checkpoints',
            'randnla',
            'eigenvalue_problem',
        )
    )
    ckpt_src_dir = os.environ.get('CKPT_SRC_DIR', default_ckpt_src_dir)

    save_dir = f"{ckpt_src_dir}/recurr_model/dtype_{args.dtype}/{args.mlp_block}/{args.input_values}/sketch_dim_{sketch_dim}/dataset_size_{args.dataset_size}_train_dim_{train_dim_str}/shift_{args.shift_ratio}/iter_{T}_coeffs_{num_coeffs}_norm_{args.norm}_nlayers_{args.num_layers}_append_{args.append_layers_from_ckpt}_freeze_{args.freeze_layers}/optim_{args.optim}/bs_{bs}/epochs_{num_epochs}/loss_{args.loss}/lr_{args.lr}_schedule_{args.lr_schedule}_warmup_{args.warmup}_wd_{args.weight_decay}/input_dim_{args.input_dim}/hid_dim_{args.hid_dim}/seed_{args.seed}"
    assert os.path.exists(save_dir), f"Checkpoint directory {save_dir} does not exist."
    backbone_ckpt_dir = os.path.join(save_dir, 'final_model.pth')
    backbone_ckpt = torch.load(backbone_ckpt_dir, map_location=device)

    head_optim_str = f"head_optim_{args.head_optim}"
    save_dir = os.path.join(save_dir, f'embedding/dtype_{args.dtype}/actual_iters_{args.head_ft_actual_iters}/aug_{args.augment_train_data}/{head_optim_str}/head_epochs_{args.ft_head_epochs}/head_shift_{args.head_shift_ratio}/lr_{args.ft_head_lr}/l1_lambda_w1_{args.head_l1_lambda}/l1_lambda_w2_{args.head_l1_lambda_2}/seed_{args.head_seed}')
    os.makedirs(save_dir, exist_ok=True)
    print(save_dir)

    # Open files for stdout and stderr redirection
    stdout_file = open(os.path.join(save_dir, 'stdout.log'), 'w')
    stderr_file = open(os.path.join(save_dir, 'stderr.log'), 'w')
    # Redirect stdout and stderr to the files
    sys.stdout = stdout_file
    sys.stderr = stderr_file

    plot_dir = os.path.join(save_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    base_model = EigsBackbone(m=d, T=args.T, num_coeffs=num_coeffs, hid_dim=args.hid_dim, input_dim=args.input_dim, num_layers=args.num_layers, mlp_block=args.mlp_block).to(device)
    base_model.load_state_dict(backbone_ckpt)
    model = EigsEmbedding(base_model, embedding_input_dim=args.embedding_input_dim, args=args).to(device).to(model_dtype)

    if args.head_ft_actual_iters == 20:
        # best_ckpt = torch.load("/pscratch/sd/z/zhliu02/checkpoints/randnla/all_eigs_results/recurr_model/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_0.8/iter_20_coeffs_4_norm_aq_2_randperm_nlayers_20_init_False_append_True_freeze_8/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1/optim_adamw_bs_500_epochs_2000_loss_grad_layer_ratio_lr_0.0005_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/finetune_adapter_zeros/power_iteration/n_iter_20/unfreeze_base_2/ft_input_ori_svals/method_adapter/dataset_type_failure_shift_1.0_dim_mixed_epochs_500_bs_50/loss_log_ratio_exp/optim_adamw_lr_0.0005_schedule_cosine_warmup_0.05_wd_0.0005/seed_42/decision_head_full/dtype_single/actual_iters_10/head_optim_adamw/head_epochs_480/head_shift_1.0/lr_1e-05/l1_lambda_w1_0.0/l1_lambda_w2_0.0/seed_42/final_model.pth")
        # best_ckpt = torch.load("/pscratch/sd/z/zhliu02/checkpoints/randnla/all_eigs_results/recurr_model/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_0.8/iter_20_coeffs_4_norm_aq_2_randperm_nlayers_20_init_False_append_True_freeze_12/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1/optim_adamw_bs_500_epochs_1500_loss_grad_layer_ratio_lr_0.001_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/finetune_adapter_zeros/power_iteration/n_iter_20/unfreeze_base_2/ft_input_ori_svals/method_adapter/dataset_type_failure_shift_1.0_dim_mixed_epochs_500_bs_50/loss_log_ratio_exp/optim_adamw_lr_0.0005_schedule_cosine_warmup_0.05_wd_0.0005/seed_42/decision_head_full/dtype_single/actual_iters_15/head_optim_adamw/head_epochs_600/head_shift_1.0/lr_1e-06/l1_lambda_w1_0.0/l1_lambda_w2_0.0/seed_42/final_model.pth")
        # best_ckpt = torch.load("/pscratch/sd/z/zhliu02/checkpoints/randnla/all_eigs_results/recurr_model/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_0.8/iter_20_coeffs_4_norm_aq_2_randperm_nlayers_20_init_False_append_True_freeze_12/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1/optim_adamw_bs_500_epochs_1500_loss_grad_layer_ratio_lr_0.001_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/finetune_adapter_zeros/power_iteration/n_iter_20/unfreeze_base_2/ft_input_ori_svals/method_adapter/dataset_type_failure_shift_1.0_dim_mixed_epochs_500_bs_50/loss_log_ratio_exp/optim_adamw_lr_0.0005_schedule_cosine_warmup_0.05_wd_0.0005/seed_42/decision_head_full/dtype_single/actual_iters_10/head_optim_adamw/head_epochs_600/head_shift_1.0/lr_1e-05/l1_lambda_w1_0.0/l1_lambda_w2_0.0/seed_42/final_model.pth")
        # best_ckpt = torch.load("/pscratch/sd/z/zhliu02/checkpoints/randnla/all_eigs_results/recurr_model/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_0.8/iter_20_coeffs_4_norm_aq_2_randperm_nlayers_20_init_False_append_True_freeze_12/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1/optim_adamw_bs_500_epochs_1500_loss_grad_layer_ratio_lr_0.001_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/finetune_adapter_zeros/power_iteration/n_iter_20/unfreeze_base_2/ft_input_ori_svals/method_adapter/dataset_type_failure_shift_1.0_dim_mixed_epochs_500_bs_50/loss_log_ratio_exp/optim_adamw_lr_0.0005_schedule_cosine_warmup_0.05_wd_0.0005/seed_42/decision_head_full/dtype_single/actual_iters_10/aug_False/head_optim_adamw/head_epochs_500/head_shift_1.0/lr_1e-06/l1_lambda_w1_0.0/l1_lambda_w2_0.0/seed_42/final_model.pth")
        # best_ckpt = torch.load("/pscratch/sd/z/zhliu02/checkpoints/randnla/all_eigs_results/recurr_model/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_0.8/iter_20_coeffs_4_norm_aq_2_randperm_nlayers_20_init_False_append_True_freeze_12/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1/optim_adamw_bs_500_epochs_1500_loss_grad_layer_ratio_lr_0.001_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/finetune_adapter_zeros/power_iteration/n_iter_20/unfreeze_base_2/ft_input_ori_svals/method_adapter/dataset_type_failure_shift_1.0_dim_mixed_epochs_500_bs_50/loss_log_ratio_exp/optim_adamw_lr_0.0005_schedule_cosine_warmup_0.05_wd_0.0005/seed_42/decision_head_full/dtype_single/actual_iters_10/aug_False/head_optim_adamw/head_epochs_300/head_shift_1.0/lr_1e-06/l1_lambda_w1_0.0/l1_lambda_w2_0.0/seed_42/final_model.pth")
        # model.load_state_dict(best_ckpt)
        print(f"Loaded best model for actual iters 20.")
    elif args.head_ft_actual_iters == 15:
        # best_ckpt = torch.load("/pscratch/sd/z/zhliu02/checkpoints/randnla/all_eigs_results/recurr_model/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_0.8/iter_20_coeffs_4_norm_aq_2_randperm_nlayers_20_init_False_append_True_freeze_12/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1/optim_adamw_bs_500_epochs_1500_loss_grad_layer_ratio_lr_0.001_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/finetune_adapter_zeros/power_iteration/n_iter_20/unfreeze_base_2/ft_input_ori_svals/method_adapter/dataset_type_failure_shift_1.0_dim_mixed_epochs_500_bs_50/loss_log_ratio_exp/optim_adamw_lr_0.0005_schedule_cosine_warmup_0.05_wd_0.0005/seed_42/decision_head_full/dtype_single/actual_iters_10/head_optim_adamw/head_epochs_600/head_shift_1.0/lr_1e-05/l1_lambda_w1_0.0/l1_lambda_w2_0.0/seed_42/final_model.pth")
        best_ckpt = torch.load("/pscratch/sd/z/zhliu02/checkpoints/randnla/all_eigs_results/recurr_model/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_0.8/iter_20_coeffs_4_norm_aq_2_randperm_nlayers_20_init_False_append_True_freeze_12/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1/optim_adamw_bs_500_epochs_1500_loss_grad_layer_ratio_lr_0.001_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/finetune_adapter_zeros/power_iteration/n_iter_20/unfreeze_base_2/ft_input_ori_svals/method_adapter/dataset_type_failure_shift_1.0_dim_mixed_epochs_500_bs_50/loss_log_ratio_exp/optim_adamw_lr_0.0005_schedule_cosine_warmup_0.05_wd_0.0005/seed_42/decision_head_full/dtype_single/actual_iters_10/aug_False/head_optim_adamw/head_epochs_300/head_shift_1.0/lr_1e-06/l1_lambda_w1_0.0/l1_lambda_w2_0.0/seed_42/final_model.pth")
        model.load_state_dict(best_ckpt)
        print(f"Loaded best model for actual iters 15.")

    # freeze the base model
    print(model)
    for name, param in model.base_model.named_parameters():
        param.requires_grad = False

    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"Trainable parameter: {name}, shape: {param.shape}")

    use_wd = False if hasattr(model, 'combinator') and args.head_l1_lambda > 0 and args.head_l1_lambda_2 > 0 else True
    if args.head_optim == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.ft_head_lr, momentum=0.9)
    elif args.head_optim == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.ft_head_lr)
    elif args.head_optim == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=args.ft_head_lr, weight_decay=(args.head_wd if use_wd else 0.0))

    if args.head_lr_schedule == 'cosine':
        if args.head_warmup == 0.0:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.ft_head_epochs, eta_min=0.00001, last_epoch=-1, verbose=False)
        else:
            num_warmup_steps = int(args.ft_head_epochs * args.head_warmup)
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=args.ft_head_epochs,
                eta_min=1e-5
            )
    elif args.head_lr_schedule == 'step_lr':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=total_steps, gamma=0.1)  # Reduce LR over time
    else:
        scheduler = None

    # configs that covers coarse and good probes
    train_config_dict = [   # dim, (inverse, (k_idx, l_idx), max_iter_list)
        (250, (False, (10, 100), [5])),
        (250, (False, (10, 100), [5, 10, 25])),
        (500, (False, (10, 100), [5, 10, 25, 50, 100, 200])),
        (1000, (False, (10, 100), [5, 10, 25, 50, 100, 200, 500])),
        (2500, (False, (10, 100), [5, 10, 25, 50, 100, 200, 500])),

        (250, (False, (10, 20), [5, 10, 25])),
        (500, (False, (10, 20), [5, 10, 25, 50, 100, 200])),
        (1000, (False, (10, 20), [5, 10, 25, 50, 100, 200, 500])),
        (1500, (False, (10, 20), [10, 25])),
        (2000, (False, (10, 20), [10, 25])),
        (2500, (False, (10, 20), [5, 10, 25, 50, 100, 200, 500])),

        # (250, (False, (10, 30), [5, 10, 25])),
        # (500, (False, (10, 30), [5, 10, 25, 50, 100, 200])),
        # (1000, (False, (10, 30), [5, 10, 25, 50, 100, 200, 500])),
        # (1500, (False, (10, 30), [10, 25])),
        # (2000, (False, (10, 30), [10, 25])),
        # (2500, (False, (10, 30), [5, 10, 25, 50, 100, 200, 500])),

        # (250, (False, (10, 15), [5, 10, 25])),
        # (500, (False, (10, 15), [5, 10, 25, 50, 100, 200])),
        # (1000, (False, (10, 15), [5, 10, 25, 50, 100, 200])),
        # (2500, (False, (10, 15), [10, 25, 50, 100, 200, 500])),
    ]

    # configs that cover only poor probes
    # train_config_dict = [   # dim, (inverse, (k_idx, l_idx), max_iter_list)
    #     (250, (False, (10, 100), [5, 10, 25])),
    #     (500, (False, (10, 100), [5, 10, 25, 50])),
    #     (1000, (False, (10, 100), [5, 10, 25, 50])),
    #     (2500, (False, (10, 100), [5, 10, 25, 50])),

    #     (250, (False, (10, 20), [5, 10, 25])),
    #     (500, (False, (10, 20), [5, 10, 25, 50])),
    #     (1000, (False, (10, 20), [5, 10, 25, 50])),
    #     (1500, (False, (10, 20), [10, 25])),
    #     (2000, (False, (10, 20), [10, 25])),
    #     (2500, (False, (10, 20), [5, 10, 25, 50])),

    #     (250, (False, (10, 30), [5, 10, 25])),
    #     (500, (False, (10, 30), [5, 10, 25, 50])),
    #     (1000, (False, (10, 30), [5, 10, 25, 50])),
    #     (1500, (False, (10, 30), [10, 25])),
    #     (2000, (False, (10, 30), [10, 25])),
    #     (2500, (False, (10, 30), [5, 10, 25, 50])),

    # ]

    invert_list = [s for dim, (s, _, _) in train_config_dict]
    print(f"Inverse settings in training configs: {invert_list}")
    l_list = [l_idx for dim, (_, (_, l_idx), _) in train_config_dict]
    print(f"l_idx settings in training configs: {l_list}")

    args.test_k_idx, args.test_l_idx = args.k_idx, args.l_idx
    
    max_l = max(max(l_list), args.l_idx) + 4
    min_l = min(min(l_list), args.l_idx) + 4
    print(f"Maximum l index across training configs and test config: {max_l}.")

    if args.train_data_type == 'fixed':
        num_sketches = 20
    elif args.train_data_type == 'mixed':
        num_sketches = 10

    target_dim = max([item[0] for item in train_config_dict]) + (max_l - min_l)
    print(f"Target dimension for training datasets: {target_dim}.")

    all_sets = []
    all_approx_sets = []
    all_l_idx_set = []
    for train_dim, (invert, (k_idx, l_idx), max_iter_list) in train_config_dict:
        print(f"Training dimension: {train_dim}, invert: {invert}, k_idx: {k_idx}, l_idx: {l_idx}, max_iter_list: {max_iter_list}")
        if train_dim < l_idx + 10:
            print(f"Skip dimension {train_dim} since it is smaller than l_idx {l_idx + 10}.")
            continue
        if args.head_shift_ratio in [1.0, 0.0]:
            ratio_1, ratio_2 = args.head_shift_ratio, 1 - args.head_shift_ratio
        else:
            ratio_1, ratio_2 = 1.0, 0.0
        train_data_dir = os.path.join(args.data_dir, f'finetune/dtype_{args.dtype}/shift_{ratio_1}/dim_{train_dim}_worst_eigs.pt')
        train_data_dir_2 = os.path.join(args.data_dir, f'finetune/dtype_{args.dtype}/shift_{ratio_2}/dim_{train_dim}_worst_eigs.pt') if args.head_shift_ratio not in [1.0, 0.0] else None

        train_dataset = get_dataset(args, train_data_dir, train_data_dir_2, shift_ratio=(0.0 if invert else args.head_shift_ratio), num_steps_per_epoch=num_steps_per_epoch, train_dim=train_dim, device=device)

        num_batch, batch_size, gen_train_dim = train_dataset.shape
        train_dataset = train_dataset.reshape(-1, train_dataset.shape[-1])
        train_dataset = train_dataset[torch.randperm(train_dataset.shape[0], device=device)]
        train_dataset = train_dataset.view(-1, batch_size, gen_train_dim).to(device)
        print(f"Train set shape after subsampling: {train_dataset.shape}.")

        mid_point = None

        for max_iters in max_iter_list:
            train_dataset_tmp = train_dataset.view(-1, train_dataset.shape[-1])
            print(f"Device: {train_dataset.device}")
            l_plus = random.randint(4, 25)
            vals_sorted, vecs_sorted, error, eigs_error, num_iters = subspace_iteration_diag(train_dataset_tmp, l=l_idx + l_plus, k=k_idx, max_iters=max_iters, tol=args.approx_tol, invert=True)
            vals_sorted, error = vals_sorted[:, : l_idx + 4], error[:, : l_idx + 4]
            sample_dim = vals_sorted.shape[1]
            # if sample_dim < max_l:
            #     half_dim = sample_dim // 2
            #     vals_sorted, error = extend_tensor_rows_nonuniform(vals_sorted, error, max_l, k=k_idx)

            eigs_trunc, residual_trunc = truncate_spectral_probes(vals_sorted, error, final_dim=args.embedding_input_dim, k=k_idx - 1, l=l_idx - 1)

            print(f"Average number of subspace iterations: {num_iters}")
            vals = get_input_eigs(eigs_trunc, args, error=residual_trunc)

            approx_train_dataset = vals.reshape(train_dataset.shape[0], train_dataset.shape[1], -1)
            raw_approx_eigs = approx_train_dataset.clone()


            for i in range(num_sketches + 1):
                l_idx_set = torch.ones(train_dataset.shape[0], train_dataset.shape[1], dtype=int, device=device) * l_idx
                new_set = torch.zeros(train_dataset.shape[0], train_dataset.shape[1], target_dim, device=device, dtype=train_dataset.dtype)
                base_rand_proj = torch.randn(train_dim, sketch_dim, device=device, dtype=train_dataset.dtype) / np.sqrt(sketch_dim)
                rand_proj = base_rand_proj.unsqueeze(0).expand(train_dataset.shape[1], -1, -1)
                base_theta = torch.randn(train_dim, sketch_dim * 4, device=device, dtype=train_dataset.dtype) / np.sqrt(sketch_dim * 4)
                theta = base_theta.unsqueeze(0).expand(train_dataset.shape[1], -1, -1)

                # check if there is nan in values
                if torch.isnan(train_dataset).any():
                    raise ValueError("NaN values found in the training dataset.")

                norm_flag = False if i == num_sketches else True
                approx_new_set = torch.zeros(train_dataset.shape[0], train_dataset.shape[1], approx_train_dataset.shape[-1], device=device, dtype=train_dataset.dtype) if approx_train_dataset is not None else None
                for batch_idx in range(train_dataset.shape[0]):
                    tmp = train_dataset[batch_idx].clone().to(device)
                    if approx_train_dataset is not None:
                        approx_tmp = approx_train_dataset[batch_idx].clone().to(device)
                    if norm_flag:
                        if invert:
                            tmp_norm = torch.max(torch.abs(approx_tmp), dim=1).values
                        else:
                            tmp_norm = aq_norm(tmp, rand_proj, theta)

                        if torch.isnan(tmp_norm).any() or torch.isinf(tmp_norm).any():
                            raise ValueError("NaN or Inf values found in the computed norms.")
                        
                        if 'randperm' in args.norm:
                            # add random perturbation to the tmp_norm
                            scales = torch.rand_like(tmp_norm) * (2 - 1) + 1
                            invert_mask = torch.rand_like(tmp_norm) < 0.5
                            scales[invert_mask] = 1 / scales[invert_mask]
                            tmp_norm = tmp_norm * scales

                        tmp = tmp / tmp_norm.unsqueeze(1)

                        if approx_train_dataset is not None:
                            approx_tmp = approx_tmp / tmp_norm.unsqueeze(1)

                    if approx_train_dataset is not None:
                        approx_new_set[batch_idx] = approx_tmp

                    if l_idx + 4 < max_l:
                        mid_point = (l_idx + 4) // 2
                        eigs_pad = tmp[:, mid_point].unsqueeze(-1).repeat(1, max_l - (l_idx + 4))
                        tmp = torch.concat([tmp[:, : mid_point], eigs_pad, tmp[:, mid_point:]], dim=-1)

                    if tmp.shape[-1] != target_dim:
                        assert tmp.shape[-1] < target_dim, f"The target dimension {target_dim} must be larger than the current dimension {tmp.shape[-1]}."
                        mid = tmp[:, tmp.shape[1] // 2]
                        stuff_len = target_dim - tmp.shape[-1]
                        mid = mid.unsqueeze(1).expand(tmp.shape[0], stuff_len)
                        tmp = torch.cat([tmp[:, : tmp.shape[1] // 2], mid, tmp[:, tmp.shape[1] // 2:]], dim=1)
                        assert tmp.shape[-1] == target_dim, f"After stuffing, the dimension should be {target_dim}, but got {tmp.shape[-1]}."

                    new_set[batch_idx] = tmp
                if approx_new_set is not None:
                    all_approx_sets.append(approx_new_set)

                all_sets.append(new_set)
                all_l_idx_set.append(l_idx_set)

    train_dataset = torch.cat([item.reshape(-1, item.shape[-1]).to(device) for item in all_sets], dim=0)

    assert train_dataset.dim() == 2, f"Expected train_dataset to be 2D, but got {train_dataset.dim()}D"
    print(f"New train dataset shape: {train_dataset.shape}")

    if len(all_approx_sets) > 0:
        approx_train_dataset = torch.cat([item.reshape(-1, item.shape[-1]).to(device) for item in all_approx_sets], dim=0)

    if args.augment_train_data == 'True':
        from scipy.io import loadmat
        # mat_dir_template = "/pscratch/sd/z/zhliu02/repos/LearningNLA/realistic_spectral_probes/spectral_probes_{}_k20_10.mat"
        mat_dir_template = "/pscratch/sd/z/zhliu02/repos/LearningNLA/realistic_spectral_probes/spectral_probes_{}_new.mat"
        ori_aug_data = []
        for mat_name in ['CO', 'SiO2']:
            mat = loadmat(mat_dir_template.format(mat_name))
            ori_aug_data.append(torch.tensor(mat['spectral_probes'], device=device, dtype=train_dataset.dtype))
        ori_aug_data = torch.cat(ori_aug_data, dim=1)
        print(f"Loaded original augmentation data with shape {ori_aug_data.shape}.")

        approx_train_aug, train_aug = load_augment_dataset(ori_aug_data, num_sketches=num_sketches, total_dim=train_dataset.shape[-1])
        assert train_aug.shape[-1] == train_dataset.shape[-1], f"Augmented data dimension {train_aug.shape[-1]} does not match train dataset dimension {train_dataset.shape[-1]}."
        train_dataset = torch.cat([train_dataset, train_aug], dim=0)
        approx_train_dataset = torch.cat([approx_train_dataset, approx_train_aug], dim=0) if approx_train_dataset is not None else None

    rand_indices = torch.randperm(train_dataset.shape[0], device=device)
    train_dataset = train_dataset[rand_indices]
    num_batches = train_dataset.shape[0] // args.head_bs
    train_dataset = train_dataset[:num_batches * args.head_bs].reshape(num_batches, args.head_bs, -1)
    if approx_train_dataset is not None:
        approx_train_dataset = approx_train_dataset[rand_indices]
        approx_train_dataset = approx_train_dataset[:num_batches * args.head_bs].reshape(num_batches, args.head_bs, -1)


    new_num_batches, new_batch_size, data_dim = train_dataset.shape
    print(f"New train dataset shape: {train_dataset.shape}, num batches: {new_num_batches}, batch size: {new_batch_size}, data dim: {data_dim}")
        
    args.eval_dim = 500
    test_data_dir = os.path.join(args.data_dir, f'eval/dtype_{args.dtype}/shift_{args.head_shift_ratio}/dim_{args.eval_dim}_dataset_size_40.pt')
    if os.path.exists(test_data_dir):
        # test_dataset = torch.load(test_data_dir)
        test_dataset = generate_eigs(num_batches=40, batch_size=32, dim=args.eval_dim, device=device, shift_ratio=args.head_shift_ratio)
    else:
        test_dataset = generate_eigs(num_batches=40, batch_size=32, dim=args.eval_dim, device=device, shift_ratio=args.head_shift_ratio)
        torch.save(test_dataset, test_data_dir)

    test_dataset = test_dataset.view(-1, args.eval_dim).to(device).to(model_dtype)

    # plot the spectrum of the test dataset
    import matplotlib.pyplot as plt
    # set font -- 'serif' resolves to a bundled font (DejaVu Serif) so it never
    # warns with "Font family not found" on machines without Times New Roman installed
    plt.rcParams['font.family'] = 'serif'

    for name, plot_set in zip(['train', 'test'], [train_dataset[0], test_dataset]):
        plt.figure(figsize=(8, 6))
        for i in range(min(plot_set.shape[0], 250)):
            plt.plot(plot_set[i].cpu().numpy(), 'o-', alpha=0.5, linewidth=0.5)
        plt.xlabel('Index', fontsize=20)
        plt.ylabel('Value', fontsize=20)
        plt.xticks(fontsize=20)
        plt.yticks(fontsize=20)
        plt.title('Spectrum of ' + name.capitalize() + ' Dataset', fontsize=20)
        plt.savefig(os.path.join(plot_dir, f'{name}_spectrum.png'), bbox_inches='tight', format='png', dpi=300)
        plt.close()

    test_s_normalized = test_dataset

    all_train_step = 0
    cheb_flag = True
    acc_loss = 0.
    loss_steps = 0
    train_stats = {
        'step': [],
        'loss': [],
        'train_objective': [],
        'lr': [],
        'negative_ratio': [],
    }
    eval_stats = {
        'step': [],
        'loss': [],
        'test_log_objective': [],
        'cheb_log_objective': [],
    }
    # all_eigenvalues = []
    all_loss_dict = {}
    
    base_rand_proj = torch.randn(args.eval_dim, sketch_dim, device=device, dtype=train_dataset.dtype) / np.sqrt(sketch_dim)
    rand_proj = base_rand_proj.unsqueeze(0).expand(bs, -1, -1)
    base_theta = torch.randn(args.eval_dim, sketch_dim * 4, device=device, dtype=train_dataset.dtype) / np.sqrt(sketch_dim * 4) # the sketching dimension for theta should be 4 times the original sketching dimension
    theta = base_theta.unsqueeze(0).expand(bs, -1, -1)

    test_rand_proj = base_rand_proj.unsqueeze(0).expand(test_s_normalized.shape[0], -1, -1)
    test_theta = base_theta.unsqueeze(0).expand(test_s_normalized.shape[0], -1, -1)

    assert approx_train_dataset is not None, "Approximate eigenvalues should be precomputed for subspace_iter input values."
    print(f"Approximated eigenvalue dataset: {approx_train_dataset.shape}")
    approx_eigs = approx_train_dataset

    test_vals_sorted, test_vecs_sorted, test_error, test_eigs_error, num_iters = subspace_iteration_diag(test_s_normalized, l=args.test_l_idx + 4, k=args.test_k_idx, max_iters=1, tol=args.approx_tol)
    print(f"Average number of subspace iterations on test dataset: {num_iters}")
    eigs_trunc, residual_trunc = truncate_spectral_probes(test_vals_sorted, test_error, final_dim=args.embedding_input_dim, k=args.test_k_idx - 1, l=args.test_l_idx - 1)
    test_spectral_probe = get_input_eigs(eigs_trunc, args, error=residual_trunc)

    train_dataset = train_dataset.to(model_dtype)
    approx_eigs = approx_eigs.to(model_dtype) if approx_eigs is not None else None
    test_s_normalized = test_s_normalized.to(model_dtype)
    test_spectral_probe = test_spectral_probe.to(model_dtype) if test_spectral_probe is not None else None

    cheb_ratio = 0
    cheb_gap_list = torch.zeros(test_s_normalized.shape[0], device=device)
    cheb_eigs = torch.zeros_like(test_s_normalized, device=device)

    beta_values_1 = torch.stack([torch.linspace(s[args.k_idx - 1], s[args.l_idx + 3], 100) for s in test_s_normalized]).to(device)
    beta_values_2 = torch.stack([torch.linspace(s[args.k_idx - 1], s[args.l_idx], 100) for s in test_s_normalized]).to(device)
    beta_values_3 = torch.stack([torch.linspace(s[args.l_idx], s[args.l_idx] - (s[args.k_idx] - s[args.l_idx]), 100) for s in test_s_normalized]).to(device)
    
    beta_values = torch.cat([beta_values_1, beta_values_2, beta_values_3], dim=1).to(device)
    cheb_all_eigs = torch.zeros(test_s_normalized.shape[0], T - 1, test_s_normalized.shape[1], device=device)
    for i in range(beta_values.shape[1]):
        beta = beta_values[:, i]
        A_cheb = (1 + 2 * (test_s_normalized - beta.unsqueeze(-1)) / (beta - test_s_normalized[:, -1]).unsqueeze(-1))/(1 + 2 * (test_s_normalized[:, 0] - test_s_normalized[:, 1]).unsqueeze(-1)/(beta - test_s_normalized[:, -1]).unsqueeze(-1))
        A_cheb, all_cheb_iters = chebyshev_polynomial(A_cheb, T)
        cheb_max_val, cheb_second_val = get_target_eigs(A_cheb, args, test=True)
        tmp = torch.abs(cheb_max_val / cheb_second_val)
        for j in range(len(tmp)):
            if tmp[j] > cheb_gap_list[j]:
                cheb_gap_list[j] = tmp[j]
                cheb_eigs[j] = torch.sort(torch.abs(A_cheb[j]), descending=True).values
                cheb_all_eigs[j, :, :] = all_cheb_iters[:, j, :]
    cheb_gap = torch.mean(cheb_gap_list)

    anchor_interval = args.ft_head_epochs // args.num_layers
    max_train_steps = num_epochs * train_dataset.shape[0]
    eval_interval = max_train_steps // 200
    loss_name = getattr(args, 'head_loss', args.loss)

    # initial evaluation on test set
    model.eval()
    X_final, coeffs_list, all_X, all_inputs = model(test_spectral_probe, test_s_normalized, test_rand_proj, test_theta, args, train=False, approx_inference=True, actual_iters=args.head_ft_actual_iters)
    max_val, second_val = get_target_eigs(X_final, args, test=True)

    autospec_gap = torch.mean(torch.clamp(max_val / second_val, min=-2)) # modified by Oleg
    pi_max_val, pi_second_val = get_target_eigs(test_s_normalized, args, test=True)
    pi_gap = torch.mean(pi_max_val / pi_second_val)
    pi_log_gap_list = T * torch.log(pi_max_val / pi_second_val)
    pi_log_gap = torch.mean(pi_log_gap_list)

    autospec_log_gap_list = torch.clamp(torch.log(max_val / second_val) / pi_log_gap_list, min = -2)
    test_log_improvement = torch.mean(autospec_log_gap_list)
    test_num_negative = torch.sum(autospec_log_gap_list < 0).item()

    if cheb_flag == True:
        cheb_log_objective = torch.mean(torch.log(cheb_gap_list) / pi_log_gap_list)
        cheb_flag = False

        print(f"Base-line: PI Eigen Gap: {pi_gap.item():.6f}| Chebyshev Eigen Gap: {cheb_gap.item():.6f} | Chebyshev Log Eigen Gap Improvement: {cheb_log_objective.item():.6f}")

    print('=' * 80)
    print(f"Initial Evaluation on Embedding: | Ratio: {autospec_gap.item():.6f} | AutoSpec Log Eigen Gap Improvement: {test_log_improvement.item():.6f} | # negative samples: {test_num_negative}/{len(autospec_log_gap_list)} | PI Ratio: {pi_gap.item():.6f}| Chebyshev Eigen Gap: {cheb_gap.item():.6f} | Chebyshev Log Eigen Gap Improvement: {cheb_log_objective.item():.6f}")
    print('=' * 80)

    X_final, coeffs_list, all_X, all_inputs = model(test_spectral_probe, test_s_normalized, test_rand_proj, test_theta, args, train=False, approx_inference=False, actual_iters=args.head_ft_actual_iters)
    max_val, second_val = get_target_eigs(X_final, args, test=True)

    autospec_gap = torch.mean(torch.clamp(max_val / second_val, min=-2)) # modified by Oleg
    pi_max_val, pi_second_val = get_target_eigs(test_s_normalized, args, test=True)
    pi_gap = torch.mean(pi_max_val / pi_second_val)
    pi_log_gap_list = T * torch.log(pi_max_val / pi_second_val)
    pi_log_gap = torch.mean(pi_log_gap_list)

    autospec_log_gap_list = torch.clamp(torch.log(max_val / second_val) / pi_log_gap_list, min = -2)
    test_log_improvement = torch.mean(autospec_log_gap_list)
    test_num_negative = torch.sum(autospec_log_gap_list < 0).item()

    print('=' * 80)
    print(f"Initial Evaluation on Backbone: | Ratio: {autospec_gap.item():.6f} | AutoSpec Log Eigen Gap Improvement: {test_log_improvement.item():.6f} | # negative samples: {test_num_negative}/{len(autospec_log_gap_list)} | PI Ratio: {pi_gap.item():.6f}| Chebyshev Eigen Gap: {cheb_gap.item():.6f} | Chebyshev Log Eigen Gap Improvement: {cheb_log_objective.item():.6f}")
    print('=' * 80)

    best_log_objective = float('-inf')
    subspace_iter_flag = False
    for epoch in range(args.ft_head_epochs):
        # shuffle train dataset
        num_batches, batch_size, data_dim = train_dataset.shape

        raw_data = train_dataset.view(-1, data_dim)
        random_indices = torch.randperm(raw_data.shape[0])
        raw_data = raw_data[random_indices]
        train_dataset = raw_data.view(num_batches, batch_size, data_dim)

        raw_approx_eigs = approx_eigs.view(-1, approx_eigs.shape[-1])
        assert raw_approx_eigs.shape[0] == raw_data.shape[0], "Approximate eigenvalues should match the number of training samples."
        approx_eigs = raw_approx_eigs[random_indices].view(num_batches, batch_size, -1)

        anchor_layer_idx = epoch // anchor_interval
        total_negative_sample = 0
        sample_count = 0
        for step, batch in enumerate(train_dataset):
            S_normalized = batch

            spectral_probe_batch = approx_eigs[step]
            if not subspace_iter_flag:
                print(f"Approximated eigenvalues batch shape: {spectral_probe_batch[:5, :]}")
                print(f"Original data: {S_normalized[:5, :5]}, {S_normalized[:5, -5:]}")
                print(f"Using subspace iteration approximate eigenvalues as input, shape: {spectral_probe_batch.shape}")
                subspace_iter_flag = True
                    
            optimizer.zero_grad()

            X_final, coeffs_list, all_X, all_inputs = model(spectral_probe_batch, S_normalized, rand_proj, theta, args, train=True, actual_iters=args.head_ft_actual_iters)

            loss_dict = compute_eigs_loss(
                X_final,
                S_normalized,
                T,
                args,
                loss=loss_name,
                all_X=all_X,
                anchor_layer_idx=anchor_layer_idx,
                step=step,
            )
            if loss_dict is None:
                return

            loss = loss_dict['loss']
            loss_obj_list = loss_dict['loss_obj_list']
            loss_reg = loss_dict['loss_reg']
            num_negatives = loss_dict['num_negatives']
            
            log_ratio_list = loss_dict['loss_obj_list']
            max_ratio_list = loss_dict['loss_reg_list']

            acc_loss += loss.item()
            loss_steps += 1

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping

            grad_norm_module = model.iterative_mlps if hasattr(model, 'iterative_mlps') else model.base_model.iterative_mlps
            total_norm, grad_norm_list = compute_grad_norm(grad_norm_module, norm_type=2)

            total_negative_sample += num_negatives
            sample_count += batch.shape[0]

            if all_train_step % 50 == 0:
                # compute gradient norm
                total_norm, grad_norm_list = compute_grad_norm(grad_norm_module, norm_type=2)
                mean_loss = acc_loss / loss_steps

                train_objective = torch.mean(1 / loss_obj_list).item()
                curr_lr = scheduler.get_last_lr()[0] if scheduler is not None else args.lr
                print(f"Training Step {all_train_step} | Epoch {epoch:4d} | Loss: {mean_loss:.6f} | AutoSpec Log Eigen Gap Improvement: {train_objective:.6f}, Min: {torch.min(log_ratio_list):.6f}, Max: {torch.max(log_ratio_list):.6f} | Max Ratio Loss Mean: {torch.mean(max_ratio_list):.6f}, Min: {torch.min(max_ratio_list):.6f}, Max: {torch.max(max_ratio_list):.6f} | # negative: {total_negative_sample}/{sample_count} | LR: {curr_lr:.6f}")
                print(f"Gradient Norms: {grad_norm_list}")
                acc_loss = 0.
                loss_steps = 0
                negative_ratio = total_negative_sample / sample_count if sample_count > 0 else 0

                train_stats['step'].append(all_train_step)
                train_stats['loss'].append(mean_loss)
                train_stats['train_objective'].append(train_objective)
                train_stats['lr'] = curr_lr
                train_stats['negative_ratio'].append(negative_ratio)

                sample_count = 0
                total_negative_sample = 0
                
            optimizer.step()
            all_train_step += 1

        # evaluate
        model.eval()

        X_final, coeffs_list, all_X, all_inputs = model(test_spectral_probe, test_s_normalized, test_rand_proj, test_theta, args, train=False, actual_iters=args.head_ft_actual_iters)
        max_val, second_val = get_target_eigs(X_final, args, test=True)

        autospec_gap = torch.mean(torch.clamp(max_val / second_val, min=-2))

        pi_max_val, pi_second_val = get_target_eigs(test_s_normalized, args, test=True)
        pi_gap = torch.mean(pi_max_val / pi_second_val)
        pi_log_gap_list = T * torch.log(pi_max_val / pi_second_val)
        first_ratio = torch.mean(pi_log_gap_list)

        test_log_objective_list = torch.clamp(torch.log(max_val / second_val) / pi_log_gap_list, min = -2)
        test_log_objective = torch.mean(test_log_objective_list)
        test_num_negative = torch.sum(test_log_objective_list < 0).item()

        if cheb_flag == True:
            cheb_log_objective = torch.mean(torch.log(cheb_gap_list) / pi_log_gap_list)
            cheb_flag = False
            print(f"Base-line: PI Eigen Gap: {pi_gap.item():.6f}| Chebyshev Eigen Gap: {cheb_gap.item():.6f} | Chebyshev Log Eigen Gap Improvement: {cheb_log_objective.item():.6f}")

        print('=' * 80)
        print(f"Evaluation: Epoch {epoch:4d} | Loss: {mean_loss:.6f} | AutoSpec Eigen Gap: {autospec_gap.item():.6f} | AutoSpec Log Eigen Gap Improvement: {test_log_objective.item():.6f} # Failure samples: {test_num_negative}/{len(test_log_objective_list)} | PI Eigen Gap: {pi_gap.item():.6f}| Chebyshev Eig Gap Improvement: {cheb_gap.item():.6f} | Chebyshev Log Eigen Gap Improvement: {cheb_log_objective.item():.6f}")
        print('=' * 80)

        if test_log_objective.item() > best_log_objective:
            best_log_objective = test_log_objective.item()
            print(f"New best log objective: {best_log_objective:.6f} at step {all_train_step}")
            torch.save(model.state_dict(), os.path.join(save_dir, 'curr_best_model.pth'))


        eval_stats['step'].append(all_train_step)
        eval_stats['loss'].append(mean_loss)
        eval_stats['test_log_objective'].append(test_log_objective.item())
        eval_stats['cheb_log_objective'].append(cheb_log_objective.item())
        model.train()

        if scheduler is not None:
            scheduler.step()

        if epoch >= num_epochs-1:
            print(model.parameters)

        # flush output
        stdout_file.flush()
        stderr_file.flush()

    np.save(os.path.join(save_dir, 'all_loss_dict.npy'), all_loss_dict)
    np.save(os.path.join(save_dir, 'train_stats.npy'), train_stats)
    np.save(os.path.join(save_dir, 'eval_stats.npy'), eval_stats)
    # np.save(os.path.join(save_dir, 'all_eigenvalues.npy'), all_eigenvalues)

    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))

    


if __name__ == '__main__':
    train_model()
