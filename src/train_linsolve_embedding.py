import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
import sys
import argparse
import math

from utils.generate_eigenspectrum import generate_linsolve
from model import aq_norm, DeepRecurredModelLinsolve, DeepUnrolledModelCombineLinsolve
from utils.cheb_utils import chebyshev_iteration
from utils.train_utils import get_cosine_schedule_with_warmup, set_seed, compute_linsolve_loss, compute_spectral_probe_input, compute_grad_norm
from utils.subspace_iter import subspace_iteration_diag

# use cuda if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

from torch.optim.lr_scheduler import LambdaLR

import matplotlib.pyplot as plt
# set font
plt.rcParams['font.family'] = 'Times New Roman'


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
    parser.add_argument('--num_dist', type=int, default=3, help='Number of distributions to sample from')
    parser.add_argument('--loss', type=str, default='ratio', help='Loss function to use')
    parser.add_argument('--optim', type=str, default='sgd', help='optimizer')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--mask_ratio', type=float, default=0.0, help='Mask ratio for the input matrix')
    parser.add_argument('--scaling_ratio', type=float, default=1.0, help='Scaling ratio after normalization')
    parser.add_argument('--norm', type=str, default='sketch_fro', help='Type of norm to use for normalization')
    parser.add_argument('--hid_dim', type=int, default=64, help='Hidden dimension of the MLP')
    parser.add_argument('--input_dim', type=int, default=10, help='input dimension of the diagonal matrix')
    parser.add_argument('--num_layers', type=int, default=3, help='Number of layers in the MLP')
    parser.add_argument('--top_num', type=int, default=0, help='Number of top eigenvalues to consider')
    parser.add_argument('--input_largest', type=str, default='True', help='Whether to use the largest eigenvalue as input')
    parser.add_argument('--data_dir', type=str, default='../data/randnla/linsolve_train_datasets', help='Directory to save the data')
    parser.add_argument('--mlp_block', type=str, default='mlp', help='Type of MLP block to use')
    parser.add_argument('--input_values', type=str, default='ori_svals', help='Type of input values to use, default to original singular values')
    parser.add_argument('--krylov_iters', type=int, default=10, help='Number of Krylov iterations to use for approximating the eigenvalues')
    parser.add_argument('--train_data_type', type=str, default='fixed', help='Type of training data to use, fixed or mixed')

    parser.add_argument('--shift_ratio', type=float, default=0.0, help='Shift ratio for the input matrix')
    parser.add_argument('--init_process', type=str, default='False', help='Whether to add a initial processing layer')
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
    parser.add_argument('--input_coeffs', type=str, default='False', help='Whether to input the previous coefficients to the model')
    parser.add_argument('--normalize', type=str, default='True', help='Whether to normalize the input')

    parser.add_argument('--cond_eps', type=float, default=1e-8, help='Epsilon value to avoid division by zero when calculating condition number')
    parser.add_argument('--cond_relative', type=str, default='False', help='Whether to compute the eps relatively')
    parser.add_argument('--cond_relative_head', type=str, default='False', help='Whether to compute the eps relatively for the decision head loss')

    # finetune arguments
    parser.add_argument('--finetune_method', type=str, default='original', help='Method for finetuning')
    parser.add_argument('--finetune_dim', type=int, default=50, help='Dimension of the matrix used for finetuning')
    parser.add_argument('--finetune_epochs', type=int, default=500, help='Number of epochs for finetuning')
    parser.add_argument('--finetune_dataset_size', type=int, default=200, help='Number of data samples for finetuning')
    parser.add_argument('--finetune_loss', type=str, default='grad_layer_ratio', help='Optimizer for finetuning')
    parser.add_argument('--finetune_bs', type=int, default=50, help='Batch size for finetuning')
    parser.add_argument('--finetune_optim', type=str, default='adam', help='Optimizer for finetuning')
    parser.add_argument('--finetune_lr', type=float, default=1e-3, help='Learning rate for finetuning')
    parser.add_argument('--finetune_lr_schedule', type=str, default='cosine', help='Learning rate schedule for finetuning')
    parser.add_argument('--finetune_wd', type=float, default=5e-4, help='Weight decay for finetuning')
    parser.add_argument('--finetune_warmup', type=float, default=0.05, help='Warmup ratio for finetuning')
    parser.add_argument('--finetune_data_type', type=str, default='fixed', help='Type of training data to use, fixed or mixed')
    parser.add_argument('--finetune_shift_ratio', type=float, default=0.0, help='Shift ratio of the input matrices for fine-tuning')
    parser.add_argument('--finetune_seed', type=int, default=42, help='Random seed for fine-tuning')
    parser.add_argument('--finetune_input_values', type=str, default='ori_svals', help='Type of input values to use for finetuning, default to original singular values')

    # data arguments
    parser.add_argument('--data_used', type=str, default='failure', help='Type of training data to use, default to use worst data')

    # power iteration or subspace iteration
    parser.add_argument('--objective', type=str, default='power', help='Objective for the optimization, power or subspace')
    parser.add_argument('--k_idx', type=int, default=10, help='k for subspace iteration')
    parser.add_argument('--l_idx', type=int, default=100, help='l for subspace iteration')
    parser.add_argument('--approx_tol', type=float, default=1e-2, help='Tolerance for approximating the eigenvalues using Krylov method')

    parser.add_argument('--model_type', type=str, default='combinator', help='Type of model to use, adapter or combinator')
    parser.add_argument('--head_lr', type=float, default=1e-4, help='Learning rate for the decision head')
    parser.add_argument('--head_seed', type=int, default=0, help='Random seed for the decision head')
    parser.add_argument('--head_bs', type=int, default=200, help='Batch size for the decision head')
    parser.add_argument('--head_shift_ratio', type=float, default=1.0, help='Shift ratio for the decision head')
    parser.add_argument('--head_optim', type=str, default='adamw', help='Optimizer for the decision head')
    parser.add_argument('--base_optim', type=str, default='sgd', help='Base Optimizer for SAM if used')
    parser.add_argument('--mask_init_weight', type=str, default='False')
    parser.add_argument('--head_epochs', type=int, default=500, help='Number of epochs for training the decision head')
    parser.add_argument('--head_dtype', type=str, default='single', help='Data type to use for training the decision head')
    parser.add_argument('--actual_iters', type=int, default=10, help='Actual number of iterations to run during inference')
    parser.add_argument('--head_input_dim', type=int, default=5, help='Input dimension for the decision head')
    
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
        train_dataset_1 = generate_linsolve(num_batches=num_steps_per_epoch, batch_size=args.head_bs, dim=train_dim, device=device, shift_ratio=shift_ratio_1)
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
            train_dataset_2 = generate_linsolve(num_batches=num_steps_per_epoch, batch_size=args.head_bs, dim=train_dim, device=device, shift_ratio=shift_ratio_2)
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

def train_model():
    args = parse_args()
    set_seed(args.head_seed)
    d = args.d  # Dimension
    T = args.actual_iters   # Number of iterations
    num_coeffs = args.num_coeffs
    bs = args.bs
    num_steps_per_epoch = args.finetune_dataset_size // args.head_bs
    total_steps = num_steps_per_epoch * args.head_epochs

    sketch_dim = args.sketch_dim
    num_epochs = args.epochs

    if args.dtype == 'single':
        model_dtype = torch.float32
    elif args.dtype == 'double':
        model_dtype = torch.float64
    else:
        raise ValueError(f"Unknown dtype: {args.dtype}")
    
    # if args.T >= 20:
    #     model_dtype = torch.float64

    if args.input_values == 'ori_svals':
        input_val_str = args.input_values
    elif args.input_values == 'krylov_approx':
        input_val_str = f'{args.input_values}_k_{args.krylov_iters}'
    elif args.input_values == 'subspace_iter':
        input_val_str = f'{args.input_values}_k_{args.k_idx}_l_{args.l_idx}'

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
            'preconditioned_richardson_iteration',
        )
    )
    ckpt_src_dir = os.environ.get('CKPT_SRC_DIR', default_ckpt_src_dir)
    save_dir = f"{ckpt_src_dir}/recurr_model_normalize_{args.normalize}/dtype_{args.dtype}/{args.mlp_block}/{input_val_str}/sketch_dim_{sketch_dim}/dataset_size_{args.dataset_size}_train_dim_{train_dim_str}/shift_{args.shift_ratio}/iter_{T}_coeffs_{num_coeffs}_norm_{args.norm}_nlayers_{args.num_layers}_init_{args.init_process}_append_{args.append_layers_from_ckpt}_freeze_{args.freeze_layers}/input_coeffs_{args.input_coeffs}/optim_{args.optim}/bs_{bs}_epochs_{num_epochs}/loss_{args.loss}/cond_eps_{args.cond_eps}_relative_{args.cond_relative}/lr_{args.lr}_schedule_{args.lr_schedule}_warmup_{args.warmup}_wd_{args.weight_decay}/input_dim_{args.input_dim}/hid_dim_{args.hid_dim}/seed_{args.seed}"
    assert os.path.exists(save_dir), f"Checkpoint directory {save_dir} does not exist."
    
    base_ckpt_path = os.path.join(save_dir, 'final_model.pth')

    head_optim_str = f"head_optim_{args.head_optim}"

    save_dir = os.path.join(save_dir, f'decision_head_small/cond_relative_head_{args.cond_relative_head}/dtype_{args.head_dtype}/actual_iters_{args.actual_iters}/input_dim_{args.head_input_dim}/{head_optim_str}/head_epochs_{args.head_epochs}/head_shift_{args.head_shift_ratio}/lr_{args.head_lr}/seed_{args.head_seed}')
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

    base_model = DeepRecurredModelLinsolve(m=d, T=T, num_coeffs=num_coeffs, hid_dim=args.hid_dim, norm=args.norm, input_dim=args.input_dim, num_layers=args.num_layers, mlp_block=args.mlp_block, input_values=args.input_values, init_process=(args.init_process == 'True'), recurr_len=args.recurr_len, input_coeffs=(args.input_coeffs == 'True')).to(device)
    state_dict = torch.load(base_ckpt_path, map_location=device)
    base_model.load_state_dict(state_dict)

    model = DeepUnrolledModelCombineLinsolve(base_model, eigs_dim=args.head_input_dim, args=args).to(device).to(model_dtype)
    print(model)

    # freeze the base model
    for module_idx, module in enumerate(model.base_model.modules()):
        for param in module.parameters():
            param.requires_grad = False

    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"Trainable parameter: {name}, shape: {param.shape}")

    use_wd = True
    if args.head_optim == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.head_lr, momentum=0.9)
    elif args.head_optim == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.head_lr)
    elif args.head_optim == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=args.head_lr, weight_decay=(args.finetune_wd if use_wd else 0.0))

    if args.finetune_lr_schedule == 'cosine':
        if args.finetune_warmup == 0.0:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.head_epochs, eta_min=0.00001, last_epoch=-1, verbose=False)
        else:
            num_warmup_steps = int(args.head_epochs * args.finetune_warmup)
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=args.head_epochs,
                eta_min=1e-5
            )
    elif args.finetune_lr_schedule == 'step_lr':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=total_steps, gamma=0.1)  # Reduce LR over time
    else:
        scheduler = None

    train_config_dict = [   # dim, (inverse, (l_idx_1, l_idx_2), max_iter_list)
    (50, (False, (10, 20), [1]))
        # (50, (False, (10, 20), [1, 2, 3, 4, 5])),
        # (100, (False, (10, 20), [1, 2, 3, 4, 5, 10, 20])),
        # (200, (False, (10, 20), [1, 2, 5, 10, 25, 50, 100])),
        # (500, (False, (10, 20), [1, 2, 5, 10, 25, 50, 100, 200])),
        # (1000, (False, (10, 20), [1, 5, 10, 50, 100, 500])),
        # (2000, (False, (10, 50), [1, 5, 10, 50, 100, 500])),
    ]

    invert_list = [s for dim, (s, _, _) in train_config_dict]
    print(f"Inverse settings in training configs: {invert_list}")
    l_list = [l_idx for dim, (_, (_, l_idx), _) in train_config_dict]
    print(f"l_idx settings in training configs: {l_list}")

    args.test_k_idx, args.test_l_idx = args.k_idx, args.l_idx
    
    if args.train_data_type == 'fixed':
        num_sketches = 20
    elif args.train_data_type == 'mixed':
        num_sketches = 10

    target_dim = max([item[0] for item in train_config_dict]) if args.data_used == 'failure' else args.eval_dim

    dataset_plot_coords_x = []
    dataset_plot_coords_y = []

    all_sets = []
    all_approx_sets = []
    for train_dim, (invert, (l_idx_1, l_idx_2), max_iter_list) in train_config_dict:
        l_idx_1, l_idx_2 = args.head_input_dim + 10, args.head_input_dim + 20
        print(f"Training dimension: {train_dim}, invert: {invert}, l_idx_1: {l_idx_1}, l_idx_2: {l_idx_2}, max_iter_list: {max_iter_list}")
        if train_dim < l_idx_1 + 10:
            print(f"Skip dimension {train_dim} since it is smaller than l_idx_1 {l_idx_1 + 10}.")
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
        dataset_cond = train_dataset[:, 0] / train_dataset[:, -1]
        dataset_plot_coords_y.append(dataset_cond)
        dataset_plot_coords_x.append(torch.ones_like(dataset_cond) * train_dim)

        train_dataset = train_dataset[torch.randperm(train_dataset.shape[0], device=device)]
        train_dataset = train_dataset.view(-1, batch_size, gen_train_dim).to(device)
        print(f"Train set shape after subsampling: {train_dataset.shape}.")

        for max_iters in max_iter_list:

            # compute spectral probe
            train_dataset_tmp = train_dataset.view(-1, train_dataset.shape[-1])
            print(f"Device: {train_dataset.device}")

            vals = compute_spectral_probe_input(train_dataset_tmp, args.head_input_dim, max_iters, l_idx_1, l_idx_2, args.approx_tol)

            approx_train_dataset = vals.reshape(train_dataset.shape[0], train_dataset.shape[1], -1)
            raw_approx_eigs = approx_train_dataset.clone()

            for i in range(num_sketches + 1):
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

    dataset_plot_coords_x = torch.cat(dataset_plot_coords_x).cpu()
    dataset_plot_coords_y = torch.cat(dataset_plot_coords_y).cpu()

    plt.figure(figsize=(8, 6))
    plt.scatter(dataset_plot_coords_x, dataset_plot_coords_y, alpha=0.5, s=10)
    plt.xlabel('Dimension', fontsize=20)
    plt.ylabel('Condition Number', fontsize=20)
    plt.xscale('log')
    plt.yscale('log')
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.title('Condition Number of Training Dataset', fontsize=20)
    plt.savefig(os.path.join(plot_dir, 'train_dataset_condition_number.pdf'), bbox_inches='tight', format='pdf', dpi=300)
    plt.savefig(os.path.join(plot_dir, 'train_dataset_condition_number.png'), bbox_inches='tight', format='png', dpi=300)

    all_data = []
    for item in all_sets:
        all_data.append(item.reshape(-1, item.shape[-1]).to(device))
    train_dataset = torch.cat(all_data, dim=0)

    assert train_dataset.dim() == 2, f"Expected train_dataset to be 2D, but got {train_dataset.dim()}D"
    print(f"New train dataset shape: {train_dataset.shape}")
    rand_indices = torch.randperm(train_dataset.shape[0], device=device)
    train_dataset = train_dataset[rand_indices]
    num_batches = train_dataset.shape[0] // args.head_bs
    train_dataset = train_dataset[:num_batches * args.head_bs].reshape(num_batches, args.head_bs, -1)

    if len(all_approx_sets) > 0:
        all_approx_data = []
        for item in all_approx_sets:
            all_approx_data.append(item.reshape(-1, item.shape[-1]).to(device))
        approx_train_dataset = torch.cat(all_approx_data, dim=0)
        approx_train_dataset = approx_train_dataset[rand_indices]
        approx_train_dataset = approx_train_dataset[:num_batches * args.head_bs].reshape(num_batches, args.head_bs, -1)

    new_num_batches, new_batch_size, data_dim = train_dataset.shape
    print(f"New train dataset shape: {train_dataset.shape}, num batches: {new_num_batches}, batch size: {new_batch_size}, data dim: {data_dim}")
        
    args.eval_dim = 500
    test_data_dir = os.path.join(args.data_dir, f'eval/dtype_{args.dtype}/shift_{args.finetune_shift_ratio}/dim_{args.eval_dim}_dataset_size_40.pt')
    test_dataset = generate_linsolve(num_batches=40, batch_size=32, dim=args.eval_dim, device=device, shift_ratio=args.finetune_shift_ratio)
    torch.save(test_dataset, test_data_dir)

    test_dataset = test_dataset.view(-1, args.eval_dim).to(device).to(model_dtype)

    plt.figure(figsize=(8, 6))
    for i in range(min(test_dataset.shape[0], 250)):
        plt.plot(test_dataset[i].cpu().numpy(), 'o-', alpha=0.5, linewidth=0.5)
    plt.xlabel('Index', fontsize=20)
    plt.ylabel('Value', fontsize=20)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.title('Spectrum of Test Dataset', fontsize=20)
    # plt.yscale('log')
    plt.savefig(os.path.join(plot_dir, 'eval_spectrum.pdf'), bbox_inches='tight', format='pdf', dpi=300)
    plt.savefig(os.path.join(plot_dir, 'eval_spectrum.png'), bbox_inches='tight', format='png', dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    for i in range(min(train_dataset[0].shape[0], 250)):
        plt.plot(train_dataset[0][i].cpu().numpy(), 'o-', alpha=0.5, linewidth=0.5)
    plt.xlabel('Index', fontsize=20)
    plt.ylabel('Value', fontsize=20)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.title('Spectrum of Train Dataset', fontsize=20)
    plt.savefig(os.path.join(plot_dir, 'train_spectrum.pdf'), bbox_inches='tight', format='pdf', dpi=300)
    plt.savefig(os.path.join(plot_dir, 'train_spectrum.png'), bbox_inches='tight', format='png', dpi=300)
    plt.close()

    if args.objective == 'power':
        test_s_normalized = test_dataset
    elif args.objective == 'subspace':
        test_s_normalized = test_dataset

    all_train_step = 0
    cheb_flag = True
    acc_loss = 0.
    loss_steps = 0
    train_coeff_list = {
        'eta': [],
        'alpha': [],
        'beta': [],
        'gamma': [],
        'step': [],
    }
    test_coeff_list = {
        'eta': [],
        'alpha': [],
        'beta': [],
        'gamma': [],
        'step': [],
    }
    train_stats = {
        'step': [],
        'loss': [],
        'log_ratio': [],
        'lr': [],
        'negative_ratio': [],
    }
    eval_stats = {
        'step': [],
        'loss': [],
        'log_ratio': [],
        'cheb_log_ratio': [],
    }
    # all_eigenvalues = []
    all_loss_dict = {}
    
    base_rand_proj = torch.randn(args.eval_dim, sketch_dim, device=device, dtype=train_dataset.dtype) / np.sqrt(sketch_dim)
    rand_proj = base_rand_proj.unsqueeze(0).expand(bs, -1, -1)
    base_theta = torch.randn(args.eval_dim, sketch_dim * 4, device=device, dtype=train_dataset.dtype) / np.sqrt(sketch_dim * 4) # the sketching dimension for theta should be 4 times the original sketching dimension
    theta = base_theta.unsqueeze(0).expand(bs, -1, -1)

    test_rand_proj = base_rand_proj.unsqueeze(0).expand(test_s_normalized.shape[0], -1, -1)
    test_theta = base_theta.unsqueeze(0).expand(test_s_normalized.shape[0], -1, -1)

    tmp_norm = aq_norm(test_s_normalized, test_rand_proj, test_theta)
    test_s_normalized = test_s_normalized / tmp_norm.unsqueeze(1)

    assert approx_train_dataset is not None, "Approximate eigenvalues should be precomputed for subspace_iter input values."
    print(f"Approximated eigenvalue dataset: {approx_train_dataset.shape}")
    approx_eigs = approx_train_dataset

    approx_eigs_test = compute_spectral_probe_input(test_s_normalized, args.head_input_dim, max_iters=50, l_idx_1=l_idx_1, l_idx_2=l_idx_2, approx_tol=args.approx_tol)

    cheb_polynomial = chebyshev_iteration(test_s_normalized, T)
    cheb_final_pa = cheb_polynomial * test_s_normalized
    if args.normalize == 'max':
        cheb_final_pa = cheb_final_pa / torch.max(torch.abs(cheb_final_pa), dim=1).values.unsqueeze(1)
    elif args.normalize == 'mean':
        cheb_final_pa = cheb_final_pa / torch.mean(torch.abs(cheb_final_pa), dim=1, keepdim=True)
    cheb_residual_errors = torch.max(torch.abs(1 - cheb_final_pa), dim=1).values

    cheb_ratios = cheb_residual_errors
    cheb_ratio = torch.mean(cheb_ratios)

    train_dataset = train_dataset.to(model_dtype)
    approx_eigs = approx_eigs.to(model_dtype) if approx_eigs is not None else None
    test_s_normalized = test_s_normalized.to(model_dtype)
    approx_eigs_test = approx_eigs_test.to(model_dtype) if approx_eigs_test is not None else None

    anchor_interval = args.head_epochs // args.num_layers
    max_train_steps = num_epochs * train_dataset.shape[0]

    ori_residual_error = 1 - torch.abs(test_s_normalized[:, -1]) / torch.abs(test_s_normalized[:, 0])
    original_log = T * torch.log(ori_residual_error)

    if cheb_flag == True:
        log_cheb_ratio = torch.mean(torch.log(cheb_ratios) / original_log)
        cheb_flag = False
    
        print(f"Base-line: PI Ratio: {torch.mean(original_log):.6f}| Cheb Log Ratio: {log_cheb_ratio.item():.6f}")

    # initial evaluation on test set
    model.eval()
    X_final, coeffs_list, all_X, all_input_values = model(approx_eigs_test, test_s_normalized, test_rand_proj, test_theta, args, train=False, full_dim=False, approx_inference=False, actual_iters=args.actual_iters, normalize=(args.normalize != 'False'))
    
    final_pa = X_final * test_s_normalized
    if args.normalize == 'max':
        final_pa = final_pa / torch.max(torch.abs(final_pa), dim=1).values.unsqueeze(1)
    elif args.normalize == 'mean':
        final_pa = final_pa / torch.mean(torch.abs(final_pa), dim=1, keepdim=True)
    final_residual_errors = torch.max(torch.abs(1 - final_pa), dim=1).values

    test_log_ratio_list = torch.log(final_residual_errors) / original_log
    log_ratio = torch.mean(test_log_ratio_list)
    test_num_negative = torch.sum(final_residual_errors > 1).item()

    init_test_dict = {
        'backbone_p': X_final.detach().cpu().numpy(),
        'backbone_pa': final_pa.detach().cpu().numpy(),
    }

    init_p_cond = torch.max(torch.abs(X_final), dim=1).values / torch.min(torch.abs(X_final), dim=1).values

    print(f"Initial Evaluation with exact input: cond(P): {torch.mean(init_p_cond):.6f} | PI Ratio: {torch.mean(original_log):.6f} | Ratio: {torch.mean(final_residual_errors).item():.6f} | Log Ratio: {log_ratio.item():.6f} | # negative samples: {test_num_negative}/{len(test_log_ratio_list)} | Cheb Ratio: {cheb_ratio.item():.6f} | Cheb Log Ratio: {log_cheb_ratio.item():.6f}")

    X_final, coeffs_list, all_X, all_input_values = model(approx_eigs_test, test_s_normalized, test_rand_proj, test_theta, args, train=False, full_dim=False, approx_inference=True, actual_iters=args.actual_iters, normalize=(args.normalize != 'False'))
    print(f"Final output of the model (first 5 samples): {X_final[:5, :5]}, {X_final[:5, -5:]}")
    
    final_pa = X_final * test_s_normalized
    if args.normalize == 'max':
        final_pa = final_pa / torch.max(torch.abs(final_pa), dim=1).values.unsqueeze(1)
    elif args.normalize == 'mean':
        final_pa = final_pa / torch.mean(torch.abs(final_pa), dim=1, keepdim=True)
    final_residual_errors = torch.max(torch.abs(1 - final_pa), dim=1).values

    test_log_ratio_list = torch.log(final_residual_errors) / original_log
    log_ratio = torch.mean(test_log_ratio_list)
    test_num_negative = torch.sum(final_residual_errors > 1).item()

    init_test_dict['embedding_p'] = X_final.detach().cpu().numpy()
    init_test_dict['embedding_pa'] = final_pa.detach().cpu().numpy()

    for key, x_values in init_test_dict.items():
        plt.figure(figsize=(8, 6))
        for plot_idx in range(10):
            plt.plot(abs(x_values[plot_idx][::-1]), 'o-', label=f'Sample {plot_idx}', alpha=0.5)
        plt.xlabel('Index', fontsize=20)
        plt.ylabel('Value', fontsize=20)
        plt.xticks(fontsize=20)
        plt.yticks(fontsize=20)
        plt.yscale('log')
        plt.title(f'{key}', fontsize=20)
        plt.savefig(os.path.join(plot_dir, f'init_test_{key}.png'), bbox_inches='tight', format='png', dpi=300)

    init_p_cond = torch.max(torch.abs(X_final), dim=1).values / torch.min(torch.abs(X_final), dim=1).values

    print(f"Initial Evaluation with approximate input: cond(P): {torch.mean(init_p_cond):.6f} | PI Ratio: {torch.mean(original_log):.6f} | Ratio: {torch.mean(final_residual_errors).item():.6f} | Log Ratio: {log_ratio.item():.6f} | # negative samples: {test_num_negative}/{len(test_log_ratio_list)} | Cheb Ratio: {cheb_ratio.item():.6f} | Cheb Log Ratio: {log_cheb_ratio.item():.6f}")

    model.train()

    best_log_ratio = float('-inf')
    subspace_iter_flag = False
    for epoch in range(args.head_epochs):
        # shuffle train dataset
        num_batches, batch_size, data_dim = train_dataset.shape
        raw_data = train_dataset.view(-1, data_dim)
        random_indices = torch.randperm(raw_data.shape[0])
        raw_data = raw_data[random_indices]
        train_dataset = raw_data.view(num_batches, batch_size, data_dim)

        if approx_eigs is not None:
            raw_approx_eigs = approx_eigs.view(-1, approx_eigs.shape[-1])
            assert raw_approx_eigs.shape[0] == raw_data.shape[0], "Approximate eigenvalues should match the number of training samples."
            raw_approx_eigs = raw_approx_eigs[random_indices]
            approx_eigs = raw_approx_eigs.view(num_batches, batch_size, -1)

        total_negative_sample = 0
        sample_count = 0
        for step, batch in enumerate(train_dataset):
            S_normalized = batch

            if args.finetune_input_values in ['krylov_approx', 'subspace_iter']:
                assert approx_eigs is not None, "Approximate eigenvalues should be precomputed for krylov_approx input values."
                approx_eigs_batch = approx_eigs[step]
                if args.finetune_input_values == 'subspace_iter':
                    if not subspace_iter_flag:
                        print(f"Approximated eigenvalues batch shape: {approx_eigs_batch[:5, :]}")
                        print(f"Original data: {S_normalized[:5, :5]}, {S_normalized[:5, -5:]}")
                        print(f"Using subspace iteration approximate eigenvalues as input, shape: {approx_eigs_batch.shape}")
                        subspace_iter_flag = True
            else:
                approx_eigs_batch = None

            optimizer.zero_grad()

            X_final, coeffs_list, all_X, all_input_values = model(approx_eigs_batch, S_normalized, rand_proj, theta, args, train=True, full_dim=False, actual_iters=args.actual_iters, normalize=(args.normalize != 'False'))

            if all_train_step % 200 == 0:
                coeffs_list = [coeffs.cpu().detach().numpy() for coeffs in coeffs_list]
                train_coeff_list = np.array(coeffs_list)
                eta_list = train_coeff_list[:, :, 0]
                alpha_list = train_coeff_list[:, :, 1]
                beta_list = train_coeff_list[:, :, 2]
                gamma_list = train_coeff_list[:, :, 3]

            loss_dict = compute_linsolve_loss(X_final, S_normalized, T, args)
            loss, mean_ratio, max_ratio, final_residual_error = loss_dict['loss'], loss_dict['mean_ratio'], loss_dict['max_ratio'], loss_dict['final_residual_error']

            if all_train_step % 200 == 0:
                if 'mean_ratio' not in all_loss_dict:
                    all_loss_dict['mean_ratio'] = []
                if 'max_ratio' not in all_loss_dict:
                    all_loss_dict['max_ratio'] = []
                all_loss_dict['mean_ratio'].append(mean_ratio.item())
                all_loss_dict['max_ratio'].append(max_ratio.item())

            num_negatives = torch.sum(final_residual_error > 1).item()

            acc_loss += loss.item()
            loss_steps += 1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping

            total_negative_sample += num_negatives
            sample_count += batch.shape[0]

            if all_train_step % 50 == 0:
                # check if model has iterative_mlps
                if hasattr(model, 'iterative_mlps'):
                    iter_model = model
                else:
                    assert hasattr(model, 'base_model'), "Model should have either iterative_mlps or base_model."
                    iter_model = model.base_model
                # compute gradient norm
                total_norm, grad_norm_list = compute_grad_norm(iter_model, norm_type=2)

                log_ratio_list, p_cond_penalty, weighted_p_cond_penalty, a_cond, p_cond, pa_cond, final_pa = loss_dict['log_ratio_list'], loss_dict['p_cond_penalty'], loss_dict['weighted_p_cond_penalty'], loss_dict['a_cond'], loss_dict['p_cond'], loss_dict['pa_cond'], loss_dict['final_pa']

                mean_loss = acc_loss / loss_steps
                train_log_ratio = torch.mean(1 / log_ratio_list).item()
                curr_lr = scheduler.get_last_lr()[0] if scheduler is not None else args.lr

                

                train_log_str = f"Training Step {all_train_step} | Epoch {epoch:4d} | Loss: {mean_loss:.6f} | Mean ratio: {mean_ratio.item():.6f} | Max ratio: {max_ratio.item():.6f} | Log Ratio: {train_log_ratio:.6f} | No cond(P) penalty | # negative: {total_negative_sample}/{sample_count} | LR: {curr_lr:.6f}"
                # print(f"Gradient Norms: {grad_norm_list}")
                if 'cond' in args.loss:
                    train_log_str = train_log_str.replace("No cond(P) penalty", f"cond(P) penalty: {p_cond_penalty.item():.4f}, weighted cond(P) penalty: {weighted_p_cond_penalty.item():.4f}")
                    max_final_pa, min_final_pa = torch.max(torch.abs(final_pa), dim=1).values, torch.min(torch.abs(final_pa), dim=1).values
                    max_p, min_p = torch.max(torch.abs(X_final), dim=1).values, torch.min(torch.abs(X_final), dim=1).values
                    max_a, min_a = torch.max(torch.abs(S_normalized), dim=1).values, torch.min(torch.abs(S_normalized), dim=1).values
                    pa_cond_no_eps = max_final_pa / min_final_pa
                    p_cond_no_eps = max_p / min_p
                    a_cond_no_eps = max_a / min_a
                    cond_ratio = p_cond_no_eps * pa_cond_no_eps / a_cond_no_eps
                    if not all(cond_ratio >= 1):
                        print(f"Warning: Condition ratio should be always greater or equal than 1., but get min {cond_ratio.min().item()} at step {all_train_step}, total number of <1 samples: {len(torch.where(cond_ratio < 1)[0])}.")
                    # check if X_final has negative values
                    negative_x_final = torch.sum(X_final <= 0, dim=1)
                    if any(negative_x_final > 0):
                        print(f"Warning: X_final has negative values at step {all_train_step}, number of samples with negative values: {torch.sum(negative_x_final > 0).item()}.")

                    cond_ratio_error = torch.mean(torch.abs(1 - cond_ratio))
                    print(f"cond(A): {torch.mean(a_cond).item():.4f}, cond(P): {torch.mean(p_cond).item():.4f}, cond(PA): {torch.mean(pa_cond).item():.4f}, ||1 - cond(P) * cond(PA) / cond(A)||: {cond_ratio_error.item():.4f}")
                    print(f"Without eps: min(P): {torch.mean(min_p).item():.9f}, max(P): {torch.mean(max_p).item():.9f}, min(PA): {torch.mean(min_final_pa).item():.6f}, cond(A): {torch.mean(a_cond_no_eps).item():.4f}, cond(P): {torch.mean(p_cond_no_eps).item():.4f}, cond(PA): {torch.mean(pa_cond_no_eps).item():.4f}")
                    cond_stats = {
                        'cond_a': torch.mean(a_cond).item(),
                        'cond_p': torch.mean(p_cond).item(),
                        'cond_pa': torch.mean(pa_cond).item(),
                        'cond_ratio_error': cond_ratio_error.item(),
                    }
                    for key, value in cond_stats.items():
                        if key not in all_loss_dict:
                            all_loss_dict[key] = []
                        all_loss_dict[key].append(value)  
                print(train_log_str)
                    
                acc_loss = 0.
                loss_steps = 0
                negative_ratio = total_negative_sample / sample_count if sample_count > 0 else 0

                train_stats['step'].append(all_train_step)
                train_stats['loss'].append(mean_loss)
                train_stats['log_ratio'].append(train_log_ratio)
                train_stats['lr'] = curr_lr
                train_stats['negative_ratio'].append(negative_ratio)

                sample_count = 0
                total_negative_sample = 0

            optimizer.step()
            all_train_step += 1

        # evaluate
        model.eval()

        X_final, coeffs_list, all_X, all_input_values = model(approx_eigs_test, test_s_normalized, test_rand_proj, test_theta, args, train=False, full_dim=False, actual_iters=args.actual_iters, normalize=(args.normalize != 'False'))

        final_pa = X_final * test_s_normalized
        if args.normalize == 'max':
            final_pa = final_pa / torch.max(torch.abs(final_pa), dim=1).values.unsqueeze(1)
        elif args.normalize == 'mean':
            final_pa = final_pa / torch.mean(torch.abs(final_pa), dim=1, keepdim=True)
        final_residual_errors = torch.max(torch.abs(1 - final_pa), dim=1).values

        ori_residual_error = 1 - torch.abs(test_s_normalized[:, -1]) / torch.abs(test_s_normalized[:, 0])
        original_log = T * torch.log(ori_residual_error)

        test_log_ratio_list = torch.log(final_residual_errors) / original_log
        log_ratio = torch.mean(test_log_ratio_list)
        test_num_negative = torch.sum(ori_residual_error > 1).item()

        print(f"Evaluation: Epoch {epoch:4d} | Loss: {mean_loss:.6f} | Ratio: {torch.mean(final_residual_errors):.6f} | Log Ratio: {log_ratio.item():.6f} # negative: {test_num_negative}/{len(test_log_ratio_list)} | PI Ratio: {torch.mean(ori_residual_error):.6f}| Cheb Ratio: {cheb_ratio.item():.6f} | Cheb Log Ratio: {log_cheb_ratio.item():.6f}")

        if log_ratio.item() > best_log_ratio:
            best_log_ratio = log_ratio.item()
            print(f"New best log ratio: {best_log_ratio:.6f} at step {all_train_step}")
            torch.save(model.state_dict(), os.path.join(save_dir, 'model.pth'))

        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'epoch': epoch,
        }, os.path.join(save_dir, 'last_model_ckpt.pth'))

        coeffs_list_ = [coeffs.cpu().detach().numpy() for coeffs in coeffs_list]
        test_coeff_list = np.array(coeffs_list_)
        print(f"coeff shape: {test_coeff_list.shape}")
        eta_list = test_coeff_list[:, :, 0]
        alpha_list = test_coeff_list[:, :, 1]
        beta_list = test_coeff_list[:, :, 2]
        gamma_list = test_coeff_list[:, :, 3]
        delta_list = test_coeff_list[:, :, 4]
        print("#" * 100)
        print(f"coefficients")
        print(f"eta: {np.mean(eta_list, axis=-1)}")
        print(f"alpha: {np.mean(alpha_list, axis=-1)}")
        print(f"beta: {np.mean(beta_list, axis=-1)}")
        print(f"gamma: {np.mean(gamma_list, axis=-1)}")
        print(f"scaling \delta: {np.mean(delta_list, axis=-1)}")
        print("#" * 100)

        eval_stats['step'].append(all_train_step)
        eval_stats['loss'].append(mean_loss)
        eval_stats['log_ratio'].append(log_ratio.item())
        eval_stats['cheb_log_ratio'].append(log_cheb_ratio.item())
        model.train()

        if scheduler is not None:
            scheduler.step()

        if epoch >= args.head_epochs - 1:
            print(model.parameters)

        # flush output
        stdout_file.flush()
        stderr_file.flush()

    np.save(os.path.join(save_dir, 'train_coeffs_list.npy'), train_coeff_list)
    np.save(os.path.join(save_dir, 'test_coeffs_list.npy'), test_coeff_list)
    np.save(os.path.join(save_dir, 'all_loss_dict.npy'), all_loss_dict)
    np.save(os.path.join(save_dir, 'train_stats.npy'), train_stats)
    np.save(os.path.join(save_dir, 'eval_stats.npy'), eval_stats)

    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))

if __name__ == '__main__':
    train_model()
