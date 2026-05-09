import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
import sys
import argparse
import math
# from generate_eigenspectrum import generate
from utils.generate_eigenspectrum import generate_linsolve
from torch.optim.lr_scheduler import LambdaLR

from utils.train_utils import compute_linsolve_loss, compute_grad_norm, get_cosine_schedule_with_warmup, set_seed

# use cuda if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

import math
from torch.optim.lr_scheduler import LambdaLR
from model import aq_norm, DeepRecurredModelLinsolve
from utils.cheb_utils import chebyshev_iteration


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
    parser.add_argument('--lr', type=float, default=1e-1, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay for optimizer')
    parser.add_argument('--warmup', type=float, default=0.0, help='Warmup ratio for learning rate')
    parser.add_argument('--num_dist', type=int, default=3, help='Number of distributions to sample from')
    parser.add_argument('--loss', type=str, default='ratio', help='Loss function to use')
    parser.add_argument('--optim', type=str, default='sgd', help='optimizer')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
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
    parser.add_argument('--dtype', type=str, default='single', help='Data type to use for training')

    parser.add_argument('--shift_ratio', type=float, default=0.0, help='Shift ratio for the input matrix')
    parser.add_argument('--init_process', type=str, default='False', help='Whether to add a initial processing layer')
    parser.add_argument('--recurr_len', type=int, default=2, help='Number of recurrent modules to apply')
    parser.add_argument('--recurr_coeff_reg', type=str, default='False', help='Whether to use regularize coefficients to achieve recurrence')
    parser.add_argument('--recurr_reg_lambda', type=int, default=1, help='Regularization lambda for recurrent coefficient regularization')
    parser.add_argument('--recurr_type', type=str, default='repeat', help='Method of recurring the layers during training')
    parser.add_argument('--start_idx', type=int, default=-1, help='Starting index for recurrence')

    parser.add_argument('--normalize', type=str, default='True', help='Whether to normalize the input')
    parser.add_argument('--cond_eps', type=float, default=1e-8, help='Epsilon value to avoid division by zero when calculating condition number')
    parser.add_argument('--cond_relative', type=str, default='False', help='Whether to compute the eps relatively')

    # spam parameters
    parser.add_argument("--threshold", type=float, default=5000)
    parser.add_argument("--grad_accu_steps",type=float,default=20)
    parser.add_argument("--density", type=float, default=1.0)
    parser.add_argument("--update_gap", type=int, default=500)
    parser.add_argument("--DeltaT", type=int, default=500)

    parser.add_argument('--continue_from_ckpt', type=str, default='False', help='Whether to continue training from a checkpoint')
    parser.add_argument('--append_layers_from_ckpt', type=str, default='False', help='Whether to append layers when loading from checkpoint')
    parser.add_argument('--append_num_layers', type=int, default=0, help='Number of layers to append when loading from checkpoint')
    parser.add_argument('--freeze_layers', type=int, default=10, help='Number of layers to freeze if appending from checkpoint')
    parser.add_argument('--input_coeffs', type=str, default='False', help='Whether to input the previous coefficients to the model')

    args = parser.parse_args()
    return args

def train_model():
    args = parse_args()
    set_seed(args.seed)
    d = args.d  # Dimension
    T = args.T   # Number of iterations
    num_coeffs = args.num_coeffs
    bs = args.bs
    num_steps_per_epoch = args.dataset_size // bs
    total_steps = num_steps_per_epoch * args.epochs

    if args.dtype == 'single':
        model_dtype = torch.float32
    elif args.dtype == 'double':
        model_dtype = torch.float64
    else:
        raise ValueError(f"Unknown dtype: {args.dtype}")

    sketch_dim = args.sketch_dim
    num_epochs = args.epochs

    if args.input_values == 'ori_svals':
        input_val_str = args.input_values
    elif args.input_values == 'krylov_approx':
        input_val_str = f'{args.input_values}_k_{args.krylov_iters}'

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
    os.makedirs(save_dir, exist_ok=True)
    
    if args.continue_from_ckpt == 'True':
        last_ckpt_dir = f"{save_dir}/last_model_ckpt.pth"
        assert os.path.exists(last_ckpt_dir), f"Checkpoint not found at {last_ckpt_dir}"
        continue_flag = True
        print(f"=====> Continue training from checkpoint: {last_ckpt_dir}")
        last_ckpt = torch.load(last_ckpt_dir, map_location='cpu')
        last_epoch = last_ckpt['epoch']
    else:
        continue_flag = False
        last_ckpt = None
        last_epoch = -1
        print(f"=====> Start training from scratch.")

    print(f"=====> Saving logs and models to {save_dir}")

    log_type = 'a' if args.continue_from_ckpt == 'True' else 'w'
    # Open files for stdout and stderr redirection
    stdout_file = open(os.path.join(save_dir, 'stdout.log'), log_type)
    stderr_file = open(os.path.join(save_dir, 'stderr.log'), 'w')
    # Redirect stdout and stderr to the files
    sys.stdout = stdout_file
    sys.stderr = stderr_file

    plot_dir = os.path.join(save_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    model = DeepRecurredModelLinsolve(m=d, T=T, num_coeffs=num_coeffs, hid_dim=args.hid_dim, norm=args.norm, input_dim=args.input_dim, num_layers=args.num_layers, mlp_block=args.mlp_block, input_values=args.input_values, init_process=(args.init_process == 'True'), recurr_len=args.recurr_len, input_coeffs=(args.input_coeffs == 'True')).to(device)
    print(model)
    if last_ckpt is not None and continue_flag:
        model.load_state_dict(last_ckpt['model_state_dict'], strict=False)
        requires_grad_dict = np.load(os.path.join(save_dir, 'requires_grad_dict.npy'), allow_pickle=True).item()
        print(f"*" * 20)
        print(f"=====> Loaded requires_grad_dict from file.")
        for name, param in model.named_parameters():
            if name in requires_grad_dict:
                param.requires_grad = requires_grad_dict[name]
                print(f"=====> Parameter {name} requires_grad set to {param.requires_grad}")
            else:
                print(f"=====> Parameter {name} not found in requires_grad_dict, using default requires_grad: {param.requires_grad}")

    if args.append_layers_from_ckpt == 'True' and args.continue_from_ckpt != 'True':
        ckpt_lr = 0.001 if args.loss == 'grad_layer_ratio' else 0.001
        model_ckpt_dir = f"{ckpt_src_dir}/recurr_model_normalize_{args.normalize}/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_0.0/iter_10_coeffs_4_norm_{args.norm}_nlayers_10_init_False_append_False_freeze_0/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1_input_coeffs_False/optim_adamw_bs_500_epochs_1200_loss_{args.loss}_lr_{ckpt_lr}_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/final_model.pth"
        ckpt = torch.load(model_ckpt_dir, map_location='cpu')
        model.load_from_partial_ckpt(ckpt)
        print(f"Loading and appending layers from checkpoint: {model_ckpt_dir}")

        freeze_layer_indices = range(args.freeze_layers)
        requires_grad_dict = {}

        for name, param in model.named_parameters():
            layer_idx = int(name.split('.')[1])
            if layer_idx in freeze_layer_indices:
                param.requires_grad = False
                # print(f"=====> Freezing parameter {name}")
                requires_grad_dict[name] = False
            else:
                # print(f"=====> Training parameter {name}")
                requires_grad_dict[name] = True

        model.requires_grad_dict = requires_grad_dict
        np.save(os.path.join(save_dir, 'requires_grad_dict.npy'), requires_grad_dict)

    for name, param in model.named_parameters():
        print(f"=====> Parameter {name}: {param.shape}, requires_grad: {param.requires_grad}")

    if args.optim == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    elif args.optim == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
    elif args.optim == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if last_ckpt is not None and continue_flag:
        optimizer.load_state_dict(last_ckpt['optimizer_state_dict'])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(model_dtype)

    if args.optim == 'spam':
        scheduler = None
    elif args.lr_schedule == 'cosine':
        if args.warmup == 0.0:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, num_epochs, eta_min=0.00001, last_epoch=-1, verbose=False)
        else:
            num_warmup_steps = int(num_epochs * args.warmup)
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_epochs,
                eta_min=1e-5
            )
    elif args.lr_schedule == 'step_lr':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=total_steps, gamma=0.1)  # Reduce LR over time
    else:
        scheduler = None

    if last_ckpt is not None and continue_flag:
        scheduler.load_state_dict(last_ckpt['scheduler_state_dict'])
        print(f"=====> Loaded scheduler state dict from checkpoint.")
    print(f"=====> Model and optimizer initialized.")

    if args.train_data_type == 'fixed':
        train_dim_list = [d]
        num_sketches = 25
        subset_factor = 4
    elif args.train_data_type == 'mixed':
        num_sketches = 20
        all_train_dim_list = [100, 200, 500, 1000, 2000]
        train_dim_list = [s for s in all_train_dim_list]
        subset_factor = 10

    target_dim = train_dim_list[-1]

    all_sets = []
    for train_dim in train_dim_list:
        train_data_dir = os.path.join(args.data_dir, f'train/dtype_{args.dtype}_backup/shift_{args.shift_ratio}/dim_{train_dim}_dataset_size_{args.dataset_size}_bs_{args.bs}.pt')
        if args.shift_ratio == 0.0 or args.shift_ratio == 1.0:
            if os.path.exists(train_data_dir):
                train_dataset = torch.load(train_data_dir)
            else:
                os.makedirs(os.path.dirname(train_data_dir), exist_ok=True)
                train_dataset = generate_linsolve(num_batches=num_steps_per_epoch, batch_size=bs, dim=train_dim, device=device, shift_ratio=args.shift_ratio, dtype=model_dtype)
                torch.save(train_dataset, train_data_dir)
        else:
            assert args.shift_ratio > 0.0 and args.shift_ratio < 1.0, "Shift ratio must be between 0 and 1."
            train_data_dir_shift = os.path.join(args.data_dir, f'train/dtype_{args.dtype}_backup/shift_1.0/dim_{train_dim}_dataset_size_{args.dataset_size}_bs_{args.bs}.pt')
            train_data_dir_unshift = os.path.join(args.data_dir, f'train/dtype_{args.dtype}_backup/shift_0.0/dim_{train_dim}_dataset_size_{args.dataset_size}_bs_{args.bs}.pt')
            if not os.path.exists(train_data_dir_shift):
                os.makedirs(os.path.join(args.data_dir, f"train/dtype_{args.dtype}_backup/shift_1.0"), exist_ok=True)
                shift_set = generate_linsolve(num_batches=num_steps_per_epoch, batch_size=bs, dim=train_dim, device=device, shift_ratio=1.0, dtype=model_dtype)
                torch.save(shift_set, train_data_dir_shift)
            if not os.path.exists(train_data_dir_unshift):
                os.makedirs(os.path.join(args.data_dir, f"train/dtype_{args.dtype}_backup/shift_0.0"), exist_ok=True)
                unshift_set = generate_linsolve(num_batches=num_steps_per_epoch, batch_size=bs, dim=train_dim, device=device, shift_ratio=0.0, dtype=model_dtype)
                torch.save(unshift_set, train_data_dir_unshift)
                
            assert os.path.exists(train_data_dir_shift) and os.path.exists(train_data_dir_unshift), "Both shifted and unshifted training data must exist."
            train_dataset_shift = torch.load(train_data_dir_shift)
            train_dataset_unshift = torch.load(train_data_dir_unshift)
            num_batch, batch_size, data_dim = train_dataset_shift.shape
            train_dataset_shift.view(-1, data_dim)
            train_dataset_unshift.view(-1, data_dim)
            train_dataset = torch.zeros_like(train_dataset_shift)
            shift_len = int(train_dataset.shape[0] * args.shift_ratio)
            unshift_len = train_dataset.shape[0] - shift_len
            shift_rand_indices = torch.randperm(train_dataset_shift.shape[0], device=device)[:shift_len]
            unshift_rand_indices = torch.randperm(train_dataset_unshift.shape[0], device=device)[:unshift_len]
            train_dataset[:shift_len] = train_dataset_shift[shift_rand_indices]
            train_dataset[shift_len:] = train_dataset_unshift[unshift_rand_indices]
            train_dataset = train_dataset.view(num_batch, batch_size, data_dim)
            os.makedirs(os.path.dirname(train_data_dir), exist_ok=True)
            torch.save(train_dataset, train_data_dir)

        num_batch, batch_size = train_dataset.shape[:2]
        train_dataset = train_dataset.reshape(-1, train_dataset.shape[-1])
        random_indices = torch.randperm(train_dataset.shape[0], device=device)
        train_dataset = train_dataset[random_indices]
        train_dataset = train_dataset.view(num_batch, batch_size, -1)
        train_dataset = train_dataset[: num_batch // subset_factor]
        print(num_batch, subset_factor, train_dataset.shape)
        
        for i in range(num_sketches):
            # new_set = torch.zeros(train_dataset.shape[0], train_dataset.shape[1], target_dim + 1, device=device, dtype=train_dataset.dtype)
            new_set = []
            for batch_idx in range(train_dataset.shape[0]):
                base_rand_proj = torch.randn(train_dim, sketch_dim, device=device, dtype=model_dtype) / np.sqrt(sketch_dim)
                rand_proj = base_rand_proj.unsqueeze(0).expand(bs, -1, -1)
                base_theta = torch.randn(train_dim, sketch_dim * 4, device=device, dtype=model_dtype) / np.sqrt(sketch_dim * 4) # the sketching dimension for theta should be 4 times the original sketching dimension
                theta = base_theta.unsqueeze(0).expand(bs, -1, -1)

                tmp = train_dataset[batch_idx].clone()
                tmp_norm = aq_norm(tmp, rand_proj, theta)
                # tmp = tmp / tmp_norm.unsqueeze(1)

                if 'randperm' in args.norm:
                    # add random perturbation to the tmp_norm
                    scales = torch.rand_like(tmp_norm) * 0.75 + 1
                    invert_mask = torch.rand_like(tmp_norm) < 0.5
                    scales[invert_mask] = 1 / scales[invert_mask]
                    tmp_norm = tmp_norm * scales
                
                if tmp.shape[-1] != target_dim:
                    assert tmp.shape[-1] < target_dim, f"The target dimension {target_dim} must be larger than the current dimension {tmp.shape[-1]}."
                    # stuff up to target dimension
                    mid = tmp[:, tmp.shape[1] // 2]
                    stuff_len = target_dim - tmp.shape[-1]
                    mid = mid.unsqueeze(1).expand(tmp.shape[0], stuff_len)
                    tmp = torch.cat([tmp[:, : tmp.shape[1] // 2], mid, tmp[:, tmp.shape[1] // 2:]], dim=1)
                    assert tmp.shape[-1] == target_dim, f"After stuffing, the dimension should be {target_dim}, but got {tmp.shape[-1]}."

                tmp = torch.concat([tmp, tmp_norm.unsqueeze(1)], dim=1)  # add the norm as the last column

                new_set.append(tmp)

            new_set = torch.stack(new_set, dim=0)
            all_sets.append(new_set)

    print(len(all_sets), all_sets[0].shape, all_sets[1].shape, all_sets[2].shape)
    train_dataset = torch.cat(all_sets, dim=0)
    new_num_batches, new_batch_size, data_dim = train_dataset.shape
    print(f"New train dataset shape: {train_dataset.shape}, num batches: {new_num_batches}, batch size: {new_batch_size}, data dim: {data_dim}")
        
    test_data_dir = os.path.join(args.data_dir, f'eval/dtype_{args.dtype}/shift_{args.shift_ratio}/dim_{args.eval_dim}_dataset_size_40.pt')
    if os.path.exists(test_data_dir):
        test_dataset = torch.load(test_data_dir)
    else:
        os.makedirs(os.path.dirname(test_data_dir), exist_ok=True)
        test_dataset = generate_linsolve(num_batches=40, batch_size=32, dim=args.eval_dim, device=device, shift_ratio=args.shift_ratio, dtype=model_dtype)
        torch.save(test_dataset, test_data_dir)

    test_dataset = test_dataset.view(-1, args.eval_dim)

    # plot the spectrum of the test dataset
    import matplotlib.pyplot as plt
    # set font
    plt.rcParams['font.family'] = 'Times New Roman'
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

    test_s_normalized = test_dataset

    ori_condition_number_inv = torch.abs(test_s_normalized[:, -1]) / torch.abs(test_s_normalized[:, 0])
    denominator = T * torch.log(1 - ori_condition_number_inv)

    cheb_polynomial = chebyshev_iteration(test_s_normalized, T)
    cheb_final_pa = cheb_polynomial * test_s_normalized
    if args.normalize == 'max':
        cheb_final_pa = cheb_final_pa / torch.max(torch.abs(cheb_final_pa), dim=1).values.unsqueeze(1)
    elif args.normalize == 'mean':
        cheb_final_pa = cheb_final_pa / torch.mean(torch.abs(cheb_final_pa), dim=1, keepdim=True)
    cheb_residual_errors = torch.max(torch.abs(1 - cheb_final_pa), dim=1).values

    cheb_ratios = cheb_residual_errors
    cheb_ratio = torch.mean(cheb_ratios)

    all_train_step = 0
    cheb_flag = True
    acc_loss = 0.
    loss_steps = 0

    if args.continue_from_ckpt == 'True' and os.path.exists(os.path.join(save_dir, 'train_coeffs_list.npy')):
        train_coeff_list = np.load(os.path.join(save_dir, 'train_coeffs_list.npy'), allow_pickle=True)
        test_coeff_list = np.load(os.path.join(save_dir, 'test_coeffs_list.npy'), allow_pickle=True)
        all_loss_dict = np.load(os.path.join(save_dir, 'all_loss_dict.npy'), allow_pickle=True).item()
        train_stats = np.load(os.path.join(save_dir, 'train_stats.npy'), allow_pickle=True).item()
        eval_stats = np.load(os.path.join(save_dir, 'eval_stats.npy'), allow_pickle=True).item()
        all_eigenvalues = np.load(os.path.join(save_dir, 'all_eigenvalues.npy'), allow_pickle=True).tolist()
    else:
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
        all_eigenvalues = []
        all_loss_dict = {}
        cond_dict = {}

    base_rand_proj = torch.randn(args.eval_dim, sketch_dim, device=device, dtype=model_dtype) / np.sqrt(sketch_dim)
    rand_proj = base_rand_proj.unsqueeze(0).expand(bs, -1, -1)
    base_theta = torch.randn(args.eval_dim, sketch_dim * 4, device=device, dtype=model_dtype) / np.sqrt(sketch_dim * 4) # the sketching dimension for theta should be 4 times the original sketching dimension
    theta = base_theta.unsqueeze(0).expand(bs, -1, -1)

    test_rand_proj = base_rand_proj.unsqueeze(0).expand(test_s_normalized.shape[0], -1, -1)
    test_theta = base_theta.unsqueeze(0).expand(test_s_normalized.shape[0], -1, -1)

    approx_eigs = None
    approx_eigs_test = None

    non_recurr_layers = 10 - args.recurr_len
    if args.append_layers_from_ckpt == 'True':
        layer_idx_to_include = range(10, args.num_layers)
    elif args.recurr_len == 0:
        layer_idx_to_include = [i for i in range(args.num_layers)]
    else:
        layer_idx_to_include = [i for i in range(args.num_layers) if (i < non_recurr_layers) or ((i - non_recurr_layers) % args.recurr_len == (args.recurr_len - 1))]
    if 'grad_layer_ratio' in args.loss:
        print(f"=====> Using only outputs of layers {layer_idx_to_include} for constructing the loss function.")

    anchor_interval = num_epochs // len(layer_idx_to_include)
    max_train_steps = num_epochs * train_dataset.shape[0]
    eval_interval = max_train_steps // 500
    best_log_ratio = float('-inf')

    if args.recurr_type == 'shuffle':
        base = torch.arange(0, args.recurr_len, device=device)
        repeated = base.unsqueeze(0).repeat(train_dataset.shape[0], 1)
        shuffled_indices = torch.stack([row[torch.randperm(repeated.shape[1])] for row in repeated])
    else:
        shuffled_indices = None

    for epoch in range(last_epoch + 1, num_epochs):
        # shuffle train dataset
        num_batches, batch_size, data_dim = train_dataset.shape

        if not args.recurr_type == 'shuffle':
            raw_data = train_dataset.view(-1, data_dim)
            random_indices = torch.randperm(raw_data.shape[0])
            raw_data = raw_data[random_indices]
            train_dataset = raw_data.view(num_batches, batch_size, data_dim)

        if approx_eigs is not None:
            raw_approx_eigs = approx_eigs.view(-1, approx_eigs.shape[-1])
            # assert raw_approx_eigs.shape[0] == raw_data.shape[0], "Approximate eigenvalues should match the number of training samples."
            raw_approx_eigs = raw_approx_eigs[random_indices]
            approx_eigs = raw_approx_eigs.view(num_batches, batch_size, -1)
            sample_idx = 99
            
        total_negative_sample = 0
        sample_count = 0

        for step, batch in enumerate(train_dataset):
            batch_shuffled_indices = shuffled_indices[step] if shuffled_indices is not None else None
            if args.recurr_coeff_reg == 'True':
                n_recurr_iters = 1
            else:
                # n_recurr_iters = random.randint(2, 8)
                n_recurr_iters = 1
            if batch.shape[-1] > target_dim:
                assert train_dataset.shape[-1] == target_dim + 1, f"Expected input dimension {target_dim + 1}, but got {train_dataset.shape[-1]}."
                S_normalized, tmp_norm = batch[:, :-1], batch[:, -1]
            else:
                assert train_dataset.shape[-1] == target_dim
                S_normalized, tmp_norm = batch, None

            if args.input_values == 'krylov_approx':
                assert approx_eigs is not None, "Approximate eigenvalues should be precomputed for krylov_approx input values."
                approx_eigs_batch = approx_eigs[step]
            else:
                approx_eigs_batch = None

            S_normalized_tmp = S_normalized / tmp_norm.unsqueeze(1)
            
            optimizer.zero_grad()
            X_final, coeffs_list, all_X = model(S_normalized_tmp, rand_proj, theta, train=True, approx_eigs=approx_eigs_batch, tmp_norm=tmp_norm, n_recurr_iters=n_recurr_iters, recurr_type=args.recurr_type, start_idx=args.start_idx, shuffled_indices=batch_shuffled_indices, normalize=(args.normalize != 'False'))

            if all_train_step % 200 == 0:
                coeffs_list_ = [coeffs.cpu().detach().numpy() for coeffs in coeffs_list]
                train_coeff_list = np.array(coeffs_list_)
                eta_list = train_coeff_list[:, :, 0]
                alpha_list = train_coeff_list[:, :, 1]
                beta_list = train_coeff_list[:, :, 2]
                gamma_list = train_coeff_list[:, :, 3]

            top2 = torch.topk(torch.abs(X_final[:, 1:]), k=1, dim=1)
            max_val = torch.abs(X_final[:, 0])
            second_val = torch.abs(top2.values).squeeze()
            if epoch == 0 and step == 0:
                print("max_val: ", max_val.shape)
                print("second_val: ", second_val.shape, second_val)
                print("S_normalized_tmp: ", S_normalized_tmp.shape)
                print(torch.max(torch.abs(S_normalized_tmp[:, 1: ]), dim=1).values.shape)
                print(torch.max(torch.abs(S_normalized_tmp[:, 1: ])))
                print(S_normalized_tmp[:, 0] / torch.max(torch.abs(S_normalized_tmp[:, 1: ]), dim=1).values)

            # compute loss
            loss_dict = compute_linsolve_loss(X_final, S_normalized_tmp, T, args)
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

            total_norm, grad_norm_list = compute_grad_norm(model.iterative_mlps, norm_type=2)
            if torch.isnan(torch.tensor(grad_norm_list)).any():
                print(f"NaN detected in gradients at step {step}.")
                print(f"loss: {loss.item()}")
                print(f"grad_norms: {grad_norm_list}")
                for mlp_module in model.iterative_mlps:
                    grad_norm = 0
                    for p in mlp_module.parameters():
                        if p.grad is not None:
                            print(f"Param grad norm: {p.grad.data}")

            total_negative_sample += num_negatives
            sample_count += batch.shape[0]

            if all_train_step % 50 == 0:
                # compute gradient norm
                total_norm, grad_norm_list = compute_grad_norm(model.iterative_mlps, norm_type=2)
                mean_loss = acc_loss / loss_steps
                train_log_ratio = torch.mean(1 / mean_ratio).item()
                curr_lr = scheduler.get_last_lr()[0] if scheduler is not None else args.lr

                train_log_str = f"Training Step {all_train_step} | Epoch {epoch:4d} | Loss: {mean_loss:.6f} | Mean ratio: {mean_ratio.item():.6f} | Max ratio: {max_ratio.item():.6f} | Log Ratio: {train_log_ratio:.6f} | No cond(P) penalty | # negative: {total_negative_sample}/{sample_count} | LR: {curr_lr:.6f}"

                p_cond_penalty, weighted_p_cond_penalty, a_cond, p_cond, pa_cond, final_pa = loss_dict['p_cond_penalty'], loss_dict['weighted_p_cond_penalty'], loss_dict['a_cond'], loss_dict['p_cond'], loss_dict['pa_cond'], loss_dict['final_pa']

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
                        'cond_a_no_eps': torch.mean(a_cond_no_eps).item(),
                        'cond_p_no_eps': torch.mean(p_cond_no_eps).item(),
                        'cond_pa_no_eps': torch.mean(pa_cond_no_eps).item(),
                    }
                    for key, value in cond_stats.items():
                        if key not in all_loss_dict:
                            all_loss_dict[key] = []
                        all_loss_dict[key].append(value)  

                print(train_log_str)
                print(f"Gradient Norms: {grad_norm_list}")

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

        test_tmp_norm = aq_norm(test_s_normalized, test_rand_proj, test_theta)
        test_s_normalized_tmp = test_s_normalized / test_tmp_norm.unsqueeze(1)

        X_final, coeffs_list, all_X = model(test_s_normalized_tmp, test_rand_proj, test_theta, train=False, approx_eigs=approx_eigs_test, normalize=(args.normalize != 'False'))
        final_pa = X_final * test_s_normalized_tmp
        if args.normalize == 'max':
            final_pa = final_pa / torch.max(torch.abs(final_pa), dim=1).values.unsqueeze(1)
        elif args.normalize == 'mean':
            final_pa = final_pa / torch.mean(torch.abs(final_pa), dim=1, keepdim=True)
        final_residual_errors = torch.max(torch.abs(1 - final_pa), dim=1).values

        ori_residual_error = 1 - torch.abs(test_s_normalized_tmp[:, -1]) / torch.abs(test_s_normalized_tmp[:, 0])
        original_log = T * torch.log(ori_residual_error)

        test_log_ratio_list = torch.log(final_residual_errors) / original_log
        log_ratio = torch.mean(test_log_ratio_list)

        test_num_negative = torch.sum(final_residual_errors > 1).item()

        if cheb_flag == True:
            log_cheb_ratio = torch.mean(torch.log(cheb_ratios) / original_log)
            cheb_flag = False
        
            print(f"Base-line: PI Ratio: {torch.mean(original_log):.6f}| Cheb Log Ratio: {log_cheb_ratio.item():.6f}")

        print(f"Evaluation: Epoch {epoch:4d} | Loss: {mean_loss:.6f} | Ratio: {torch.mean(final_residual_errors):.6f} | Log Ratio: {log_ratio.item():.6f} # negative: {test_num_negative}/{len(test_log_ratio_list)} | PI Ratio: {torch.mean(ori_residual_error):.6f}| Cheb Ratio: {cheb_ratio.item():.6f} | Cheb Log Ratio: {log_cheb_ratio.item():.6f}")

        if log_ratio.item() > best_log_ratio:
            best_log_ratio = log_ratio.item()
            print(f"New best log ratio: {best_log_ratio:.6f} at step {all_train_step}")
            torch.save(model.state_dict(), os.path.join(save_dir, 'curr_best_model.pth'))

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
        print("#" * 100)
        print(f"coefficients")
        print(f"eta: {np.mean(eta_list, axis=-1)}")
        print(f"alpha: {np.mean(alpha_list, axis=-1)}")
        print(f"beta: {np.mean(beta_list, axis=-1)}")
        print(f"gamma: {np.mean(gamma_list, axis=-1)}")
        print("#" * 100)

        eval_stats['step'].append(all_train_step)
        eval_stats['loss'].append(mean_loss)
        eval_stats['log_ratio'].append(log_ratio.item())
        eval_stats['cheb_log_ratio'].append(log_cheb_ratio.item())
        model.train()

        if scheduler is not None:
            scheduler.step()

        if epoch >= num_epochs-1:
            print(model.parameters)

        # flush output
        stdout_file.flush()
        stderr_file.flush()

        np.save(os.path.join(save_dir, 'train_coeffs_list.npy'), train_coeff_list)
        np.save(os.path.join(save_dir, 'test_coeffs_list.npy'), test_coeff_list)
        np.save(os.path.join(save_dir, 'all_loss_dict.npy'), all_loss_dict)
        np.save(os.path.join(save_dir, 'train_stats.npy'), train_stats)
        np.save(os.path.join(save_dir, 'eval_stats.npy'), eval_stats)
        np.save(os.path.join(save_dir, 'all_eigenvalues.npy'), all_eigenvalues)
        np.save(os.path.join(save_dir, 'cond_dict.npy'), cond_dict)

    # save model parameters
    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))

if __name__ == '__main__':
    train_model()
