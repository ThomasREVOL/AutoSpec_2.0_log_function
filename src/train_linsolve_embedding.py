import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
import sys
import argparse
import math
import json
import hashlib
import subprocess

from utils.generate_eigenspectrum import generate_linsolve
from model.model import aq_norm, LinsolveBackbone, LinsolveEmbedding
from utils.cheb_utils import chebyshev_iteration
from utils.train_utils import get_cosine_schedule_with_warmup, set_seed, compute_linsolve_loss, compute_spectral_probe_input, compute_grad_norm

# use cuda if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

# T21: with AUTOSPEC_DIAG_STEPS=N, every 10 steps print each loss term, any non-finite value and the
# gradient norm before clipping, and stop after N steps. 0, the default, changes nothing.
DIAG_STEPS = int(os.environ.get('AUTOSPEC_DIAG_STEPS', '0'))

from torch.optim.lr_scheduler import LambdaLR

import matplotlib.pyplot as plt
# set font -- 'serif' resolves to a bundled font (DejaVu Serif) so it never
# warns with "Font family not found" on machines without Times New Roman installed
plt.rcParams['font.family'] = 'serif'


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

    parser.add_argument('--spike_ratio', type=float, default=0.0, help='Fraction of training spectra given isolated small eigenvalues detached from the bulk. Must match the backbone: it is part of the checkpoint path.')
    parser.add_argument('--spike_mode', type=str, default='gap', choices=['gap', 'cluster'], help='How a spiked spectrum is altered, gap or cluster (see the backbone). Must match the backbone: a non-default mode is part of the checkpoint path. The head stage and its held-out set use the same mode.')

    parser.add_argument('--head_warmup_epochs', type=int, default=0, help='Train the combinator to reproduce the probe extremes for this many epochs before switching to the solver objective. The objective has no gradient for samples whose preconditioner is worse than none, so a head that starts by underestimating lambda_max cannot recover on its own.')

    parser.add_argument('--head_spike_ratio', type=float, default=-1.0, help='Spike fraction for the head stage and its held-out set. Negative means follow --spike_ratio. Deliberately lower than the backbone: the objective has zero gradient for any sample whose preconditioner is worse than none, so a batch that is entirely spiked cannot train at all.')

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
    parser.add_argument('--finetune_dataset_size', type=int, default=200, help='Number of data samples for finetuning')
    parser.add_argument('--finetune_lr', type=float, default=1e-3, help='Learning rate for finetuning')
    parser.add_argument('--finetune_lr_schedule', type=str, default='cosine', help='Learning rate schedule for finetuning')
    parser.add_argument('--finetune_wd', type=float, default=5e-4, help='Weight decay for finetuning')
    parser.add_argument('--finetune_warmup', type=float, default=0.05, help='Warmup ratio for finetuning')
    parser.add_argument('--finetune_shift_ratio', type=float, default=0.0, help='Shift ratio of the input matrices for fine-tuning')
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
    parser.add_argument('--head_loss', type=str, default='log_ratio_exp', help='Loss function for the decision head')
    parser.add_argument('--head_epochs', type=int, default=500, help='Number of epochs for training the decision head')
    parser.add_argument('--head_dtype', type=str, default='single', help='Data type to use for training the decision head')
    parser.add_argument('--actual_iters', type=int, default=10, help='Actual number of iterations to run during inference')
    parser.add_argument('--head_input_dim', type=int, default=5, help='Input dimension for the decision head')
    
    parser.add_argument('--finetune_step_size', type=int, default=100, help='Epochs')
    parser.add_argument('--step_size', type=int, default=100, help='Epochs')
    
    parser.add_argument('--backbone_ckpt', type=str, default='final', help='Checkpoint to load for the backbone model, best or final')
    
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
        train_dataset_1 = generate_linsolve(num_batches=num_steps_per_epoch, batch_size=args.head_bs, dim=train_dim, device=device, shift_ratio=shift_ratio_1, spike_ratio=args.head_spike_ratio, spike_mode=args.spike_mode)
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
            train_dataset_2 = generate_linsolve(num_batches=num_steps_per_epoch, batch_size=args.head_bs, dim=train_dim, device=device, shift_ratio=shift_ratio_2, spike_ratio=args.head_spike_ratio, spike_mode=args.spike_mode)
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

    if args.head_dtype == 'single':
        model_dtype = torch.float32
    elif args.head_dtype == 'double':
        model_dtype = torch.float64
    else:
        raise ValueError(f"Unknown dtype: {args.head_dtype}")
    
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
    # Must match the backbone's tag exactly: the line below reconstructs the
    # backbone's checkpoint directory and asserts it exists.
    mode_tag = '' if args.spike_mode == 'gap' else f'_{args.spike_mode}'
    spike_tag = '' if args.spike_ratio == 0.0 else f'_spike_{args.spike_ratio}{mode_tag}'
    # The head trains on its own spike fraction, defaulting to the backbone's.
    # It needs its own path component too, or two head settings on one backbone
    # would overwrite each other.
    if args.head_spike_ratio < 0:
        args.head_spike_ratio = args.spike_ratio
    head_spike_tag = '' if args.head_spike_ratio == 0.0 else f'_spike_{args.head_spike_ratio}{mode_tag}'
    head_spike_tag += f'_wu{args.head_warmup_epochs}' if args.head_warmup_epochs else ''
    save_dir = f"{ckpt_src_dir}/recurr_model_normalize_{args.normalize}/dtype_{args.dtype}/{args.mlp_block}/{args.input_values}/sketch_dim_{sketch_dim}/dataset_size_{args.dataset_size}_train_dim_{train_dim_str}/shift_{args.shift_ratio}{spike_tag}/iter_{T}_coeffs_{num_coeffs}_norm_{args.norm}_nlayers_{args.num_layers}/input_coeffs_{args.input_coeffs}/optim_{args.optim}/bs_{bs}_epochs_{num_epochs}/loss_{args.loss}/cond_eps_{args.cond_eps}_relative_{args.cond_relative}/lr_{args.lr}_schedule_{args.lr_schedule}_warmup_{args.warmup}_wd_{args.weight_decay}/input_dim_{args.input_dim}/hid_dim_{args.hid_dim}/seed_{args.seed}"
    assert os.path.exists(save_dir), f"Checkpoint directory {save_dir} does not exist."
    
    base_ckpt_path = os.path.join(
        save_dir,
        'curr_best_model.pth' if args.backbone_ckpt == 'best' else 'final_model.pth'
    )

    head_optim_str = f"head_optim_{args.head_optim}"

    save_dir = os.path.join(save_dir, f'embedding/loss_{args.head_loss}/cond_relative_head_{args.cond_relative_head}/dtype_{args.head_dtype}/actual_iters_{args.actual_iters}/input_dim_{args.head_input_dim}/{head_optim_str}/head_epochs_{args.head_epochs}/head_shift_{args.head_shift_ratio}{head_spike_tag}/lr_{args.head_lr}/seed_{args.head_seed}')
    if DIAG_STEPS:
        save_dir += f'_diag{DIAG_STEPS}'   # a diagnostic run never writes into a real run's directory
    os.makedirs(save_dir, exist_ok=True)
    print(save_dir)

    # Provenance, matching the block in train_linsolve_backbone.py. The
    # embedding generates its own training spectra, so it needs its own
    # fingerprint rather than relying on the backbone's.
    try:
        gen_src = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'utils', 'generate_eigenspectrum.py')
        with open(gen_src, 'rb') as _f:
            gen_sha = hashlib.sha256(_f.read()).hexdigest()[:16]
        try:
            git_sha = subprocess.check_output(
                ['git', 'rev-parse', '--short', 'HEAD'],
                cwd=os.path.dirname(os.path.abspath(__file__)),
                stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            git_sha = 'unknown'
        with open(os.path.join(save_dir, 'provenance.json'), 'w') as _f:
            json.dump({'generator_sha256_16': gen_sha,
                       'git_commit': git_sha,
                       'backbone_ckpt': args.backbone_ckpt,
                       'head_shift_ratio': args.head_shift_ratio,
                        'spike_mode': args.spike_mode,
                       'backbone_seed': args.seed,
                       'head_seed': args.head_seed}, _f, indent=2)
    except Exception as _e:
        print(f"WARNING: could not write provenance.json: {_e}")

    # Open files for stdout and stderr redirection
    stdout_file = open(os.path.join(save_dir, 'stdout.log'), 'w')
    stderr_file = open(os.path.join(save_dir, 'stderr.log'), 'w')
    # Redirect stdout and stderr to the files
    sys.stdout = stdout_file
    sys.stderr = stderr_file

    plot_dir = os.path.join(save_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    base_model = LinsolveBackbone(m=d, T=T, num_coeffs=num_coeffs, hid_dim=args.hid_dim, input_dim=args.input_dim, num_layers=args.num_layers, mlp_block=args.mlp_block, input_coeffs=(args.input_coeffs == 'True')).to(device)
    state_dict = torch.load(base_ckpt_path, map_location=device)
    base_model.load_state_dict(state_dict)

    model = LinsolveEmbedding(base_model, eigs_dim=args.head_input_dim, input_dim=args.input_dim, args=args).to(device).to(model_dtype)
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
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.finetune_step_size, gamma=0.1)  # Reduce LR over time
    else:
        scheduler = None

    train_config_dict = [   # dim, (inverse, (l_idx_1, l_idx_2), max_iter_list)
        # (50, (False, (10, 20), [1, 2, 3, 4, 5])),
        # (100, (False, (10, 20), [1, 2, 3, 4, 5, 10, 20])),
        # (200, (False, (10, 20), [1, 2, 5, 10, 25, 50, 100])),
        # (500, (False, (10, 20), [1, 2, 5, 10, 25, 50, 100, 200])),
        # (1000, (False, (10, 20), [1, 5, 10, 50, 100, 500])),
        # (2000, (False, (10, 50), [1, 5, 10, 50, 100, 500])),

        (50, (False, (10, 20), [1, 2, 3, 4, 5])),
        (100, (False, (10, 20), [1, 2, 3, 4, 5, 10, 20])),
        (200, (False, (10, 20), [1, 2, 5, 10, 25, 50, 100])),
        (500, (False, (10, 20), [1, 2, 5, 10, 25, 50, 100])),
        (1000, (False, (10, 20), [1, 5, 10, 50, 100, 200])),
        (2000, (False, (10, 50), [1, 5, 10, 50, 100, 200])),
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
        l_idx_1, l_idx_2 = args.head_input_dim + l_idx_1, args.head_input_dim + l_idx_2
        print(f"Training dimension: {train_dim}, invert: {invert}, l_idx_1: {l_idx_1}, l_idx_2: {l_idx_2}, max_iter_list: {max_iter_list}")
        if train_dim < l_idx_1 + 10:
            print(f"Skip dimension {train_dim} since it is smaller than l_idx_1 {l_idx_1 + 10}.")
            continue
        if args.head_shift_ratio in [1.0, 0.0]:
            ratio_1, ratio_2 = args.head_shift_ratio, 1 - args.head_shift_ratio
        else:
            ratio_1, ratio_2 = 1.0, 0.0
        train_data_dir = os.path.join(args.data_dir, f'finetune/dtype_{args.dtype}/shift_{ratio_1}{head_spike_tag}/dim_{train_dim}_worst_eigs.pt')
        train_data_dir_2 = os.path.join(args.data_dir, f'finetune/dtype_{args.dtype}/shift_{ratio_2}{head_spike_tag}/dim_{train_dim}_worst_eigs.pt') if args.head_shift_ratio not in [1.0, 0.0] else None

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
                            #approx_tmp = approx_tmp / tmp_norm.unsqueeze(1)
                            # scale only the eigenvalue blocks; residual blocks keep their own convention
                            h = approx_tmp.shape[-1] // 4          # 20
                            approx_tmp[:, :h]        /= tmp_norm.unsqueeze(1)   # large eigenvalues
                            approx_tmp[:, 2*h:3*h]   /= tmp_norm.unsqueeze(1)   # small eigenvalues
                            approx_tmp[:, 3*h:]      /= tmp_norm.unsqueeze(1)   # small ABS residuals
                            # large relative residuals [h:2h] are scale-invariant -- left untouched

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
    test_data_dir = os.path.join(args.data_dir, f'eval/dtype_{args.dtype}/shift_{args.finetune_shift_ratio}{head_spike_tag}/dim_{args.eval_dim}_dataset_size_80.pt')
    if os.path.exists(test_data_dir):
        test_dataset = torch.load(test_data_dir)
    else:
        os.makedirs(os.path.dirname(test_data_dir), exist_ok=True)
        test_dataset = generate_linsolve(num_batches=80, batch_size=32, dim=args.eval_dim, device=device, shift_ratio=args.finetune_shift_ratio, spike_ratio=args.head_spike_ratio, spike_mode=args.spike_mode)
        torch.save(test_dataset, test_data_dir)

    test_dataset = test_dataset.view(-1, args.eval_dim).to(device).to(model_dtype)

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
    base_theta = torch.randn(args.eval_dim, sketch_dim * 4, device=device, dtype=train_dataset.dtype) / np.sqrt(sketch_dim * 4)   

    test_rand_proj = base_rand_proj.unsqueeze(0).expand(test_s_normalized.shape[0], -1, -1)
    test_theta = base_theta.unsqueeze(0).expand(test_s_normalized.shape[0], -1, -1)

    tmp_norm = aq_norm(test_s_normalized, test_rand_proj, test_theta)
    test_s_normalized = test_s_normalized / tmp_norm.unsqueeze(1)

    assert approx_train_dataset is not None, "Approximate eigenvalues should be precomputed for subspace_iter input values."
    print(f"Approximated eigenvalue dataset: {approx_train_dataset.shape}")
    approx_eigs = approx_train_dataset

    approx_eigs_test = compute_spectral_probe_input(test_s_normalized, args.head_input_dim, max_iters=50, l_idx_1=args.head_input_dim + 10, l_idx_2=args.head_input_dim + 20, approx_tol=args.approx_tol)

    cheb_p = chebyshev_iteration(test_s_normalized, T)
    cheb_pa = cheb_p * test_s_normalized
    if args.normalize == 'max':
        cheb_pa = cheb_pa / torch.max(torch.abs(cheb_pa), dim=1).values.unsqueeze(1)
    elif args.normalize == 'mean':
        cheb_pa = cheb_pa / torch.mean(torch.abs(cheb_pa), dim=1, keepdim=True)
    cheb_residual_errors = torch.max(torch.abs(1 - cheb_pa), dim=1).values

    cheb_residual_error = torch.mean(cheb_residual_errors)

    train_dataset = train_dataset.to(model_dtype)
    approx_eigs = approx_eigs.to(model_dtype) if approx_eigs is not None else None
    test_s_normalized = test_s_normalized.to(model_dtype)
    approx_eigs_test = approx_eigs_test.to(model_dtype) if approx_eigs_test is not None else None
    
    # M28: first half keeps the existing name and drives checkpoint selection exactly as before;
    # second half is never used for selection, purely for honest, unbiased reporting.
    n_eval = test_s_normalized.shape[0] // 2
    test_s_normalized, test_s_normalized_report = test_s_normalized[:n_eval], test_s_normalized[n_eval:]
    approx_eigs_test, approx_eigs_test_report = approx_eigs_test[:n_eval], approx_eigs_test[n_eval:]
    # keep in sync with the same selection-half split as test_s_normalized/approx_eigs_test above,
    # since cheb_residual_errors was computed from the full pre-split set
    cheb_residual_errors = cheb_residual_errors[:n_eval]


    neumann_residual_error = 1 - torch.abs(test_s_normalized[:, -1]) / torch.abs(test_s_normalized[:, 0])
    log_neumann_error = T * torch.log(neumann_residual_error)

    if cheb_flag == True:
        cheb_log_objective = torch.mean(torch.log(cheb_residual_errors) / log_neumann_error)
        cheb_flag = False
    
        print(f"Base-line: Neumann Error: {torch.mean(log_neumann_error):.6f}| Chebyshev Log Improvement: {cheb_log_objective.item():.6f}")

    # initial evaluation on test set
    with torch.no_grad():
        model.eval()
        X_final, coeffs_list, all_X, all_input_values = model(approx_eigs_test, test_s_normalized, approx_inference=False, actual_iters=args.actual_iters, normalize=(args.normalize != 'False'))
        # keep the true extremes; the approximate pass below overwrites the name
        exact_input_values = all_input_values.detach().clone()
       
        autospec_pa = X_final * test_s_normalized
        if args.normalize == 'max':
            autospec_pa = autospec_pa / torch.max(torch.abs(autospec_pa), dim=1).values.unsqueeze(1)
        elif args.normalize == 'mean':
            autospec_pa = autospec_pa / torch.mean(torch.abs(autospec_pa), dim=1, keepdim=True)
        autospec_residual_errors = torch.max(torch.abs(1 - autospec_pa), dim=1).values

        test_log_objective_list = torch.log(autospec_residual_errors) / log_neumann_error
        test_log_objective = torch.mean(test_log_objective_list)
        test_num_negative = torch.sum(autospec_residual_errors > 1).item()

        init_test_dict = {
            'backbone_p': X_final.detach().cpu().numpy(),
            'backbone_pa': autospec_pa.detach().cpu().numpy(),
        }

        init_p_cond = torch.max(torch.abs(X_final), dim=1).values / torch.min(torch.abs(X_final), dim=1).values

        print(f"Initial Evaluation with exact input: cond(P): {torch.mean(init_p_cond):.6f} | Neumann Residual Error Mean: {torch.mean(log_neumann_error):.6f} | AutoSpec Residual Error Mean: {torch.mean(autospec_residual_errors).item():.6f} | AutoSpec Log Improvement: {test_log_objective.item():.6f} | # Failure samples: {test_num_negative}/{len(test_log_objective_list)} | Chebyshev Residual Error Mean: {cheb_residual_error.item():.6f} | Chebyshev Log Improvement: {cheb_log_objective.item():.6f}")

        X_final, coeffs_list, all_X, all_input_values = model(approx_eigs_test, test_s_normalized, approx_inference=True, actual_iters=args.actual_iters, normalize=(args.normalize != 'False'))

        # What the untrained combinator actually emits, against the truth, on the
        # same spectra and before any training. The backbone was cleared as the
        # cause: all three respond identically to a small end wrong by 1e-4.
        _h, _e = all_input_values.detach(), exact_input_values
        _k = model.base_model.input_dim
        _hl, _hs = _h[:, :_k], _h[:, _k:]
        _el, _es = _e[:, :_k], _e[:, _k:]
        _inv = (_hl.min(dim=1).values < _hs.max(dim=1).values).float().mean().item()
        print(f"[head-diag] estimated  large [{_hl.min():.3e}, {_hl.max():.3e}]  "
              f"small [{_hs.min():.3e}, {_hs.max():.3e}]")
        print(f"[head-diag] true       large [{_el.min():.3e}, {_el.max():.3e}]  "
              f"small [{_es.min():.3e}, {_es.max():.3e}]")
        print(f"[head-diag] inverted interval (min large < max small): {100 * _inv:.1f}% of samples")
        print(f"[head-diag] estimated kappa median "
              f"{(_hl.max(dim=1).values / _hs.min(dim=1).values).median():.3e}  "
              f"true kappa median "
              f"{(_el.max(dim=1).values / _es.min(dim=1).values).median():.3e}")
        print(f"Final output of the model (first 5 samples): {X_final[:5, :5]}, {X_final[:5, -5:]}")
        
        autospec_pa = X_final * test_s_normalized
        if args.normalize == 'max':
            autospec_pa = autospec_pa / torch.max(torch.abs(autospec_pa), dim=1).values.unsqueeze(1)
        elif args.normalize == 'mean':
            autospec_pa = autospec_pa / torch.mean(torch.abs(autospec_pa), dim=1, keepdim=True)
        autospec_residual_errors = torch.max(torch.abs(1 - autospec_pa), dim=1).values

        test_log_objective_list = torch.log(autospec_residual_errors) / log_neumann_error
        test_log_objective = torch.mean(test_log_objective_list)
        test_num_negative = torch.sum(autospec_residual_errors > 1).item()

        init_test_dict['embedding_p'] = X_final.detach().cpu().numpy()
        init_test_dict['embedding_pa'] = autospec_pa.detach().cpu().numpy()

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

        print(f"Initial Evaluation with approximate input: cond(P): {torch.mean(init_p_cond):.6f} | Neumann Residual Error Mean: {torch.mean(log_neumann_error):.6f} | AutoSpec Residual Error Mean: {torch.mean(autospec_residual_errors).item():.6f} | AutoSpec Log Improvement: {test_log_objective.item():.6f} | # Failure samples: {test_num_negative}/{len(test_log_objective_list)} | Chebyshev Residual Error Mean: {cheb_residual_error.item():.6f} | Chebyshev Log Improvement: {cheb_log_objective.item():.6f}")

        model.train()
        
    best_log_objective = float('-inf')
    # Counts how many times the selector actually fired. If it only ever fires
    # once, model.pth is the first epoch's weights and the evaluator would load
    # them as a trained model -- see the guard beside the final_model.pth save.
    n_best_saves = 0
    subspace_iter_flag = False
    for epoch in range(args.head_epochs):
        # shuffle train dataset
        num_batches, batch_size, data_dim = train_dataset.shape
        raw_data = train_dataset.view(-1, data_dim)
        random_indices = torch.randperm(raw_data.shape[0])
        raw_data = raw_data[random_indices]
        train_dataset = raw_data.view(num_batches, batch_size, data_dim)

        raw_approx_eigs = approx_eigs.view(-1, approx_eigs.shape[-1])
        assert raw_approx_eigs.shape[0] == raw_data.shape[0], "Approximate eigenvalues should match the number of training samples."
        raw_approx_eigs = raw_approx_eigs[random_indices]
        approx_eigs = raw_approx_eigs.view(num_batches, batch_size, -1)

        total_negative_sample = 0
        sample_count = 0
        epoch_loss_sum = 0.
        epoch_loss_steps = 0
        for step, batch in enumerate(train_dataset):
            S_normalized = batch

            assert approx_eigs is not None, "Approximate eigenvalues should be precomputed for krylov_approx input values."
            approx_eigs_batch = approx_eigs[step]
            if args.finetune_input_values == 'subspace_iter':
                if not subspace_iter_flag:
                    print(f"Approximated eigenvalues batch shape: {approx_eigs_batch[:5, :]}")
                    subspace_iter_flag = True

            optimizer.zero_grad()

            X_final, coeffs_list, all_X, all_input_values = model(approx_eigs_batch, S_normalized, actual_iters=args.actual_iters, normalize=(args.normalize != 'False'))

            loss_dict = compute_linsolve_loss(X_final, S_normalized, T, args, loss_name=args.head_loss, cond_relative=args.cond_relative_head)
            loss, loss_obj, loss_reg, autospec_residual_errors = loss_dict['loss'], loss_dict['loss_obj'], loss_dict['loss_reg'], loss_dict['autospec_residual_errors']

            # Warm-up: teach the combinator to reproduce the probe's own extremes
            # before asking it to optimise the solver objective. That objective
            # clamps any sample with residual error > 1 and zeroes its gradient,
            # and a 10% underestimate of lambda_max is already enough to put every
            # sample there -- measured 22 Sep. These targets are exactly the values
            # the approx_inference=False path feeds through, which give 0% failures.
            # Log space, because the two ends differ by orders of magnitude.
            if epoch < args.head_warmup_epochs:
                _k = model.base_model.input_dim
                _half = approx_eigs_batch.shape[-1] // 4
                _tgt = torch.cat([approx_eigs_batch[:, :_k].abs(),
                                  approx_eigs_batch[:, 3 * _half - _k: 3 * _half].abs()], dim=1)
                loss = torch.nn.functional.mse_loss(
                    torch.log(all_input_values.clamp_min(1e-12)),
                    torch.log(_tgt.clamp_min(1e-12)))

            if all_train_step % 200 == 0:
                if 'loss_obj' not in all_loss_dict:
                    all_loss_dict['loss_obj'] = []
                if 'loss_reg' not in all_loss_dict:
                    all_loss_dict['loss_reg'] = []
                all_loss_dict['loss_obj'].append(loss_obj.item())
                all_loss_dict['loss_reg'].append(loss_reg.item())

            num_negatives = torch.sum(autospec_residual_errors > 1).item()

            acc_loss += loss.item()
            loss_steps += 1
            epoch_loss_sum += loss.item()
            epoch_loss_steps += 1
            loss.backward()
            grad_norm_before_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
            if DIAG_STEPS and all_train_step % 10 == 0:
                terms = {k: loss_dict[k] for k in ('loss_obj', 'loss_reg', 'loss_cond_penalty', 'loss_omega_penalty')
                         if torch.is_tensor(loss_dict.get(k))}
                bad = [k for k, v in terms.items() if not torch.isfinite(v).all()]
                bad += ['X_final'] if not torch.isfinite(X_final).all() else []
                print(f"DIAG step {all_train_step} | loss {loss.item():.6g} | "
                      + " | ".join(f"{k} {v.mean().item():.6g}" for k, v in terms.items())
                      + f" | non-finite: {', '.join(bad) or 'none'}"
                      + f" | e median {autospec_residual_errors.median().item():.4f}, max {autospec_residual_errors.max().item():.4f}, "
                      + f"{num_negatives}/{autospec_residual_errors.numel()} with e > 1"
                      + f" | grad norm before clipping {grad_norm_before_clip.item():.6g}")
            if DIAG_STEPS and all_train_step >= DIAG_STEPS:
                print("DIAG: stopped after the diagnostic steps")
                stdout_file.flush()
                sys.exit(0)

            total_negative_sample += num_negatives
            sample_count += batch.shape[0]

            if all_train_step % 50 == 0:
                grad_target = model.combinator if hasattr(model, 'combinator') else model
                # compute gradient norm
                total_norm, grad_norm_list = compute_grad_norm(grad_target, norm_type=2)

                loss_obj_list, p_cond_penalty, loss_cond_penalty, a_cond, p_cond, pa_cond, autospec_pa = loss_dict['loss_obj_list'], loss_dict['p_cond_penalty'], loss_dict['loss_cond_penalty'], loss_dict['a_cond'], loss_dict['p_cond'], loss_dict['pa_cond'], loss_dict['autospec_pa']

                mean_loss = acc_loss / loss_steps
                train_objective = torch.mean(1 / loss_obj_list).item()
                curr_lr = scheduler.get_last_lr()[0] if scheduler is not None else args.lr

                train_log_str = f"Training Step {all_train_step} | Epoch {epoch:4d} | Loss: {mean_loss:.6f} | Objective Loss: {loss_obj:.6f} | Regularization Loss: {loss_reg.item():.6f} | Train Objective: {train_objective:.6f} | No cond(P) penalty | # negative: {total_negative_sample}/{sample_count} | LR: {curr_lr:.6f}"
                print(f"Gradient Norms: {grad_norm_list}")
                if 'cond' in args.head_loss:
                    train_log_str = train_log_str.replace("No cond(P) penalty", f"cond(P) penalty: {p_cond_penalty.item():.4f}, weighted cond(P) penalty: {loss_cond_penalty.item():.4f}")
                    max_autospec_pa, min_autospec_pa = torch.max(torch.abs(autospec_pa), dim=1).values, torch.min(torch.abs(autospec_pa), dim=1).values
                    max_p, min_p = torch.max(torch.abs(X_final), dim=1).values, torch.min(torch.abs(X_final), dim=1).values
                    max_a, min_a = torch.max(torch.abs(S_normalized), dim=1).values, torch.min(torch.abs(S_normalized), dim=1).values
                    pa_cond_no_eps = max_autospec_pa / min_autospec_pa
                    p_cond_no_eps = max_p / min_p
                    a_cond_no_eps = max_a / min_a
                    cond_ratio = p_cond * pa_cond / a_cond
                    # if not all(cond_ratio >= 1):
                    #     print(f"Warning: Condition ratio should be always greater or equal than 1., but get min {cond_ratio.min().item()} at step {all_train_step}, total number of <1 samples: {len(torch.where(cond_ratio < 1)[0])}.")
                    # # check if X_final has negative values
                    # negative_x_final = torch.sum(X_final <= 0, dim=1)
                    # if any(negative_x_final > 0):
                    #     print(f"Warning: X_final has negative values at step {all_train_step}, number of samples with negative values: {torch.sum(negative_x_final > 0).item()}.")

                    cond_ratio_error = torch.mean(torch.abs(1 - cond_ratio))
                    print(f"cond(A): {torch.mean(a_cond).item():.4f}, cond(P): {torch.mean(p_cond).item():.4f}, cond(PA): {torch.mean(pa_cond).item():.4f}, ||1 - cond(P) * cond(PA) / cond(A)||: {cond_ratio_error.item():.4f}")
                    # print(f"Without eps: min(P): {torch.mean(min_p).item():.9f}, max(P): {torch.mean(max_p).item():.9f}, min(PA): {torch.mean(min_autospec_pa).item():.6f}, cond(A): {torch.mean(a_cond_no_eps).item():.4f}, cond(P): {torch.mean(p_cond_no_eps).item():.4f}, cond(PA): {torch.mean(pa_cond_no_eps).item():.4f}")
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
                        
                if loss_dict.get('omega') is not None:
                    train_log_str = train_log_str.replace(
                        "No cond(P) penalty",
                        f"log omega(M) penalty: {loss_dict['omega_penalty'].item():.4f}, "
                        f"weighted: {loss_dict['loss_omega_penalty'].item():.4f}")
                    print(f"omega(M): {torch.mean(loss_dict['omega']).item():.4f}, "
                          f"cond(M): {torch.mean(loss_dict['pa_cond']).item():.4f}")
        
                
                print(train_log_str)
                    
                acc_loss = 0.
                loss_steps = 0
                negative_ratio = total_negative_sample / sample_count if sample_count > 0 else 0

                train_stats['step'].append(all_train_step)
                train_stats['loss'].append(mean_loss)
                train_stats['train_objective'].append(train_objective)
                train_stats['lr'].append(curr_lr)
                train_stats['negative_ratio'].append(negative_ratio)

                sample_count = 0
                total_negative_sample = 0

            optimizer.step()
            all_train_step += 1

        # evaluate
        with torch.no_grad():
            model.eval()

            X_final, coeffs_list, all_X, all_input_values = model(approx_eigs_test, test_s_normalized, actual_iters=args.actual_iters, normalize=(args.normalize != 'False'))

            autospec_pa = X_final * test_s_normalized
            if args.normalize == 'max':
                autospec_pa = autospec_pa / torch.max(torch.abs(autospec_pa), dim=1).values.unsqueeze(1)
            elif args.normalize == 'mean':
                autospec_pa = autospec_pa / torch.mean(torch.abs(autospec_pa), dim=1, keepdim=True)
            autospec_residual_errorss = torch.max(torch.abs(1 - autospec_pa), dim=1).values

            ori_residual_error = 1 - torch.abs(test_s_normalized[:, -1]) / torch.abs(test_s_normalized[:, 0])
            log_neumann_error = T * torch.log(ori_residual_error)

            test_loss_obj_list = torch.log(autospec_residual_errorss) / log_neumann_error
            test_log_objective = torch.mean(test_loss_obj_list)
            test_num_negative = torch.sum(autospec_residual_errorss > 1).item()

            print('=' * 80)
            print(f"Evaluation: Epoch {epoch:4d} | Loss: {mean_loss:.6f} | AutoSpec Residual Error Mean: {torch.mean(autospec_residual_errorss):.6f} | AutoSpec Log Improvement: {test_log_objective.item():.6f} # Failure samples: {test_num_negative}/{len(test_loss_obj_list)} | Chebyshev Log Improvement: {cheb_log_objective.item():.6f}")
            print('=' * 80)
            
            X_final_report, _, _, _ = model(approx_eigs_test_report, test_s_normalized_report, actual_iters=args.actual_iters, normalize=(args.normalize != 'False'))
            autospec_pa_report = X_final_report * test_s_normalized_report
            if args.normalize == 'max':
                autospec_pa_report = autospec_pa_report / torch.max(torch.abs(autospec_pa_report), dim=1).values.unsqueeze(1)
            elif args.normalize == 'mean':
                autospec_pa_report = autospec_pa_report / torch.mean(torch.abs(autospec_pa_report), dim=1, keepdim=True)
            autospec_residual_errors_report = torch.max(torch.abs(1 - autospec_pa_report), dim=1).values
            ori_residual_error_report = 1 - torch.abs(test_s_normalized_report[:, -1]) / torch.abs(test_s_normalized_report[:, 0])
            log_neumann_error_report = T * torch.log(ori_residual_error_report)
            test_loss_obj_list_report = torch.log(autospec_residual_errors_report) / log_neumann_error_report
            test_log_objective_report = torch.mean(test_loss_obj_list_report)
            test_num_negative_report = torch.sum(autospec_residual_errors_report > 1).item()

            print(f"Held-out Evaluation: Epoch {epoch:4d} | AutoSpec Residual Error Mean: {torch.mean(autospec_residual_errors_report):.6f} | AutoSpec Log Improvement: {test_log_objective_report.item():.6f} # Failure samples: {test_num_negative_report}/{len(test_loss_obj_list_report)}")

            
            if test_log_objective.item() > best_log_objective:
                best_log_objective = test_log_objective.item()
                n_best_saves += 1
                print(f"New best log objective: {best_log_objective:.6f} at step {all_train_step}")
                torch.save(model.state_dict(), os.path.join(save_dir, 'model.pth'))

            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epoch': epoch,
            }, os.path.join(save_dir, 'last_model_ckpt.pth'))


            eval_stats['step'].append(all_train_step)
            eval_stats['loss'].append(epoch_loss_sum / epoch_loss_steps)
            eval_stats['test_log_objective'].append(test_log_objective.item())
            eval_stats['cheb_log_objective'].append(cheb_log_objective.item())
        model.train()

        if scheduler is not None:
            scheduler.step()

        if epoch >= args.head_epochs - 1:
            print(model.parameters)

        # flush output
        stdout_file.flush()
        stderr_file.flush()

    np.save(os.path.join(save_dir, 'all_loss_dict.npy'), all_loss_dict)
    np.save(os.path.join(save_dir, 'train_stats.npy'), train_stats)
    np.save(os.path.join(save_dir, 'eval_stats.npy'), eval_stats)

    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))
    # A held-out metric that never improves means model.pth is the first epoch's
    # weights, which the evaluator would then load as if it were a trained model.
    # That cost a full run on 21 Sep: the metric saturated, the selector fired
    # once at step 418, and every evaluated right-hand side stalled near 0.6.
    if n_best_saves <= 1:
        print(f"WARNING: held-out objective never improved ({n_best_saves} save(s)). "
              f"model.pth is the first-epoch checkpoint. Overwriting with the final model.")
        torch.save(model.state_dict(), os.path.join(save_dir, 'model.pth'))


if __name__ == '__main__':
    train_model()
