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
from torch.optim.lr_scheduler import LambdaLR

from utils.train_utils import compute_linsolve_loss, compute_grad_norm, get_cosine_schedule_with_warmup, neumann_rho, set_seed

# use cuda if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

import math
from torch.optim.lr_scheduler import LambdaLR
from model.model import aq_norm
from model.logm_model import NUM_LINEAR, QuadraticBackbone
from utils.logm_utils import pad_to, padding_mask
from utils.plateau import in_plateau, judge as judge_plateau
from utils.cheb_utils import chebyshev_iteration

DIAG_STEPS = int(os.environ.get('AUTOSPEC_DIAG_STEPS', '0'))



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
    parser.add_argument('--train_data_type', type=str, default='fixed', help='Type of training data to use, fixed or mixed')
    parser.add_argument('--dtype', type=str, default='single', help='Data type to use for training')

    parser.add_argument('--shift_ratio', type=float, default=0.0, help='Shift ratio for the input matrix')

    parser.add_argument('--spike_ratio', type=float, default=0.0, help='Fraction of training spectra given isolated small eigenvalues detached from the bulk')
    parser.add_argument('--spike_mode', type=str, default='gap', choices=['gap', 'cluster'], help='How a spiked spectrum is altered. gap: the one to four smallest eigenvalues are divided by one factor, which every spiked model before October used. cluster: the 10 to 30 smallest are bent down to a floor, forming a cluster attached to the bulk (worklist item A). Only a non-default mode enters the checkpoint and cache paths.')

    parser.add_argument('--max_kappa', type=float, default=None, help='Keep only the training and evaluation spectra whose condition number is below this (a rejection in generate_linsolve). None, the default, changes nothing; a value enters the checkpoint and cache paths.')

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
    parser.add_argument('--input_coeffs', type=str, default='False', help='Whether to input the previous coefficients to the model')
    parser.add_argument('--transition', type=str, default='quadratic', choices=['quadratic', 'linear'], help='quadratic: the step of phase1_logm/DESIGN_T57.md; linear: the same model with the seven new coefficients fixed at zero')
    parser.add_argument('--state_norm', type=str, default='rms', choices=['rms', 'l2', 'none', 'exact'], help='What the state is divided by after each step: its root mean square over the real eigenvalues, its 2-norm with the padding (as LinsolveBackbone), nothing, or each block by its own rms with the scale kept apart (exact: the polynomial of none, without overflow)')
    parser.add_argument('--coeff_base', type=str, default='none', choices=['none', 'comp_2x6'], help='comp_2x6: each step adds the network output to the hand-set 2 x 6 composition, from the input lambda_min and lambda_max (src/model/logm_composition.py); the last layer starts at zero, so training starts at the composition. Needs state_norm exact or none. Only a non-default value enters the checkpoint and cache paths.')
    parser.add_argument('--input_transform', type=str, default='none', choices=['none', 'log'], help='log: the coefficient network reads the logs of its 10 input eigenvalues. Only a non-default value enters the checkpoint and cache paths.')
    
    parser.add_argument('--finetune_step_size', type=int, default=100, help='Epochs')
    parser.add_argument('--step_size', type=int, default=100, help='Epochs')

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
            'logm_backbone',
        )
    )
    ckpt_src_dir = os.environ.get('CKPT_SRC_DIR', default_ckpt_src_dir)
    # Appended only when spikes are on, so every existing checkpoint and cache
    # path is byte-identical to before and nothing on disk is orphaned -- while
    # a spiked run can never land in an unspiked run's directory.
    # The spike mode is appended only when it is not the default, for the same
    # reason: gap-mode paths stay byte-identical to the ones already on disk.
    mode_tag = '' if args.spike_mode == 'gap' else f'_{args.spike_mode}'
    spike_tag = '' if args.spike_ratio == 0.0 else f'_spike_{args.spike_ratio}{mode_tag}'
    # the same for the condition-number filter: appended only when it is on
    spike_tag += '' if args.max_kappa is None else f'_maxkappa_{args.max_kappa:g}'
    # and for the composition start and the log input
    spike_tag += '' if args.coeff_base == 'none' else f'_base_{args.coeff_base}'
    spike_tag += '' if args.input_transform == 'none' else f'_input_{args.input_transform}'
    save_dir = f"{ckpt_src_dir}/recurr_model_normalize_{args.normalize}/dtype_{args.dtype}/{args.mlp_block}/{args.input_values}/sketch_dim_{sketch_dim}/dataset_size_{args.dataset_size}_train_dim_{train_dim_str}/shift_{args.shift_ratio}{spike_tag}/iter_{T}_{args.transition}_{args.state_norm}_norm_{args.norm}_nlayers_{args.num_layers}/input_coeffs_{args.input_coeffs}/optim_{args.optim}/bs_{bs}_epochs_{num_epochs}/loss_{args.loss}/cond_eps_{args.cond_eps}_relative_{args.cond_relative}/lr_{args.lr}_schedule_{args.lr_schedule}_warmup_{args.warmup}_wd_{args.weight_decay}/input_dim_{args.input_dim}/hid_dim_{args.hid_dim}/seed_{args.seed}"
    os.makedirs(save_dir, exist_ok=True)

    # Provenance. The checkpoint path records the block, the loss, the epochs
    # and the seeds, but nothing about the CODE that produced the training
    # spectra. Two models trained by different versions of the generator
    # therefore land in identical directories and cannot be told apart
    # afterwards, which is what made the September 2026 attribution grid
    # unanswerable. Fingerprint the generator source and the commit, once,
    # when the directory is created.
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
                       'shift_ratio': args.shift_ratio,
                       'spike_ratio': args.spike_ratio,
                       'spike_mode': args.spike_mode,
                       'max_kappa': args.max_kappa,
                       'dataset_size': args.dataset_size,
                       'seed': args.seed,
                       'T': T,
                       'transition': args.transition,
                       'state_norm': args.state_norm,
                       'coeff_base': args.coeff_base,
                       'input_transform': args.input_transform}, _f, indent=2)

    except Exception as _e:
        print(f"WARNING: could not write provenance.json: {_e}")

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

    model = QuadraticBackbone(T=T, hid_dim=args.hid_dim, input_dim=args.input_dim, mlp_block=args.mlp_block, transition=args.transition, state_norm=args.state_norm, coeff_base=args.coeff_base, input_transform=args.input_transform).to(device=device, dtype=model_dtype)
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
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.finetune_step_size, gamma=0.1)  # Reduce LR over time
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

    def get_train_data_path(train_dim, shift_ratio):
        return os.path.join(
            args.data_dir,
            f'train/dtype_{args.dtype}/shift_{shift_ratio}{spike_tag}/dim_{train_dim}_dataset_size_{args.dataset_size}_bs_{args.bs}.pt'
        )

    def load_or_generate_train_dataset(train_dim, shift_ratio):
        train_data_path = get_train_data_path(train_dim, shift_ratio)
        if os.path.exists(train_data_path):
            return torch.load(train_data_path)

        os.makedirs(os.path.dirname(train_data_path), exist_ok=True)
        train_dataset = generate_linsolve(
            num_batches=num_steps_per_epoch,
            batch_size=bs,
            dim=train_dim,
            device=device,
            shift_ratio=shift_ratio,
            spike_ratio=args.spike_ratio,
            spike_mode=args.spike_mode,
            dtype=model_dtype,
            max_kappa=args.max_kappa,
        )
        torch.save(train_dataset, train_data_path)
        return train_dataset

    all_sets = []
    for train_dim in train_dim_list:
        if args.shift_ratio == 0.0 or args.shift_ratio == 1.0:
            train_dataset = load_or_generate_train_dataset(train_dim, args.shift_ratio)
        else:
            assert args.shift_ratio > 0.0 and args.shift_ratio < 1.0, "Shift ratio must be between 0 and 1."

            train_dataset_shift = load_or_generate_train_dataset(train_dim, 1.0)
            train_dataset_unshift = load_or_generate_train_dataset(train_dim, 0.0)
            num_batch, batch_size, data_dim = train_dataset_shift.shape

            train_dataset = torch.zeros_like(train_dataset_shift)
            shift_len = int(num_batch * args.shift_ratio)
            unshift_len = num_batch - shift_len
            shift_rand_indices = torch.randperm(train_dataset_shift.shape[0], device=device)[:shift_len]
            unshift_rand_indices = torch.randperm(train_dataset_unshift.shape[0], device=device)[:unshift_len]

            train_dataset[:shift_len] = train_dataset_shift[shift_rand_indices]
            train_dataset[shift_len:] = train_dataset_unshift[unshift_rand_indices]
            train_dataset = train_dataset.view(num_batch, batch_size, data_dim)

            train_data_dir = get_train_data_path(train_dim, args.shift_ratio)
            os.makedirs(os.path.dirname(train_data_dir), exist_ok=True)
            torch.save(train_dataset, train_data_dir)

        num_batch, batch_size = train_dataset.shape[:2]
        train_dataset = train_dataset.reshape(-1, train_dataset.shape[-1])

        cond_numbers = train_dataset[:, 0] / train_dataset[:, -1]
        random_indices = torch.randperm(train_dataset.shape[0], device=device)
        train_dataset = train_dataset[random_indices].view(num_batch, batch_size, -1)
        train_dataset = train_dataset[: num_batch // subset_factor]

        # get condition number stats
        print(f"Dataset shape: {train_dataset.shape}, dimension: {train_dataset.shape[-1]}, shift ratio: {args.shift_ratio}")
        print(f"Condition numbers: {cond_numbers.min()} to {cond_numbers.max()}, mean: {cond_numbers.mean()}, median: {cond_numbers.median()}")
        print(f'-' * 20)
        
        for i in range(num_sketches):
            new_set = []
            for batch_idx in range(train_dataset.shape[0]):
                base_rand_proj = torch.randn(train_dim, sketch_dim, device=device, dtype=model_dtype) / np.sqrt(sketch_dim)
                rand_proj = base_rand_proj.unsqueeze(0).expand(bs, -1, -1)
                base_theta = torch.randn(train_dim, sketch_dim * 4, device=device, dtype=model_dtype) / np.sqrt(sketch_dim * 4) # the sketching dimension for theta should be 4 times the original sketching dimension
                theta = base_theta.unsqueeze(0).expand(bs, -1, -1)

                tmp = train_dataset[batch_idx].clone()
                tmp_norm = aq_norm(tmp, rand_proj, theta)

                if 'randperm' in args.norm:
                    # add random perturbation to the tmp_norm
                    scales = torch.rand_like(tmp_norm) * 0.75 + 1
                    invert_mask = torch.rand_like(tmp_norm) < 0.5
                    scales[invert_mask] = 1 / scales[invert_mask]
                    tmp_norm = tmp_norm * scales
                
                # pad to the target dimension as before, and keep the real dimension for the mask
                n_real = torch.full_like(tmp_norm, tmp.shape[-1])
                tmp = pad_to(tmp, target_dim)
                tmp = torch.concat([tmp, tmp_norm.unsqueeze(1), n_real.unsqueeze(1)], dim=1)  # the norm, then the real dimension

                new_set.append(tmp)

            new_set = torch.stack(new_set, dim=0)
            all_sets.append(new_set)

    print(len(all_sets), all_sets[0].shape, all_sets[1].shape, all_sets[2].shape)
    train_dataset = torch.cat(all_sets, dim=0)
    new_num_batches, new_batch_size, data_dim = train_dataset.shape
    print(f"New train dataset shape: {train_dataset.shape}, num batches: {new_num_batches}, batch size: {new_batch_size}, data dim: {data_dim}")
        
    test_data_dir = os.path.join(args.data_dir, f'eval/dtype_{args.dtype}/shift_{args.shift_ratio}{spike_tag}/dim_{args.eval_dim}_dataset_size_80.pt')
    if os.path.exists(test_data_dir):
        test_dataset = torch.load(test_data_dir)
    else:
        os.makedirs(os.path.dirname(test_data_dir), exist_ok=True)
        test_dataset = generate_linsolve(num_batches=40, batch_size=32, dim=args.eval_dim, device=device, shift_ratio=args.shift_ratio,dtype=model_dtype, spike_ratio=args.spike_ratio, spike_mode=args.spike_mode, max_kappa=args.max_kappa)

        torch.save(test_dataset, test_data_dir)

    test_dataset = test_dataset.view(-1, args.eval_dim)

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

    cheb_p = chebyshev_iteration(test_s_normalized, T)
    cheb_pa = cheb_p * test_s_normalized
    if args.normalize == 'max':
        cheb_pa = cheb_pa / torch.max(torch.abs(cheb_pa), dim=1).values.unsqueeze(1)
    elif args.normalize == 'mean':
        cheb_pa = cheb_pa / torch.mean(torch.abs(cheb_pa), dim=1, keepdim=True)
    cheb_residual_errors = torch.max(torch.abs(1 - cheb_pa), dim=1).values

    all_train_step = 0
    cheb_flag = True
    acc_loss = 0.
    loss_steps = 0

    if args.continue_from_ckpt == 'True' and os.path.exists(os.path.join(save_dir, 'eval_stats.npy')):
        all_loss_dict = np.load(os.path.join(save_dir, 'all_loss_dict.npy'), allow_pickle=True).item()
        train_stats = np.load(os.path.join(save_dir, 'train_stats.npy'), allow_pickle=True).item()
        eval_stats = np.load(os.path.join(save_dir, 'eval_stats.npy'), allow_pickle=True).item()
    else:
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
            'log_cheb_objective': [],
        }
        all_loss_dict = {}

    _eval_gen = torch.Generator(device=device).manual_seed(12345)
    base_rand_proj = torch.randn(args.eval_dim, sketch_dim, device=device, dtype=model_dtype, generator=_eval_gen) / np.sqrt(sketch_dim)
    base_theta = torch.randn(args.eval_dim, sketch_dim * 4, device=device, dtype=model_dtype, generator=_eval_gen) / np.sqrt(sketch_dim * 4)

    test_rand_proj = base_rand_proj.unsqueeze(0).expand(test_s_normalized.shape[0], -1, -1)
    test_theta = base_theta.unsqueeze(0).expand(test_s_normalized.shape[0], -1, -1)

    max_train_steps = num_epochs * train_dataset.shape[0]
    if continue_flag and eval_stats.get('test_log_objective'):
        best_log_objective = max(eval_stats['test_log_objective'])
        best_epoch = int(np.argmax(eval_stats['test_log_objective']))
        print(f"=====> Restored best_log_objective = {best_log_objective:.6f}")
    else:
        best_log_objective = float('-inf')
        best_epoch = -1

    # the usability rule (src/utils/plateau.py): every epoch's learning rate, and the models of the
    # plateau, kept to save its median one. A resumed run starts from the peak learning rate, and only
    # the models after the resume are kept.
    epoch_lrs, plateau = ([args.lr] if continue_flag else []), []


    for epoch in range(last_epoch + 1, num_epochs):
        # shuffle train dataset
        num_batches, batch_size, data_dim = train_dataset.shape
        raw_data = train_dataset.view(-1, data_dim)
        random_indices = torch.randperm(raw_data.shape[0])
        raw_data = raw_data[random_indices]
        train_dataset = raw_data.view(num_batches, batch_size, data_dim)
            
        total_negative_sample = 0
        sample_count = 0
        epoch_loss_sum = 0.
        epoch_loss_steps = 0
        epoch_neu_sum = 0.

        for step, batch in enumerate(train_dataset):
            assert train_dataset.shape[-1] == target_dim + 2, f"Expected {target_dim} eigenvalues, the norm and the real dimension, but got {train_dataset.shape[-1]} columns."
            S_normalized, tmp_norm, n_real = batch[:, :target_dim], batch[:, target_dim], batch[:, target_dim + 1]
            mask = padding_mask(n_real, target_dim, dtype=batch.dtype)

            S_normalized_tmp = S_normalized / tmp_norm.unsqueeze(1)

            optimizer.zero_grad()
            X_final, coeffs_list, all_X = model(S_normalized_tmp, model_input=None, normalize=(args.normalize != 'False'), mask=mask)

            if epoch == 0 and step == 0:
                print("S_normalized_tmp: ", S_normalized_tmp.shape)

            # compute loss
            loss_dict = compute_linsolve_loss(X_final, S_normalized_tmp, T, args)
            loss, loss_obj, loss_obj_list, loss_reg, autospec_residual_errors = loss_dict['loss'], loss_dict['loss_obj'], loss_dict['loss_obj_list'], loss_dict['loss_reg'], loss_dict['autospec_residual_errors']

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
            if loss_dict['loss_neu_penalty'] is not None:
                epoch_neu_sum += loss_dict['loss_neu_penalty'].item()
            epoch_loss_steps += 1
            loss.backward()
            grad_norm_before_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
            if DIAG_STEPS and all_train_step % 10 == 0:
                terms = {k: loss_dict[k] for k in ('loss_obj', 'loss_reg', 'loss_cond_penalty', 'loss_omega_penalty', 'loss_neu_penalty')
                         if torch.is_tensor(loss_dict.get(k))}
                bad = [k for k, v in terms.items() if not torch.isfinite(v).all()]
                bad += ['X_final'] if not torch.isfinite(X_final).all() else []
                grad_new = sum(m.mlp[-1].weight.grad[NUM_LINEAR:].norm() ** 2 for m in model.iterative_mlps) ** 0.5
                print(f"DIAG step {all_train_step} | loss {loss.item():.6g} | "
                      + " | ".join(f"{k} {v.mean().item():.6g}" for k, v in terms.items())
                      + f" | non-finite: {', '.join(bad) or 'none'}"
                      + f" | e median {autospec_residual_errors.median().item():.4f}, max {autospec_residual_errors.max().item():.4f}, "
                      + f"{num_negatives}/{autospec_residual_errors.numel()} with e > 1"
                      + f" | grad norm before clipping {grad_norm_before_clip.item():.6g}, new coefficients' rows after clipping {grad_new.item():.6g}")
            if DIAG_STEPS and all_train_step >= DIAG_STEPS:
                print("DIAG: stopped after the diagnostic steps")
                stdout_file.flush()
                sys.exit(0)


            total_norm, grad_norm_list = compute_grad_norm(model.iterative_mlps, norm_type=2)
            if torch.isnan(torch.tensor(grad_norm_list)).any():
                print(f"NaN detected in gradients at step {step}.")
                print(f"loss: {loss.item()}")
                print(f"grad_norms: {grad_norm_list}")

            total_negative_sample += num_negatives
            sample_count += batch.shape[0]

            if all_train_step % 50 == 0:
                # compute gradient norm
                total_norm, grad_norm_list = compute_grad_norm(model.iterative_mlps, norm_type=2)
                mean_loss = acc_loss / loss_steps
                train_objective = torch.mean(1 / loss_obj_list).item()
                curr_lr = scheduler.get_last_lr()[0] if scheduler is not None else args.lr

                train_log_str = f"Training Step {all_train_step} | Epoch {epoch:4d} | Loss: {mean_loss:.6f} | Objective Loss: {loss_obj.item():.6f} | Regularization Loss: {loss_reg.item():.6f} | No cond(P) penalty | Train Objective: {train_objective:.6f} | # negative: {total_negative_sample}/{sample_count} | LR: {curr_lr:.6e}"

                loss_obj_list, p_cond_penalty, loss_cond_penalty, a_cond, p_cond, pa_cond, autospec_pa = loss_dict['loss_obj_list'], loss_dict['p_cond_penalty'], loss_dict['loss_cond_penalty'], loss_dict['a_cond'], loss_dict['p_cond'], loss_dict['pa_cond'], loss_dict['autospec_pa']

                if 'cond' in args.loss:
                    train_log_str = train_log_str.replace("No cond(P) penalty", f"cond(P) penalty: {p_cond_penalty.item():.4f}, weighted cond(P) penalty: {loss_cond_penalty.item():.4f}")
                    max_final_pa, min_final_pa = torch.max(torch.abs(autospec_pa), dim=1).values, torch.min(torch.abs(autospec_pa), dim=1).values
                    max_p, min_p = torch.max(torch.abs(X_final), dim=1).values, torch.min(torch.abs(X_final), dim=1).values
                    max_a, min_a = torch.max(torch.abs(S_normalized), dim=1).values, torch.min(torch.abs(S_normalized), dim=1).values
                    pa_cond_no_eps = max_final_pa / min_final_pa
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
                    # print(f"Without eps: min(P): {torch.mean(min_p).item():.9f}, max(P): {torch.mean(max_p).item():.9f}, min(PA): {torch.mean(min_final_pa).item():.6f}, cond(A): {torch.mean(a_cond_no_eps).item():.4f}, cond(P): {torch.mean(p_cond_no_eps).item():.4f}, cond(PA): {torch.mean(pa_cond_no_eps).item():.4f}")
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

                if loss_dict.get('omega') is not None:
                    train_log_str = train_log_str.replace(
                        "No cond(P) penalty",
                        f"log omega(M) penalty: {loss_dict['omega_penalty'].item():.4f}, "
                        f"weighted: {loss_dict['loss_omega_penalty'].item():.4f}")
                    print(f"omega(M): {torch.mean(loss_dict['omega']).item():.4f}, "
                          f"cond(M): {torch.mean(loss_dict['pa_cond']).item():.4f}")

                print(train_log_str)
                # print(f"Gradient Norms: {grad_norm_list}")
                new_coeffs = torch.stack([c[:, NUM_LINEAR:] for c in coeffs_list])  # (T, batch, 7): a0 to a3, then b0, b2, b3
                print(f"New coefficients: mean |a| {new_coeffs[..., :4].abs().mean().item():.4g}, mean |b| {new_coeffs[..., 4:].abs().mean().item():.4g}")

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

            test_tmp_norm = aq_norm(test_s_normalized, test_rand_proj, test_theta)
            test_s_normalized_tmp = test_s_normalized / test_tmp_norm.unsqueeze(1)
            n_eval = test_s_normalized_tmp.shape[0] // 2
            test_s_normalized_tmp, test_s_normalized_tmp_report = test_s_normalized_tmp[:n_eval], test_s_normalized_tmp[n_eval:]

            autospec_p, coeffs_list, all_X = model(test_s_normalized_tmp, model_input=None, normalize=(args.normalize != 'False'))
            autospec_pa = autospec_p * test_s_normalized_tmp
            if args.normalize == 'max':
                autospec_pa = autospec_pa / torch.max(torch.abs(autospec_pa), dim=1).values.unsqueeze(1)
            elif args.normalize == 'mean':
                autospec_pa = autospec_pa / torch.mean(torch.abs(autospec_pa), dim=1, keepdim=True)
            autospec_residual_errors = torch.max(torch.abs(1 - autospec_pa), dim=1).values

            neumann_residual_error = 1 - torch.abs(test_s_normalized_tmp[:, -1]) / torch.abs(test_s_normalized_tmp[:, 0])
            log_neumann_error = T * torch.log(neumann_residual_error)

            test_log_objective_list = torch.log(autospec_residual_errors) / log_neumann_error
            test_log_objective = torch.mean(test_log_objective_list)

            test_num_negative = torch.sum(autospec_residual_errors > 1).item()

            if cheb_flag == True:
                # the take-off line of the usability rule (src/utils/plateau.py): Chebyshev on the held-out half,
                # the same matrices as the held-out log ratio it is compared with
                log_neumann_error_takeoff = T * torch.log(1 - torch.abs(test_s_normalized_tmp_report[:, -1]) / torch.abs(test_s_normalized_tmp_report[:, 0]))
                takeoff_line = torch.mean(torch.log(cheb_residual_errors[n_eval:]) / log_neumann_error_takeoff).item()
                cheb_residual_errors = cheb_residual_errors[:n_eval]
                log_cheb_objective = torch.mean(torch.log(cheb_residual_errors) / log_neumann_error)
                cheb_flag = False
            
                print(f"Base-line: Neumann Residual Error Mean: {torch.mean(neumann_residual_error):.6f} | Chebyshev Residual Error Mean: {torch.mean(cheb_residual_errors):.6f} | Chebyshev Log Improvement: {log_cheb_objective.item():.6f}")
                print(f"Take-off line (Chebyshev of degree {T} on the held-out half): {takeoff_line:.6f}")

            print("=" * 100)
            print(f"Evaluation: Epoch {epoch:4d} | Loss: {mean_loss:.6f} | AutoSpec Residual Error Mean: {torch.mean(autospec_residual_errors):.6f} | Residual Log Improvement (objective): {test_log_objective.item():.6f} # Failure cases: {test_num_negative}/{len(test_log_objective_list)} | Chebyshev Log Improvement: {log_cheb_objective.item():.6f}")
            print("=" * 100)
            
            autospec_p_report, _, _ = model(test_s_normalized_tmp_report, model_input=None, normalize=(args.normalize != 'False'))
            autospec_pa_report = autospec_p_report * test_s_normalized_tmp_report
            if args.normalize == 'max':
                autospec_pa_report = autospec_pa_report / torch.max(torch.abs(autospec_pa_report), dim=1).values.unsqueeze(1)
            elif args.normalize == 'mean':
                autospec_pa_report = autospec_pa_report / torch.mean(torch.abs(autospec_pa_report), dim=1, keepdim=True)
            autospec_residual_errors_report = torch.max(torch.abs(1 - autospec_pa_report), dim=1).values
            neumann_residual_error_report = 1 - torch.abs(test_s_normalized_tmp_report[:, -1]) / torch.abs(test_s_normalized_tmp_report[:, 0])
            log_neumann_error_report = T * torch.log(neumann_residual_error_report)
            test_log_objective_list_report = torch.log(autospec_residual_errors_report) / log_neumann_error_report
            test_log_objective_report = torch.mean(test_log_objective_list_report)
            test_num_negative_report = torch.sum(autospec_residual_errors_report > 1).item()

            print(f"Held-out Evaluation: Epoch {epoch:4d} | AutoSpec Residual Error Mean: {torch.mean(autospec_residual_errors_report):.6f} | Residual Log Improvement (objective): {test_log_objective_report.item():.6f} # Failure cases: {test_num_negative_report}/{len(test_log_objective_list_report)}")

            if '_neu_' in args.loss:
                # Oleg's penalty: its mean over the epoch's batches, and the evaluation matrices below the floored
                # Neumann series (rho < 1), which the robustness target counts
                below = int((neumann_rho(autospec_residual_errors, test_s_normalized_tmp, T) < 1).sum())
                below_report = int((neumann_rho(autospec_residual_errors_report, test_s_normalized_tmp_report, T) < 1).sum())
                print(f"Neumann {2 ** T}-term series: epoch mean penalty {epoch_neu_sum / epoch_loss_steps:.6f} | "
                      f"below it (rho < 1): selection {below}/{len(autospec_residual_errors)}, "
                      f"held-out {below_report}/{len(autospec_residual_errors_report)}")
            
            epoch_lrs.append(scheduler.get_last_lr()[0] if scheduler is not None else args.lr)
            if in_plateau(epoch_lrs):
                plateau.append((epoch, test_log_objective.item(), test_log_objective_report.item(),
                                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))

            if test_log_objective.item() > best_log_objective:
                best_log_objective = test_log_objective.item()
                best_epoch = epoch
                print(f"New best log ratio: {best_log_objective:.6f} at step {all_train_step}")
                torch.save(model.state_dict(), os.path.join(save_dir, 'curr_best_model.pth'))

            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epoch': epoch,
            }, os.path.join(save_dir, 'last_model_ckpt.pth'))

            eval_stats['step'].append(all_train_step)
            eval_stats['loss'].append(epoch_loss_sum / epoch_loss_steps)
            eval_stats['test_log_objective'].append(test_log_objective.item())
            eval_stats['log_cheb_objective'].append(log_cheb_objective.item())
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

    # save model parameters
    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))

    # checkpoint rule (A25's leftover): curr_best_model.pth counts only if its last save came after
    # the first tenth of training, not from an early lucky evaluation
    after_first_tenth = best_epoch >= num_epochs // 10
    print(f"Last best save: epoch {best_epoch} of {num_epochs} | after the first tenth of training: {after_first_tenth}")
    with open(os.path.join(save_dir, 'best_save.json'), 'w') as _f:
        json.dump({'best_epoch': best_epoch, 'num_epochs': num_epochs, 'best_log_objective': best_log_objective,
                   'after_first_tenth': after_first_tenth}, _f, indent=2)

    # the usability rule of Phase 1 (src/utils/plateau.py): no collapse in the plateau, the second half
    # of the schedule's cool-down; plateau_model.pth is its median model, the one the next stage loads
    # and, for the quadratic arm, the take-off condition (7 November): the median model above Chebyshev on the held-out half
    verdict = judge_plateau([p[0] for p in plateau], [p[1] for p in plateau], [p[2] for p in plateau],
                            takeoff=takeoff_line if args.transition == 'quadratic' else None)
    if verdict['evaluations']:
        torch.save(plateau[verdict['index']][3], os.path.join(save_dir, 'plateau_model.pth'))
    print(f"Plateau: epochs {verdict['first_epoch']} to {verdict['last_epoch']} ({verdict['evaluations']} evaluations; "
          f"the cool-down starts at epoch {verdict['cooldown_first_epoch']}), {verdict['collapses']} collapses | "
          f"median model: epoch {verdict['median_epoch']}, held-out {verdict['median_held_out']:.6f} | "
          f"take-off line {verdict['takeoff_line']}, took off: {verdict['took_off']} | usable: {verdict['usable']}")
    with open(os.path.join(save_dir, 'plateau.json'), 'w') as _f:
        json.dump(verdict, _f, indent=2)


if __name__ == '__main__':
    train_model()
