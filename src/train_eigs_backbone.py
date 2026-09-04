import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
import sys
import argparse

from utils.generate_eigenspectrum import generate_eigs
from utils.train_utils import get_cosine_schedule_with_warmup, set_seed, compute_eigs_loss, compute_grad_norm

# use cuda if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

from model.model import aq_norm, EigsBackbone
from utils.cheb_utils import chebyshev_polynomial

def parse_args():
    parser = argparse.ArgumentParser(description='Deep Unrolled Model')
    parser.add_argument('--d', type=int, default=50, help='Dimension of the matrix')
    parser.add_argument('--eval_dim', type=int, default=50, help='Dimension of the matrix')
    parser.add_argument('--T', type=int, default=10, help='Number of iterations')
    parser.add_argument('--sketch_dim', type=int, default=20, help='Number of iterations')
    parser.add_argument('--dataset_size', type=int, default=20000)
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
    parser.add_argument('--norm', type=str, default='sketch_fro', help='Type of norm to use for normalization')
    parser.add_argument('--hid_dim', type=int, default=64, help='Hidden dimension of the MLP')
    parser.add_argument('--input_dim', type=int, default=10, help='input dimension of the diagonal matrix')
    parser.add_argument('--num_layers', type=int, default=3, help='Number of layers in the MLP')
    parser.add_argument('--data_dir', type=str, default='../data/randnla/eigs_train_datasets', help='Directory to save the data')
    parser.add_argument('--mlp_block', type=str, default='mlp', help='Type of MLP block to use')
    parser.add_argument('--input_values', type=str, default='ori_svals', help='Type of input values to use, default to original singular values')
    parser.add_argument('--train_data_type', type=str, default='fixed', help='Type of training data to use, fixed or mixed')
    parser.add_argument('--dtype', type=str, default='single', help='Data type to use for training')

    parser.add_argument('--shift_ratio', type=float, default=0.0, help='Shift ratio for the input matrix')

    parser.add_argument('--continue_from_ckpt', type=str, default='False', help='Whether to continue training from a checkpoint')
    parser.add_argument('--append_layers_from_ckpt', type=str, default='False', help='Whether to append layers when loading from checkpoint')
    parser.add_argument('--freeze_layers', type=int, default=10, help='Number of layers to freeze if appending from checkpoint')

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
            'eigenvalue_problem',
        )
    )
    ckpt_src_dir = os.environ.get('CKPT_SRC_DIR', default_ckpt_src_dir)

    save_dir = f"{ckpt_src_dir}/recurr_model/dtype_{args.dtype}/{args.mlp_block}/{args.input_values}/sketch_dim_{sketch_dim}/dataset_size_{args.dataset_size}_train_dim_{train_dim_str}/shift_{args.shift_ratio}/iter_{T}_coeffs_{num_coeffs}_norm_{args.norm}_nlayers_{args.num_layers}_append_{args.append_layers_from_ckpt}_freeze_{args.freeze_layers}/optim_{args.optim}/bs_{bs}/epochs_{num_epochs}/loss_{args.loss}/lr_{args.lr}_schedule_{args.lr_schedule}_warmup_{args.warmup}_wd_{args.weight_decay}/input_dim_{args.input_dim}/hid_dim_{args.hid_dim}/seed_{args.seed}"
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

    model = EigsBackbone(m=d, T=T, num_coeffs=num_coeffs, hid_dim=args.hid_dim, input_dim=args.input_dim, num_layers=args.num_layers, mlp_block=args.mlp_block).to(device)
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
        # model_ckpt_dir = "/pscratch/sd/z/zhliu02/checkpoints/randnla/all_eigs_results/recurr_model/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_0.8/iter_10_coeffs_4_norm_aq_2_randperm_nlayers_10_init_False_append_False/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1/optim_adamw_bs_500_epochs_1500_loss_grad_layer_ratio_lr_0.001_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/final_model.pth"
        # model_ckpt_dir = "/pscratch/sd/z/zhliu02/checkpoints/randnla/all_eigs_results/recurr_model/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_0.8/iter_15_coeffs_4_norm_aq_2_randperm_nlayers_15_init_False_append_True_freeze_8/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1/optim_adamw_bs_500_epochs_1500_loss_grad_layer_ratio_lr_0.001_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/final_model.pth"
        # model_ckpt_dir = "/pscratch/sd/z/zhliu02/checkpoints/randnla/all_eigs_results/recurr_model/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_1.0/iter_10_coeffs_4_norm_aq_2_randperm_nlayers_10_init_False_append_False_freeze_0/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1/optim_adamw_bs_500_epochs_1600_loss_grad_layer_ratio_lr_0.001_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/final_model.pth"
        # model_ckpt_dir = "/pscratch/sd/z/zhliu02/checkpoints/randnla/all_eigs_results/recurr_model/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_1.0/iter_15_coeffs_4_norm_aq_2_randperm_nlayers_15_init_False_append_True_freeze_8/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1/optim_adamw_bs_500_epochs_1500_loss_grad_layer_ratio_lr_0.001_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/final_model.pth"
        # model_ckpt_dir = "/pscratch/sd/z/zhliu02/checkpoints/randnla/all_eigs_results/recurr_model/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_1.0/iter_10_coeffs_4_norm_aq_2_randperm_nlayers_10_init_False_append_False_freeze_0/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1/optim_adamw_bs_500_epochs_1000_loss_grad_layer_ratio_lr_0.001_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/final_model.pth" # ablation on worse training
        model_ckpt_dir = "/pscratch/sd/z/zhliu02/checkpoints/randnla/all_eigs_results/recurr_model/dtype_single/mlp_norm/ori_svals/sketch_dim_10/dataset_size_10000_train_dim_mixed/shift_0.8/iter_20_coeffs_4_norm_aq_2_randperm_nlayers_20_init_False_append_True_freeze_12/recurr_len_0_recurr_reg_False_reg_lambda_1_recurr_type_none_start_idx_-1/optim_adamw_bs_500_epochs_1500_loss_grad_layer_ratio_lr_0.001_schedule_cosine_warmup_0.1_wd_0.0005/input_dim_5/hid_dim_16/seed_6000/final_model.pth"
        ckpt = torch.load(model_ckpt_dir, map_location='cpu')
        model.load_from_partial_ckpt(ckpt)
        print(f"=====> Loaded model parameters from {model_ckpt_dir}......")

        freeze_layer_indices = range(args.freeze_layers)
        requires_grad_dict = {}

        for name, param in model.named_parameters():
            layer_idx = int(name.split('.')[1])
            if layer_idx in freeze_layer_indices:
                param.requires_grad = False
                requires_grad_dict[name] = False
            else:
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


    ######################################
    #### Generate Training/Eval Data #####
    ######################################

    if args.train_data_type == 'fixed':
        train_dim_list = [d]
        num_sketches = 25
        subset_factor = 4
    elif args.train_data_type == 'mixed':
        num_sketches = 20
        all_train_dim_list = [50, 100, 250, 500, 1000, 2500]
        train_dim_list = [s for s in all_train_dim_list if s <= args.d]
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
                train_dataset = generate_eigs(num_batches=num_steps_per_epoch, batch_size=bs, dim=train_dim, device=device, shift_ratio=args.shift_ratio, dtype=model_dtype)
                torch.save(train_dataset, train_data_dir)
        else:
            assert args.shift_ratio > 0.0 and args.shift_ratio < 1.0, "Shift ratio must be between 0 and 1."
            train_data_dir_shift = os.path.join(args.data_dir, f'train/dtype_{args.dtype}_backup/shift_1.0/dim_{train_dim}_dataset_size_{args.dataset_size}_bs_{args.bs}.pt')
            train_data_dir_unshift = os.path.join(args.data_dir, f'train/dtype_{args.dtype}_backup/shift_0.0/dim_{train_dim}_dataset_size_{args.dataset_size}_bs_{args.bs}.pt')
            if not os.path.exists(train_data_dir_shift):
                os.makedirs(os.path.join(args.data_dir, f"train/dtype_{args.dtype}_backup/shift_1.0"), exist_ok=True)
                shift_set = generate_eigs(num_batches=num_steps_per_epoch, batch_size=bs, dim=train_dim, device=device, shift_ratio=1.0, dtype=model_dtype)
                torch.save(shift_set, train_data_dir_shift)
            if not os.path.exists(train_data_dir_unshift):
                os.makedirs(os.path.join(args.data_dir, f"train/dtype_{args.dtype}_backup/shift_0.0"), exist_ok=True)
                unshift_set = generate_eigs(num_batches=num_steps_per_epoch, batch_size=bs, dim=train_dim, device=device, shift_ratio=0.0, dtype=model_dtype)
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

                if 'randperm' in args.norm:
                    # add random perturbation to the tmp_norm
                    scales = torch.rand_like(tmp_norm) * (2 - 1) + 1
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
        test_dataset = generate_eigs(num_batches=40, batch_size=32, dim=args.eval_dim, device=device, shift_ratio=args.shift_ratio, dtype=model_dtype)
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

    cheb_gap = 0
    cheb_gap_list = torch.zeros(test_s_normalized.shape[0], device=device)
    cheb_eigs = torch.zeros_like(test_s_normalized, device=device)
    beta_values_1 = torch.stack([torch.linspace(s[0], s[(args.eval_dim // 20)], 100) for s in test_s_normalized]).to(device)
    beta_values_2 = torch.stack([torch.linspace(s[0], s[1], 100) for s in test_s_normalized]).to(device)
    beta_values_3 = torch.stack([torch.linspace(s[1], s[1] - (s[0] - s[1]) * 5, 100) for s in test_s_normalized]).to(device)
    beta_values = torch.cat([beta_values_1, beta_values_2, beta_values_3], dim=1).to(device)
    cheb_all_eigs = torch.zeros(test_s_normalized.shape[0], T - 1, test_s_normalized.shape[1], device=device)
    for i in range(beta_values.shape[1]):
        beta = beta_values[:, i]
        A_cheb = (1 + 2 * (test_s_normalized - beta.unsqueeze(-1)) / (beta - test_s_normalized[:, -1]).unsqueeze(-1))/(1 + 2 * (test_s_normalized[:, 0] - test_s_normalized[:, 1]).unsqueeze(-1)/(beta - test_s_normalized[:, -1]).unsqueeze(-1))
        A_cheb, all_cheb_iters = chebyshev_polynomial(A_cheb, T)
        tmp2 = torch.max(torch.abs(A_cheb[:, 1:]), dim=1).values
        tmp = torch.abs(A_cheb[:, 0]) / tmp2
        for j in range(len(tmp)):
            if tmp[j] > cheb_gap_list[j]:
                cheb_gap_list[j] = tmp[j]
                cheb_eigs[j] = torch.sort(torch.abs(A_cheb[j]), descending=True).values
                cheb_all_eigs[j, :, :] = all_cheb_iters[:, j, :]
    cheb_gap = torch.mean(cheb_gap_list)

    np.save(os.path.join(save_dir, 'cheb_all_eigs.npy'), cheb_all_eigs.cpu().detach().numpy())
    np.save(os.path.join(save_dir, 'cheb_gap_list.npy'), cheb_gap_list.cpu().detach().numpy())

    all_train_step = 0
    cheb_flag = True
    acc_loss = 0.
    loss_steps = 0

    if args.continue_from_ckpt == 'True' and os.path.exists(os.path.join(save_dir, 'train_coeffs_list.npy')):
        train_stats = np.load(os.path.join(save_dir, 'train_stats.npy'), allow_pickle=True).item()
        eval_stats = np.load(os.path.join(save_dir, 'eval_stats.npy'), allow_pickle=True).item()
        all_eigenvalues = np.load(os.path.join(save_dir, 'all_eigenvalues.npy'), allow_pickle=True).tolist()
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
            'cheb_log_objective': [],
        }
        all_eigenvalues = []

    base_rand_proj = torch.randn(args.eval_dim, sketch_dim, device=device, dtype=model_dtype) / np.sqrt(sketch_dim)
    rand_proj = base_rand_proj.unsqueeze(0).expand(bs, -1, -1)
    base_theta = torch.randn(args.eval_dim, sketch_dim * 4, device=device, dtype=model_dtype) / np.sqrt(sketch_dim * 4) # the sketching dimension for theta should be 4 times the original sketching dimension
    theta = base_theta.unsqueeze(0).expand(bs, -1, -1)

    test_rand_proj = base_rand_proj.unsqueeze(0).expand(test_s_normalized.shape[0], -1, -1)
    test_theta = base_theta.unsqueeze(0).expand(test_s_normalized.shape[0], -1, -1)

    if args.append_layers_from_ckpt == 'True':
        layer_idx_to_include = range(min(args.freeze_layers, args.num_layers, 10), args.num_layers)
    else:
        layer_idx_to_include = [i for i in range(args.num_layers)]
    print(f"=====> Layers included in the loss function: {layer_idx_to_include}")
    if 'grad_layer_ratio' in args.loss:
        print(f"=====> Using only outputs of layers {layer_idx_to_include} for constructing the loss function.")

    anchor_interval = num_epochs // len(layer_idx_to_include)
    max_train_steps = num_epochs * train_dataset.shape[0]
    best_log_objective = float('-inf')

    ######################################
    #### Model Training #####
    ######################################

    for epoch in range(last_epoch + 1, num_epochs):
        num_batches, batch_size, data_dim = train_dataset.shape

        raw_data = train_dataset.view(-1, data_dim)
        random_indices = torch.randperm(raw_data.shape[0])
        raw_data = raw_data[random_indices]
        train_dataset = raw_data.view(num_batches, batch_size, data_dim)
            
        anchor_layer_idx = epoch // anchor_interval
        total_negative_sample = 0
        sample_count = 0

        for step, batch in enumerate(train_dataset):
            if batch.shape[-1] > args.d:
                assert train_dataset.shape[-1] == args.d + 1, f"Expected input dimension {args.d + 1}, but got {train_dataset.shape[-1]}."
                S_normalized, tmp_norm = batch[:, :-1], batch[:, -1]
            else:
                assert train_dataset.shape[-1] == args.d
                S_normalized, tmp_norm = batch, None

            optimizer.zero_grad()
            X_final, coeffs_list, all_X = model(S_normalized, rand_proj, theta, train=True, model_input=None, tmp_norm=tmp_norm)

            # loss function
            loss_dict = compute_eigs_loss(
                X_final,
                S_normalized,
                T,
                args,
                loss=args.loss,
                all_X=all_X,
                layer_idx_to_include=layer_idx_to_include,
                anchor_layer_idx=anchor_layer_idx,
                step=step,
            )
            if loss_dict is None:
                return

            loss = loss_dict['loss']
            loss_obj_list = loss_dict['loss_obj_list']
            num_negatives = loss_dict['num_negatives']

            acc_loss += loss.item()
            loss_steps += 1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping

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
                print(f"Training Step {all_train_step} | Epoch {epoch:4d} | Loss: {mean_loss:.6f} | Log Eigen Gap Improvement: {train_objective:.6f} # negative: {total_negative_sample}/{sample_count} | LR: {curr_lr:.6f}")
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

        X_final, coeffs_list, all_X = model(test_s_normalized, test_rand_proj, test_theta, train=False, model_input=None)
        max_val = torch.abs(X_final[:, 0])
        second_val = torch.abs(torch.max(torch.abs(X_final[:, 1:]), dim=1).values)
        if epoch % 5 == 0:
            all_eigenvalues.append(X_final.cpu().detach().numpy())
    
        autospec_gap = torch.mean(torch.clamp(max_val / second_val, min=-2))
        pi_gap = torch.mean((test_s_normalized[:, 0] / torch.max(torch.abs(test_s_normalized[:, 1: ]), dim=1).values) ** T)

        pi_log_gap_list = T * torch.log(test_s_normalized[:, 0] / torch.max(torch.abs(test_s_normalized[:, 1: ]), dim=1).values)
        
        autospec_log_gap_list = torch.log(max_val / second_val)
        test_log_objective_list = torch.clamp(autospec_log_gap_list / pi_log_gap_list, min = -2)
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

        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'epoch': epoch,
        }, os.path.join(save_dir, 'last_model_ckpt.pth'))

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

        np.save(os.path.join(save_dir, 'train_stats.npy'), train_stats)
        np.save(os.path.join(save_dir, 'eval_stats.npy'), eval_stats)
        np.save(os.path.join(save_dir, 'all_eigenvalues.npy'), all_eigenvalues)

    # save model parameters
    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))

if __name__ == '__main__':
    train_model()
