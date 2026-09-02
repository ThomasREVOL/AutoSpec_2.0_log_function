import torch
import numpy as np
import random
import os
import math
import sys

from torch.optim.lr_scheduler import LambdaLR

from .subspace_iter import subspace_iteration_diag

def set_seed(seed=42):
    print(f"=====> Set the random seed as {seed}")
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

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


def compute_linsolve_loss(
    X_final,
    S_normalized_tmp,
    T,
    args,
    loss_name=None,
    step=None,
):
    """Compute the linsolve training loss and related diagnostics.

    This mirrors the loss block in train_backbone_linsolve.py without changing
    the caller-side training code. The returned dictionary contains tensors
    used by the current loop for logging and diagnostics.
    """
    loss_name = loss_name if loss_name is not None else args.loss

    neumann_residual_error = 1 - torch.abs(S_normalized_tmp[:, -1]) / torch.abs(S_normalized_tmp[:, 0])
    log_neumann_error = T * torch.log(neumann_residual_error)

    autospec_pa = X_final * S_normalized_tmp
    if args.normalize == 'max':
        autospec_pa = autospec_pa / torch.max(torch.abs(autospec_pa), dim=1).values.unsqueeze(1)
    elif args.normalize == 'mean':
        autospec_pa = autospec_pa / torch.mean(torch.abs(autospec_pa), dim=1, keepdim=True)
    autospec_residual_errors = torch.max(torch.abs(1 - autospec_pa), dim=1).values
    log_autospec_error = torch.clamp(torch.log(autospec_residual_errors), max=0.0)

    pa_max = torch.max(torch.abs(autospec_pa), dim=1).values
    pa_min = torch.min(torch.abs(autospec_pa), dim=1).values
    pa_cond = pa_max / (pa_min + 1e-8)

    loss_obj_list = torch.clamp(log_neumann_error / (log_autospec_error + 1e-8), min=0.0)

    if args.normalize == 'max':
        loss_reg_list = torch.exp(15 * (autospec_residual_errors - 1))
    elif args.normalize == 'mean':
        loss_reg_list = autospec_residual_errors
    else:
        loss_reg_list = autospec_residual_errors

    loss_obj = torch.mean(loss_obj_list)
    loss_reg = torch.mean(loss_reg_list)

    loss = loss_obj + loss_reg

    p_cond = None
    a_cond = None
    p_cond_penalty = None
    loss_cond_penalty = None
    p_cond_ratio = None

    if 'cond' in loss_name:
        elements = loss_name.split('_')
        if elements[-1].isdigit():
            cond_weight = int(elements[-1])
        else:
            cond_weight = 5

        p_max = torch.max(torch.abs(X_final), dim=1).values
        p_min = torch.min(torch.abs(X_final), dim=1).values
        a_max = torch.max(torch.abs(S_normalized_tmp), dim=1).values
        a_min = torch.min(torch.abs(S_normalized_tmp), dim=1).values

        if args.cond_relative == 'True':
            p_cond = p_max / (p_min + p_max * args.cond_eps)
            a_cond = a_max / (a_min + a_max * args.cond_eps)
        else:
            p_cond = p_max / (p_min + args.cond_eps)
            a_cond = a_max / (a_min + args.cond_eps)

        if torch.isnan(p_cond).any() or torch.isinf(p_cond).any():
            step_msg = f" at step {step}" if step is not None else ""
            print(f"NaN or Inf detected in condition number{step_msg}.")
            indices = torch.where(torch.isnan(p_cond) | torch.isinf(p_cond))[0]
            for idx in indices:
                print(
                    f"Sample {idx}: X_final = {X_final[idx]}, "
                    f"min abs val = {torch.min(torch.abs(X_final[idx]))}, "
                    f"max abs val = {torch.max(torch.abs(X_final[idx]))}"
                )
            return None

        if '_cond' in loss_name:
            p_cond_penalty = torch.mean(p_cond / (T ** 3))
            loss_cond_penalty = p_cond_penalty / cond_weight
            loss += loss_cond_penalty
        elif '_pcond_ratio' in loss_name:
            p_cond_pa_cond = p_cond * pa_cond
            if args.cond_relative == 'True':
                p_cond_ratio = p_cond_pa_cond / (a_cond + p_cond_pa_cond * args.cond_eps)
            else:
                p_cond_ratio = p_cond_pa_cond / (a_cond + args.cond_eps)

            p_cond_penalty = torch.mean(torch.abs(p_cond_ratio))
            loss_cond_penalty = cond_weight * p_cond_penalty
            loss += loss_cond_penalty

    return {
        'loss': loss,
        'neumann_residual_error': neumann_residual_error,
        'log_neumann_error': log_neumann_error,
        'autospec_pa': autospec_pa,
        'autospec_residual_errors': autospec_residual_errors,
        'log_autospec_error': log_autospec_error,
        'pa_cond': pa_cond,
        'loss_obj_list': loss_obj_list,
        'loss_reg_list': loss_reg_list,
        'loss_obj': loss_obj,
        'loss_reg': loss_reg,
        'p_cond': p_cond,
        'a_cond': a_cond,
        'p_cond_ratio': p_cond_ratio,
        'p_cond_penalty': p_cond_penalty,
        'loss_cond_penalty': loss_cond_penalty,
    }

def _get_eigs_target_values(svals, args, l_indices=None):
    if svals.dim() == 1:
        svals = svals.unsqueeze(0)

    assert svals.dim() == 2, f"svals should be a 2D tensor, but got {svals.shape} tensor."

    if getattr(args, 'objective', 'power') == 'subspace':
        max_val = torch.min(torch.abs(svals[:, : args.k_idx]), dim=1).values
        sorted_vals = torch.sort(torch.abs(svals), descending=True, dim=1).values
        if l_indices is None:
            second_val = sorted_vals[:, args.l_idx]
        else:
            assert l_indices.shape[-1] == svals.shape[0], f"l_indices shape {l_indices.shape} does not match svals shape {svals.shape}."
            row_idx = torch.arange(svals.size(0), device=svals.device)
            second_val = sorted_vals[row_idx, l_indices]
    else:
        max_val = torch.abs(svals[:, 0])
        second_val = torch.max(torch.abs(svals[:, 1:]), dim=1).values

    return max_val, second_val


def compute_eigs_loss(
    X_final,
    S_normalized,
    T,
    args,
    loss='log_ratio_exp',
    all_X=None,
    layer_idx_to_include=None,
    anchor_layer_idx=0,
    l_indices=None,
    step=None,
):
    """Compute the eigs training loss and related diagnostics."""
    fix_val = 1.00005

    if loss == 'log_ratio_exp':
        max_val, second_val = _get_eigs_target_values(X_final, args, l_indices=l_indices)
        pi_max_val, pi_second_val = _get_eigs_target_values(S_normalized, args, l_indices=l_indices)
        pi_log_gap_list = T * torch.log(pi_max_val / pi_second_val)

        eps = 1e-7
        nn_log_gap_list = torch.log(torch.clamp(max_val, min=eps)) - torch.log(torch.clamp(second_val, min=eps))

        loss_obj_list = pi_log_gap_list / torch.clamp(nn_log_gap_list, min=math.log(fix_val))
        loss_reg_list = 100 * torch.exp(-10 * (max_val / second_val - fix_val))
        loss_obj = torch.mean(loss_obj_list)
        loss_reg = torch.mean(loss_reg_list)
        loss = loss_obj + loss_reg

        return {
            'loss': loss,
            'loss_obj': loss_obj,
            'loss_reg': loss_reg,
            'loss_obj_list': loss_obj_list,
            'loss_reg_list': loss_reg_list,
            'num_negatives': torch.sum(nn_log_gap_list < 0).item(),
            'nn_log_gap_list': nn_log_gap_list,
            'pi_log_gap_list': pi_log_gap_list,
            'max_val': max_val,
            'second_val': second_val,
            'all_layer_loss_obj': None,
            'all_layer_loss_reg': None,
            'all_layer_weights': None,
        }

    elif 'grad_layer_ratio' in loss:
        if all_X is None:
            raise ValueError("all_X must be provided when using grad_layer_ratio loss.")

        if layer_idx_to_include is None:
            if args.append_layers_from_ckpt == 'True':
                layer_idx_to_include = range(10, args.num_layers)
            else:
                layer_idx_to_include = [i for i in range(args.num_layers)]

        all_loss_obj = 0.
        all_loss_reg = 0.

        loss_weights = torch.zeros(len(layer_idx_to_include), dtype=X_final.dtype, device=X_final.device)
        for layer_idx in range(len(loss_weights)):
            loss_weights[layer_idx] = 1.0 if layer_idx == anchor_layer_idx else 1 / (abs(layer_idx - anchor_layer_idx) + 1e-8) ** 2

        loss_weights = loss_weights / loss_weights.sum()

        all_layer_loss_obj = []
        all_layer_loss_reg = []
        all_layer_weights = []
        nn_log_gap_list = None
        loss_obj = None
        loss_reg = None

        for idx_included, layer_idx in enumerate(layer_idx_to_include):
            weight, layer_X = loss_weights[idx_included], all_X[layer_idx]
            max_val, second_val = _get_eigs_target_values(layer_X, args, l_indices=l_indices)
            pi_max_val, pi_second_val = _get_eigs_target_values(S_normalized, args, l_indices=l_indices)
            pi_log_gap_list = (layer_idx + 1) * torch.log(pi_max_val / pi_second_val)

            eps = 1e-7
            nn_log_gap_list = torch.log(torch.clamp(max_val, min=eps)) - torch.log(torch.clamp(second_val, min=eps))

            loss_obj_list = pi_log_gap_list / torch.clamp(nn_log_gap_list, min=math.log(fix_val))
            loss_reg_list = 10 * (torch.exp(-10 * (max_val / second_val - fix_val)))

            loss_obj = torch.mean(loss_obj_list)
            loss_reg = torch.mean(loss_reg_list)

            all_loss_obj += weight * loss_obj
            all_loss_reg += weight * loss_reg

            all_layer_loss_obj.append(loss_obj.item())
            all_layer_loss_reg.append(loss_reg.item())
            all_layer_weights.append(weight.item())

            if torch.isnan(all_loss_obj) or torch.isnan(all_loss_reg):
                step_msg = f" at step {step}" if step is not None else ""
                print(f"NaN detected in loss calculation{step_msg}, layer {idx_included}.")
                return None

        loss = all_loss_obj + all_loss_reg

        return {
            'loss': loss,
            'loss_obj': loss_obj,
            'loss_reg': loss_reg,
            'loss_obj_list': loss_obj_list,
            'loss_reg_list': loss_reg_list,
            'num_negatives': torch.sum(nn_log_gap_list < 0).item(),
            'nn_log_gap_list': nn_log_gap_list,
            'pi_log_gap_list': pi_log_gap_list,
            'max_val': max_val,
            'second_val': second_val,
            'all_layer_loss_obj': all_layer_loss_obj,
            'all_layer_loss_reg': all_layer_loss_reg,
            'all_layer_weights': all_layer_weights,
        }

    raise ValueError(f"Unsupported eigs loss: {loss}")

def compute_grad_norm(model, norm_type=2):
    total_norm = 0.0
    grad_norm_list = []
    for module_name, module in model.named_modules():
        module_norm = 0.0
        for p in module.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(norm_type)
                module_norm += param_norm.item() ** norm_type
        total_norm += module_norm
        grad_norm_list.append(module_norm ** (1. / norm_type))
    total_norm = total_norm ** (1. / norm_type)
    return total_norm, grad_norm_list

def compute_spectral_probe_input(spectra, head_input_dim, max_iters, l_idx_1, l_idx_2, approx_tol):
    if spectra.dim() != 2:
        spectra = spectra.view(-1, spectra.shape[-1])

    vals_sorted, vecs_sorted, error, eigs_error, num_iters = subspace_iteration_diag(spectra, l=l_idx_1, k=head_input_dim, max_iters=20, tol=approx_tol, invert=True)
    vals_sorted_large, error_large = vals_sorted[:, : head_input_dim], error[:, : head_input_dim]

    # shift the matrix
    spectra_shift = 1 - spectra / 1.1
    shifted_vals_sorted, shifted_vecs_sorted, shifted_error, shifted_eigs_error, num_iters = subspace_iteration_diag(spectra_shift, l=l_idx_2, k=head_input_dim, max_iters=max_iters, tol=approx_tol, invert=True)
    vals_small = 1.1 * (1 - shifted_vals_sorted)
    vals_sorted_small = torch.flip(vals_small, dims=[-1])[:, -head_input_dim:]
    shifted_vecs_small = torch.flip(shifted_vecs_sorted, dims=[-1])[:, : , -head_input_dim:]
    print(f"Vec shape: {shifted_vecs_sorted.shape}")

    def A_mv(d, X):  # matvec: diag(d) @ X
        return d.unsqueeze(-1) * X

    AX = A_mv(spectra, shifted_vecs_small)
    R = AX - shifted_vecs_small * vals_sorted_small.unsqueeze(-2)  # (batch, n, k)
    error_small = torch.linalg.norm(R, dim=-2)

    print(f"Exact smallest eigenvalues: {spectra[:2, -5:]}")
    print(f"Approximated smallest eigenvalues (first 5 samples): {vals_sorted_small[:2, -5:]}")
    print(f"Error estimates for smallest eigenvalues (first 5 samples): {error_small[:2, -5:]}")

    vals = torch.cat([vals_sorted_large, error_large, vals_sorted_small, error_small], dim=-1)

    return vals

def subspace_iteration_diag(
    d: torch.Tensor,   # (batch_size, n), diagonal entries (positive, sorted)
    l: int,
    k: int = 5,
    max_iters: int = 50,
    tol: float = 1e-2,
    use_stopping_criterion: bool = True,
    invert: bool = False,
):
    """
    Subspace iteration for top-k eigenpairs of diagonal matrices
    given in vector form.

    Args:
        d: (batch_size, n) diagonal entries, assumed >= 0.
        k: number of eigenvalues to measure the accuracy for stopping.
        l: total number of eigenvalues to approximate.
        max_iters: maximum number of iterations.
        tol: accepted for interface compatibility.

    Returns:
        evals: (batch_size, k) approximate eigenvalues.
        evecs: (batch_size, n, k) approximate eigenvectors.
    """
    batch, n = d.shape
    device, dtype = d.device, d.dtype

    # Initial random block
    Q = torch.randn(batch, n, l, device=device, dtype=dtype)

    # Orthonormalize (batched QR)
    Q, _ = torch.linalg.qr(Q)

    def A_mv(X):  # matvec: diag(d) @ X
        return d.unsqueeze(-1) * X

    original_k = d[:, k - 1]
    original_l = d[:, l]
    original_gap = original_k - original_l

    num_iters = 0
    finished_iteration = torch.zeros(batch, dtype=torch.bool, device=device)
    prev_eigs = torch.zeros(batch, l, device=device)
    eigs_diff = None
    break_flag = False
    
    while True:
        Z = A_mv(Q)
        Q, _ = torch.linalg.qr(Z)  # re-orthonormalize

        # Rayleigh–Ritz
        T = torch.matmul(Q.transpose(-2, -1), A_mv(Q))  # (batch, k, k)
        vals, V = torch.linalg.eigh(T)  # (batch, k), (batch, k, k)
        # _, vals, V = torch.svd(A_mv(Q))  # (batch, k), (batch, k, k)
        X = torch.matmul(Q, V)                          # Ritz vectors

        vals = torch.flip(vals, dims=[-1])  # descending
        X = torch.flip(X, dims=[-1])        # match

        # Residuals r_i = A x_i - λ x_i
        AX = A_mv(X)
        R = AX - X * vals.unsqueeze(-2)  # (batch, n, k)

        if invert:
            res = torch.linalg.norm(R, dim=-2) / (vals.abs().clamp_min(1e-12))
        else:
            res = torch.linalg.norm(R, dim=-2)
            
        eigs_diff = torch.abs(vals - prev_eigs)
        prev_eigs = vals

        if break_flag:
            sorted_eigs_diff = torch.take_along_dim(eigs_diff, order, dim=-1)
            break

        # ranked_res = torch.sort(res, dim=-1, descending=True).values
        # target_idx = int(ranked_res.shape[-1] * 0.1)
        # no need to rank
        target_idx = max(int(2 * k * 0.9), 5)
        
        # interval_lb = torch.max(lower_bound, dim=-1).values - torch.min(upper_bound, dim=-1).values
        # interval_lb = torch.min(upper_bound, dim=-1).values - torch.max(lower_bound, dim=-1).values
        # we want the minimum lower bound of the first k eigenvalues to be larger than the minimum upper bound of the first l eigenvalues
        first_k_upper_bound, first_k_lower_bound = vals[:, :k] + res[:, :k], vals[:, :k]
        first_l_upper_bound, first_l_lower_bound = vals[:, :l] + res[:, :l], vals[:, :l]

        k_lower_bound_min = torch.min(first_k_lower_bound, dim=-1).values
        # l_upper_bound_min = torch.min(first_l_upper_bound, dim=-1).values
        l_upper_bound_min = first_l_upper_bound[:, l // 2]

        interval_lb = k_lower_bound_min - l_upper_bound_min
        if num_iters % 10 == 0:
            print(f"Iter {num_iters}: min interval_lb {interval_lb.min().item():.4e}, max interval_lb {interval_lb.max().item():.4e}, mean interval_lb {interval_lb.mean().item():.4e} | k_lower_bound_min mean {k_lower_bound_min.mean().item():.4e}, l_upper_bound_min mean {l_upper_bound_min.mean().item():.4e}")
            print(f"original gap min {original_gap.min().item():.4e}, max {original_gap.max().item():.4e}, mean {original_gap.mean().item():.4e}")

            sys.stdout.flush()
            sys.stderr.flush()

        left_bound_set = first_k_upper_bound - vals[:, l - 1].unsqueeze(-1)
        right_bound_set = vals[:, k].unsqueeze(-1) - first_l_upper_bound[:, k:]

        left_bound_min = torch.min(left_bound_set.abs(), dim=-1).values
        right_bound_max = torch.max(right_bound_set.abs(), dim=-1).values
        gap_coeff = random.uniform(0, 0.5)
        bound_diff = torch.abs(left_bound_min - right_bound_max) - gap_coeff * right_bound_max
        # if torch.all(torch.sum((res[:, :k] < new_tol.unsqueeze(-1)).int(), dim=-1) >= target_idx):

        stop_sign = use_stopping_criterion and (torch.all(interval_lb > 0) and torch.all(torch.sum((res[:, :l] < interval_lb.unsqueeze(-1) * 0.5).int(), dim=-1) >= target_idx) and torch.all(bound_diff < 0))

        if num_iters == max_iters - 1 or stop_sign:
            break_flag = True

            order = torch.argsort(vals, dim=-1, descending=True)
            vals_sorted = torch.take_along_dim(vals, order, dim=-1)
            idx = order.unsqueeze(-2).expand(-1, X.shape[-2], -1)
            vecs_sorted = torch.take_along_dim(X, idx, dim=-1)
            sorted_res = torch.take_along_dim(res, order, dim=-1)
            # break

        Q = X
        num_iters += 1

    # Sort by eigenvalue descending
    # order = torch.argsort(vals, dim=-1, descending=True)
    # vals_sorted = torch.take_along_dim(vals, order, dim=-1)
    # idx = order.unsqueeze(-2).expand(-1, X.shape[-2], -1)
    # vecs_sorted = torch.take_along_dim(X, idx, dim=-1)
    # sorted_res = torch.take_along_dim(res, order, dim=-1)
    # sorted_eigs_diff = torch.take_along_dim(eigs_diff, order, dim=-1)

    return vals_sorted, vecs_sorted, sorted_res, sorted_eigs_diff, num_iters

def extend_tensor_rows_nonuniform(vals: torch.Tensor, errors: torch.Tensor, dim2: int, k: int = 10, ori_vals: torch.Tensor = None) -> torch.Tensor:
    batch_size, dim = vals.shape

    assert k < dim, "k must be less than the number of columns in vals"

    extra_count = dim2 - dim
    val_rows = []
    error_rows = []
    ori_val_rows = []
    for i in range(batch_size):
        val_row, error_row = vals[i], errors[i]
        val_cand, error_cand = val_row[k:], error_row[k:]
        # generate random sampling weights
        weights = torch.rand(len(val_cand))
        indices = torch.multinomial(weights, num_samples=extra_count, replacement=True)
        
        vals_sampled, errors_sampled = val_cand[indices], error_cand[indices]
        vals_extended, errors_extended = torch.cat([val_row, vals_sampled]), torch.cat([error_row, errors_sampled])

        vals_extended, sorted_indices = torch.sort(vals_extended, descending=True)
        errors_extended = errors_extended[sorted_indices]

        val_rows.append(vals_extended)
        error_rows.append(errors_extended)

        if ori_vals is not None:
            ori_vals_sampled = ori_vals[i, k:][indices]
            ori_vals_extended = torch.cat([ori_vals[i], ori_vals_sampled])
            ori_vals_extended = ori_vals_extended[sorted_indices]
            ori_val_rows.append(ori_vals_extended)

    if ori_vals is not None:
        return torch.stack(val_rows), torch.stack(error_rows), torch.stack(ori_val_rows)

    return torch.stack(val_rows), torch.stack(error_rows)

def get_input_eigs(svals, args, error=None, finetune=True):
    input_values = args.finetune_input_values if finetune else args.input_values
    assert input_values in ['ori_svals', 'krylov_approx', 'subspace_iter'], f"Input values {input_values} not recognized."
    assert svals.dim() == 2, f"svals should be a 2D tensor, but got {svals.shape} tensor."

    if input_values == 'ori_svals':
        if args.objective == 'subspace':
            input_vals = torch.cat([svals[:, args.k_idx - 1: args.k_idx], svals[:, args.l_idx: args.l_idx + 4]], dim=-1)
        elif args.objective == 'power':
            input_vals = svals[:, : args.input_dim]

    elif input_values == 'subspace_iter':
        # assert error is not None, "Error estimates must be provided for subspace_iter input values."
        # for the k-th value we should consider the lower bound, and for the l+1-th value and beyond we should consider the upper bound
        if args.model_type == 'combinator':
            return torch.concat([svals, error], dim=-1)
        else:
            if args.objective == 'subspace':
                s_plus_error = svals + error
                s_minus_error = svals - error

                input_k = torch.sort(torch.abs(s_minus_error[:, : args.k_idx]), descending=True, dim=1).values[:, -1]
                input_l = torch.sort(torch.abs(s_plus_error), descending=True, dim=1).values[:, args.l_idx: args.l_idx + 4]

                input_l = torch.minimum(input_l, input_k[:, None].expand(-1, input_l.shape[1]))

                input_vals = torch.concat([input_k.unsqueeze(-1), input_l], dim=-1)
                
            elif args.objective == 'power':
                input_vals = svals[:, : args.input_dim]

    input_vals = torch.cat([input_vals, torch.zeros_like(input_vals)], dim=-1)

    return input_vals

def load_augment_dataset(aug_data, num_sketches=10, total_dim=100):
    """
    Load augmented data, that consits of spectral probes on real-world matrices.
    
    Args:
        args: argparse namespace (needs data_dir, dtype, shift_ratio, dataset_size, bs)
        aug_data: list of tuples (train_dim, num_steps_per_epoch, generate_fn)
        l_idx_list: list of indices l for the spectral probes
        num_sketches: number of sketches to generate
        total_dim: total dimension of the augmented dataset

    Returns:
        torch.Tensor: The loaded augmented dataset.
    """
    assert aug_data.dim() == 2, f"Expected aug_data to be a 2D tensor, but got {aug_data.dim()}D tensor."
    val_dim, num_vals = aug_data.shape
    eigs, residuals = aug_data[:val_dim // 2, :].T, aug_data[val_dim // 2:, :].T

    upper_bound, lower_bound = eigs + residuals, eigs - residuals
    ori_eigs = torch.rand_like(upper_bound) * (upper_bound - lower_bound) + lower_bound
    ori_eigs = torch.sort(ori_eigs, dim=-1, descending=True).values
    model_input_eigs = aug_data.T

    model_input_eigs, ori_eigs = model_input_eigs / ori_eigs[:, 0:1], ori_eigs / ori_eigs[:, 0:1]

    if ori_eigs.shape[-1] < total_dim:
        pad_dim = total_dim - ori_eigs.shape[-1]
        tail = ori_eigs[:, -1:]
        # Extend the spectrum by linearly decaying from the current tail value toward 0,
        # excluding the starting endpoint so the original last entry is preserved.
        interp_weights = torch.linspace(
            1.0,
            0.0,
            steps=pad_dim + 2,
            device=ori_eigs.device,
            dtype=ori_eigs.dtype,
        )[1:-1]
        extra_eigs = tail * interp_weights.unsqueeze(0)
        ori_eigs = torch.cat([ori_eigs, extra_eigs], dim=-1)

    all_inputs, all_eigs = [], []
    for i in range(num_sketches + 1):
        scales = torch.rand(ori_eigs.shape[0]).to(ori_eigs.device) * 0.5 + 0.8
        all_inputs.append(model_input_eigs * scales[:, None])
        all_eigs.append(ori_eigs * scales[:, None])

    all_inputs = torch.cat(all_inputs, dim=0)
    all_eigs = torch.cat(all_eigs, dim=0)

    return all_inputs, all_eigs

def get_target_eigs(svals, args, cheb_approx=False, cheb_approx_l=90, test=False, indefinite=False, ori_svals=None, k_index=None, l_index=None):
    if k_index is not None and l_index is not None:
        k_idx, l_idx = k_index, l_index
    elif test:
        k_idx, l_idx = args.test_k_idx, args.test_l_idx
    else:
        k_idx, l_idx = args.k_idx, args.l_idx

    if args.objective == 'subspace' or (k_idx != 1 and l_idx != 2):
        objective = 'subspace'
    else:
        objective = 'power'

    if svals.dim() == 1:
        svals = svals.unsqueeze(0)

    assert svals.dim() == 2, f"svals should be a 2D tensor, but got {svals.shape} tensor."

    if objective == 'power':
        if indefinite:
            assert ori_svals is not None, "Original svals must be provided for indefinite case."
            smallest_mag_idx = torch.argmin(torch.abs(ori_svals), dim=1, keepdim=True)
            max_val = torch.abs(torch.gather(svals, 1, smallest_mag_idx).squeeze(1))
            second_val = torch.sort(torch.abs(svals), descending=True, dim=1).values[:, 1]
        else:
            max_val = torch.abs(svals[:, 0])
            second_val = torch.max(torch.abs(svals[:, 1:]), dim=1).values

    elif objective == 'subspace':
        if indefinite:
            # smallest_mag_idx = torch.argsort(torch.abs(ori_svals), dim=1)[:, : k_idx]
            # max_val = torch.min(torch.abs(torch.gather(svals, 1, smallest_mag_idx)), dim=1).values 
            # second_val = torch.sort(torch.abs(svals), descending=True, dim=1).values[:, l_idx]

            target_idx = torch.argsort(torch.abs(ori_svals), dim=1)[:, :k_idx]
            target_vals = torch.abs(torch.gather(svals, 1, target_idx))
            max_val = torch.min(target_vals, dim=1).values

            mask = torch.ones_like(svals, dtype=torch.bool)
            mask.scatter_(1, target_idx, False)
            non_target_vals = torch.abs(svals).masked_fill(~mask, float('-inf'))
            non_target_sorted = torch.sort(non_target_vals, descending=True, dim=1).values
            second_val = non_target_sorted[:, l_idx - k_idx]
        elif cheb_approx:
            max_val = torch.min(torch.abs(svals[:, : k_idx - 1]), dim=1).values
            second_val = torch.sort(torch.abs(svals), descending=True, dim=1).values[:, cheb_approx_l - 1]
        else:
            max_val = torch.min(torch.abs(svals[:, : k_idx]), dim=1).values
            second_val = torch.sort(torch.abs(svals), descending=True, dim=1).values[:, l_idx - 1]

    return max_val, second_val