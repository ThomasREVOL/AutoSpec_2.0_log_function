import torch
import numpy as np
import random
import os
import math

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
    step=None,
):
    """Compute the linsolve training loss and related diagnostics.

    This mirrors the loss block in train_backbone_linsolve.py without changing
    the caller-side training code. The returned dictionary contains tensors
    used by the current loop for logging and diagnostics.
    """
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

    if 'cond' in args.loss:
        elements = args.loss.split('_')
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

        if '_cond' in args.loss:
            p_cond_penalty = torch.mean(p_cond / (T ** 3))
            loss_cond_penalty = p_cond_penalty / cond_weight
            loss += loss_cond_penalty
        elif '_pcond_ratio' in args.loss:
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