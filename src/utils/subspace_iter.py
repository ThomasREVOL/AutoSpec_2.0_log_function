from typing import Tuple
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
import sys
import argparse
import math
import sys

# Dedicated stream for the stopping-criterion jitter in the subspace iterations below. Drawing it from the ambient `random` module made probe values depend on how many unrelated random numbers the rest of the program had consumed. Reseeded by set_seed(), so --seed controls it -- same convention as GEN in generate_eigenspectrum.py (M31).
_GAP_RNG = random.Random(0)

def subspace_iteration(A, X, num_iters=100):
    """
    Perform subspace iteration to approximate the leading eigenvalues and eigenvectors of matrix A.

    Args:
        A (torch.Tensor): The input square matrix of shape (n, n).
        X (torch.Tensor): The initial subspace of shape (n, k), where k is the number of desired eigenvectors.
        num_iters (int): The number of iterations to perform.

    Returns:
        torch.Tensor: Approximated eigenvalues of shape (k,).
        torch.Tensor: Approximated eigenvectors of shape (n, k).
    """
    n, k = X.shape
    for _ in range(num_iters):
        # Multiply A with the current subspace
        Y = torch.matmul(A, X)  # Shape: (n, k)

        # Orthonormalize Y using QR decomposition
        Q, R = torch.linalg.qr(Y)  # Q: (n, k), R: (k, k)

        # Update X to be the orthonormal basis
        X = Q

    # Compute the Rayleigh quotient to approximate eigenvalues
    B = torch.matmul(X.T, torch.matmul(A, X))  # Shape: (k, k)
    eigvals, eigvecs = torch.linalg.eig(B)  # eigvals: (k,), eigvecs: (k, k)

    # Sort eigenvalues and corresponding eigenvectors
    idx = eigvals.real.argsort(descending=True)
    eigvals = eigvals.real[idx]
    eigvecs = eigvecs[:, idx]

    # Compute the approximated eigenvectors of A
    eigvecs_A = torch.matmul(X, eigvecs)  # Shape: (n, k)

    return eigvals, eigvecs_A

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

        # ranked_res = torch.sort(res, dim=-1, descending=True).values
        # target_idx = int(ranked_res.shape[-1] * 0.1)
        # no need to rank
        target_idx = min(max(int(2 * k * 0.9), 5), l)
        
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
        gap_coeff = _GAP_RNG.uniform(0.0, 0.5)
        bound_diff = torch.abs(left_bound_min - right_bound_max) - gap_coeff * right_bound_max
        # if torch.all(torch.sum((res[:, :k] < new_tol.unsqueeze(-1)).int(), dim=-1) >= target_idx):

        stop_sign = use_stopping_criterion and (torch.all(interval_lb > 0) and torch.all(torch.sum((res[:, :l] < interval_lb.unsqueeze(-1) * 0.5).int(), dim=-1) >= target_idx) and torch.all(bound_diff < 0))

        if num_iters == max_iters - 1 or stop_sign:
            order = torch.argsort(vals, dim=-1, descending=True)
            vals_sorted = torch.take_along_dim(vals, order, dim=-1)
            idx = order.unsqueeze(-2).expand(-1, X.shape[-2], -1)
            vecs_sorted = torch.take_along_dim(X, idx, dim=-1)
            sorted_res = torch.take_along_dim(res, order, dim=-1)
            sorted_eigs_diff = torch.take_along_dim(eigs_diff, order, dim=-1) 
            break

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

def subspace_iteration_sparse(
    A,
    l: int,
    k: int = 5,
    max_iters: int = 50,
    tol: float = 1e-2,        # kept for API symmetry (not used in your custom criterion)
    assume_symmetric: bool = True,
    init: torch.Tensor | None = None,
    verbose_every: int = 10,  # mimic your periodic prints (set 0 to silence)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """
    Subspace iteration for top-l Ritz pairs of a (symmetric/PSD) matrix A,
    using torch.sparse.mm for the A @ Q multiplies and matching the user's
    custom convergence criterion and output structure.

    Returns:
        vals_sorted: (l,)    descending Ritz values
        vecs_sorted: (n, l)  corresponding Ritz vectors
        sorted_res:  (l,)    residual norms for each Ritz pair (normalized by |λ|)
        sorted_eigs_diff: (l,) eigenvalue changes |λ_t - λ_{t-1}| in sorted order
        num_iters:    int
    """
    assert A.dim() == 2 and A.shape[0] == A.shape[1], "A must be square."
    n = A.shape[0]
    assert 1 <= k <= l <= n, "Require 1 <= k <= l <= n."

    device, dtype = A.device, A.dtype

    # Prepare sparse COO for sparse.mm
    if A.is_sparse:
        A_sparse = A.coalesce()
    elif A.layout == torch.sparse_csr:
        A_sparse = A.to_sparse_coo()
    else:
        A_sparse = A.to_sparse_coo()

    if not assume_symmetric:
        # one-time symmetrization
        Ad = A_sparse.to_dense()
        Ad = 0.5 * (Ad + Ad.T)
        A_sparse = Ad.to_sparse_coo()
        del Ad

    def A_mv(X: torch.Tensor) -> torch.Tensor:
        return torch.sparse.mm(A_sparse, X)

    # Initialization and orthonormalization
    if init is not None:
        assert init.shape == (n, l)
        Q = init.to(device=device, dtype=dtype)
    else:
        Q = torch.randn(n, l, device=device, dtype=dtype)
    Q, _ = torch.linalg.qr(Q, mode="reduced")

    # For logging of original gap (approximate) using diagonal of Rayleigh quotient at start
    T0 = Q.T @ A_mv(Q)
    v0, _ = torch.linalg.eigh(T0)
    v0 = torch.flip(v0, dims=[0])
    if l < n:
        # rough proxy for original gap between λ_k and λ_l+1 (not exact spectrum)
        original_k = v0[k-1]
        original_l = v0[min(l, v0.numel()-1)-1] if l < v0.numel() else v0[-1]
        original_gap = original_k - original_l
    else:
        original_gap = torch.tensor(float('nan'), device=device, dtype=dtype)

    num_iters = 0
    break_flag = False
    prev_eigs = torch.zeros(l, device=device, dtype=dtype)
    eigs_diff = None

    while True:
        Z = A_mv(Q)
        Q, _ = torch.linalg.qr(Z, mode="reduced")

        # Rayleigh–Ritz
        AQ = A_mv(Q)
        T = Q.T @ AQ                  # (l,l)
        vals, V = torch.linalg.eigh(T)
        vals = torch.flip(vals, dims=[0])     # descending
        V = torch.flip(V, dims=[1])
        X = Q @ V                              # (n,l)

        # Residuals r_i = A x_i - λ_i x_i, normalized by |λ_i|
        AX = A_mv(X)
        R = AX - X * vals.unsqueeze(0)         # (n,l)
        res = torch.linalg.vector_norm(R, dim=0) / vals.abs().clamp_min(1e-12)  # (l,)

        eigs_diff = (vals - prev_eigs).abs()
        prev_eigs = vals

        if break_flag:
            # finalize sorting & return
            order = torch.argsort(vals, dim=0, descending=True)
            vals_sorted = vals[order]
            vecs_sorted = X[:, order]
            sorted_res = res[order]
            sorted_eigs_diff = eigs_diff[order]
            break

        # ===== Your custom convergence criterion =====
        # target_idx: ensure ~90% among first l are below tol based on interval_lb
        target_idx = min(max(int(2 * k * 0.9), 5), l)

        first_k_upper_bound = vals[:k] + res[:k]
        first_k_lower_bound = vals[:k]
        first_l_upper_bound = vals[:l] + res[:l]   # same as vals + res
        # first_l_lower_bound = vals[:l]           # unused in your logic

        k_lower_bound_min = torch.min(first_k_lower_bound)
        # Your code chooses the l//2-th element (0-based) of the upper bounds
        l_upper_bound_min = first_l_upper_bound[l // 2]

        interval_lb = k_lower_bound_min - l_upper_bound_min

        if verbose_every and (num_iters % verbose_every == 0):
            print(
                f"Iter {num_iters}: interval_lb {interval_lb.item():.4e} | "
                f"k_lower_bound_min {k_lower_bound_min.item():.4e}, "
                f"l_upper_bound_min {l_upper_bound_min.item():.4e}"
            )
            if torch.isfinite(original_gap):
                print(f"original gap ~ {original_gap.item():.4e}")
            sys.stdout.flush(); sys.stderr.flush()

        # Left/right bound sets for bound_diff
        if l - 1 < vals.numel() and k < vals.numel():
            left_bound_set = first_k_upper_bound - vals[l - 1].expand_as(first_k_upper_bound)
            right_bound_set = vals[k].expand(l - k) - first_l_upper_bound[k:]
            left_bound_min = left_bound_set.abs().min()
            right_bound_max = right_bound_set.abs().max()
        else:
            # Fallback if indices degenerate (shouldn't happen when k<=l<=n)
            left_bound_min = torch.tensor(0.0, device=device, dtype=dtype)
            right_bound_max = torch.tensor(1.0, device=device, dtype=dtype)

        gap_coeff = _GAP_RNG.uniform(0.0, 0.5)
        bound_diff = (left_bound_min - right_bound_max).abs() - gap_coeff * right_bound_max

        # 90% below interval_lb * 0.5 among the first l residuals
        satisfied = (res[:l] < (interval_lb * 0.5)).to(torch.int32).sum() >= target_idx

        # Final break condition (or max iters)
        if (num_iters == max_iters - 1) or (interval_lb > 0 and satisfied and bound_diff < 0):
            break_flag = True
            # sort once and keep for next iteration to also sort eigs_diff like your code
            order = torch.argsort(vals, dim=0, descending=True)
            # Stash these in locals so we can reuse after the next RR step
            vals_sorted = vals[order]
            vecs_sorted = X[:, order]
            sorted_res = res[order]
            # (eigs_diff sorted will be done at top of next loop after one more RR step)
            # but we mimic your two-phase exit by flipping break_flag and looping once more

        Q = X
        num_iters += 1

    num_iters_done = num_iters  # number of iterations taken when exiting

    return vals_sorted, vecs_sorted, sorted_res, sorted_eigs_diff, num_iters_done

def subspace_iteration_dense(
    A,
    l: int,
    k: int = 5,
    max_iters: int = 50,
    tol: float = 1e-2,        # kept for API symmetry (not used in your custom criterion)
    assume_symmetric: bool = True,
    init: torch.Tensor | None = None,
    verbose_every: int = 10,  # mimic your periodic prints (set 0 to silence)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """
    Subspace iteration for top-l Ritz pairs of a (symmetric/PSD) matrix A,
    using torch.mm for the A @ Q multiplies and matching the user's
    custom convergence criterion and output structure.

    Returns:
        vals_sorted: (l,)    descending Ritz values
        vecs_sorted: (n, l)  corresponding Ritz vectors
        sorted_res:  (l,)    residual norms for each Ritz pair (normalized by |λ|)
        sorted_eigs_diff: (l,) eigenvalue changes |λ_t - λ_{t-1}| in sorted order
        num_iters:    int
    """
    assert A.dim() == 2 and A.shape[0] == A.shape[1], "A must be square."
    n = A.shape[0]
    assert 1 <= k <= l <= n, "Require 1 <= k <= l <= n."

    device, dtype = A.device, A.dtype

    def A_mv(X: torch.Tensor) -> torch.Tensor:
        return torch.mm(A, X)

    # Initialization and orthonormalization
    if init is not None:
        assert init.shape == (n, l)
        Q = init.to(device=device, dtype=dtype)
    else:
        Q = torch.randn(n, l, device=device, dtype=dtype)
    Q, _ = torch.linalg.qr(Q, mode="reduced")

    # For logging of original gap (approximate) using diagonal of Rayleigh quotient at start
    T0 = Q.T @ A_mv(Q)
    v0, _ = torch.linalg.eigh(T0)
    v0 = torch.flip(v0, dims=[0])
    if l < n:
        # rough proxy for original gap between λ_k and λ_l+1 (not exact spectrum)
        original_k = v0[k-1]
        original_l = v0[min(l, v0.numel()-1)-1] if l < v0.numel() else v0[-1]
        original_gap = original_k - original_l
    else:
        original_gap = torch.tensor(float('nan'), device=device, dtype=dtype)

    num_iters = 0
    break_flag = False
    prev_eigs = torch.zeros(l, device=device, dtype=dtype)
    eigs_diff = None

    while True:
        Z = A_mv(Q)
        Q, _ = torch.linalg.qr(Z, mode="reduced")

        # Rayleigh–Ritz
        AQ = A_mv(Q)
        T = Q.T @ AQ                  # (l,l)
        vals, V = torch.linalg.eigh(T)
        vals = torch.flip(vals, dims=[0])     # descending
        V = torch.flip(V, dims=[1])
        X = Q @ V                              # (n,l)

        # Residuals r_i = A x_i - λ_i x_i, normalized by |λ_i|
        AX = A_mv(X)
        R = AX - X * vals.unsqueeze(0)         # (n,l)
        res = torch.linalg.vector_norm(R, dim=0) / vals.abs().clamp_min(1e-12)  # (l,)

        eigs_diff = (vals - prev_eigs).abs()
        prev_eigs = vals

        if break_flag:
            # finalize sorting & return
            order = torch.argsort(vals, dim=0, descending=True)
            vals_sorted = vals[order]
            vecs_sorted = X[:, order]
            sorted_res = res[order]
            sorted_eigs_diff = eigs_diff[order]
            break

        # ===== Your custom convergence criterion =====
        # target_idx: ensure ~90% among first l are below tol based on interval_lb
        target_idx = min(max(int(2 * k * 0.9), 5), l)

        first_k_upper_bound = vals[:k] + res[:k]
        first_k_lower_bound = vals[:k]
        first_l_upper_bound = vals[:l] + res[:l]   # same as vals + res
        # first_l_lower_bound = vals[:l]           # unused in your logic

        k_lower_bound_min = torch.min(first_k_lower_bound)
        # Your code chooses the l//2-th element (0-based) of the upper bounds
        l_upper_bound_min = first_l_upper_bound[l // 2]

        interval_lb = k_lower_bound_min - l_upper_bound_min

        if verbose_every and (num_iters % verbose_every == 0):
            print(
                f"Iter {num_iters}: interval_lb {interval_lb.item():.4e} | "
                f"k_lower_bound_min {k_lower_bound_min.item():.4e}, "
                f"l_upper_bound_min {l_upper_bound_min.item():.4e}"
            )
            if torch.isfinite(original_gap):
                print(f"original gap ~ {original_gap.item():.4e}")
            sys.stdout.flush(); sys.stderr.flush()

        # Left/right bound sets for bound_diff
        if l - 1 < vals.numel() and k < vals.numel():
            left_bound_set = first_k_upper_bound - vals[l - 1].expand_as(first_k_upper_bound)
            right_bound_set = vals[k].expand(l - k) - first_l_upper_bound[k:]
            left_bound_min = left_bound_set.abs().min()
            right_bound_max = right_bound_set.abs().max()
        else:
            # Fallback if indices degenerate (shouldn't happen when k<=l<=n)
            left_bound_min = torch.tensor(0.0, device=device, dtype=dtype)
            right_bound_max = torch.tensor(1.0, device=device, dtype=dtype)

        gap_coeff = _GAP_RNG.uniform(0.0, 0.5)
        bound_diff = (left_bound_min - right_bound_max).abs() - gap_coeff * right_bound_max

        # 90% below interval_lb * 0.5 among the first l residuals
        satisfied = (res[:l] < (interval_lb * 0.5)).to(torch.int32).sum() >= target_idx

        # Final break condition (or max iters)
        if (num_iters == max_iters - 1) or (interval_lb > 0 and satisfied and bound_diff < 0):
            break_flag = True
            # sort once and keep for next iteration to also sort eigs_diff like your code
            order = torch.argsort(vals, dim=0, descending=True)
            # Stash these in locals so we can reuse after the next RR step
            vals_sorted = vals[order]
            vecs_sorted = X[:, order]
            sorted_res = res[order]
            # (eigs_diff sorted will be done at top of next loop after one more RR step)
            # but we mimic your two-phase exit by flipping break_flag and looping once more

        Q = X
        num_iters += 1

    num_iters_done = num_iters  # number of iterations taken when exiting

    return vals_sorted, vecs_sorted, sorted_res, sorted_eigs_diff, num_iters_done