import torch

from model.logm_model import exact_step, quadratic_step, rescale_blocks, unpack


def pad_to(spectra, target_dim):
    """Pad a batch of spectra, shape (batch, n), to target_dim entries by repeating the middle
    eigenvalue, as train_linsolve_backbone.py does; the largest and smallest stay at the two ends."""
    n = spectra.shape[-1]
    assert n <= target_dim, f"The target dimension {target_dim} must be at least the current dimension {n}."
    mid = spectra[:, n // 2].unsqueeze(1).expand(spectra.shape[0], target_dim - n)
    return torch.cat([spectra[:, : n // 2], mid, spectra[:, n // 2:]], dim=1)


def padding_mask(n_real, target_dim, dtype=torch.float32):
    """1 on the real eigenvalues of spectra padded by pad_to, 0 on the inserted copies.
    n_real: (batch,) the real dimension of each spectrum."""
    n_real = n_real.long().unsqueeze(1)
    idx = torch.arange(target_dim, device=n_real.device).unsqueeze(0)
    start = n_real // 2
    return ((idx < start) | (idx >= start + target_dim - n_real)).to(dtype)


def apply_quadratic_dense(A, coeffs_list, state_norm='rms', normalize=True, return_scale=False):
    """Run the recurrence on a dense symmetric matrix A, shape (n, n), with one matrix's
    coefficients (T tensors of 13 values). Returns X = P(A) and the number of matrix products.
    With state_norm='exact', X = P(A) / exp(l1), as run_exact; a block's rms is its Frobenius norm
    over sqrt(n), which needs no matrix product. return_scale=True (step 2, exact only) also returns
    l1, so that the true P(A) = X exp(l1) is formed from the matrices alone: (X, l1, products)."""
    n = A.shape[0]
    eye = torch.eye(n, device=A.device, dtype=A.dtype)
    products = 0

    def mul(L, R):
        nonlocal products
        products += 1
        Q = L @ R
        return (Q + Q.T) / 2  # L and R commute, so the product is symmetric up to rounding

    p1, p2, p3 = A, eye, eye
    if state_norm == 'exact':
        q, logs = (p1, p2, p3), (torch.zeros((), device=A.device, dtype=A.dtype),) * 3
        tiny = torch.finfo(A.dtype).tiny
        for coeffs in coeffs_list:
            k = {name: c.reshape(()) for name, c in unpack(coeffs.reshape(1, -1)).items()}
            q, logs = exact_step(A, q, logs, k, eye, mul)
            q, logs = rescale_blocks(q, logs, lambda X: torch.sqrt(((X ** 2).sum() / n).clamp_min(tiny)))
        return (q[0], logs[0], products) if return_scale else (q[0], products)

    for coeffs in coeffs_list:
        k = {name: c.reshape(()) for name, c in unpack(coeffs.reshape(1, -1)).items()}
        p1, p2, p3 = quadratic_step(A, p1, p2, p3, k, eye, mul)
        if normalize and state_norm != 'none':
            sq = (p1 ** 2).sum() + (p2 ** 2).sum() + (p3 ** 2).sum()
            s = torch.sqrt(sq) if state_norm == 'l2' else torch.sqrt(sq / (3 * n)).clamp_min(1e-30)
            p1, p2, p3 = p1 / s, p2 / s, p3 / s
    return p1, products
