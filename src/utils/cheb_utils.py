import torch
import numpy as np

def chebyshev_iteration(lambda_vals, deg, approx_vals=None, lambda_min=None, lambda_max=None):
    """
    Computes P(lambda) in a batched manner.
    
    Args:
        lambda_vals (torch.Tensor): Input eigenvalues. Shape (Batch, N) or (N,).
        deg (int): Degree of the polynomial.
                                            
    Returns:
        torch.Tensor: P(lambda_vals) with same shape as lambda_vals.
    """
    # 1. Handle Automatic Bounds (Per Batch)
    if lambda_min is not None and lambda_max is not None:
        lambda_min = lambda_min.unsqueeze(-1) if lambda_min.dim() == 1 else lambda_min
        lambda_max = lambda_max.unsqueeze(-1) if lambda_max.dim() == 1 else lambda_max
    elif approx_vals is not None:
        lambda_min, lambda_max = approx_vals.min(dim=-1, keepdim=True).values, approx_vals.max(dim=-1, keepdim=True).values
    else:
        lambda_min, lambda_max = lambda_vals.min(dim=-1, keepdim=True).values, lambda_vals.max(dim=-1, keepdim=True).values
    
    # 2. Compute Spectral Parameters (Broadcasting enabled)
    # These will have shape (Batch, 1) or (1,) depending on input
    d_center = (lambda_max + lambda_min) / 2.0
    c_width  = (lambda_max - lambda_min) / 2.0
    
    # rho = c / d. Shape matches lambda_min/max
    rho = c_width / d_center 
    mu = 1.0 / d_center 

    # 3. Initialization
    # p_curr starts as the degree-0 solution (simple Richardson scaling)
    # mu broadcasts from (Batch, 1) to (Batch, N)
    p_prev = torch.zeros_like(lambda_vals)
    p_curr = mu.expand_as(lambda_vals).clone() 

    if deg == 0:
        return p_curr

    # 4. Chebyshev Recurrence Loop
    # We maintain omega as a tensor to support varying rho per batch
    omega = torch.zeros_like(rho) 
    
    for k in range(1, deg + 1):
        # Update Omega (Weights)
        # Note: If rho varies per batch, omega varies per batch
        if k == 1:
            omega = 2.0 / (2.0 - rho**2)
        else:
            omega = 1.0 / (1.0 - (rho**2 / 4.0) * omega)
        
        # Recurrence: 
        # term_A calculation broadcasts mu (B,1) against lambda_vals (B,N)
        term_A = (1.0 - lambda_vals * mu) * p_curr + mu
        
        # P_{k} calculation broadcasts omega (B,1) against term_A (B,N)
        p_next = omega * term_A + (1.0 - omega) * p_prev
        
        # Shift buffers
        p_prev = p_curr
        p_curr = p_next

    return p_curr

def chebyshev_inverse_sqrt(
    eigenvalues: torch.Tensor,
    degree: int,
    lambda_min=None,
    lambda_max=None,
    per_spectrum: bool = True,
    clamp_x: bool = True,
    eps: float = 1e-6,
):
    """
    Approximate lambda^(-1/2) on eigenvalues using Chebyshev polynomial.

    Supports two modes:
      - per_spectrum=True: each row i uses its own [min_i, max_i] and its own coefficients c_i
      - per_spectrum=False: one global [min, max] and one shared coefficient vector c

    Args:
        eigenvalues: Tensor (n, m)
        degree: polynomial degree d
        lambda_min/lambda_max:
            * if per_spectrum=True:
                - can be None (computed per-row), or a tensor shape (n,) / (n,1),
                  or a float (broadcasted)
            * if per_spectrum=False:
                - can be None (computed globally), or floats
        per_spectrum: whether to compute bounds/coeffs per spectrum
        clamp_x: clamp mapped x into (-1, 1) for stability
        eps: lower bound for lambda_min and stability
    Returns:
        Tensor (n, m): approximation to lambda^(-1/2)
    """
    if eigenvalues.ndim != 2:
        raise ValueError(f"Expected eigenvalues shape (n,m), got {tuple(eigenvalues.shape)}")
    if degree < 0:
        raise ValueError("degree must be >= 0")

    device = eigenvalues.device
    dtype  = eigenvalues.dtype
    n, m   = eigenvalues.shape

    # -----------------------------
    # Helper: compute Chebyshev coeffs on [a,b] for f(x)=x^-1/2
    # Using NumPy Chebyshev.interpolate on t in [-1,1] mapped to x in [a,b].
    # -----------------------------
    def _coeffs_for_interval(a: float, b: float):
        a = float(max(a, eps))
        b = float(b)
        if not (b > a):
            # Degenerate interval: treat as constant function at a
            # (Returning degree+1 coeffs; only c0 used effectively.)
            c = np.zeros(degree + 1, dtype=np.float64)
            c[0] = a ** (-0.5)
            return c

        slope = (b - a) / 2.0
        intercept = (b + a) / 2.0

        def target_func(t):
            # t in [-1,1] -> x in [a,b]
            x = slope * t + intercept
            return x ** (-0.5)

        # Note: interpolate gives Chebyshev series coefficients for T_k basis
        return np.polynomial.chebyshev.Chebyshev.interpolate(target_func, degree).coef.astype(np.float64)

    # -----------------------------
    # Bounds
    # -----------------------------
    if per_spectrum:
        # Per-row mins/maxs
        if lambda_min is None:
            lam_min = eigenvalues.min(dim=1).values
        else:
            lam_min = torch.as_tensor(lambda_min, device=device, dtype=dtype)
            if lam_min.ndim == 0:
                lam_min = lam_min.expand(n)
            lam_min = lam_min.view(n)

        if lambda_max is None:
            lam_max = eigenvalues.max(dim=1).values
        else:
            lam_max = torch.as_tensor(lambda_max, device=device, dtype=dtype)
            if lam_max.ndim == 0:
                lam_max = lam_max.expand(n)
            lam_max = lam_max.view(n)

        lam_min = torch.clamp(lam_min, min=eps)

        # Build coeffs per spectrum: (n, degree+1)
        # This loop is unavoidable if you truly want different intervals -> different coefficients.
        coeffs_np = np.stack([_coeffs_for_interval(lam_min[i].item(), lam_max[i].item()) for i in range(n)], axis=0)
        coeffs = torch.tensor(coeffs_np, device=device, dtype=torch.float64).to(dtype)

        # Map eigenvalues to x in [-1,1] per row
        lam_min_ = lam_min.view(n, 1)
        lam_max_ = lam_max.view(n, 1)
        denom = (lam_max_ - lam_min_)
        # avoid /0 (degenerate intervals)
        denom_safe = torch.where(denom > 0, denom, torch.ones_like(denom))
        x = (2 * eigenvalues - (lam_max_ + lam_min_)) / denom_safe

        if clamp_x:
            x = x.clamp(-1 + 1e-7, 1 - 1e-7)

        # Clenshaw evaluation for each row (broadcast coeffs[:,k] over m)
        b_kplus1 = torch.zeros((n, m), device=device, dtype=dtype)
        b_kplus2 = torch.zeros((n, m), device=device, dtype=dtype)
        for k in range(degree, 0, -1):
            ck = coeffs[:, k].view(n, 1)
            b_k = 2 * x * b_kplus1 - b_kplus2 + ck
            b_kplus2 = b_kplus1
            b_kplus1 = b_k

        c0 = coeffs[:, 0].view(n, 1)
        result = x * b_kplus1 - b_kplus2 + c0

        # If degenerate interval (lam_max<=lam_min), the mapping is arbitrary; force constant
        degenerate = (lam_max <= lam_min + 0.0).view(n, 1)
        if degenerate.any():
            const_val = lam_min_.pow(-0.5)
            result = torch.where(degenerate, const_val.expand_as(result), result)

        return result

    else:
        # Global bounds (single interval for all)
        if lambda_max is None:
            lam_max = float(eigenvalues.max().item())
        else:
            lam_max = float(lambda_max)

        if lambda_min is None:
            lam_min = float(eigenvalues.min().item())
        else:
            lam_min = float(lambda_min)

        lam_min = max(lam_min, eps)

        coeffs_np = _coeffs_for_interval(lam_min, lam_max)
        coeffs = torch.tensor(coeffs_np, device=device, dtype=torch.float64).to(dtype)

        denom = (lam_max - lam_min)
        if denom <= 0:
            return eigenvalues.new_full((n, m), lam_min ** (-0.5))

        x = (2 * eigenvalues - (lam_max + lam_min)) / denom
        if clamp_x:
            x = x.clamp(-1 + 1e-7, 1 - 1e-7)

        b_kplus1 = torch.zeros_like(x)
        b_kplus2 = torch.zeros_like(x)
        for k in range(degree, 0, -1):
            b_k = 2 * x * b_kplus1 - b_kplus2 + coeffs[k]
            b_kplus2 = b_kplus1
            b_kplus1 = b_k

        result = x * b_kplus1 - b_kplus2 + coeffs[0]
        return result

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

# --- Example Usage ---
if __name__ == "__main__":
    # 1. Create a synthetic spectrum (e.g., ill-conditioned problem)
    # Eigenvalues from 0.1 to 100
    dataset = torch.load("./data/randnla/full_eigs_train_datasets/test/dtype_single/shift_1.0/dim_500_dataset_size_40.pt")
    print(f"Loaded dataset with shape: {dataset.shape}")
    eigs = dataset[0]
    
    # 2. Compute Preconditioner P(L) of degree
    degree = 10
    P_vals = chebyshev_iteration(eigs, degree)
    
    # 3. Verify the objective: The residual |1 - lambda * P(lambda)| should be small
    residual = torch.abs(1.0 - eigs * P_vals)
    
    print(f"Max residual error: {torch.max(residual, dim=-1).values}")
    print(f"Initial residual max: {1 - eigs[:, -1] / eigs[:, 0]}")