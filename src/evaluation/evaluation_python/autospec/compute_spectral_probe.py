"""
Extremal eigenvalue approximations via plain Lanczos (no reorthogonalization).

Standard problem:   A x = lambda x
Generalized problem: A x = lambda B x  (using B^{-1} only)

Supports dense, torch.sparse_csc, torch.sparse_csr, torch.sparse_coo,
and callable operators.

Translated from MATLAB: lanczos_extremal_ritz.m
"""

from __future__ import annotations
import torch
from dataclasses import dataclass
from typing import Callable, Optional, Union

import os
import argparse
import mat73
import scipy.io as sio
from ssgetpy import fetch

Operator = Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]


@dataclass
class LanczosResult:
    theta_small: torch.Tensor
    res_small: torch.Tensor
    theta_large: torch.Tensor
    res_large: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    beta_next: float
    iters: int
    info: str = "OK"
    mode: str = "standard"
    T: Optional[torch.Tensor] = None
    Q: Optional[torch.Tensor] = None


# ══════════════════════════════════════════════════════════════════════
#  Sparse matvec helpers
# ══════════════════════════════════════════════════════════════════════

def _is_sparse(M: torch.Tensor) -> bool:
    return M.layout in (torch.sparse_csr, torch.sparse_csc,
                        torch.sparse_coo, torch.sparse_bsr, torch.sparse_bsc)


def _sparse_mv(M: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    Sparse matrix @ dense vector.

    torch.mv only supports CSR (and COO in some builds).  For CSC and
    other layouts we fall back to matmul with a column vector and squeeze.
    """
    if M.layout == torch.sparse_csr:
        return torch.mv(M, x)
    # CSC, COO, BSR, BSC  –  use matmul via 2-D view
    return (M @ x.unsqueeze(-1)).squeeze(-1)


def _make_op(M: Operator, n: int, symmetrize: bool = False
             ) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap a tensor (dense or sparse) or callable into x ↦ M·x."""
    if callable(M) and not isinstance(M, torch.Tensor):
        return M
    assert isinstance(M, torch.Tensor), "Operator must be a Tensor or callable."
    assert M.shape == (n, n), f"Expected ({n},{n}), got {M.shape}"
    if _is_sparse(M):
        if symmetrize:
            # sparse (A + Aᵀ)/2 – go via COO for addition
            coo = M.to_sparse_coo().coalesce()
            Mt  = coo.t().coalesce()
            M   = ((coo + Mt).coalesce() * 0.5)
            # keep in COO; conversion back to CSC/CSR is optional
        return lambda x, _M=M: _sparse_mv(_M, x)
    else:
        if symmetrize:
            M = (M + M.T) / 2
        return lambda x, _M=M: _M @ x


def _apply_op_cols(op: Callable[[torch.Tensor], torch.Tensor],
                   Y: torch.Tensor) -> torch.Tensor:
    """Apply a vector operator column-by-column."""
    return torch.stack([op(Y[:, j]) for j in range(Y.shape[1])], dim=1)


# ══════════════════════════════════════════════════════════════════════
#  Core Lanczos
# ══════════════════════════════════════════════════════════════════════

def lanczos_extremal_ritz(
    A: Operator,
    m: int,
    k: int = 20,
    v0: Optional[torch.Tensor] = None,
    *,
    n: Optional[int] = None,
    tol_break: float = 0.0,
    return_T: bool = False,
    return_Q: bool = False,
    force_symmetrize: bool = False,
    generalized: bool = False,
    Binv: Optional[Operator] = None,
    force_symmetrize_Binv: bool = False,
    reorth: bool = False,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> LanczosResult:
    """
    Extremal eigenvalue approximations via plain Lanczos (no reorth).

    A can be:
      - a dense (n, n) tensor
      - a sparse tensor (CSC, CSR, COO, …) — e.g. from load_suitesparse()
      - a callable  x ↦ A·x

    Parameters
    ----------
    A       : operator (see above)
    m       : number of Lanczos iterations (>= 2 recommended)
    k       : eigenvalues to return at each end (default 20)
    v0      : starting vector (default randn on the same device as A)
    n       : dimension (required only when A is callable)
    tol_break : breakdown tolerance for β (default 0)
    return_T  : return the dense tridiagonal T
    return_Q  : return the n × m Lanczos basis  ⚠ memory-heavy for large n
    force_symmetrize : replace A with (A + Aᵀ)/2
    generalized : solve A x = λ B x via Binv
    Binv    : B⁻¹ operator (required when generalized=True)
    force_symmetrize_Binv : replace Binv with (Binv + Binvᵀ)/2
    dtype   : torch dtype (inferred from A when A is a Tensor)
    device  : torch device (inferred from A when A is a Tensor)
    """

    # ── resolve dimension / device / dtype ───────────────────────────
    if isinstance(A, torch.Tensor):
        assert A.shape[0] == A.shape[1], "A must be square."
        n_resolved = A.shape[0]
        device = device or A.device
        dtype = A.dtype
    else:
        assert n is not None, "If A is callable, n must be provided."
        n_resolved = n
        device = device or torch.device("cpu")

    Afun = _make_op(A, n_resolved, symmetrize=force_symmetrize)

    # ── Binv ─────────────────────────────────────────────────────────
    Binvfun: Optional[Callable] = None
    if generalized:
        assert Binv is not None, "generalized mode requires Binv."
        Binvfun = _make_op(Binv, n_resolved, symmetrize=force_symmetrize_Binv)

    # ── starting vector ──────────────────────────────────────────────
    if v0 is None:
        v0 = torch.randn(n_resolved, dtype=dtype, device=device)
    else:
        v0 = v0.to(dtype=dtype, device=device).reshape(-1)
        assert v0.numel() == n_resolved, "v0 has wrong dimension."

    m = min(m, n_resolved)
    k = min(k, m)

    alpha = torch.zeros(m, dtype=dtype, device=device)
    beta  = torch.zeros(max(0, m - 1), dtype=dtype, device=device)

    Q: Optional[torch.Tensor] = None
    if return_Q:
        Q = torch.zeros(n_resolved, m, dtype=dtype, device=device)
    Qr: Optional[torch.Tensor] = None
    if reorth:
        Qr = torch.zeros(n_resolved, m, dtype=dtype, device=device)

    # ── normalise start ──────────────────────────────────────────────
    if generalized:
        assert Binvfun is not None
        z0 = Binvfun(v0)
        b0sq = torch.dot(v0, z0).real.item()
        if b0sq <= 0:
            raise ValueError("v0' * Binv * v0 must be positive.")
        b0 = b0sq ** 0.5
    else:
        b0 = torch.linalg.norm(v0).item()
        if b0 == 0:
            raise ValueError("Starting vector must be nonzero.")

    q = v0 / b0
    q_prev = torch.zeros_like(q)
    beta_prev: float = 0.0

    beta_next = float("nan")
    iters_done = 0
    info = "OK"

    # ── Lanczos loop ─────────────────────────────────────────────────
    for j in range(m):
        if Q is not None:
            Q[:, j] = q
        if Qr is not None:
            Qr[:, j] = q

        if generalized:
            assert Binvfun is not None
            z  = Binvfun(q)
            Az = Afun(z)

            w = Az - beta_prev * q_prev
            alpha[j] = torch.dot(z, Az).real
            w = w - alpha[j] * q
            if Qr is not None:   # full reorthogonalisation in the Binv inner product, twice
                for _ in range(2):
                    w = w - Qr[:, : j + 1] @ (Qr[:, : j + 1].T @ Binvfun(w))

            zw = Binvfun(w)
            b2 = torch.dot(w, zw).real.item()
            if b2 < 0 and abs(b2) <= 100 * torch.finfo(dtype).eps:
                b2 = 0.0
            if b2 < 0:
                raise RuntimeError(
                    "Negative Binv-norm squared. Check that Binv is SPD.")
            b = b2 ** 0.5
        else:
            w = Afun(q) - beta_prev * q_prev
            alpha[j] = torch.dot(q, w).real
            w = w - alpha[j] * q
            if Qr is not None:   # full reorthogonalisation, twice
                for _ in range(2):
                    w = w - Qr[:, : j + 1] @ (Qr[:, : j + 1].T @ w)
            b = torch.linalg.norm(w).item()

        iters_done = j + 1

        if j < m - 1:
            beta[j] = b
        else:
            beta_next = b

        if b <= tol_break:
            info = "Lanczos breakdown/termination (beta ~ 0)."
            beta_next = 0.0
            alpha = alpha[: j + 1]
            beta  = beta[: max(0, j)]
            if Q is not None:
                Q = Q[:, : j + 1]
            break

        if j < m - 1:
            q_prev = q
            q = w / b
            beta_prev = b

    # ── build tridiagonal T (always small & dense) ───────────────────
    mT = alpha.numel()
    if mT == 1:
        T = alpha[0].unsqueeze(0).unsqueeze(0)
    else:
        T = (torch.diag(alpha)
             + torch.diag(beta[: mT - 1], 1)
             + torch.diag(beta[: mT - 1], -1))

    # ── Ritz values / vectors ────────────────────────────────────────
    D, S = torch.linalg.eigh(T)
    idx_asc  = torch.argsort(D)
    idx_desc = torch.argsort(D, descending=True)
    D_asc  = D[idx_asc]
    D_desc = D[idx_desc]

    # ── residual estimates ───────────────────────────────────────────
    if mT >= 1:
        e_mT = torch.zeros(mT, dtype=dtype, device=device)
        e_mT[-1] = 1.0
        tail_asc  = (e_mT @ S[:, idx_asc[:k]]).abs()
        tail_desc = (e_mT @ S[:, idx_desc[:k]]).abs()
        res_small = abs(beta_next) * tail_asc
        res_large = abs(beta_next) * tail_desc
    else:
        res_small = torch.tensor([], dtype=dtype, device=device)
        res_large = torch.tensor([], dtype=dtype, device=device)

    # ── exact residual norms (if Q stored) ───────────────────────────
    if Q is not None:
        Y = Q @ S
        if generalized:
            assert Binvfun is not None
            X  = _apply_op_cols(Binvfun, Y)
            AX = _apply_op_cols(Afun, X)
            RY = AX - Y * D.unsqueeze(0)
        else:
            AY = _apply_op_cols(Afun, Y)
            RY = AY - Y * D.unsqueeze(0)

        res_all   = torch.linalg.norm(RY, dim=0)
        res_small = res_all[idx_asc[:k]]
        res_large = res_all[idx_desc[:k]]

        print("*" * 50)
        print(Q.shape, T.shape, S.shape, Y.shape, RY.shape)

    # ── pack output ──────────────────────────────────────────────────
    return LanczosResult(
        theta_small=D_asc[:k],
        res_small=res_small,
        theta_large=D_desc[:k],
        res_large=res_large,
        alpha=alpha,
        beta=beta,
        beta_next=beta_next,
        iters=iters_done,
        info=info,
        mode="generalized_Binv_only" if generalized else "standard",
        T=T if return_T else None,
        Q=Q if return_Q else None,
    )

def load_suitesparse(location, problem, device):
        matrix = fetch(problem, format='MAT', dry_run=True)
        if len(matrix) == 0:
            raise Exception(f'Unsupported problem {problem}!')

        location = os.path.abspath(os.path.expanduser(location))
        group, name = problem.split('/')
        fetch(problem, format='MAT',
              location=os.path.join(location, group))[0]
        try:
            P = sio.loadmat(os.path.join(location, problem))
            A = P['Problem']['A'][0][0]
        except NotImplementedError:
            P = mat73.loadmat(os.path.join(location, problem + '.mat'))
            A = P['Problem']['A']
        del P
        A = torch.sparse_csc_tensor(
            A.indptr, A.indices, A.data, A.shape,
            dtype=torch.float64).to(device)
        return A

# ══════════════════════════════════════════════════════════════════════
#  Example: load from SuiteSparse and run
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ------------------------------------------------------------------
    #  Your SuiteSparse loader (returns torch.sparse_csc, float64)
    # ------------------------------------------------------------------
    

    # ------------------------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Lanczos extremal Ritz values on a SuiteSparse matrix")
    parser.add_argument("--problem", type=str, default="Oberwolfach/gyro_m",
                        help="SuiteSparse problem id, e.g. Oberwolfach/gyro_m")
    parser.add_argument("--location", type=str, default="/pscratch/sd/z/zhliu02/data/suitesparse",
                        help="Local cache directory for .mat files")
    parser.add_argument("--device", type=str, default="cpu",
                        help="torch device, e.g. cpu or cuda:0")
    parser.add_argument("--m", type=int, default=200,
                        help="Lanczos iterations")
    parser.add_argument("--k", type=int, default=20,
                        help="Eigenvalues per end")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Loading {args.problem} …")
    A = load_suitesparse(args.location, args.problem, device)
    n = A.shape[0]
    nnz = A._nnz()
    print(f"  n = {n:,},  nnz = {nnz:,},  density = {nnz / n**2:.2e}")

    # Symmetrise if needed: (A + Aᵀ) / 2
    # Many SuiteSparse matrices are already symmetric; this is a safety net.
    out = lanczos_extremal_ritz(
        A, m=args.m, k=args.k,
        force_symmetrize=True,
        device=device,
        generalized=True,
        Binv=lambda x: x,  # dummy preconditioner for testing
    )

    print(f"\nSmallest {args.k} Ritz values : {out.theta_small}")
    print(f"Residuals (small)         : {out.res_small}")
    print(f"\nLargest  {args.k} Ritz values : {out.theta_large}")
    print(f"Residuals (large)         : {out.res_large}")
    print(f"\nIterations: {out.iters}   Info: {out.info}")

    model_input = torch.zeros((1, 80), device=device)
    theta_small_indices = torch.argsort(out.theta_small, descending=True)
    model_input[:, :20] = out.theta_large
    model_input[:, 20:40] = out.res_large
    model_input[:, 40:60] = out.theta_small[theta_small_indices]
    model_input[:, 60:80] = out.res_small[theta_small_indices]

    print(model_input)