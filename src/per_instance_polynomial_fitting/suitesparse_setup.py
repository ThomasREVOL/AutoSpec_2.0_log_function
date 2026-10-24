"""SuiteSparse setup matching evaluation_python without running a solver."""

from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np
from scipy import linalg as sla
from scipy import sparse
import torch

from evaluation.evaluation_python.precond import (
    AMGPreconditioner,
    BlockJacobi,
    IChol,
    ILU,
    Jacobi,
)
from evaluation.evaluation_python.precond.IChol import (
    incomplete_cholesky_zero_fill,
)
from evaluation.evaluation_python.problems import (
    gen_b_all_ones,
    gen_b_randn,
    gen_x_all_ones,
    gen_x_randn,
)
from evaluation.evaluation_python.utils import (
    extract_diagonal,
    load_suitesparse,
)


@dataclass
class MatrixSetup:
    A: torch.Tensor
    b: torch.Tensor
    first_level_preconditioner: object | None
    metadata: dict


def apply_symmetric_diagonal_scaling(A, b):
    """Match run_suitesparse_evaluation.apply_symmetric_diagonal_scaling."""
    diagonal = extract_diagonal(A)
    if torch.any(diagonal <= 0):
        raise ValueError(
            "Symmetric diagonal scaling requires positive diagonal entries."
        )
    inverse_sqrt = torch.rsqrt(diagonal)
    if A.layout == torch.sparse_csc:
        coo = A.to_sparse_coo().coalesce()
        indices = coo.indices()
        values = (
            inverse_sqrt[indices[0]]
            * coo.values()
            * inverse_sqrt[indices[1]]
        )
        scaled = torch.sparse_coo_tensor(
            indices,
            values,
            A.shape,
            dtype=A.dtype,
            device=A.device,
        ).coalesce().to_sparse_csc()
    elif A.layout == torch.strided:
        scaled = inverse_sqrt[:, None] * A * inverse_sqrt[None, :]
    else:
        raise NotImplementedError("Unsupported matrix layout for scaling.")
    return scaled, inverse_sqrt * b


def apply_ichol_preprocessing(A, b):
    """Match evaluation_python's explicit L^-1 A L^-T preprocessing."""
    cpu_matrix = A.to("cpu")
    cpu_rhs = b.detach().to("cpu").numpy()
    if cpu_matrix.layout == torch.sparse_csc:
        n = cpu_matrix.shape[0]
        scipy_matrix = sparse.csc_array(
            (
                cpu_matrix.values().numpy(),
                cpu_matrix.row_indices().numpy(),
                cpu_matrix.ccol_indices().numpy(),
            ),
            shape=(n, n),
        )
        factor = incomplete_cholesky_zero_fill(scipy_matrix).toarray()
        dense_matrix = scipy_matrix.toarray()
    elif cpu_matrix.layout == torch.strided:
        dense_matrix = cpu_matrix.numpy()
        factor = np.linalg.cholesky(dense_matrix)
    else:
        raise NotImplementedError("Unsupported matrix layout for iChol.")

    transformed = sla.solve_triangular(
        factor, dense_matrix, lower=True, check_finite=False
    )
    transformed = sla.solve_triangular(
        factor, transformed.T, lower=True, check_finite=False
    ).T
    transformed_rhs = sla.solve_triangular(
        factor, cpu_rhs, lower=True, check_finite=False
    )
    return (
        torch.from_numpy(transformed).to(A.device).to(A.dtype),
        torch.from_numpy(transformed_rhs).to(b.device).to(b.dtype),
    )


def build_rhs(A, rhs: str):
    n = A.shape[0]
    if rhs == "b_all_ones":
        return gen_b_all_ones(n).to(A.device).to(A.dtype)
    if rhs == "x_all_ones":
        x = gen_x_all_ones(n).to(A.device).to(A.dtype)
        return A @ x
    if rhs == "b_randn":
        b = gen_b_randn(n).to(A.device).to(A.dtype)
        return b / torch.linalg.norm(b)
    if rhs == "x_randn":
        x = gen_x_randn(n).to(A.device).to(A.dtype)
        return A @ x
    raise ValueError(f"Unsupported rhs setting: {rhs}.")


def build_first_level_preconditioner(A, args, factor_directory):
    """Use the same first-level preconditioner choices as evaluation_python."""
    name = args.autospec_B
    if name == "identity":
        return None
    if name in ("diag_inv", "jacobi"):
        return Jacobi(A)
    if name == "ilu":
        factor_file = args.ilu_factors_file
        if factor_file is None and args.save_ilu_factors:
            factor_file = os.path.join(factor_directory, "autospec_B_ilu.pkl")
        return ILU(
            A,
            factor_file,
            bool(args.save_ilu_factors),
            fill_factor=args.fill_factor,
        )
    if name == "ichol":
        try:
            return IChol(A, problem_name=args.problem)
        except ValueError:
            if not args.ichol_fallback_ilu:
                raise
            factor_file = args.ilu_factors_file
            if factor_file is None and args.save_ilu_factors:
                factor_file = os.path.join(
                    factor_directory, "autospec_B_ilu_fallback.pkl"
                )
            return ILU(
                A,
                factor_file,
                bool(args.save_ilu_factors),
                fill_factor=args.fill_factor,
            )
    if name == "bjacobi":
        factor_file = args.bjac_lu_factors_file
        if factor_file is None and args.save_bjac_lu_factors:
            factor_file = os.path.join(
                factor_directory, "autospec_B_bjacobi.pkl"
            )
        return BlockJacobi(
            A,
            factor_file,
            bool(args.save_bjac_lu_factors),
            block_size=args.block_size,
        )
    if name == "amg":
        return AMGPreconditioner(A)
    raise ValueError(f"Unsupported autospec_B setting: {name}.")


def load_matrix_setup(args, device, factor_directory) -> MatrixSetup:
    """Load and preprocess one SuiteSparse matrix exactly once."""
    A = load_suitesparse(args.location, args.problem, device)
    b = build_rhs(A, args.rhs)
    original_layout = str(A.layout)
    original_nnz = int(A._nnz()) if A.layout == torch.sparse_csc else None

    if args.diagonal_scaling == "True":
        A, b = apply_symmetric_diagonal_scaling(A, b)
    if args.ichol_preprocessing == "True":
        A, b = apply_ichol_preprocessing(A, b)

    first_level = build_first_level_preconditioner(
        A, args, factor_directory
    )
    metadata = {
        "problem": args.problem,
        "matrix_size": int(A.shape[0]),
        "matrix_layout": str(A.layout),
        "original_matrix_layout": original_layout,
        "original_nnz": original_nnz,
        "rhs": args.rhs,
        "diagonal_scaling": args.diagonal_scaling,
        "ichol_preprocessing": args.ichol_preprocessing,
        "autospec_B": args.autospec_B,
        "device": str(device),
        "dtype": str(A.dtype).removeprefix("torch."),
    }
    return MatrixSetup(
        A=A,
        b=b,
        first_level_preconditioner=first_level,
        metadata=metadata,
    )
