"""Numerical core for per-instance polynomial-fitting baselines.

The fitting target for a degree-d polynomial preconditioner is

    lambda * P_d(lambda) ~= 1.

Two parameterizations are supported:

* ``direct``: d+1 coefficients in a shifted Chebyshev basis.
* ``recurrence``: the effective AutoSpec recurrence coefficients
  [gamma, eta, alpha, beta, (rho)].

All routines operate on small arrays of approximate eigenvalues. They never
need the matrix or its full eigenspectrum.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
from numpy.polynomial import Chebyshev, Polynomial
from numpy.polynomial.chebyshev import chebvander, chebval
from numpy.polynomial.polynomial import polyvander, polyval
from scipy import linalg, optimize


_FLOAT_EPS = np.finfo(np.float64).eps
DIRECT_BASES = ("shifted_chebyshev", "canonical")


@dataclass
class SpectralSupport:
    """Spectral nodes constructed from one approximate Lanczos probe."""

    theta_large: np.ndarray
    residual_large: np.ndarray
    theta_small: np.ndarray
    residual_small: np.ndarray
    support_original: np.ndarray
    support_normalized: np.ndarray
    dense_grid_normalized: np.ndarray
    scaling_factor: float
    basis_lower: float
    basis_upper: float
    interpolation_points: int
    interpolation_strategy: str
    residual_mode: str
    values_per_end: int


@dataclass
class FitResult:
    """Result of one coefficient-fitting problem."""

    parameterization: str
    objective: str
    degree: int
    coefficients: np.ndarray
    coefficient_format: str
    success: bool
    message: str
    fit_seconds: float
    support_metrics: dict[str, float | bool | None]
    dense_metrics: dict[str, float | bool | None]
    trace: list[dict[str, Any]] = field(default_factory=list)
    optimizer_details: dict[str, Any] = field(default_factory=dict)
    chebyshev_coefficients: np.ndarray | None = None
    power_coefficients: np.ndarray | None = None
    basis_lower: float | None = None
    basis_upper: float | None = None
    direct_basis: str | None = None
    recurrence_has_rho: bool | None = None


def _as_finite_vector(name: str, values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values.")
    return array


def _sort_with_residuals(values, residuals, *, descending: bool):
    values = _as_finite_vector("Ritz values", values)
    residuals = _as_finite_vector("Ritz residuals", residuals)
    if values.size != residuals.size:
        raise ValueError(
            "Ritz values and residuals must contain the same number of entries."
        )
    if np.any(residuals < 0):
        raise ValueError("Ritz residual estimates must be non-negative.")
    order = np.argsort(values)
    if descending:
        order = order[::-1]
    return values[order], residuals[order]


def _interior_nodes(
    lower: float,
    upper: float,
    count: int,
    strategy: str,
) -> np.ndarray:
    """Return nodes strictly inside [lower, upper], in descending order."""
    if count < 0:
        raise ValueError("interpolation_points must be non-negative.")
    if count == 0:
        return np.empty(0, dtype=np.float64)
    if not (0 < lower < upper):
        raise ValueError(
            "Interpolation requires 0 < lower < upper, got "
            f"lower={lower:.8e}, upper={upper:.8e}."
        )

    if strategy == "linear":
        return np.linspace(upper, lower, count + 2, dtype=np.float64)[1:-1]
    if strategy == "log":
        return np.geomspace(upper, lower, count + 2, dtype=np.float64)[1:-1]
    if strategy == "chebyshev_lobatto":
        indices = np.arange(1, count + 1, dtype=np.float64)
        mapped = np.cos(np.pi * indices / (count + 1))
        center = 0.5 * (upper + lower)
        radius = 0.5 * (upper - lower)
        return center + radius * mapped
    raise ValueError(f"Unknown interpolation strategy: {strategy}.")


def _dense_validation_grid(lower: float, upper: float, count: int) -> np.ndarray:
    if count < 2:
        raise ValueError("dense_grid_points must be at least two.")
    linear = np.linspace(lower, upper, count, dtype=np.float64)
    indices = np.arange(count, dtype=np.float64)
    lobatto = 0.5 * (upper + lower) + 0.5 * (upper - lower) * np.cos(
        np.pi * indices / (count - 1)
    )
    return np.unique(np.concatenate([linear, lobatto]))


def build_spectral_support(
    theta_large,
    residual_large,
    theta_small,
    residual_small,
    *,
    values_per_end: int = 20,
    interpolation_points: int = 64,
    interpolation_strategy: str = "linear",
    residual_mode: str = "ignore",
    scaling_multiplier: float = 1.5,
    dense_grid_points: int = 4096,
    positive_floor_ratio: float = 1e-12,
) -> SpectralSupport:
    """Build fitting nodes using only extremal Ritz pairs.

    ``residual_mode="ignore"`` reproduces the point-estimate construction used
    by the existing per-instance experiment. ``"envelope"`` additionally adds
    theta +/- residual nodes and expands the interpolation gap conservatively.
    """
    if values_per_end < 1:
        raise ValueError("values_per_end must be at least one.")
    if scaling_multiplier <= 0:
        raise ValueError("scaling_multiplier must be positive.")
    if not 0 < positive_floor_ratio < 1:
        raise ValueError("positive_floor_ratio must lie in (0, 1).")
    if residual_mode not in ("ignore", "envelope"):
        raise ValueError("residual_mode must be 'ignore' or 'envelope'.")

    large, large_res = _sort_with_residuals(
        theta_large, residual_large, descending=True
    )
    small, small_res = _sort_with_residuals(
        theta_small, residual_small, descending=False
    )
    use_k = min(values_per_end, large.size, small.size)
    if use_k < 1:
        raise ValueError("The spectral probe contains no extremal Ritz values.")
    large, large_res = large[:use_k], large_res[:use_k]
    small, small_res = small[:use_k], small_res[:use_k]

    if np.any(large <= 0) or np.any(small <= 0):
        raise ValueError("Polynomial fitting requires positive Ritz values.")

    scaling_factor = scaling_multiplier * float(large[0])
    if not np.isfinite(scaling_factor) or scaling_factor <= 0:
        raise ValueError("The spectral scaling factor must be positive and finite.")

    # Store the small block in ascending order, as returned by Lanczos. For the
    # concatenated fitting support it is reversed so all retained Ritz nodes are
    # ordered from largest to smallest.
    small_desc = small[::-1]
    small_res_desc = small_res[::-1]

    if residual_mode == "ignore":
        gap_upper = float(large[-1])
        gap_lower = float(small_desc[0])
        extremal_nodes = np.concatenate([large, small_desc])
    else:
        positive_floor = positive_floor_ratio * float(large[0])
        large_lower = np.maximum(large - large_res, positive_floor)
        large_upper = large + large_res
        small_lower = np.maximum(small_desc - small_res_desc, positive_floor)
        small_upper = small_desc + small_res_desc
        gap_upper = float(large_lower[-1])
        gap_lower = float(small_upper[0])
        extremal_nodes = np.concatenate(
            [
                large,
                large_lower,
                large_upper,
                small_desc,
                small_lower,
                small_upper,
            ]
        )

    if gap_upper <= gap_lower:
        # The uncertainty envelopes overlap. The Ritz/envelope nodes already
        # cover this region, so no artificial gap nodes are needed.
        interior = np.empty(0, dtype=np.float64)
    else:
        interior = _interior_nodes(
            gap_lower,
            gap_upper,
            interpolation_points,
            interpolation_strategy,
        )

    support_original = np.unique(np.concatenate([extremal_nodes, interior]))
    support_original = np.sort(support_original)[::-1]
    if support_original.size < 2:
        raise ValueError("At least two distinct fitting nodes are required.")
    if np.any(support_original <= 0):
        raise ValueError("All constructed fitting nodes must be positive.")

    support_normalized = support_original / scaling_factor
    basis_lower = float(np.min(support_normalized))
    basis_upper = float(np.max(support_normalized))
    if basis_upper <= basis_lower:
        raise ValueError("The normalized fitting interval is degenerate.")
    dense_grid = _dense_validation_grid(
        basis_lower, basis_upper, dense_grid_points
    )

    return SpectralSupport(
        theta_large=large,
        residual_large=large_res,
        theta_small=small,
        residual_small=small_res,
        support_original=support_original,
        support_normalized=support_normalized,
        dense_grid_normalized=dense_grid,
        scaling_factor=scaling_factor,
        basis_lower=basis_lower,
        basis_upper=basis_upper,
        interpolation_points=interpolation_points,
        interpolation_strategy=interpolation_strategy,
        residual_mode=residual_mode,
        values_per_end=use_k,
    )


def _map_to_chebyshev(nodes: np.ndarray, lower: float, upper: float):
    if upper <= lower:
        raise ValueError("Chebyshev basis requires upper > lower.")
    return (2.0 * nodes - (upper + lower)) / (upper - lower)


def _validate_direct_basis(basis: str) -> str:
    if basis not in DIRECT_BASES:
        raise ValueError(
            f"Unknown direct basis {basis!r}; expected one of {DIRECT_BASES}."
        )
    return basis


def _direct_basis_matrix(
    nodes: np.ndarray,
    degree: int,
    lower: float,
    upper: float,
    basis: str,
) -> np.ndarray:
    basis = _validate_direct_basis(basis)
    if basis == "canonical":
        # [1, lambda, ..., lambda**degree] in the normalized eigenvalue.
        return polyvander(nodes, degree)
    mapped = _map_to_chebyshev(nodes, lower, upper)
    return chebvander(mapped, degree)


def _direct_design(
    nodes: np.ndarray,
    degree: int,
    lower: float,
    upper: float,
    basis: str = "shifted_chebyshev",
):
    if degree < 1:
        raise ValueError("degree must be at least one.")
    nodes = _as_finite_vector("nodes", nodes)
    basis_matrix = _direct_basis_matrix(
        nodes, degree, lower, upper, basis
    )
    return nodes[:, None] * basis_matrix, basis_matrix


def _design_diagnostics(
    design: np.ndarray,
    *,
    singular_values: np.ndarray | None = None,
    rank: int | None = None,
) -> dict[str, Any]:
    """Return SVD diagnostics for the actual fitting operator."""
    design = np.asarray(design, dtype=np.float64)
    if singular_values is None:
        singular_values = linalg.svdvals(
            design, check_finite=False
        )
    singular_values = np.asarray(
        singular_values, dtype=np.float64
    ).reshape(-1)
    if rank is None:
        rank = int(np.linalg.matrix_rank(design))

    if singular_values.size == 0 or singular_values[-1] == 0:
        condition = float("inf")
    else:
        condition = float(
            singular_values[0] / singular_values[-1]
        )
    log10_condition = (
        float(np.log10(condition))
        if np.isfinite(condition) and condition > 0
        else float("inf")
    )
    return {
        "rank": int(rank),
        "design_rank": int(rank),
        "num_unknowns": int(design.shape[1]),
        "num_support_nodes": int(design.shape[0]),
        "singular_values": singular_values.tolist(),
        "design_sigma_max": (
            float(singular_values[0])
            if singular_values.size
            else None
        ),
        "design_sigma_min": (
            float(singular_values[-1])
            if singular_values.size
            else None
        ),
        "design_condition": condition,
        "design_log10_condition": log10_condition,
        "design_condition_finite": bool(np.isfinite(condition)),
    }


def evaluate_direct_polynomial(
    nodes,
    coefficients,
    *,
    basis_lower: float | None = None,
    basis_upper: float | None = None,
    basis: str = "shifted_chebyshev",
) -> np.ndarray:
    """Evaluate direct coefficients at scalar normalized eigenvalues."""
    nodes = _as_finite_vector("nodes", nodes)
    coefficients = _as_finite_vector("coefficients", coefficients)
    basis = _validate_direct_basis(basis)
    if basis == "canonical":
        with np.errstate(over="ignore", invalid="ignore"):
            return polyval(nodes, coefficients)
    if basis_lower is None or basis_upper is None:
        raise ValueError(
            "Shifted-Chebyshev evaluation requires basis bounds."
        )
    mapped = _map_to_chebyshev(nodes, basis_lower, basis_upper)
    return chebval(mapped, coefficients)


def chebyshev_to_power_coefficients(
    coefficients,
    *,
    basis_lower: float,
    basis_upper: float,
) -> np.ndarray:
    """Convert shifted-Chebyshev coefficients to powers of normalized lambda."""
    polynomial = Chebyshev(
        _as_finite_vector("coefficients", coefficients),
        domain=[basis_lower, basis_upper],
    ).convert(kind=Polynomial)
    return np.asarray(polynomial.coef, dtype=np.float64)


def direct_power_to_recurrence(power_coefficients, *, has_rho: bool):
    """Represent a degree-d power polynomial with d-1 AutoSpec-style rows.

    The initial recurrence state is C_0(lambda)=lambda. The first row packs the
    three highest-degree Horner terms, and every later row performs one Horner
    step. This exactly represents any degree >= 2 polynomial in exact
    arithmetic without using eta or rho.
    """
    power = _as_finite_vector("power_coefficients", power_coefficients)
    degree = power.size - 1
    if degree < 2:
        raise ValueError("Recurrence conversion requires polynomial degree >= 2.")
    width = 5 if has_rho else 4
    rows = np.zeros((degree - 1, width), dtype=np.float64)

    # gamma + alpha*lambda + beta*lambda*C_0, with C_0=lambda.
    rows[0, 0] = power[degree - 2]
    rows[0, 2] = power[degree - 1]
    rows[0, 3] = power[degree]

    row = 1
    for power_index in range(degree - 3, -1, -1):
        rows[row, 0] = power[power_index]
        rows[row, 3] = 1.0
        row += 1
    return rows


def evaluate_recurrence(nodes, coefficients) -> np.ndarray:
    """Evaluate effective AutoSpec recurrence coefficients on scalar nodes."""
    nodes = _as_finite_vector("nodes", nodes)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if coefficients.ndim != 2 or coefficients.shape[1] not in (4, 5):
        raise ValueError(
            "recurrence coefficients must have shape (steps, 4 or 5)."
        )
    if not np.isfinite(coefficients).all():
        raise ValueError("recurrence coefficients contain non-finite values.")

    current = nodes.copy()
    previous = np.ones_like(nodes)
    accumulator = np.ones_like(nodes)
    with np.errstate(over="ignore", invalid="ignore"):
        for row in coefficients:
            gamma, eta, alpha, beta = row[:4]
            new_current = (
                gamma * accumulator
                + eta * previous
                + alpha * current
                + beta * nodes * current
            )
            new_previous = current
            if row.size == 5:
                new_accumulator = accumulator + row[4] * current
            else:
                new_accumulator = accumulator
            current, previous, accumulator = (
                new_current,
                new_previous,
                new_accumulator,
            )
    return current


def objective_metrics(nodes, polynomial_values):
    nodes = _as_finite_vector("nodes", nodes)
    polynomial_values = np.asarray(
        polynomial_values, dtype=np.float64
    ).reshape(-1)
    if polynomial_values.size == 0:
        raise ValueError("polynomial_values must not be empty.")
    if nodes.size != polynomial_values.size:
        raise ValueError("nodes and polynomial_values must have equal lengths.")
    q_values = nodes * polynomial_values
    residual = q_values - 1.0
    finite = bool(
        np.isfinite(polynomial_values).all()
        and np.isfinite(q_values).all()
        and np.isfinite(residual).all()
    )
    if not finite:
        return {
            "finite": False,
            "least_squares_sse": float("inf"),
            "least_squares_mse": float("inf"),
            "least_squares_rmse": float("inf"),
            "minimax_max_abs": float("inf"),
            "min_polynomial": None,
            "max_polynomial": None,
            "min_lambda_p": None,
            "max_lambda_p": None,
            "polynomial_positive": False,
            "lambda_p_positive": False,
            "lambda_p_condition": None,
            "polynomial_abs_condition": None,
        }

    abs_poly = np.abs(polynomial_values)
    abs_q = np.abs(q_values)
    min_abs_poly = float(np.min(abs_poly))
    min_abs_q = float(np.min(abs_q))
    return {
        "finite": True,
        "least_squares_sse": float(np.dot(residual, residual)),
        "least_squares_mse": float(np.mean(residual**2)),
        "least_squares_rmse": float(np.sqrt(np.mean(residual**2))),
        "minimax_max_abs": float(np.max(np.abs(residual))),
        "min_polynomial": float(np.min(polynomial_values)),
        "max_polynomial": float(np.max(polynomial_values)),
        "min_lambda_p": float(np.min(q_values)),
        "max_lambda_p": float(np.max(q_values)),
        "polynomial_positive": bool(np.min(polynomial_values) > 0),
        "lambda_p_positive": bool(np.min(q_values) > 0),
        "lambda_p_condition": (
            float(np.max(abs_q) / min_abs_q) if min_abs_q > 0 else None
        ),
        "polynomial_abs_condition": (
            float(np.max(abs_poly) / min_abs_poly)
            if min_abs_poly > 0
            else None
        ),
    }


def _direct_result(
    *,
    objective: str,
    degree: int,
    coefficients: np.ndarray,
    support: SpectralSupport,
    success: bool,
    message: str,
    fit_seconds: float,
    trace: list[dict[str, Any]],
    optimizer_details: dict[str, Any],
    basis: str,
) -> FitResult:
    basis = _validate_direct_basis(basis)
    support_values = evaluate_direct_polynomial(
        support.support_normalized,
        coefficients,
        basis_lower=support.basis_lower,
        basis_upper=support.basis_upper,
        basis=basis,
    )
    dense_values = evaluate_direct_polynomial(
        support.dense_grid_normalized,
        coefficients,
        basis_lower=support.basis_lower,
        basis_upper=support.basis_upper,
        basis=basis,
    )
    if basis == "shifted_chebyshev":
        chebyshev_coefficients = np.asarray(
            coefficients, dtype=np.float64
        )
        power_coefficients = chebyshev_to_power_coefficients(
            coefficients,
            basis_lower=support.basis_lower,
            basis_upper=support.basis_upper,
        )
        coefficient_format = "shifted_chebyshev"
    else:
        chebyshev_coefficients = None
        power_coefficients = np.asarray(coefficients, dtype=np.float64)
        coefficient_format = "canonical_power_normalized"
    return FitResult(
        parameterization="direct",
        objective=objective,
        degree=degree,
        coefficients=np.asarray(coefficients, dtype=np.float64),
        coefficient_format=coefficient_format,
        success=success,
        message=message,
        fit_seconds=fit_seconds,
        support_metrics=objective_metrics(
            support.support_normalized, support_values
        ),
        dense_metrics=objective_metrics(
            support.dense_grid_normalized, dense_values
        ),
        trace=trace,
        optimizer_details=optimizer_details,
        chebyshev_coefficients=chebyshev_coefficients,
        power_coefficients=power_coefficients,
        basis_lower=support.basis_lower,
        basis_upper=support.basis_upper,
        direct_basis=basis,
    )


def fit_direct_least_squares(
    support: SpectralSupport,
    degree: int,
    *,
    rcond: float | None = None,
    basis: str = "shifted_chebyshev",
) -> FitResult:
    """Globally solve the finite-node direct least-squares problem."""
    basis = _validate_direct_basis(basis)
    design, _ = _direct_design(
        support.support_normalized,
        degree,
        support.basis_lower,
        support.basis_upper,
        basis=basis,
    )
    started = time.perf_counter()
    coefficients, residuals, rank, singular_values = linalg.lstsq(
        design,
        np.ones(design.shape[0], dtype=np.float64),
        cond=rcond,
        lapack_driver="gelsd",
    )
    fit_seconds = time.perf_counter() - started
    values = evaluate_direct_polynomial(
        support.support_normalized,
        coefficients,
        basis_lower=support.basis_lower,
        basis_upper=support.basis_upper,
        basis=basis,
    )
    metrics = objective_metrics(support.support_normalized, values)
    trace = [{"stage": "closed_form", **metrics}]
    details = {
        **_design_diagnostics(
            design, singular_values=singular_values, rank=int(rank)
        ),
        "reported_residuals": np.asarray(residuals).reshape(-1).tolist(),
        "rcond": rcond,
        "direct_basis": basis,
    }
    return _direct_result(
        objective="least_squares",
        degree=degree,
        coefficients=coefficients,
        support=support,
        success=bool(rank == degree + 1 and np.isfinite(coefficients).all()),
        message=(
            "Direct least-squares solve completed."
            if rank == degree + 1
            else f"Design matrix is rank deficient ({rank}/{degree + 1})."
        ),
        fit_seconds=fit_seconds,
        trace=trace,
        optimizer_details=details,
        basis=basis,
    )


def _solve_direct_minimax_lp(
    nodes: np.ndarray,
    degree: int,
    lower: float,
    upper: float,
    positivity_margin: float | None,
    basis_name: str,
):
    design, basis_matrix = _direct_design(
        nodes, degree, lower, upper, basis=basis_name
    )
    num_coefficients = degree + 1
    objective = np.zeros(num_coefficients + 1, dtype=np.float64)
    objective[-1] = 1.0

    # |V c - 1| <= t.
    a_ub = [
        np.column_stack([design, -np.ones(design.shape[0])]),
        np.column_stack([-design, -np.ones(design.shape[0])]),
    ]
    b_ub = [
        np.ones(design.shape[0], dtype=np.float64),
        -np.ones(design.shape[0], dtype=np.float64),
    ]
    if positivity_margin is not None:
        # P(lambda) >= margin on the LP nodes.
        a_ub.append(
            np.column_stack(
                [
                    -basis_matrix,
                    np.zeros(basis_matrix.shape[0], dtype=np.float64),
                ]
            )
        )
        b_ub.append(
            -np.full(
                basis_matrix.shape[0], positivity_margin, dtype=np.float64
            )
        )

    bounds = [(None, None)] * num_coefficients + [(0.0, None)]
    return optimize.linprog(
        objective,
        A_ub=np.vstack(a_ub),
        b_ub=np.concatenate(b_ub),
        bounds=bounds,
        method="highs",
    )


def fit_direct_minimax(
    support: SpectralSupport,
    degree: int,
    *,
    positivity_margin: float | None = 0.0,
    exchange_iterations: int = 0,
    exchange_tolerance: float = 1e-8,
    basis: str = "shifted_chebyshev",
) -> FitResult:
    """Solve discrete minimax fitting as a linear program.

    Optional exchange iterations add the worst dense-grid node and resolve the
    LP, providing a controlled approximation to continuous-interval minimax.
    """
    if exchange_iterations < 0:
        raise ValueError("exchange_iterations must be non-negative.")
    if exchange_tolerance < 0:
        raise ValueError("exchange_tolerance must be non-negative.")
    if positivity_margin is not None and positivity_margin < 0:
        raise ValueError("positivity_margin must be non-negative or None.")
    basis = _validate_direct_basis(basis)

    fit_nodes = np.asarray(support.support_normalized, dtype=np.float64)
    trace: list[dict[str, Any]] = []
    started = time.perf_counter()
    lp_result = None
    coefficients = None

    for exchange_index in range(exchange_iterations + 1):
        lp_result = _solve_direct_minimax_lp(
            fit_nodes,
            degree,
            support.basis_lower,
            support.basis_upper,
            positivity_margin,
            basis,
        )
        if not lp_result.success:
            break
        coefficients = np.asarray(lp_result.x[:-1], dtype=np.float64)
        dense_values = evaluate_direct_polynomial(
            support.dense_grid_normalized,
            coefficients,
            basis_lower=support.basis_lower,
            basis_upper=support.basis_upper,
            basis=basis,
        )
        dense_residual = (
            support.dense_grid_normalized * dense_values - 1.0
        )
        worst_index = int(np.argmax(np.abs(dense_residual)))
        worst_node = float(support.dense_grid_normalized[worst_index])
        dense_max = float(np.abs(dense_residual[worst_index]))
        lp_bound = float(lp_result.x[-1])
        trace.append(
            {
                "stage": "exchange",
                "exchange_iteration": exchange_index,
                "num_lp_nodes": int(fit_nodes.size),
                "lp_minimax_bound": lp_bound,
                "dense_minimax_max_abs": dense_max,
                "worst_dense_node": worst_node,
            }
        )
        threshold = lp_bound * (1.0 + exchange_tolerance) + exchange_tolerance
        if exchange_index == exchange_iterations or dense_max <= threshold:
            break
        if np.min(np.abs(fit_nodes - worst_node)) <= 10 * _FLOAT_EPS:
            break
        fit_nodes = np.unique(np.concatenate([fit_nodes, [worst_node]]))

    fit_seconds = time.perf_counter() - started
    if lp_result is None or not lp_result.success or coefficients is None:
        message = (
            "Direct minimax LP did not run."
            if lp_result is None
            else str(lp_result.message)
        )
        raise RuntimeError(f"Direct minimax fit failed: {message}")

    final_design, _ = _direct_design(
        fit_nodes,
        degree,
        support.basis_lower,
        support.basis_upper,
        basis=basis,
    )
    return _direct_result(
        objective="minimax",
        degree=degree,
        coefficients=coefficients,
        support=support,
        success=bool(lp_result.success),
        message=str(lp_result.message),
        fit_seconds=fit_seconds,
        trace=trace,
        optimizer_details={
            **_design_diagnostics(final_design),
            "status": int(lp_result.status),
            "nit": int(lp_result.nit),
            "lp_minimax_bound": float(lp_result.x[-1]),
            "num_final_lp_nodes": int(fit_nodes.size),
            "positivity_margin": positivity_margin,
            "exchange_iterations_requested": int(exchange_iterations),
            "exchange_iterations_completed": int(len(trace) - 1),
            "exchange_tolerance": float(exchange_tolerance),
            "direct_basis": basis,
        },
        basis=basis,
    )


def _recurrence_result(
    *,
    objective: str,
    degree: int,
    coefficients: np.ndarray,
    support: SpectralSupport,
    success: bool,
    message: str,
    fit_seconds: float,
    trace: list[dict[str, Any]],
    optimizer_details: dict[str, Any],
) -> FitResult:
    support_values = evaluate_recurrence(
        support.support_normalized, coefficients
    )
    dense_values = evaluate_recurrence(
        support.dense_grid_normalized, coefficients
    )
    return FitResult(
        parameterization="recurrence",
        objective=objective,
        degree=degree,
        coefficients=np.asarray(coefficients, dtype=np.float64),
        coefficient_format="autospec_effective_recurrence",
        success=success,
        message=message,
        fit_seconds=fit_seconds,
        support_metrics=objective_metrics(
            support.support_normalized, support_values
        ),
        dense_metrics=objective_metrics(
            support.dense_grid_normalized, dense_values
        ),
        trace=trace,
        optimizer_details=optimizer_details,
        recurrence_has_rho=bool(coefficients.shape[1] == 5),
    )


class _BestTrace:
    def __init__(self, objective_name: str, max_entries: int = 2000):
        self.objective_name = objective_name
        self.max_entries = max_entries
        self.best = float("inf")
        self.evaluations = 0
        self.entries: list[dict[str, Any]] = []

    def observe(self, value: float, **extra):
        self.evaluations += 1
        if not np.isfinite(value):
            return
        improved = value < self.best * (1.0 - 1e-12) or not np.isfinite(self.best)
        if improved:
            self.best = float(value)
            entry = {
                "stage": "best_so_far",
                "evaluation": self.evaluations,
                self.objective_name: float(value),
                **extra,
            }
            if len(self.entries) < self.max_entries:
                self.entries.append(entry)


def _initial_recurrence_from_direct(
    direct_result: FitResult,
    *,
    has_rho: bool,
) -> np.ndarray:
    if direct_result.power_coefficients is None:
        raise ValueError("Direct initialization lacks power coefficients.")
    recurrence = direct_power_to_recurrence(
        direct_result.power_coefficients, has_rho=has_rho
    )
    if recurrence.shape[0] != direct_result.degree - 1:
        raise AssertionError("Unexpected recurrence row count.")
    return recurrence


def _safe_recurrence_residual(nodes, flat_parameters, shape):
    coefficients = np.asarray(flat_parameters, dtype=np.float64).reshape(shape)
    values = evaluate_recurrence(nodes, coefficients)
    residual = nodes * values - 1.0
    if not np.isfinite(residual).all():
        return np.full(nodes.shape, 1e100, dtype=np.float64)
    return residual


def fit_recurrence_least_squares(
    support: SpectralSupport,
    degree: int,
    *,
    has_rho: bool = True,
    max_nfev: int = 5000,
    ftol: float = 1e-12,
    xtol: float = 1e-12,
    gtol: float = 1e-12,
    initial_direct_result: FitResult | None = None,
) -> FitResult:
    """Fit effective recurrence coefficients with nonlinear least squares."""
    if degree < 2:
        raise ValueError("recurrence fitting requires degree >= 2.")
    if max_nfev < 1:
        raise ValueError("max_nfev must be positive.")
    if initial_direct_result is None:
        initial_direct_result = fit_direct_least_squares(support, degree)
    initial = _initial_recurrence_from_direct(
        initial_direct_result, has_rho=has_rho
    )
    shape = initial.shape
    trace = _BestTrace("least_squares_sse")

    def residual_function(parameters):
        residual = _safe_recurrence_residual(
            support.support_normalized, parameters, shape
        )
        trace.observe(float(np.dot(residual, residual)))
        return residual

    initial_residual = residual_function(initial.reshape(-1))
    initial_sse = float(np.dot(initial_residual, initial_residual))
    started = time.perf_counter()
    optimized = optimize.least_squares(
        residual_function,
        initial.reshape(-1),
        method="trf",
        x_scale="jac",
        max_nfev=max_nfev,
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
    )
    fit_seconds = time.perf_counter() - started
    final_coefficients = optimized.x.reshape(shape)
    final_residual = _safe_recurrence_residual(
        support.support_normalized, optimized.x, shape
    )
    final_sse = float(np.dot(final_residual, final_residual))
    if final_sse > initial_sse or not np.isfinite(final_sse):
        selected = initial
        selected_stage = "direct_conversion_initialization"
        selected_sse = initial_sse
    else:
        selected = final_coefficients
        selected_stage = "nonlinear_least_squares"
        selected_sse = final_sse

    return _recurrence_result(
        objective="least_squares",
        degree=degree,
        coefficients=selected,
        support=support,
        success=bool(np.isfinite(selected_sse)),
        message=str(optimized.message),
        fit_seconds=fit_seconds,
        trace=trace.entries,
        optimizer_details={
            "optimizer_success": bool(optimized.success),
            "optimizer_status": int(optimized.status),
            "nfev": int(optimized.nfev),
            "njev": int(optimized.njev) if optimized.njev is not None else None,
            "optimality": float(optimized.optimality),
            "cost": float(optimized.cost),
            "initial_sse": initial_sse,
            "optimizer_final_sse": final_sse,
            "selected_sse": selected_sse,
            "selected_stage": selected_stage,
            "num_parameters": int(initial.size),
            "recurrence_has_rho": bool(has_rho),
            "ftol": ftol,
            "xtol": xtol,
            "gtol": gtol,
            "max_nfev": int(max_nfev),
            "objective_evaluations_observed": int(trace.evaluations),
        },
    )


def fit_recurrence_minimax(
    support: SpectralSupport,
    degree: int,
    *,
    has_rho: bool = True,
    maxiter: int = 2000,
    ftol: float = 1e-12,
    initial_direct_result: FitResult | None = None,
) -> FitResult:
    """Fit recurrence coefficients with an SLSQP minimax epigraph problem."""
    if degree < 2:
        raise ValueError("recurrence fitting requires degree >= 2.")
    if maxiter < 1:
        raise ValueError("maxiter must be positive.")
    if initial_direct_result is None:
        initial_direct_result = fit_direct_minimax(support, degree)
    initial_coefficients = _initial_recurrence_from_direct(
        initial_direct_result, has_rho=has_rho
    )
    shape = initial_coefficients.shape
    initial_residual = _safe_recurrence_residual(
        support.support_normalized, initial_coefficients.reshape(-1), shape
    )
    initial_max = float(np.max(np.abs(initial_residual)))
    initial = np.concatenate(
        [initial_coefficients.reshape(-1), [initial_max * (1.0 + 1e-10) + 1e-14]]
    )
    trace: list[dict[str, Any]] = [
        {
            "stage": "direct_conversion_initialization",
            "iteration": 0,
            "minimax_max_abs": initial_max,
            "epigraph_t": float(initial[-1]),
        }
    ]

    def objective(parameters):
        return float(parameters[-1])

    def constraint_values(parameters):
        residual = _safe_recurrence_residual(
            support.support_normalized, parameters[:-1], shape
        )
        bound = parameters[-1]
        return np.concatenate([bound - residual, bound + residual])

    iteration = 0

    def callback(parameters):
        nonlocal iteration
        iteration += 1
        residual = _safe_recurrence_residual(
            support.support_normalized, parameters[:-1], shape
        )
        trace.append(
            {
                "stage": "slsqp",
                "iteration": iteration,
                "minimax_max_abs": float(np.max(np.abs(residual))),
                "epigraph_t": float(parameters[-1]),
                "minimum_constraint": float(np.min(constraint_values(parameters))),
            }
        )

    bounds = [(None, None)] * initial_coefficients.size + [(0.0, None)]
    started = time.perf_counter()
    optimized = optimize.minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "ineq", "fun": constraint_values}],
        callback=callback,
        options={"maxiter": maxiter, "ftol": ftol, "disp": False},
    )
    fit_seconds = time.perf_counter() - started
    optimized_coefficients = optimized.x[:-1].reshape(shape)
    optimized_residual = _safe_recurrence_residual(
        support.support_normalized, optimized.x[:-1], shape
    )
    optimized_max = float(np.max(np.abs(optimized_residual)))
    optimized_feasible = bool(np.min(constraint_values(optimized.x)) >= -1e-7)
    if (
        optimized_feasible
        and np.isfinite(optimized_max)
        and optimized_max <= initial_max
    ):
        selected = optimized_coefficients
        selected_stage = "slsqp"
        selected_max = optimized_max
    else:
        selected = initial_coefficients
        selected_stage = "direct_conversion_initialization"
        selected_max = initial_max

    return _recurrence_result(
        objective="minimax",
        degree=degree,
        coefficients=selected,
        support=support,
        success=bool(np.isfinite(selected_max)),
        message=str(optimized.message),
        fit_seconds=fit_seconds,
        trace=trace,
        optimizer_details={
            "optimizer_success": bool(optimized.success),
            "optimizer_status": int(optimized.status),
            "nit": int(optimized.nit),
            "nfev": int(optimized.nfev),
            "njev": int(optimized.njev),
            "initial_minimax_max_abs": initial_max,
            "optimizer_final_minimax_max_abs": optimized_max,
            "optimizer_final_epigraph_t": float(optimized.x[-1]),
            "optimizer_final_feasible": optimized_feasible,
            "selected_minimax_max_abs": selected_max,
            "selected_stage": selected_stage,
            "num_parameters": int(initial_coefficients.size),
            "recurrence_has_rho": bool(has_rho),
            "ftol": ftol,
            "maxiter": int(maxiter),
        },
    )
