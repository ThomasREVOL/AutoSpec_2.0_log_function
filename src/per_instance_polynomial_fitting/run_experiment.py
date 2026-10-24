#!/usr/bin/env python
"""Run one SuiteSparse per-instance coefficient-fitting experiment.

This entry point intentionally stops after fitting and spectral-objective
diagnostics. It does not construct a polynomial preconditioner or run PCG.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from per_instance_polynomial_fitting.fitting import (
    FitResult,
    SpectralSupport,
    build_spectral_support,
    fit_direct_least_squares,
    fit_direct_minimax,
    fit_recurrence_least_squares,
    fit_recurrence_minimax,
)


SCHEMA_VERSION = 1


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fit one matrix-specific polynomial from a SuiteSparse spectral "
            "probe without running PCG."
        )
    )
    parser.add_argument(
        "--parameterization",
        choices=("direct", "recurrence"),
        required=True,
    )
    parser.add_argument(
        "--objective",
        choices=("least_squares", "minimax"),
        required=True,
    )
    parser.add_argument("--problem", required=True, help="SuiteSparse group/name")
    parser.add_argument(
        "--location",
        default="~/data/SuiteSparse/ssget/mat",
        help="SuiteSparse MAT-file root",
    )
    parser.add_argument("--degree", type=int, default=11)
    parser.add_argument(
        "--direct_basis",
        choices=("shifted_chebyshev", "canonical"),
        default="shifted_chebyshev",
        help=(
            "Basis used by direct LS/minimax: shifted Chebyshev or powers "
            "[1, lambda, ..., lambda^degree] of the normalized eigenvalue."
        ),
    )
    parser.add_argument(
        "--rhs",
        choices=("b_all_ones", "x_all_ones", "b_randn", "x_randn"),
        default="b_randn",
        help="Retained to match evaluation_python preprocessing",
    )
    parser.add_argument(
        "--diagonal_scaling",
        choices=("True", "False"),
        default="False",
    )
    parser.add_argument(
        "--ichol_preprocessing",
        choices=("True", "False"),
        default="False",
    )
    parser.add_argument(
        "--autospec_B",
        choices=(
            "identity",
            "diag_inv",
            "jacobi",
            "ilu",
            "ichol",
            "bjacobi",
            "amg",
        ),
        default="jacobi",
        help="First-level preconditioner used by the generalized probe",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )

    parser.add_argument("--probe_iters", type=int, default=50)
    parser.add_argument("--probe_k", type=int, default=20)
    parser.add_argument("--values_per_end", type=int, default=20)
    parser.add_argument("--interpolation_points", type=int, default=64)
    parser.add_argument(
        "--interpolation_strategy",
        choices=("linear", "log", "chebyshev_lobatto"),
        default="linear",
    )
    parser.add_argument(
        "--residual_mode",
        choices=("ignore", "envelope"),
        default="ignore",
    )
    parser.add_argument("--scaling_multiplier", type=float, default=1.5)
    parser.add_argument("--dense_grid_points", type=int, default=4096)
    parser.add_argument("--positive_floor_ratio", type=float, default=1e-12)

    parser.add_argument(
        "--least_squares_rcond",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--minimax_positivity_margin",
        type=float,
        default=0.0,
        help="Set to a negative value to disable the LP positivity constraint",
    )
    parser.add_argument("--minimax_exchange_iterations", type=int, default=0)
    parser.add_argument("--minimax_exchange_tolerance", type=float, default=1e-8)

    parser.add_argument(
        "--recurrence_num_coeffs",
        type=int,
        choices=(4, 5),
        default=5,
        help="[gamma, eta, alpha, beta] with optional rho",
    )
    parser.add_argument("--recurrence_ls_max_nfev", type=int, default=5000)
    parser.add_argument("--recurrence_minimax_maxiter", type=int, default=2000)
    parser.add_argument("--optimizer_ftol", type=float, default=1e-12)
    parser.add_argument("--optimizer_xtol", type=float, default=1e-12)
    parser.add_argument("--optimizer_gtol", type=float, default=1e-12)

    parser.add_argument("--ilu_factors_file", default=None)
    parser.add_argument(
        "--save_ilu_factors",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--fill_factor", type=float, default=None)
    parser.add_argument("--bjac_lu_factors_file", default=None)
    parser.add_argument(
        "--save_bjac_lu_factors",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--block_size", type=int, default=32)
    parser.add_argument(
        "--ichol_fallback_ilu",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    default_output = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "checkpoints",
            "per_instance_polynomial_fitting",
        )
    )
    parser.add_argument("--out_path", default=default_output)
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    args = parser.parse_args()

    if args.degree < 2:
        parser.error("--degree must be at least 2.")
    if args.probe_iters < 2:
        parser.error("--probe_iters must be at least 2.")
    if args.probe_k < 1 or args.values_per_end < 1:
        parser.error("--probe_k and --values_per_end must be positive.")
    if args.values_per_end > args.probe_k:
        parser.error("--values_per_end cannot exceed --probe_k.")
    if args.interpolation_points < 0:
        parser.error("--interpolation_points must be non-negative.")
    if args.dense_grid_points < 2:
        parser.error("--dense_grid_points must be at least 2.")
    if args.recurrence_ls_max_nfev < 1:
        parser.error("--recurrence_ls_max_nfev must be positive.")
    if args.recurrence_minimax_maxiter < 1:
        parser.error("--recurrence_minimax_maxiter must be positive.")
    return args


def _choose_device(requested: str):
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _output_directory(args):
    parts = [
        os.path.abspath(os.path.expanduser(args.out_path)),
        args.problem.replace("/", "_"),
        f"rhs_{args.rhs}",
        f"seed_{args.seed}",
        f"diag_{args.diagonal_scaling}",
        f"icholprep_{args.ichol_preprocessing}",
        f"B_{args.autospec_B}",
        f"probe_{args.probe_iters}_k_{args.probe_k}",
        (
            f"support_k_{args.values_per_end}_interp_"
            f"{args.interpolation_points}_{args.interpolation_strategy}_"
            f"residual_{args.residual_mode}"
        ),
        f"degree_{args.degree}",
    ]
    if args.parameterization == "direct":
        parts.append(f"basis_{args.direct_basis}")
    parts.append(f"{args.parameterization}_{args.objective}")
    if args.parameterization == "recurrence":
        parts.append(f"recurrence_coeffs_{args.recurrence_num_coeffs}")
    return os.path.join(*parts)


def _apply_first_level(preconditioner, vector):
    if preconditioner is None:
        return vector
    if hasattr(preconditioner, "apply"):
        return preconditioner.apply(vector)
    if callable(preconditioner):
        return preconditioner(vector)
    return preconditioner @ vector


def _compute_probe(A, first_level, *, iterations, k, seed):
    # Imported lazily so ``--help`` and fitting-core tests do not require the
    # optional SuiteSparse I/O dependencies.
    from evaluation.evaluation_python.autospec.compute_spectral_probe import (
        lanczos_extremal_ritz,
    )

    _set_seed(seed)
    return lanczos_extremal_ritz(
        A,
        m=iterations,
        k=k,
        force_symmetrize=True,
        device=A.device,
        n=A.shape[0],
        generalized=True,
        Binv=lambda vector: _apply_first_level(first_level, vector),
    )


def _fit(args, support: SpectralSupport):
    positivity_margin = (
        None
        if args.minimax_positivity_margin < 0
        else args.minimax_positivity_margin
    )
    initialization_seconds = 0.0
    if args.parameterization == "direct":
        if args.objective == "least_squares":
            result = fit_direct_least_squares(
                support,
                args.degree,
                rcond=args.least_squares_rcond,
                basis=args.direct_basis,
            )
        else:
            result = fit_direct_minimax(
                support,
                args.degree,
                positivity_margin=positivity_margin,
                exchange_iterations=args.minimax_exchange_iterations,
                exchange_tolerance=args.minimax_exchange_tolerance,
                basis=args.direct_basis,
            )
        return result, initialization_seconds

    has_rho = args.recurrence_num_coeffs == 5
    initialization_started = time.perf_counter()
    if args.objective == "least_squares":
        initial_direct = fit_direct_least_squares(
            support,
            args.degree,
            rcond=args.least_squares_rcond,
        )
    else:
        initial_direct = fit_direct_minimax(
            support,
            args.degree,
            positivity_margin=positivity_margin,
            exchange_iterations=args.minimax_exchange_iterations,
            exchange_tolerance=args.minimax_exchange_tolerance,
        )
    initialization_seconds = time.perf_counter() - initialization_started

    if args.objective == "least_squares":
        result = fit_recurrence_least_squares(
            support,
            args.degree,
            has_rho=has_rho,
            max_nfev=args.recurrence_ls_max_nfev,
            ftol=args.optimizer_ftol,
            xtol=args.optimizer_xtol,
            gtol=args.optimizer_gtol,
            initial_direct_result=initial_direct,
        )
    else:
        result = fit_recurrence_minimax(
            support,
            args.degree,
            has_rho=has_rho,
            maxiter=args.recurrence_minimax_maxiter,
            ftol=args.optimizer_ftol,
            initial_direct_result=initial_direct,
        )
    return result, initialization_seconds


def _jsonify(value):
    if isinstance(value, dict):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonify(value.tolist())
    if isinstance(value, np.generic):
        return _jsonify(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, torch.Tensor):
        return _jsonify(value.detach().cpu().numpy().tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def _coefficient_export(result: FitResult, support: SpectralSupport):
    exported = {
        "schema_version": SCHEMA_VERSION,
        "parameterization": result.parameterization,
        "objective": result.objective,
        "degree": result.degree,
        "coefficient_format": result.coefficient_format,
        "coeffs": np.asarray(result.coefficients, dtype=np.float64),
        "scaling_factor": support.scaling_factor,
        "operator_convention": (
            "Fit is for normalized eigenvalues of (A B) / scaling_factor."
        ),
        "basis_lower": support.basis_lower,
        "basis_upper": support.basis_upper,
    }
    if result.direct_basis is not None:
        exported["direct_basis"] = result.direct_basis
        for key in (
            "design_rank",
            "num_unknowns",
            "num_support_nodes",
            "design_sigma_max",
            "design_sigma_min",
            "design_condition",
            "design_log10_condition",
            "design_condition_finite",
        ):
            if key in result.optimizer_details:
                exported[key] = result.optimizer_details[key]
        if "singular_values" in result.optimizer_details:
            exported["design_singular_values"] = np.asarray(
                result.optimizer_details["singular_values"],
                dtype=np.float64,
            )
    if result.chebyshev_coefficients is not None:
        exported["chebyshev_coefficients"] = np.asarray(
            result.chebyshev_coefficients, dtype=np.float64
        )
    if result.power_coefficients is not None:
        exported["power_coefficients_normalized"] = np.asarray(
            result.power_coefficients, dtype=np.float64
        )
    if result.recurrence_has_rho is not None:
        exported["recurrence_has_rho"] = result.recurrence_has_rho
        exported["recurrence_layout"] = (
            "[gamma, eta, alpha, beta, rho]"
            if result.recurrence_has_rho
            else "[gamma, eta, alpha, beta]"
        )
    return exported


def _save_outputs(
    output_dir,
    args,
    matrix_metadata,
    probe,
    support,
    result,
    *,
    matrix_setup_seconds,
    probe_seconds,
    initialization_seconds,
    total_fit_seconds,
):
    os.makedirs(output_dir, exist_ok=True)
    coefficient_export = _coefficient_export(result, support)

    # Pickled dictionary compatible with the repository's current coefficient
    # artifact convention. Recurrence results expose the existing ``coeffs``
    # and ``scaling_factor`` keys directly.
    np.save(
        os.path.join(output_dir, "coefficients.npy"),
        coefficient_export,
        allow_pickle=True,
    )

    npz_export = {
        key: value
        for key, value in coefficient_export.items()
        if isinstance(value, (np.ndarray, int, float, bool, str))
    }
    np.savez(os.path.join(output_dir, "coefficients.npz"), **npz_export)
    np.savez(
        os.path.join(output_dir, "spectral_support.npz"),
        theta_large=support.theta_large,
        residual_large=support.residual_large,
        theta_small=support.theta_small,
        residual_small=support.residual_small,
        support_original=support.support_original,
        support_normalized=support.support_normalized,
        dense_grid_normalized=support.dense_grid_normalized,
        scaling_factor=np.asarray(support.scaling_factor),
        basis_lower=np.asarray(support.basis_lower),
        basis_upper=np.asarray(support.basis_upper),
        lanczos_alpha=probe.alpha.detach().cpu().numpy(),
        lanczos_beta=probe.beta.detach().cpu().numpy(),
        lanczos_beta_next=np.asarray(probe.beta_next),
    )

    with open(
        os.path.join(output_dir, "optimization_trace.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(_jsonify(result.trace), file, indent=2, allow_nan=False)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "per_instance_polynomial_fitting",
        "matrix": matrix_metadata,
        "configuration": vars(args),
        "probe": {
            "iterations_requested": args.probe_iters,
            "iterations_completed": int(probe.iters),
            "k": args.probe_k,
            "info": probe.info,
            "mode": probe.mode,
            "lambda_max_estimate": float(support.theta_large[0]),
            "lambda_min_estimate": float(support.theta_small[0]),
            "largest_residual_estimate": float(
                np.max(support.residual_large)
            ),
            "smallest_residual_estimate": float(
                np.max(support.residual_small)
            ),
        },
        "support": {
            "values_per_end": support.values_per_end,
            "num_support_nodes": int(support.support_normalized.size),
            "interpolation_points_requested": support.interpolation_points,
            "interpolation_strategy": support.interpolation_strategy,
            "residual_mode": support.residual_mode,
            "scaling_factor": support.scaling_factor,
            "basis_lower_normalized": support.basis_lower,
            "basis_upper_normalized": support.basis_upper,
            "dense_grid_points": int(support.dense_grid_normalized.size),
        },
        "fit": {
            "parameterization": result.parameterization,
            "objective": result.objective,
            "degree": result.degree,
            "num_exported_coefficients": int(result.coefficients.size),
            "coefficient_shape": list(result.coefficients.shape),
            "coefficient_format": result.coefficient_format,
            "direct_basis": result.direct_basis,
            "success": result.success,
            "message": result.message,
            "support_metrics": result.support_metrics,
            "dense_metrics": result.dense_metrics,
            "optimizer_details": result.optimizer_details,
        },
        "timing_seconds": {
            "matrix_setup": matrix_setup_seconds,
            "spectral_probe": probe_seconds,
            "direct_initialization": initialization_seconds,
            "coefficient_optimizer": result.fit_seconds,
            "total_coefficient_fit": total_fit_seconds,
            "end_to_end_through_fit": (
                matrix_setup_seconds + probe_seconds + total_fit_seconds
            ),
        },
        "artifacts": {
            "coefficients_npy": os.path.join(output_dir, "coefficients.npy"),
            "coefficients_npz": os.path.join(output_dir, "coefficients.npz"),
            "spectral_support_npz": os.path.join(
                output_dir, "spectral_support.npz"
            ),
            "optimization_trace_json": os.path.join(
                output_dir, "optimization_trace.json"
            ),
        },
    }
    with open(
        os.path.join(output_dir, "summary.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(_jsonify(summary), file, indent=2, allow_nan=False)
    return summary


def main():
    args = parse_args()

    # This import pulls in mat73, ssgetpy, and the configured preconditioner
    # backends. Keep it after argument parsing so CLI help remains lightweight.
    from per_instance_polynomial_fitting.suitesparse_setup import (
        load_matrix_setup,
    )

    args.location = os.path.abspath(os.path.expanduser(args.location))
    args.out_path = os.path.abspath(os.path.expanduser(args.out_path))
    if args.ilu_factors_file is not None:
        args.ilu_factors_file = os.path.abspath(
            os.path.expanduser(args.ilu_factors_file)
        )
    if args.bjac_lu_factors_file is not None:
        args.bjac_lu_factors_file = os.path.abspath(
            os.path.expanduser(args.bjac_lu_factors_file)
        )

    output_dir = _output_directory(args)
    summary_path = os.path.join(output_dir, "summary.json")
    if os.path.exists(summary_path) and not args.overwrite:
        raise FileExistsError(
            f"{summary_path} already exists. Pass --overwrite to replace it."
        )
    os.makedirs(output_dir, exist_ok=True)
    factor_directory = os.path.join(output_dir, "factors")
    os.makedirs(factor_directory, exist_ok=True)

    device = _choose_device(args.device)
    _set_seed(args.seed)
    print(json.dumps(vars(args), indent=2))
    print(f"Output directory: {output_dir}")

    setup_started = time.perf_counter()
    setup = load_matrix_setup(args, device, factor_directory)
    matrix_setup_seconds = time.perf_counter() - setup_started
    print(
        f"Loaded {args.problem}: n={setup.A.shape[0]}, "
        f"layout={setup.A.layout}, B={args.autospec_B}"
    )

    probe_started = time.perf_counter()
    probe = _compute_probe(
        setup.A,
        setup.first_level_preconditioner,
        iterations=args.probe_iters,
        k=args.probe_k,
        seed=args.seed,
    )
    probe_seconds = time.perf_counter() - probe_started
    print(
        "Probe interval: "
        f"[{probe.theta_small[0].item():.8e}, "
        f"{probe.theta_large[0].item():.8e}]"
    )

    support = build_spectral_support(
        probe.theta_large.detach().cpu().numpy(),
        probe.res_large.detach().cpu().numpy(),
        probe.theta_small.detach().cpu().numpy(),
        probe.res_small.detach().cpu().numpy(),
        values_per_end=args.values_per_end,
        interpolation_points=args.interpolation_points,
        interpolation_strategy=args.interpolation_strategy,
        residual_mode=args.residual_mode,
        scaling_multiplier=args.scaling_multiplier,
        dense_grid_points=args.dense_grid_points,
        positive_floor_ratio=args.positive_floor_ratio,
    )
    print(
        f"Constructed {support.support_normalized.size} support nodes "
        f"and {support.dense_grid_normalized.size} validation nodes."
    )

    total_fit_started = time.perf_counter()
    result, initialization_seconds = _fit(args, support)
    total_fit_seconds = time.perf_counter() - total_fit_started
    summary = _save_outputs(
        output_dir,
        args,
        setup.metadata,
        probe,
        support,
        result,
        matrix_setup_seconds=matrix_setup_seconds,
        probe_seconds=probe_seconds,
        initialization_seconds=initialization_seconds,
        total_fit_seconds=total_fit_seconds,
    )

    print(
        "Support objectives: "
        f"LS RMSE={result.support_metrics['least_squares_rmse']:.8e}, "
        f"minimax={result.support_metrics['minimax_max_abs']:.8e}"
    )
    print(
        "Dense-grid diagnostics: "
        f"LS RMSE={result.dense_metrics['least_squares_rmse']:.8e}, "
        f"minimax={result.dense_metrics['minimax_max_abs']:.8e}, "
        f"P>0={result.dense_metrics['polynomial_positive']}"
    )
    if result.parameterization == "direct":
        print(
            "Fitting-operator diagnostics: "
            f"basis={result.direct_basis}, "
            f"rank={result.optimizer_details['design_rank']}/"
            f"{result.optimizer_details['num_unknowns']}, "
            f"condition={result.optimizer_details['design_condition']:.8e}"
        )
    print(f"Coefficient fit time: {total_fit_seconds:.6f} seconds")
    print(f"Saved summary to {summary['artifacts']['coefficients_npy']}")


if __name__ == "__main__":
    main()
