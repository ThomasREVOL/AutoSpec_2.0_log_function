"""Per-instance polynomial-fitting baselines for the AutoSpec experiments."""

from .fitting import (
    FitResult,
    SpectralSupport,
    build_spectral_support,
    evaluate_direct_polynomial,
    evaluate_recurrence,
    fit_direct_least_squares,
    fit_direct_minimax,
    fit_recurrence_least_squares,
    fit_recurrence_minimax,
)

__all__ = [
    "FitResult",
    "SpectralSupport",
    "build_spectral_support",
    "evaluate_direct_polynomial",
    "evaluate_recurrence",
    "fit_direct_least_squares",
    "fit_direct_minimax",
    "fit_recurrence_least_squares",
    "fit_recurrence_minimax",
]
