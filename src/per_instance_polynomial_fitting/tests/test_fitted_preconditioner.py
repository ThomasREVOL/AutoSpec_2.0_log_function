import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch

from per_instance_polynomial_fitting.fitting import (
    build_spectral_support,
    evaluate_direct_polynomial,
    fit_direct_least_squares,
)


_PRECONDITIONER_PATH = (
    Path(__file__).resolve().parents[2]
    / "evaluation"
    / "evaluation_python"
    / "precond"
    / "FittedPolynomial.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "fitted_polynomial_preconditioner",
    _PRECONDITIONER_PATH,
)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
FittedPolynomial = _MODULE.FittedPolynomial


class FittedPolynomialPreconditionerTests(unittest.TestCase):
    def _fit(self, basis="shifted_chebyshev"):
        support = build_spectral_support(
            theta_large=np.array([0.8, 0.65, 0.5]),
            residual_large=np.zeros(3),
            theta_small=np.array([0.08, 0.12, 0.2]),
            residual_small=np.zeros(3),
            values_per_end=3,
            interpolation_points=12,
            scaling_multiplier=1.0,
            dense_grid_points=128,
        )
        return support, fit_direct_least_squares(
            support, degree=5, basis=basis
        )

    def test_matches_scalar_polynomial_on_diagonal_matrix(self):
        support, result = self._fit()
        nodes = np.array([0.08, 0.15, 0.35, 0.55, 0.8])
        matrix = torch.diag(torch.tensor(nodes, dtype=torch.float64))
        vector = torch.tensor(
            [1.0, -2.0, 0.5, 3.0, -1.5], dtype=torch.float64
        )
        preconditioner = FittedPolynomial(
            matrix,
            result.coefficients,
            basis_lower=support.basis_lower,
            basis_upper=support.basis_upper,
        )

        expected_polynomial = evaluate_direct_polynomial(
            nodes,
            result.coefficients,
            basis_lower=support.basis_lower,
            basis_upper=support.basis_upper,
        )
        expected = torch.tensor(
            expected_polynomial, dtype=torch.float64
        ) * vector
        torch.testing.assert_close(preconditioner.apply(vector), expected)

    def test_canonical_horner_matches_scalar_polynomial(self):
        support, result = self._fit(basis="canonical")
        nodes = np.array([0.08, 0.15, 0.35, 0.55, 0.8])
        matrix = torch.diag(torch.tensor(nodes, dtype=torch.float64))
        vector = torch.tensor(
            [1.0, -2.0, 0.5, 3.0, -1.5], dtype=torch.float64
        )
        preconditioner = FittedPolynomial(
            matrix,
            result.coefficients,
            basis="canonical",
        )
        expected_polynomial = evaluate_direct_polynomial(
            nodes,
            result.coefficients,
            basis="canonical",
        )
        expected = torch.tensor(
            expected_polynomial, dtype=torch.float64
        ) * vector
        torch.testing.assert_close(
            preconditioner.apply(vector), expected, rtol=1e-11, atol=1e-11
        )

    def test_canonical_horner_applies_b_p_of_ab_noncommuting(self):
        matrix = torch.tensor(
            [[1.6, 0.3], [0.3, 0.9]], dtype=torch.float64
        )
        first_level = torch.diag(
            torch.tensor([0.4, 1.3], dtype=torch.float64)
        )
        coefficients = torch.tensor(
            [1.2, -0.7, 0.25, -0.04], dtype=torch.float64
        )
        vector = torch.tensor([0.8, -1.1], dtype=torch.float64)
        preconditioner = FittedPolynomial(
            matrix,
            coefficients,
            B=first_level,
            basis="canonical",
        )

        operator = matrix @ first_level
        polynomial = coefficients[-1] * torch.eye(
            2, dtype=torch.float64
        )
        for coefficient in reversed(coefficients[:-1]):
            polynomial = (
                operator @ polynomial
                + coefficient * torch.eye(2, dtype=torch.float64)
            )
        expected = first_level @ polynomial @ vector
        torch.testing.assert_close(
            preconditioner.apply(vector), expected, rtol=1e-12, atol=1e-12
        )

    def test_applies_b_p_of_ab(self):
        support, result = self._fit()
        ab_nodes = np.array([0.08, 0.18, 0.4, 0.6, 0.8])
        b_diagonal = np.array([0.5, 1.5, 2.0, 0.75, 1.25])
        a_diagonal = ab_nodes / b_diagonal
        matrix = torch.diag(
            torch.tensor(a_diagonal, dtype=torch.float64)
        )
        first_level = torch.diag(
            torch.tensor(b_diagonal, dtype=torch.float64)
        )
        vector = torch.tensor(
            [1.0, -2.0, 0.5, 3.0, -1.5], dtype=torch.float64
        )
        preconditioner = FittedPolynomial(
            matrix,
            result.coefficients,
            basis_lower=support.basis_lower,
            basis_upper=support.basis_upper,
            B=first_level,
        )

        expected_polynomial = evaluate_direct_polynomial(
            ab_nodes,
            result.coefficients,
            basis_lower=support.basis_lower,
            basis_upper=support.basis_upper,
        )
        expected = torch.tensor(
            b_diagonal * expected_polynomial, dtype=torch.float64
        ) * vector
        torch.testing.assert_close(preconditioner.apply(vector), expected)


if __name__ == "__main__":
    unittest.main()
