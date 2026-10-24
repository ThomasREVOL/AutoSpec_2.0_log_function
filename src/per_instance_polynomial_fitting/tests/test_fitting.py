import unittest

import numpy as np

from per_instance_polynomial_fitting.fitting import (
    build_spectral_support,
    direct_power_to_recurrence,
    evaluate_direct_polynomial,
    evaluate_recurrence,
    fit_direct_least_squares,
    fit_direct_minimax,
    fit_recurrence_least_squares,
    fit_recurrence_minimax,
)


class PolynomialFittingTests(unittest.TestCase):
    def make_support(self, interpolation_points=24):
        return build_spectral_support(
            theta_large=np.array([10.0, 8.0, 6.0]),
            residual_large=np.array([0.1, 0.1, 0.1]),
            theta_small=np.array([1.0, 1.5, 2.0]),
            residual_small=np.array([0.02, 0.03, 0.04]),
            values_per_end=3,
            interpolation_points=interpolation_points,
            interpolation_strategy="linear",
            residual_mode="ignore",
            scaling_multiplier=1.5,
            dense_grid_points=256,
        )

    def test_support_uses_only_probe_and_interpolation(self):
        support = self.make_support(interpolation_points=7)
        self.assertEqual(support.values_per_end, 3)
        self.assertEqual(support.support_original.size, 13)
        self.assertAlmostEqual(support.scaling_factor, 15.0)
        self.assertTrue(np.all(np.diff(support.support_original) < 0))
        self.assertAlmostEqual(support.support_original[0], 10.0)
        self.assertAlmostEqual(support.support_original[-1], 1.0)

    def test_direct_least_squares_interpolates_degree_plus_one_nodes(self):
        support = self.make_support(interpolation_points=0)
        # Six distinct nodes and six degree-5 coefficients.
        result = fit_direct_least_squares(support, degree=5)
        self.assertTrue(result.success)
        self.assertLess(result.support_metrics["minimax_max_abs"], 1e-8)
        self.assertEqual(result.coefficients.shape, (6,))

    def test_canonical_least_squares_interpolates_and_exports_power_basis(self):
        support = self.make_support(interpolation_points=0)
        result = fit_direct_least_squares(
            support, degree=5, basis="canonical"
        )
        self.assertTrue(result.success)
        self.assertEqual(result.direct_basis, "canonical")
        self.assertEqual(
            result.coefficient_format, "canonical_power_normalized"
        )
        self.assertIsNone(result.chebyshev_coefficients)
        np.testing.assert_array_equal(
            result.power_coefficients, result.coefficients
        )
        evaluated = evaluate_direct_polynomial(
            support.support_normalized,
            result.coefficients,
            basis="canonical",
        )
        expected = np.polynomial.polynomial.polyval(
            support.support_normalized, result.coefficients
        )
        np.testing.assert_allclose(evaluated, expected)
        self.assertLess(result.support_metrics["minimax_max_abs"], 1e-7)

    def test_direct_minimax_is_no_worse_than_least_squares_in_max_norm(self):
        support = self.make_support()
        least_squares = fit_direct_least_squares(support, degree=5)
        minimax = fit_direct_minimax(support, degree=5)
        self.assertTrue(minimax.success)
        self.assertLessEqual(
            minimax.support_metrics["minimax_max_abs"],
            least_squares.support_metrics["minimax_max_abs"] + 1e-9,
        )

    def test_direct_methods_record_actual_design_diagnostics(self):
        support = self.make_support()
        for basis in ("shifted_chebyshev", "canonical"):
            with self.subTest(basis=basis, objective="least_squares"):
                result = fit_direct_least_squares(
                    support, degree=7, basis=basis
                )
                self._assert_design_diagnostics(result, basis)
            with self.subTest(basis=basis, objective="minimax"):
                result = fit_direct_minimax(
                    support, degree=7, basis=basis
                )
                self._assert_design_diagnostics(result, basis)

    def _assert_design_diagnostics(self, result, basis):
        details = result.optimizer_details
        self.assertEqual(details["direct_basis"], basis)
        self.assertEqual(details["num_unknowns"], 8)
        self.assertEqual(len(details["singular_values"]), 8)
        self.assertGreater(details["design_sigma_max"], 0)
        self.assertGreater(details["design_sigma_min"], 0)
        self.assertGreaterEqual(details["design_condition"], 1)
        self.assertTrue(details["design_condition_finite"])

    def test_canonical_design_is_more_ill_conditioned(self):
        support = self.make_support()
        shifted = fit_direct_least_squares(
            support, degree=12, basis="shifted_chebyshev"
        )
        canonical = fit_direct_least_squares(
            support, degree=12, basis="canonical"
        )
        self.assertGreater(
            canonical.optimizer_details["design_condition"],
            1000 * shifted.optimizer_details["design_condition"],
        )

    def test_power_to_recurrence_is_exact(self):
        rng = np.random.default_rng(7)
        degree = 7
        power = rng.normal(size=degree + 1)
        recurrence = direct_power_to_recurrence(power, has_rho=True)
        nodes = np.linspace(0.05, 0.8, 100)
        expected = np.polynomial.polynomial.polyval(nodes, power)
        actual = evaluate_recurrence(nodes, recurrence)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
        self.assertEqual(recurrence.shape, (degree - 1, 5))

    def test_direct_power_export_matches_chebyshev_evaluation(self):
        support = self.make_support()
        result = fit_direct_least_squares(support, degree=6)
        direct = evaluate_direct_polynomial(
            support.dense_grid_normalized,
            result.chebyshev_coefficients,
            basis_lower=support.basis_lower,
            basis_upper=support.basis_upper,
        )
        power = np.polynomial.polynomial.polyval(
            support.dense_grid_normalized,
            result.power_coefficients,
        )
        np.testing.assert_allclose(direct, power, rtol=1e-10, atol=1e-10)

    def test_recurrence_fit_paths_return_deployable_shapes(self):
        support = self.make_support(interpolation_points=12)
        direct_ls = fit_direct_least_squares(support, degree=5)
        recurrence_ls = fit_recurrence_least_squares(
            support,
            degree=5,
            max_nfev=10,
            initial_direct_result=direct_ls,
        )
        self.assertTrue(recurrence_ls.success)
        self.assertEqual(recurrence_ls.coefficients.shape, (4, 5))
        self.assertTrue(recurrence_ls.dense_metrics["finite"])

        direct_minimax = fit_direct_minimax(support, degree=5)
        recurrence_minimax = fit_recurrence_minimax(
            support,
            degree=5,
            maxiter=10,
            initial_direct_result=direct_minimax,
        )
        self.assertTrue(recurrence_minimax.success)
        self.assertEqual(recurrence_minimax.coefficients.shape, (4, 5))
        self.assertTrue(recurrence_minimax.dense_metrics["finite"])


if __name__ == "__main__":
    unittest.main()
