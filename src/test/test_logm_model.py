import sys
import unittest
from pathlib import Path

import numpy as np
import torch


# Make repository src/ imports available when tests are run from the root.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPOSITORY_ROOT / 'src'

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from model.model import LinsolveBackbone
from model.logm_model import NUM_LINEAR, QuadraticBackbone, run_recurrence
from utils.logm_utils import apply_quadratic_dense, pad_to, padding_mask


def random_coeffs(T, scale=0.3, seed=0):
    """T steps of random coefficients for one matrix, with c4 = 1 so that no step blows up."""
    g = torch.Generator().manual_seed(seed)
    coeffs_list = []
    for _ in range(T):
        c = scale * torch.randn(1, 13, generator=g, dtype=torch.float64)
        c[0, 4] = 1.0
        coeffs_list.append(c)
    return coeffs_list


def random_spd(eigs, seed=0):
    """A = Q diag(eigs) Q^T with Q orthogonal, in double."""
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(len(eigs), len(eigs), generator=g, dtype=torch.float64))
    return Q @ torch.diag(eigs) @ Q.T, Q


class QuadraticBackboneTests(unittest.TestCase):
    """
    Tests for the quadratic transition of phase1_logm/DESIGN_T57.md (section 6).
    """

    def test_linear_arm_matches_linsolve_backbone(self):
        # With the same networks, the linear arm gives LinsolveBackbone's P; with 'rms' instead of
        # 'l2' a linear model gives the same P up to one factor per matrix.
        torch.manual_seed(0)
        T, n = 6, 50
        lin = LinsolveBackbone(m=n, T=T, num_coeffs=5, input_dim=5, num_layers=T, mlp_block='relu_mlp_norm').double()
        quad = QuadraticBackbone(T=T, input_dim=5, mlp_block='relu_mlp_norm', transition='linear', state_norm='l2').double()
        with torch.no_grad():
            for q, l in zip(quad.iterative_mlps, lin.iterative_mlps):
                q.mlp[0].weight.copy_(l.mlp[0].weight)
                q.mlp[0].bias.copy_(l.mlp[0].bias)
                q.mlp[-1].weight[:NUM_LINEAR].copy_(l.mlp[-1].weight)
                q.mlp[-1].bias[:NUM_LINEAR].copy_(l.mlp[-1].bias)
        A = torch.sort(torch.rand(4, n, dtype=torch.float64) * 0.9 + 0.05, descending=True).values
        for normalize in (False, True):
            P_lin, _, _ = lin(A, normalize=normalize)
            P_quad, _, _ = quad(A, normalize=normalize)
            torch.testing.assert_close(P_quad, P_lin, rtol=1e-10, atol=1e-12)
        quad.state_norm = 'rms'
        P_rms, _, _ = quad(A, normalize=True)
        ratio = P_rms / P_lin
        torch.testing.assert_close(ratio, ratio[:, :1].expand_as(ratio), rtol=1e-10, atol=0)

    def test_new_coefficients_start_at_zero_and_train(self):
        # The seven new coefficients start at zero, but their gradients do not vanish there, since
        # L and R start at beta*A and p1; in the linear arm they get no gradient.
        torch.manual_seed(0)
        A = torch.sort(torch.rand(8, 40) * 0.9 + 0.05, descending=True).values
        for transition, has_grad in (('quadratic', True), ('linear', False)):
            model = QuadraticBackbone(T=4, transition=transition)
            P, coeffs_list, _ = model(A)
            for coeffs in coeffs_list:
                self.assertTrue(torch.all(coeffs[:, NUM_LINEAR:] == 0))
            (P * A).sum().backward()
            grad = model.iterative_mlps[0].mlp[-1].weight.grad[NUM_LINEAR:]
            self.assertEqual(bool(grad.abs().sum() > 0), has_grad, transition)

    def test_eigenvalues_agree_with_dense_matrix(self):
        # Training on eigenvalues is exact: the recurrence on the eigenvalues and on the dense
        # A = Q diag(eigs) Q^T give the same X = Q diag(P) Q^T, for each normalisation, and the
        # dense run makes exactly T matrix products.
        T, n = 5, 40
        eigs = torch.linspace(0.02, 0.95, n, dtype=torch.float64)
        A, Q = random_spd(eigs)
        coeffs_list = random_coeffs(T)
        for state_norm in ('rms', 'l2', 'none'):
            P, _ = run_recurrence(eigs.unsqueeze(0), coeffs_list, state_norm=state_norm)
            X, products = apply_quadratic_dense(A, coeffs_list, state_norm=state_norm)
            X_eig = Q @ torch.diag(P[0]) @ Q.T
            self.assertLess((torch.linalg.norm(X - X_eig) / torch.linalg.norm(X_eig)).item(), 1e-12, state_norm)
            self.assertEqual(products, T)

    def test_degree_doubles_per_step(self):
        # Without normalisation P is a polynomial in lambda, of degree 2^T for the quadratic step
        # (a1 != 0) and T + 1 for the linear one: a fit of that degree on 60 points of [-2, 2] is
        # exact, a fit of one degree less is not.
        T = 4
        lam = 2 * torch.cos(torch.linspace(0, np.pi, 60, dtype=torch.float64))
        quadratic = random_coeffs(T, scale=0.1)
        for c in quadratic:
            c[0, 3] = 1.0   # beta
            c[0, 7] = 1.0   # a1
        linear = [torch.cat([c[:, :NUM_LINEAR], torch.zeros(1, 7, dtype=c.dtype)], dim=1) for c in quadratic]

        def fit_error(y, degree):
            fit = np.polynomial.chebyshev.Chebyshev.fit(lam.numpy(), y, degree)
            return np.max(np.abs(fit(lam.numpy()) - y)) / np.max(np.abs(y))

        for name, coeffs_list, degree in (('quadratic', quadratic, 2 ** T), ('linear', linear, T + 1)):
            P, _ = run_recurrence(lam.unsqueeze(0), coeffs_list, normalize=False)
            y = P[0].numpy()
            self.assertLess(fit_error(y, degree), 1e-9, name)
            self.assertGreater(fit_error(y, degree - 1), 1e-6, name)

    def test_padding_with_mask_leaves_p_unchanged(self):
        # A spectrum padded from 30 to 50 entries gives, on its 30 real eigenvalues, the P of the
        # unpadded spectrum when 'rms' sees the mask; without the mask it does not.
        eigs = torch.sort(torch.rand(1, 30, dtype=torch.float64) * 0.9 + 0.05, descending=True).values
        padded = pad_to(eigs, 50)
        mask = padding_mask(torch.tensor([30]), 50, dtype=torch.float64)
        self.assertEqual(int(mask.sum()), 30)
        coeffs_list = random_coeffs(5)
        P, _ = run_recurrence(eigs, coeffs_list)
        P_pad, _ = run_recurrence(padded, coeffs_list, mask=mask)
        torch.testing.assert_close(P_pad[mask.bool()].reshape(1, -1), P, rtol=1e-12, atol=1e-14)
        P_no_mask, _ = run_recurrence(padded, coeffs_list)
        self.assertFalse(torch.allclose(P_no_mask[mask.bool()].reshape(1, -1), P))

    def test_newton_schulz_inverse_in_two_steps(self):
        # Without normalisation, two prescribed steps make one Newton-Schulz iteration for the
        # inverse from X = A: p1 <- A p1, then p1 <- 2 p2 - p2 p1, which is 2A - A^3.
        step1 = torch.zeros(1, 13, dtype=torch.float64)
        step1[0, 3], step1[0, 4] = 1.0, 1.0                       # beta, c4
        step2 = torch.zeros(1, 13, dtype=torch.float64)
        step2[0, 1], step2[0, 4], step2[0, 8] = 2.0, 1.0, -1.0    # eta, c4, a2
        eigs = torch.linspace(0.1, 0.9, 20, dtype=torch.float64)
        P, _ = run_recurrence(eigs.unsqueeze(0), [step1, step2], normalize=False)
        torch.testing.assert_close(P[0], 2 * eigs - eigs ** 3)
        A, _ = random_spd(eigs)
        X, products = apply_quadratic_dense(A, [step1, step2], normalize=False)
        torch.testing.assert_close(X, 2 * A - A @ A @ A)
        self.assertEqual(products, 2)


if __name__ == '__main__':
    unittest.main()
