import sys
import unittest
from pathlib import Path

import torch


# Make repository src/ imports available when tests are run from the root.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPOSITORY_ROOT / 'src'

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from model.logm_model import NUM_LINEAR, QuadraticBackbone, run_exact, run_recurrence
from utils.logm_utils import apply_quadratic_dense, pad_to, padding_mask


def random_coeffs(T, scale=0.3, seed=0, batch=1):
    """T steps of random coefficients, with c4 = 1 and beta = a1 = 1 so that every step is quadratic."""
    g = torch.Generator().manual_seed(seed)
    coeffs_list = []
    for _ in range(T):
        c = scale * torch.randn(batch, 13, generator=g, dtype=torch.float64)
        c[:, 3], c[:, 4], c[:, 7] = 1.0, 1.0, 1.0
        coeffs_list.append(c)
    return coeffs_list


def lively_model(T, state_norm, seed=0):
    """A quadratic model whose seven new coefficients are not zero (they start at zero, which is linear)."""
    torch.manual_seed(seed)
    model = QuadraticBackbone(T=T, hid_dim=16, input_dim=5, transition='quadratic', state_norm=state_norm).double()
    with torch.no_grad():
        for mlp in model.iterative_mlps:
            mlp.mlp[-1].weight[NUM_LINEAR:].normal_(0, 0.3)
            mlp.mlp[-1].bias[NUM_LINEAR:].normal_(0, 0.3)
    return model


def same_up_to_a_factor(test, P, Q, rtol):
    ratio = P / Q
    torch.testing.assert_close(ratio, ratio[:, :1].expand_as(ratio), rtol=rtol, atol=0)
    test.assertTrue(bool((ratio > 0).all()))


class ExactRescalingTests(unittest.TestCase):
    """
    Tests for state_norm='exact' (src/model/logm_model.py, run_exact): the polynomial of 'none', without overflow.
    """

    def test_exact_equals_none(self):
        # P = q1 exp(l1) equals the unrescaled recurrence's P, on eigenvalues where 'none' stays in range.
        eigs = torch.sort(torch.rand(3, 40, dtype=torch.float64) * 1.5 + 0.1, descending=True).values
        coeffs_list = random_coeffs(6, batch=3)
        P_none, _ = run_recurrence(eigs, coeffs_list, state_norm='none')
        self.assertTrue(bool(torch.isfinite(P_none).all()))
        q1, l1, _ = run_exact(eigs, coeffs_list)
        torch.testing.assert_close(q1 * torch.exp(l1), P_none, rtol=1e-10, atol=0)
        P_exact, _ = run_recurrence(eigs, coeffs_list, state_norm='exact')
        torch.testing.assert_close(P_exact, q1)

    def test_exact_agrees_with_dense_matrix(self):
        # The dense applier gives X = Q diag(P) Q^T with P from the eigenvalues, both divided by the same scale,
        # in exactly T matrix products.
        T, n = 6, 40
        eigs = torch.linspace(0.02, 1.7, n, dtype=torch.float64)
        g = torch.Generator().manual_seed(0)
        Q, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
        A = Q @ torch.diag(eigs) @ Q.T
        coeffs_list = random_coeffs(T)
        P, _ = run_recurrence(eigs.unsqueeze(0), coeffs_list, state_norm='exact')
        X, products = apply_quadratic_dense(A, coeffs_list, state_norm='exact')
        X_eig = Q @ torch.diag(P[0]) @ Q.T
        self.assertLess((torch.linalg.norm(X - X_eig) / torch.linalg.norm(X_eig)).item(), 1e-11)
        self.assertEqual(products, T)

    def test_interior_does_not_matter(self):
        # Two spectra with the same 5 largest and 5 smallest eigenvalues get the same coefficients and, under
        # 'exact', the same polynomial (P at the shared eigenvalues equal up to one positive factor); under 'rms'
        # they do not.
        top = torch.tensor([[1.6, 1.5, 1.45, 1.4, 1.3]], dtype=torch.float64)
        bottom = torch.tensor([[2e-3, 1.5e-3, 1.2e-3, 1.1e-3, 1e-3]], dtype=torch.float64)
        dense_low = torch.logspace(-0.2, -2.6, 30, dtype=torch.float64).unsqueeze(0)
        dense_high = torch.logspace(-0.2, -0.5, 30, dtype=torch.float64).unsqueeze(0)
        a = torch.cat([top, dense_low, bottom], dim=1)
        b = torch.cat([top, dense_high, bottom], dim=1)
        ends = torch.cat([torch.arange(5), torch.arange(35, 40)])
        for state_norm, same in (('exact', True), ('rms', False)):
            model = lively_model(T=8, state_norm=state_norm)
            Pa, ca, _ = model(a)
            Pb, cb, _ = model(b)
            for x, y in zip(ca, cb):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            if same:
                same_up_to_a_factor(self, Pa[:, ends], Pb[:, ends], rtol=1e-9)
            else:
                ratio = Pa[:, ends] / Pb[:, ends]
                self.assertGreater((ratio.max() - ratio.min()).abs().item() / ratio.abs().max().item(), 1e-3)

    def test_padding_and_mask_change_only_the_scale(self):
        # Under 'exact' the padded entries and the mask change only the factor P is divided by.
        eigs = torch.sort(torch.rand(1, 30, dtype=torch.float64) * 0.9 + 0.05, descending=True).values
        padded = pad_to(eigs, 50)
        mask = padding_mask(torch.tensor([30]), 50, dtype=torch.float64)
        coeffs_list = random_coeffs(5)
        P, _ = run_recurrence(eigs, coeffs_list, state_norm='exact')
        P_mask, _ = run_recurrence(padded, coeffs_list, state_norm='exact', mask=mask)
        torch.testing.assert_close(P_mask[mask.bool()].reshape(1, -1), P, rtol=1e-12, atol=0)
        P_no_mask, _ = run_recurrence(padded, coeffs_list, state_norm='exact')
        same_up_to_a_factor(self, P_no_mask[mask.bool()].reshape(1, -1), P, rtol=1e-10)

    def test_linear_arm_same_p_for_every_rescaling(self):
        # The linear step has no fixed term (L R = beta A p1, the rest is linear in the blocks), so 'rms', 'none'
        # and 'exact' give the same P up to one factor per matrix (DESIGN_T57, section 3).
        torch.manual_seed(0)
        model = QuadraticBackbone(T=6, hid_dim=16, transition='linear', state_norm='none').double()
        A = torch.sort(torch.rand(4, 30, dtype=torch.float64) * 0.9 + 0.05, descending=True).values
        P_none, _, _ = model(A)
        for state_norm in ('rms', 'exact'):
            model.state_norm = state_norm
            P, _, _ = model(A)
            same_up_to_a_factor(self, P, P_none, rtol=1e-10)

    def test_float32_kappa_1e6_times_1_75(self):
        # Forward and backward in float32 stay finite where 'none' overflows: spectra of condition number 1e6
        # multiplied by 1.75, with every step quadratic and large coefficients.
        lam = 1.75 * torch.logspace(0, -6, 200).unsqueeze(0).repeat(4, 1)
        coeffs = [c.float().requires_grad_(True) for c in random_coeffs(10, scale=2.0, batch=4)]
        P_none, _ = run_recurrence(lam, [c.detach() for c in coeffs], state_norm='none')
        self.assertFalse(bool(torch.isfinite(P_none).all()))
        P, _ = run_recurrence(lam, coeffs, state_norm='exact')
        e = P * lam
        e = e / e.abs().max(dim=1, keepdim=True).values
        (1 - e).abs().max(dim=1).values.sum().backward()
        self.assertTrue(bool(torch.isfinite(P).all()))
        for c in coeffs:
            self.assertTrue(bool(torch.isfinite(c.grad).all()))


if __name__ == '__main__':
    unittest.main()
