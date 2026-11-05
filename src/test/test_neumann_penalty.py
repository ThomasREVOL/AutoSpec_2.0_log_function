import math
import sys
import types
import unittest
from pathlib import Path

import torch


# Make repository src/ imports available when tests are run from the root.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPOSITORY_ROOT / 'src'

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from model.logm_model import NUM_LINEAR, QuadraticBackbone
from utils.cheb_utils import chebyshev_iteration
from utils.train_utils import NEU_FLOOR, compute_linsolve_loss, neumann_rho


T = 10


def loss_args(loss):
    return types.SimpleNamespace(loss=loss, normalize='max', cond_eps=1e-8, cond_relative='True')


def spectra(kappas, n=200, dtype=torch.float64, seed=0):
    """One log-uniform spectrum per condition number, from 1 down to 1 / kappa, largest first."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for k in kappas:
        inner = torch.rand(n - 2, generator=g, dtype=torch.float64) * math.log(k)
        out.append(torch.exp(-torch.cat([torch.zeros(1, dtype=torch.float64), inner,
                                         torch.full((1,), math.log(k), dtype=torch.float64)])))
    return torch.sort(torch.stack(out), descending=True).values.to(dtype)


def lively_model(seed=0):
    """A quadratic model under exact whose new coefficients are large enough that many residuals are above 1."""
    torch.manual_seed(seed)
    model = QuadraticBackbone(T=T, hid_dim=16, input_dim=5, transition='quadratic', state_norm='exact')
    with torch.no_grad():
        for mlp in model.iterative_mlps:
            mlp.mlp[-1].weight[NUM_LINEAR:].normal_(0, 0.5)
            mlp.mlp[-1].bias[NUM_LINEAR:].normal_(0, 0.5)
    return model


class NeumannPenaltyTests(unittest.TestCase):
    """
    Tests for the '_neu_' loss (src/utils/train_utils.py, neumann_rho and compute_linsolve_loss): log_ratio_exp
    plus w * mean max(0, 1 - rho)^2 against the Neumann series with 2^T terms, floored at NEU_FLOOR.
    """

    def test_rho_is_one_at_the_series(self):
        # rho = 1 when the residual is the reference: the series' own above the floor, the floor below it.
        S = spectra([10.0, 1e3, 1e5])
        t = S[:, -1] / S[:, 0]
        ref = torch.maximum((1 - t) ** (2 ** T), torch.full_like(t, NEU_FLOOR))
        torch.testing.assert_close(neumann_rho(ref, S, T), torch.ones(3, dtype=torch.float64), rtol=1e-10, atol=0)
        self.assertEqual(ref[0].item(), NEU_FLOOR)           # kappa = 10: (0.9)^1024 is far below any float32 floor
        self.assertGreater(ref[2].item(), NEU_FLOOR)

    def test_loss_is_log_ratio_exp_plus_the_penalty(self):
        S = spectra([5.0, 50.0, 500.0, 5e3, 5e4], dtype=torch.float32)
        model = lively_model()
        with torch.no_grad():
            P, _, _ = model(S, model_input=None, normalize=True)
        old = compute_linsolve_loss(P, S, T, loss_args('log_ratio_exp'))
        new = compute_linsolve_loss(P, S, T, loss_args('log_ratio_exp_neu_1'))
        for key in ('loss_obj', 'loss_reg', 'autospec_residual_errors'):
            self.assertTrue(torch.equal(old[key], new[key]), key)
        self.assertIsNone(old['loss_neu_penalty'])
        rho = neumann_rho(new['autospec_residual_errors'], S, T)
        penalty = torch.clamp(1 - rho, min=0).pow(2).mean()
        torch.testing.assert_close(new['loss_neu_penalty'], penalty)
        torch.testing.assert_close(new['loss'], old['loss'] + penalty)

    def test_the_weight_is_read_from_the_name(self):
        S = spectra([5.0, 50.0, 500.0], dtype=torch.float32)
        with torch.no_grad():
            P, _, _ = lively_model()(S, model_input=None, normalize=True)
        one = compute_linsolve_loss(P, S, T, loss_args('log_ratio_exp_neu_1'))['loss_neu_penalty']
        half = compute_linsolve_loss(P, S, T, loss_args('log_ratio_exp_neu_0.5'))['loss_neu_penalty']
        self.assertGreater(one.item(), 0)
        torch.testing.assert_close(half, one / 2)

    def test_zero_on_chebyshev_124(self):
        # Chebyshev of degree 124 (the composition of degree 5 x 3) beats the floored series at every kappa.
        S = spectra([2.0, 10.0, 60.0, 100.0, 1e3, 1e4, 1e5, 1e6])
        d = compute_linsolve_loss(chebyshev_iteration(S, 124), S, T, loss_args('log_ratio_exp_neu_1'))
        self.assertEqual(d['loss_neu_penalty'].item(), 0.0)
        self.assertTrue(bool((d['neu_rho'] >= 1).all()))

    def test_gradient_is_finite_where_the_residual_is_above_one(self):
        S = spectra([10.0, 1e2, 1e3, 1e4, 1e5, 1e6] * 4, dtype=torch.float32, seed=1)
        model = lively_model(seed=1)
        P, _, _ = model(S, model_input=None, normalize=True)
        d = compute_linsolve_loss(P, S, T, loss_args('log_ratio_exp_neu_1'))
        self.assertTrue(bool((d['neu_rho'] < 0).any()), 'the test needs a residual above 1')
        d['loss_neu_penalty'].backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
        self.assertGreater(sum(g.abs().sum().item() for g in grads), 0)


if __name__ == '__main__':
    unittest.main()
