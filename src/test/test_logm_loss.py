"""Step 2's loss and its pieces (phase1_logm/DESIGN_STEP2.md, section 7): src/utils/logm_loss.py, the exact recurrence's
true scale, and the step 2 rule in src/utils/plateau.py. The tests marked "batch" need the edits of
sessions/tasks/2026-11-09_step2_edits.md (plateau.py's collapse flags, apply_quadratic_dense's scale)."""
import math
import sys
import unittest
from pathlib import Path

import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT / 'src'))

from utils.logm_loss import (DELTA_F, LOG_R_MIN, chebyshev_log, compute_logm_loss, log_rec_error,  # noqa: E402
                             log_reference_error, range_hinge, scale_factor, series_log, series_sq_error, state_ranges)
from utils.logm_utils import pad_to, padding_mask  # noqa: E402
from model.logm_model import run_exact, run_recurrence  # noqa: E402

D = torch.float64


def spectrum(n, kappa, top=0.8):
    """A geometric spectrum from top down to top / kappa, descending."""
    return top * torch.logspace(0, -math.log10(kappa), n, dtype=D).unsqueeze(0)


class TestSeries(unittest.TestCase):
    def test_series_is_the_truncated_sum(self):
        lam = torch.tensor([[0.9, 0.5, 0.1, 0.01]], dtype=D)
        for m in (11, 1024):
            b = 1 - lam
            direct = -sum(b ** k / k for k in range(1, m + 1))
            self.assertTrue(torch.allclose(series_log(lam, m), direct, rtol=1e-12, atol=1e-14))

    def test_series_tends_to_log(self):
        lam = torch.tensor([[0.9, 0.5, 0.1]], dtype=D)
        e11 = (series_log(lam, 11) - torch.log(lam)).abs()
        e1024 = (series_log(lam, 1024) - torch.log(lam)).abs()
        self.assertTrue((e1024 <= e11).all())
        self.assertLess(e1024[0, 0].item(), 1e-15)

    def test_table_matches_the_series(self):
        lam = torch.logspace(-7, -0.01, 500, dtype=D).unsqueeze(0)
        for m in (11, 1024):
            exact = (series_log(lam, m) - torch.log(lam)) ** 2
            keep = exact > 1e-14                   # where it can matter: delta_f^2 is about 9e-13
            rel = ((series_sq_error(lam, m) - exact).abs() / exact)[keep]
            self.assertLess(rel.max().item(), 1e-4, m)


class TestLoss(unittest.TestCase):
    def test_loss_equals_the_formulas(self):
        lam = spectrum(50, 1e3)
        mask = torch.ones_like(lam)
        X = torch.log(lam) + 0.01 * torch.sin(torch.arange(50, dtype=D))      # a toy approximation
        q1, l1 = X / 4, torch.full((1, 1), math.log(4), dtype=D)             # X = q1 exp(l1)
        log_e_ser = log_reference_error(lam, mask, 1024)
        out = compute_logm_loss(q1, l1, lam, mask, log_e_ser, w=0.3)
        e_rec = ((X - torch.log(lam)) ** 2).sum()
        e_ser = max(((series_log(lam, 1024) - torch.log(lam)) ** 2).sum().item(), 50 * DELTA_F ** 2)
        log_r = math.log(e_rec.item() / e_ser)
        self.assertAlmostEqual(out['log_r'].item(), log_r, places=6)
        self.assertAlmostEqual(out['loss'].item(), log_r + 0.3 * max(0.0, log_r) ** 2, places=6)

    def test_no_penalty_below_the_reference(self):
        lam = spectrum(50, 1e3)
        mask = torch.ones_like(lam)
        X = torch.log(lam) + 1e-9
        out = compute_logm_loss(X, torch.zeros(1, 1, dtype=D), lam, mask, log_reference_error(lam, mask, 1024))
        self.assertLess(out['log_r'].item(), 0)
        self.assertEqual(out['penalty'].item(), 0.0)
        self.assertAlmostEqual(out['loss'].item(), max(out['log_r'].item(), LOG_R_MIN), places=9)

    def test_large_scale_does_not_overflow(self):
        lam = spectrum(20, 1e2).float()
        mask = torch.ones_like(lam)
        out = log_rec_error(torch.ones_like(lam), torch.full((1, 1), 500.0), lam, mask)   # exp(500) overflows float32
        self.assertTrue(torch.isfinite(out).all())
        self.assertAlmostEqual(out.item(), 1000 + math.log(20), places=2)

    def test_the_floor(self):
        lam = spectrum(40, 3.0)                     # well conditioned: s_1024 far below float32
        mask = torch.ones_like(lam)
        self.assertAlmostEqual(log_reference_error(lam, mask, 1024).item(), math.log(40 * DELTA_F ** 2), places=9)

    def test_the_mask(self):
        lam = spectrum(30, 1e3)
        X = torch.log(lam) + 1e-3 * torch.cos(torch.arange(30, dtype=D))
        mask = torch.ones_like(lam)
        r_plain = compute_logm_loss(X, torch.zeros(1, 1, dtype=D), lam, mask, log_reference_error(lam, mask, 1024))['log_r']
        lam_p, X_p = pad_to(lam, 64), pad_to(X, 64)
        mask_p = padding_mask(torch.tensor([30.0]), 64, dtype=D)
        r_pad = compute_logm_loss(X_p, torch.zeros(1, 1, dtype=D), lam_p, mask_p, log_reference_error(lam_p, mask_p, 1024))['log_r']
        self.assertAlmostEqual(r_plain.item(), r_pad.item(), places=9)


class TestScaling(unittest.TestCase):
    def test_largest_eigenvalue_in_range(self):
        g = torch.Generator().manual_seed(0)
        lam_max = torch.rand(10000, 1, generator=g, dtype=D) * 5 + 0.1
        top = lam_max / scale_factor(lam_max, 0.5, g)
        self.assertTrue(((top >= 1 / 3 - 1e-12) & (top <= 1 + 1e-12)).all())


class TestTrueScale(unittest.TestCase):
    def coeffs(self, T=6, seed=0):
        g = torch.Generator().manual_seed(seed)
        c = 0.3 * torch.randn(T, 1, 13, generator=g, dtype=D)
        c[:, :, 4] = 1.0                                                   # c4, the divisor
        return [x for x in c]

    def test_exact_scale_matches_none(self):
        lam = spectrum(40, 1e2)
        coeffs = self.coeffs()
        q1, l1, _ = run_exact(lam, coeffs)
        P_none, _ = run_recurrence(lam, coeffs, state_norm='none')
        self.assertTrue(torch.allclose(q1 * torch.exp(l1), P_none, rtol=1e-10, atol=1e-12))

    def test_dense_applier_returns_the_scale(self):              # batch: apply_quadratic_dense(..., return_scale=True)
        from utils.logm_utils import apply_quadratic_dense
        lam = spectrum(30, 1e2)
        coeffs = self.coeffs()
        q1, l1, _ = run_exact(lam, coeffs)
        A = torch.diag(lam[0])
        Q = torch.linalg.qr(torch.randn(30, 30, generator=torch.Generator().manual_seed(1), dtype=D))[0]
        Xd, l1d, products = apply_quadratic_dense(Q @ A @ Q.T, coeffs, state_norm='exact', return_scale=True)
        self.assertEqual(products, len(coeffs))
        self.assertAlmostEqual(l1d.item(), l1.item(), places=10)
        ev = torch.linalg.eigvalsh(Xd * torch.exp(l1d)).sort(descending=True).values
        ref = (q1 * torch.exp(l1))[0].sort(descending=True).values
        self.assertTrue(torch.allclose(ev, ref, rtol=1e-10, atol=1e-12))


class TestRange(unittest.TestCase):
    def test_range_and_hinge(self):
        lam = spectrum(100, 1e2)
        mask = torch.ones_like(lam)
        healthy = [lam, lam ** 2]                                           # 2 and 4 decades
        spike = [lam ** 20]                                                 # 40 decades
        R = state_ranges(healthy, mask)
        self.assertAlmostEqual(R[0, 0].item(), 2.0, places=9)
        self.assertAlmostEqual(R[0, 1].item(), 4.0, places=9)
        self.assertEqual(range_hinge(healthy, mask, 12.0).item(), 0.0)
        self.assertAlmostEqual(range_hinge(spike, mask, 12.0).item(), 28.0 ** 2, places=6)
        # the 10% quantile ignores a root of the polynomial on one eigenvalue
        q = lam.clone()
        q[0, 50] = 1e-30
        self.assertGreater(state_ranges([q], mask, 0.0).item(), 25)
        self.assertLess(state_ranges([q], mask, 0.1).item(), 2.0)


class TestChebyshev(unittest.TestCase):
    def test_interpolant_converges(self):
        lam = spectrum(200, 10.0)
        lo, hi = lam[:, -1:], lam[:, :1]
        e = (chebyshev_log(lam, lo, hi, 50) - torch.log(lam)).abs().max().item()     # about 1.93^-50 at kappa 10
        self.assertLess(e, 1e-12)


class TestRule(unittest.TestCase):                              # batch: judge(..., collapsed=...)
    def test_collapse_flags(self):
        from utils.plateau import judge
        epochs = list(range(100, 110))
        sel = held = [0.5] * 10
        flags = [False] * 10
        self.assertTrue(judge(epochs, sel, held, takeoff=-1.8, collapsed=flags)['usable'])
        flags[7] = True                                                     # in the plateau (second half)
        v = judge(epochs, sel, held, takeoff=-1.8, collapsed=flags)
        self.assertEqual(v['collapses'], 1)
        self.assertFalse(v['usable'])
        flags = [True] * 5 + [False] * 5                                    # only in the first half: not judged
        self.assertTrue(judge(epochs, sel, held, takeoff=-1.8, collapsed=flags)['usable'])
        # without flags, step 1's rule: a negative held-out value is a collapse
        self.assertEqual(judge(epochs, sel, [-0.1] * 10)['collapses'], 5)


if __name__ == '__main__':
    unittest.main()
