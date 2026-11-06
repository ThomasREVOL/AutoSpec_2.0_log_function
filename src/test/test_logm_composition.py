import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch


# Make repository src/ imports available when tests are run from the root.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPOSITORY_ROOT / 'src'
INFERENCE_DIR = REPOSITORY_ROOT / 'phase1_logm' / 'tools' / 'inference'

for d in (SRC_DIR, INFERENCE_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))


from model import logm_composition
from model.logm_composition import composition_2x6
from model.logm_model import COEFF_NAMES, QuadraticBackbone, run_recurrence
from dense_precision import load_model


def spectra(B=64, n=200, kmin=1.5, kmax=1e6, dtype=torch.float64, seed=0):
    """B spectra sorted descending, lambda_max in (1/3, 1), condition numbers log-uniform in [kmin, kmax]."""
    g = torch.Generator().manual_seed(seed)
    kappa = kmin * (kmax / kmin) ** torch.rand(B, 1, generator=g, dtype=dtype)
    u = torch.cat([torch.zeros(B, 1, dtype=dtype), torch.rand(B, n - 2, generator=g, dtype=dtype),
                   torch.ones(B, 1, dtype=dtype)], dim=1)
    lam = (1 / kappa) ** u                                    # in [1/kappa, 1], both ends present
    top = 1 / 3 + 2 / 3 * torch.rand(B, 1, generator=g, dtype=dtype)
    return torch.sort(lam * top, dim=1, descending=True).values


def reference_coeffs(lam):
    """exact_checks.composition_coeffs (phase1_logm/tools/step1/exact_checks.py), with its original formulas."""
    B = lam.shape[0]

    def opt_step(l, u):
        c0, c1 = (u + l) / (u - l), 2 / (u - l)
        D = 2 * c0 ** 2 - 1
        return 4 * c0 * c1 / D, -2 * c1 ** 2 / D, 1 - 1 / D, 1 + 1 / D

    def K(**kw):
        c = torch.zeros(B, len(COEFF_NAMES), dtype=lam.dtype)
        c[:, COEFF_NAMES.index('c4')] = 1.0
        for n, v in kw.items():
            c[:, COEFF_NAMES.index(n)] = v.reshape(-1) if torch.is_tensor(v) else v
        return c

    l, u = lam.min(1, keepdim=True).values, lam.max(1, keepdim=True).values
    out, sx, sax = [], None, None
    for step in range(1, 11):
        if step == 1:
            a, b, l, u = opt_step(l, u)
            out.append(K(beta=b, b0=a / b, rho=b / a))
            sx, sax = a, torch.ones_like(a)
        elif step % 2 == 1:
            out.append(K(beta=1.0))
            sax = sx
        else:
            a, b, l, u = opt_step(l, u)
            coef = b * sax * sx
            out.append(K(a3=coef, b0=a / (b * sax)) if step == 2 else K(a2=coef, b0=a / (b * sax)))
            sx = torch.ones_like(a)
    return out


def residual(P, lam):
    e = P * lam
    return (1 - e / e.abs().max(dim=1, keepdim=True).values).abs().max(dim=1).values


def build(seed=0, **kw):
    torch.manual_seed(seed)
    return QuadraticBackbone(T=10, hid_dim=16, input_dim=5, mlp_block='relu_mlp_norm', transition='quadratic',
                             state_norm=kw.pop('state_norm', 'exact'), **kw)


class CompositionTests(unittest.TestCase):

    def test_coefficient_names_agree(self):
        self.assertEqual(logm_composition.COEFF_NAMES, COEFF_NAMES)

    def test_equals_the_hand_set_composition(self):
        # kappa from 10: below, the original formulas lose the interval to rounding in float64 itself
        lam = spectra(kmin=10)
        lam1 = lam / lam[:, :1]                              # exact_checks uses lambda_max = 1
        ref = reference_coeffs(lam1)
        new = composition_2x6(lam1[:, -1:], lam1[:, :1])
        for t, (a, b) in enumerate(zip(ref, new)):
            self.assertTrue(torch.allclose(a, b, rtol=1e-6, atol=1e-12), 'step %d' % (t + 1))
        r_ref = residual(run_recurrence(lam1, ref, 'exact')[0], lam1)
        r_new = residual(run_recurrence(lam1, new, 'exact')[0], lam1)
        big = r_ref > 1e-12                                 # below, both are float64 rounding
        self.assertTrue(torch.allclose(r_ref[big].log(), r_new[big].log(), rtol=1e-6))
        self.assertTrue(bool((r_new[~big] < 1e-12).all()))

    def test_scale_free_and_finite_at_small_kappa(self):
        # the residual does not depend on lambda_max; float32 stays finite down to kappa = 1.5
        lam = spectra(kmin=1.5, kmax=1e6)
        r1 = residual(run_recurrence(lam / lam[:, :1], composition_2x6(lam[:, -1:] / lam[:, :1], torch.ones_like(lam[:, :1])), 'exact')[0], lam)
        r2 = residual(run_recurrence(lam, composition_2x6(lam[:, -1:], lam[:, :1]), 'exact')[0], lam)
        self.assertTrue(torch.allclose(r1, r2, rtol=1e-9, atol=1e-15))
        lam32 = lam.float()
        cs = composition_2x6(lam32[:, -1:].double(), lam32[:, :1].double())
        P = run_recurrence(lam32, [c.float() for c in cs], 'exact')[0]
        self.assertTrue(bool(torch.isfinite(P).all()))
        self.assertTrue(bool((residual(P, lam32) < 1).all()))

    def test_model_starts_at_the_composition(self):
        lam = spectra()
        model = build(coeff_base='comp_2x6').double()
        with torch.no_grad():
            P, cs, _ = model(lam, model_input=None, normalize=True)
        for a, b in zip(cs, composition_2x6(lam[:, -1:], lam[:, :1])):
            self.assertTrue(torch.equal(a, b))
        for mlp in model.iterative_mlps:
            self.assertTrue(bool((mlp.mlp[-1].weight == 0).all()) and bool((mlp.mlp[-1].bias == 0).all()))
        # and it can move away from it: the last layer gets a gradient
        model.zero_grad()
        P, _, _ = model(lam, model_input=None, normalize=True)
        residual(P, lam).log().mean().backward()
        self.assertGreater(model.iterative_mlps[-1].mlp[-1].weight.grad.abs().max().item(), 0)

    def test_defaults_unchanged(self):
        lam = spectra().float()
        model = build()
        self.assertFalse(any(k.startswith(('coeff_base', 'input_transform')) for k in model.state_dict()))
        ones = torch.ones(lam.shape[0], 1)
        x = torch.cat([lam[:, :5], lam[:, -5:], ones], dim=1)   # the input as it was built before the options
        with torch.no_grad():
            _, cs, _ = model(lam, model_input=None, coeff_only=True)
            for t, mlp in enumerate(model.iterative_mlps):
                self.assertTrue(torch.equal(cs[t], mlp(x)))
        # with the same seed, the options change no weight except the zeroed last layer
        base = build(coeff_base='comp_2x6').state_dict()
        for k, v in model.state_dict().items():
            if '.mlp.2.' not in k:
                self.assertTrue(torch.equal(v, base[k]), k)
        log = build(input_transform='log').state_dict()
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, log[k]), k)

    def test_log_input(self):
        lam = spectra().float()
        model = build(input_transform='log')
        x = torch.cat([lam[:, :5].log(), lam[:, -5:].log(), torch.ones(lam.shape[0], 1)], dim=1)
        with torch.no_grad():
            _, cs, _ = model(lam, model_input=None, coeff_only=True)
            for t, mlp in enumerate(model.iterative_mlps):
                self.assertTrue(torch.equal(cs[t], mlp(x)))

    def test_options_need_the_unrescaled_quadratic_step(self):
        with self.assertRaises(AssertionError):
            build(coeff_base='comp_2x6', state_norm='rms')
        with self.assertRaises(AssertionError):
            QuadraticBackbone(T=10, transition='linear', state_norm='exact', coeff_base='comp_2x6')

    def test_load_model_rebuilds_the_options(self):
        lam = spectra()
        with tempfile.TemporaryDirectory() as tmp:
            for kw in ({}, {'coeff_base': 'comp_2x6'}, {'input_transform': 'log'},
                       {'coeff_base': 'comp_2x6', 'input_transform': 'log'}):
                model = build(**kw).eval()                    # float32, as the trained checkpoints
                with torch.no_grad():
                    for mlp in model.iterative_mlps:          # make the network's output nonzero
                        mlp.mlp[-1].weight.normal_(0, 0.01)
                path = os.path.join(tmp, 'quadratic_test.pth')
                torch.save(model.state_dict(), path)
                loaded, _ = load_model(path, 'exact')
                self.assertEqual((loaded.coeff_base, loaded.input_transform),
                                 (kw.get('coeff_base', 'none'), kw.get('input_transform', 'none')))
                model = model.double()
                with torch.no_grad():
                    for a, b in zip(model(lam, model_input=None, coeff_only=True)[1],
                                    loaded(lam, model_input=None, coeff_only=True)[1]):
                        self.assertTrue(torch.equal(a, b))


if __name__ == '__main__':
    unittest.main()
