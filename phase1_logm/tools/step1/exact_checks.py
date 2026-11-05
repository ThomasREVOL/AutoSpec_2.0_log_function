#!/usr/bin/env python
"""Checks of state_norm='exact' before its runs (asked by the head on 4 November).

'exact' (src/model/logm_model.py, run_exact and exact_step) computes the polynomial of state_norm='none', which the
coefficients alone decide, with each block kept as q exp(l) and divided by its own rms after every step, so that
nothing overflows. The step's terms are formed on the scale exp(m), m = max(0, l_1, l_2, l_3), where every factor
is at most 1. Checks:
  1. 'exact' equals 'none' in float64: the trained models' coefficients on Part A's held-out spectra (divided by the
     evaluation's norm estimate), on the matrices where 'none' stays finite and nonzero; largest relative difference
     of P over each matrix's largest |P|.
  2. The interior does not matter: Part F's fills (dense_grid.filled, eta = 1, 2, 4: the 5 largest and 5 smallest
     eigenvalues kept, the others replaced) give the same coefficients and, at the same points (a geometric grid of
     GRID points on the interval, masked out of the rms), the same polynomial. 'rms' alongside.
  3. composition_in_quadratic_step.py's hand-set coefficients (the composition of degree 63), not corrected for any
     scale, under 'none', 'exact' and 'rms'; Chebyshev of degree 63 for reference.
  4. float32 forward and backward, no inf or nan: spectra of kappa = 1e6 multiplied by 1.75 (the largest value of
     step 1's random factor): Part A's held-out spectra mapped to 1e6 (dimension 1000), and spectra of sizes 100 and
     500 mapped to 1e6 and padded to 2000 with the mask, as in training. The loss is the trainer's
     (compute_linsolve_loss, loss log_ratio_exp). Models: (a) a fresh model, as initialised (its seven new
     coefficients are zero, so it starts linear), (b) the same with random weights in the last-layer rows of the
     new coefficients, (c) the trained models' networks, (d) random coefficients of the trained models' size
     (normal, per step and coefficient, with the standard deviation of the models' coefficients), as leaves.
     'none' and 'rms' alongside.
The trainer's smoke run is not here (see sessions/HANDOFF.md).

    python phase1_logm/tools/step1/exact_checks.py --models DIR ... [--out MD]

Writes phase1_logm/results/step1_exact_checks.md.
"""
import argparse
import datetime
import math
import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
from model.logm_model import COEFF_NAMES, QuadraticBackbone, run_exact, run_recurrence  # noqa: E402
from utils.cheb_utils import chebyshev_iteration  # noqa: E402
from utils.logm_utils import pad_to, padding_mask  # noqa: E402
from utils.train_utils import compute_linsolve_loss  # noqa: E402
import matrix_product_baselines as M  # noqa: E402
import condition_number as C  # noqa: E402
from dense_grid import filled  # noqa: E402

T = 10
GRID = 1000
FILLS = [1, 2, 4]
FACTOR = 1.75
KAPPA = 1e6
LOSS_ARGS = types.SimpleNamespace(loss='log_ratio_exp', normalize='max', cond_eps=1e-8, cond_relative='True')

HYPOTHESES = [
    "The head's, written before the checks and the runs (4 November). By construction the interior fills change "
    "nothing: a check of the implementation, not a finding. Small kappa improves, because coefficients that build the "
    "compositions now exist as functions of lambda_min and lambda_max alone: fewer failures against the floored "
    "1024-term series than the rms models' 5.0 to 6.4%. Large kappa: Part F shows that the rms models' polynomial is "
    "good on the whole interval, so 10-product polynomials above 5 x 3 exist; whether the network finds them without "
    "the scales is open. A gain that holds means rms was not needed; a gain that drops means the scales carried "
    "information, and the fallback would be to give them to the network. Risk: training may be harder, since the "
    "coefficients must span wider ranges; watch the collapses and the usability.",
    "Code's, written before the runs. Reliability: at least 3 of the 4 seeds usable, with more collapses after "
    "start-up than the rms models (0 or 1), since early in training a change of coefficients now moves the "
    "polynomial's scale exponentially. Quality: from kappa = 3e4 to 1e5 on Part A's draw the exact models score below "
    "the rms models (2285 to 3219) but above the 5 x 3 composition (1477); below kappa = 1e3 they score above the rms "
    "models (90 to 100), and so fail the floored 1024-term series less often. No sign changes at large kappa (Part D's "
    "residuals above 1) beyond those of the rms models.",
]


def coeffs_of(model, lam_s):
    with torch.no_grad():
        return model(lam_s, model_input=None, coeff_only=True)[1]


def with_norm(model, state_norm):
    model.state_norm = state_norm
    return model


# ------------------------------------------------------------------------------------------- 1. exact = none

def check_none(models, lam_s):
    rows = []
    for name, model in models.items():
        cs = coeffs_of(model, lam_s)
        with torch.no_grad():
            P_none, _ = run_recurrence(lam_s, cs, 'none')
            q1, l1, _ = run_exact(lam_s, cs)
        top = P_none.abs().max(dim=1).values
        ok = torch.isfinite(P_none).all(dim=1) & (top > 0) & (top < 1e300)
        P_exact = q1[ok] * torch.exp(l1[ok])
        diff = ('%.1e' % ((P_exact - P_none[ok]).abs().max(dim=1).values / top[ok]).max().item() if ok.any()
                else '- (none overflows on every matrix)')
        rows.append('| %s | %d of %d | %s | %.3g to %.3g |' % (name, int(ok.sum()), lam_s.shape[0], diff,
                                                              l1.min().item(), l1.max().item()))
    return rows


# ------------------------------------------------------------------------------------------- 2. the fills

def polynomial_at(model, lam_s, extra):
    """P at the extra points over its largest |value| there, with the coefficients and the (masked) scales of lam_s;
    and the coefficients."""
    cs = coeffs_of(model, lam_s)
    x = torch.cat([lam_s, extra], dim=1)
    mask = torch.cat([torch.ones_like(lam_s), torch.zeros_like(extra)], dim=1)
    with torch.no_grad():
        P, _ = run_recurrence(x, cs, model.state_norm, True, mask)
    P = P[:, lam_s.shape[1]:]
    return P / P.abs().max(dim=1, keepdim=True).values, cs


def check_fills(models, lam_s):
    lo, hi = lam_s.min(dim=1, keepdim=True).values, lam_s.max(dim=1, keepdim=True).values
    grid = lo * (hi / lo) ** torch.linspace(0, 1, GRID, dtype=lam_s.dtype).unsqueeze(0)
    rows = []
    for name, model in models.items():
        for state_norm in ('exact', 'rms'):
            with_norm(model, state_norm)
            P, cs = polynomial_at(model, lam_s, grid)
            cells = []
            for eta in FILLS:
                Pf, csf = polynomial_at(model, filled(lam_s, eta), grid)
                dc = max((a - b).abs().max().item() for a, b in zip(cs, csf))
                cells.append('%.1e / %.1e' % (dc, (Pf - P).abs().max().item()))
            rows.append('| %s | %s | %s |' % (name, state_norm, ' | '.join(cells)))
        with_norm(model, 'rms')
    return rows


# ------------------------------------------------------------------------------------------- 3. the composition

def composition_coeffs(lam):
    """composition_in_quadratic_step.py's coefficients, as its run without rescaling sets them: two steps per
    doubling, the greedy minimax step of degree 2 on [l, u] (opt_step), X kept in p3 then p2. Shape (B, 13) per step."""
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
    for step in range(1, T + 1):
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


def check_composition(lam):
    lam = lam / lam.max(dim=1, keepdim=True).values
    cs = composition_coeffs(lam)
    rows = ['| Chebyshev, degree 63 (chebyshev_iteration) | %.1f |' % M.score(M.residual_from_e(lam * chebyshev_iteration(lam, 63)), lam).mean()]
    for state_norm in ('none', 'exact', 'rms'):
        P, _ = run_recurrence(lam, cs, state_norm)
        rows.append('| hand-set, not corrected, %s | %.1f |' % (state_norm, M.score(M.residual_from_e(lam * P), lam).mean()))
    return rows


# ------------------------------------------------------------------------------------------- 4. float32

def kappa_sets(seed):
    """kappa = 1e6 times FACTOR: Part A's held-out spectra mapped (dimension 1000), and sizes 100 and 500 mapped and
    padded to 2000 with the mask."""
    lam_a = C.part_a_draw()[640:]
    out = {'dimension 1000, unpadded': (FACTOR * C.power_map(lam_a, KAPPA), None)}
    small = [C.power_map(C.draw(seed + d, 64, d), KAPPA) for d in (100, 500)]
    padded = torch.cat([pad_to(s, 2000) for s in small])
    mask = torch.cat([padding_mask(torch.full((64,), d), 2000, dtype=torch.float64) for d in (100, 500)])
    out['sizes 100 and 500, padded to 2000'] = (FACTOR * padded, mask)
    return {k: (v.float(), m.float() if m is not None else None) for k, (v, m) in out.items()}


def finite_run(model, lam, mask, coeffs=None):
    """Forward and backward in float32 with the trainer's loss: (P finite, loss finite, gradients finite)."""
    model.zero_grad()
    if coeffs is None:
        P, _, _ = model(lam, model_input=None, normalize=True, mask=mask)
        params = [p for p in model.parameters()]
    else:
        coeffs = [c.clone().requires_grad_(True) for c in coeffs]
        P, _ = run_recurrence(lam, coeffs, model.state_norm, True, mask)
        params = coeffs
    loss = compute_linsolve_loss(P, lam, T, LOSS_ARGS)['loss']
    ok_p, ok_l = bool(torch.isfinite(P).all()), bool(torch.isfinite(loss))
    if not ok_l:
        return ok_p, ok_l, False
    loss.backward()
    return ok_p, ok_l, all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in params)


def check_float32(models, sets, seed):
    torch.manual_seed(seed)
    fresh = QuadraticBackbone(T=T, hid_dim=16, input_dim=5, mlp_block='relu_mlp_norm', transition='quadratic')
    lively = QuadraticBackbone(T=T, hid_dim=16, input_dim=5, mlp_block='relu_mlp_norm', transition='quadratic')
    lively.load_state_dict(fresh.state_dict())
    with torch.no_grad():
        for mlp in lively.iterative_mlps:
            mlp.mlp[-1].weight[6:].normal_(0, 0.5)
            mlp.mlp[-1].bias[6:].normal_(0, 0.5)
    trained = {n: m.float() for n, m in models.items()}
    # the trained models' coefficient spread, per step and coefficient, on the first set
    lam0, mask0 = next(iter(sets.values()))
    allc = torch.stack([torch.stack(coeffs_of(m, lam0)) for m in trained.values()])        # (models, T, B, 13)
    sd = allc.transpose(1, 2).reshape(-1, T, len(COEFF_NAMES)).std(dim=0)                 # (T, 13)
    rows = []
    for set_name, (lam, mask) in sets.items():
        g = torch.Generator().manual_seed(seed)
        rand = [sd[t] * torch.randn(lam.shape[0], len(COEFF_NAMES), generator=g) for t in range(T)]
        cases = [('fresh model, as initialised', fresh, None), ('fresh model, new rows random', lively, None)]
        cases += [(n, m, None) for n, m in trained.items()]
        cases += [('random coefficients of the trained models\' size', fresh, rand)]
        for case, model, coeffs in cases:
            cells = []
            for state_norm in ('exact', 'none', 'rms'):
                with_norm(model, state_norm)
                cells.append('%s / %s / %s' % tuple('yes' if x else 'NO' for x in finite_run(model, lam, mask, coeffs)))
            with_norm(model, 'rms')
            rows.append('| %s | %s | %s |' % (set_name, case, ' | '.join(cells)))
    for m in trained.values():
        m.double()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--models', nargs='*', default=[os.path.join(ROOT, 'job_summary', '2026-11-03', 'q1300_nocond')])
    ap.add_argument('--seed', type=int, default=20261104)
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_exact_checks.md'))
    a = ap.parse_args()

    models = {n: m for n, (m, tr) in M.load_models(a.models).items() if tr == 'quadratic'}
    lam = C.part_a_draw()[640:]
    lam_s = M.scaled_by_norm_estimate(lam)

    lines = ['# Checks of state_norm = exact', '',
             'Written by `phase1_logm/tools/step1/exact_checks.py` on %s. Models: %s. See the tool\'s docstring for '
             'the checks.' % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), ', '.join(models)), '',
             '## Hypotheses for the runs with exact, stated before them', ''] + ['- ' + h for h in HYPOTHESES] + [
             '', '## 1. exact equals none (float64)', '',
             'Part A\'s held-out spectra, each model\'s own coefficients. Relative difference: the largest |P_exact - '
             'P_none| over the matrix\'s largest |P_none|, worst matrix; l1 is the log scale of P under exact.', '',
             '| Model | Matrices where none is finite and nonzero | Relative difference | l1 after 10 steps |',
             '|---|---|---|---|']
    lines += check_none(models, lam_s) + ['']
    lines += ['## 2. The interior does not matter', '',
              'Part A\'s held-out spectra; each fill keeps the 5 largest and 5 smallest eigenvalues. Per fill: the '
              'largest difference between the coefficients / the largest difference of P, divided by its largest '
              '|value|, on a geometric grid of %d points of the interval (with the scales of each spectrum\'s own '
              'eigenvalues, the grid masked out).' % GRID, '',
              '| Model | state_norm | ' + ' | '.join('eta = %d' % e for e in FILLS) + ' |', '|---|---|' + '---|' * len(FILLS)]
    lines += check_fills(models, lam_s) + ['']
    lines += ['## 3. The hand-set composition of degree 63', '',
              'composition_in_quadratic_step.py\'s coefficients for no rescaling, on Part A\'s held-out spectra '
              '(lambda_max = 1). Held-out mean score.', '', '| Recurrence | Score |', '|---|---|']
    lines += check_composition(lam) + ['']
    lines += ['## 4. float32, kappa = 1e6, times %.2f' % FACTOR, '',
              'Per state_norm: P finite / loss finite / gradients finite (all entries, all matrices).', '',
              '| Spectra | Model | exact | none | rms |', '|---|---|---|---|---|']
    lines += check_float32(models, kappa_sets(a.seed), a.seed) + ['']

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))
    print('written', a.out)


if __name__ == '__main__':
    main()
