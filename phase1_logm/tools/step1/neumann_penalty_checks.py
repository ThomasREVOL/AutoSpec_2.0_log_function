#!/usr/bin/env python
"""Checks of Oleg's per-matrix penalty against the floored Neumann series (loss log_ratio_exp_neu_<w>, asked by the
head on 4 November) before its runs.

The loss (src/utils/train_utils.py, neumann_rho and compute_linsolve_loss) is log_ratio_exp's L_obj + L_reg
unchanged, plus w * mean over matrices of max(0, 1 - rho)^2, rho = log r / log r_ref: r the trainer's residual
max |1 - lambda P / max(lambda P)|, r_ref = max((1 - lambda_min / lambda_max)^1024, NEU_FLOOR). rho < 1 is worse
than the series, rho < 0 is r > 1. Everything here is in float32, the trainer's precision, with the trainer's
residual (compute_linsolve_loss). Checks:
  1. The floor: the trainer's float32 residual of two exact methods where their true residual is far below
     float32's rounding (kappa from 10 to 100): Chebyshev of degree 124 (chebyshev_iteration on the exact
     interval; the composition of degree 5 x 3 is this polynomial) and the hand-set composition of degree 63
     under state_norm exact (exact_checks.composition_coeffs). Spectra: Part A's held-out ones mapped to kappa =
     10, 30, 60 and 100 and divided by the evaluation's norm estimate (the trainer's held-out evaluation, dimension
     1000), and Part D's training-size spectra with kappa below 100, divided by a norm estimate times the
     training's random factor and padded to 2000 with the mask (the trainer's batches). The floor must be at or
     above the largest of these residuals, so that no float32 method is pushed where it cannot win.
  2. The new loss equals log_ratio_exp plus the penalty, term by term, on a training-like batch.
  3. The penalty is zero on a method that beats the series everywhere: Chebyshev of degree 124 on Part A's
     spectra (both halves, evaluation scaling) and on Part D's training-size set (training scaling, padded).
  4. The gradient is finite where rho < 0: a fresh model under exact with small random new rows (standard
     deviation 0.05; with larger ones the polynomial's values span more than float32's range, so lambda P
     underflows to 0 on part of the spectrum and r = 1 exactly, with no gradient), on a training-like batch and
     on the same spectra mapped to kappa = 1e6 times 1.75.
  5. The weight: on the exact models, the penalty at w = 1 next to L_obj, on Part A's held-out spectra and on
     Part D's training-size set; and the gradient norms of L_obj, L_reg and the penalty on training-like batches
     of 500 (100 per size, padded), since the trainer clips the total at 1.

    python phase1_logm/tools/step1/neumann_penalty_checks.py --models DIR ... [--out MD]

Writes phase1_logm/results/step1_neumann_penalty_checks.md.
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
from model.logm_model import QuadraticBackbone, run_recurrence  # noqa: E402
from utils.cheb_utils import chebyshev_iteration  # noqa: E402
from utils.logm_utils import pad_to, padding_mask  # noqa: E402
from utils.train_utils import NEU_FLOOR, compute_linsolve_loss, neumann_rho  # noqa: E402
import matrix_product_baselines as M  # noqa: E402
import condition_number as C  # noqa: E402
from exact_checks import composition_coeffs  # noqa: E402

T = 10
DIM = 2000                                   # the trainer's padded size
SIZES = [100, 200, 500, 1000, 2000]
PART_D_SEED, PART_D_PER_SIZE = 20261110, 2048
WEIGHT = 1.0
LOSS = 'log_ratio_exp_neu_%g' % WEIGHT
ARGS = types.SimpleNamespace(loss=LOSS, normalize='max', cond_eps=1e-8, cond_relative='True')
CHEB_DEGREE = 124

HYPOTHESES = [
    "The head's, written before the runs (4 November). With w = 1, failures against the floored 1024-term series "
    "fall from 1.9 to 4.4% to below 1% on Part A's draw, at a cost of less than 20% in the kappa = 3e4 to 1e5 band, "
    "with 4 of 4 usable. Alternative: failures barely move. L_obj already puts 51 to 54% of its weight on kappa below "
    "1e2, so a weak small kappa may not be a weighting problem but capacity or input representation; the next "
    "diagnostic would then be training on small kappa only.",
]


def residual(P, S):
    return compute_linsolve_loss(P, S, T, ARGS)['autospec_residual_errors']


def part_d_sizes(per_size=PART_D_PER_SIZE):
    """Part D's training-size set (robustness.py): float64 spectra and their sizes."""
    lam = [C.draw(PART_D_SEED + d, per_size, d) for d in SIZES]
    return lam, torch.cat([torch.full((x.shape[0],), d) for x, d in zip(lam, SIZES)])


def training_batch(lam_by_size, gen):
    """Training scaling (norm estimate times the random factor), padded to DIM, with the mask; float32."""
    S = torch.cat([pad_to(C.training_like_scaled(x, gen), DIM) for x in lam_by_size])
    mask = torch.cat([padding_mask(torch.full((x.shape[0],), x.shape[1]), DIM, dtype=torch.float64) for x in lam_by_size])
    return S.float(), mask.float()


def chunks(n, size=500):
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


# ------------------------------------------------------------------------------------------- 1. the floor

def floor_sets(gen):
    lam_a = C.part_a_draw()[640:]
    sets = {}
    for k in (10, 30, 60, 100):
        sets['Part A held-out, mapped to kappa = %g; evaluation scaling, dimension 1000' % k] = (
            M.scaled_by_norm_estimate(C.power_map(lam_a, k)).float(), None)
    lam, _ = part_d_sizes()
    small = [x[C.kappa_of(x) < 100] for x in lam]
    S, mask = training_batch(small, gen)
    sets['Part D training sizes, kappa below 100 (%s per size); training scaling, padded to %d'
         % (', '.join(str(x.shape[0]) for x in small), DIM)] = (S, mask)
    return sets


def check_floor(gen):
    rows, worst = [], 0.0
    for name, (S, mask) in floor_sets(gen).items():
        S64 = S.double()
        methods = {
            'Chebyshev, degree %d' % CHEB_DEGREE: lambda X, m: chebyshev_iteration(X, CHEB_DEGREE),
            'hand-set composition, degree 63, exact': lambda X, m: run_recurrence(X, composition_coeffs(X), 'exact', True, m)[0],
        }
        for mname, f in methods.items():
            r32 = torch.cat([residual(f(S[c], None if mask is None else mask[c]), S[c]) for c in chunks(S.shape[0])])
            r64 = torch.cat([residual(f(S64[c], None if mask is None else mask[c].double()), S64[c]) for c in chunks(S.shape[0])])
            rounding = r64 < 1e-3 * r32           # where the float32 value is rounding, not the polynomial
            q = r32[rounding]
            if q.numel():
                worst = max(worst, q.max().item())
            rows.append('| %s | %s | %.1e | %d of %d | %s |' % (
                name, mname, r64.max().item(), int(rounding.sum()), S.shape[0],
                '%.2e / %.2e / %.2e' % (q.median().item(), torch.quantile(q.double(), 0.99).item(), q.max().item())
                if q.numel() else '-'))
    return rows, worst


# ------------------------------------------------------------------------------------------- 2. the loss

def check_loss(model, gen):
    lam, _ = part_d_sizes(100)
    S, mask = training_batch(lam, gen)
    with torch.no_grad():
        P, _, _ = model(S, model_input=None, normalize=True, mask=mask)
    old = compute_linsolve_loss(P, S, T, types.SimpleNamespace(**dict(vars(ARGS), loss='log_ratio_exp')))
    new = compute_linsolve_loss(P, S, T, ARGS)
    same = all(torch.equal(old[k], new[k]) for k in ('loss_obj', 'loss_reg', 'autospec_residual_errors'))
    diff = (new['loss'] - (old['loss'] + new['loss_neu_penalty'])).abs().item()
    rho = neumann_rho(new['autospec_residual_errors'], S, T)
    direct = WEIGHT * torch.clamp(1 - rho, min=0).pow(2).mean().item()
    return ['| L_obj, L_reg and r identical under both names | %s |' % ('yes' if same else 'NO'),
            '| loss(%s) - (loss(log_ratio_exp) + penalty) | %.1e |' % (LOSS, diff),
            '| penalty from the loss / recomputed from neumann_rho | %.6g / %.6g |' % (new['loss_neu_penalty'].item(), direct),
            '| batch: matrices, below the series (rho < 1), L_obj, penalty | %d, %d, %.4g, %.4g |'
            % (S.shape[0], int((rho < 1).sum()), new['loss_obj'].item(), new['loss_neu_penalty'].item())]


# ------------------------------------------------------------------------------------------- 3. zero on Chebyshev 124

def check_zero(gen):
    rows = []
    lam_a = C.part_a_draw()
    lam_d, _ = part_d_sizes()
    sets = {'Part A, both halves (1280), evaluation scaling': (M.scaled_by_norm_estimate(lam_a).float(), None),
            'Part D training sizes (10240), training scaling, padded': training_batch(lam_d, gen)}
    for name, (S, mask) in sets.items():
        pen, rho_min, below = 0.0, math.inf, 0
        for c in chunks(S.shape[0]):
            d = compute_linsolve_loss(chebyshev_iteration(S[c], CHEB_DEGREE), S[c], T, ARGS)
            pen += d['loss_neu_penalty'].item() * (c.stop - c.start)
            rho_min = min(rho_min, d['neu_rho'].min().item())
            below += int((d['neu_rho'] < 1).sum())
        rows.append('| %s | %.3g | %d | %.3g |' % (name, pen / S.shape[0], below, rho_min))
    return rows


# ------------------------------------------------------------------------------------------- 4. rho < 0

def check_gradient(gen):
    torch.manual_seed(PART_D_SEED)
    model = QuadraticBackbone(T=T, hid_dim=16, input_dim=5, mlp_block='relu_mlp_norm', transition='quadratic',
                              state_norm='exact')
    with torch.no_grad():
        for mlp in model.iterative_mlps:
            mlp.mlp[-1].weight[6:].normal_(0, 0.05)
            mlp.mlp[-1].bias[6:].normal_(0, 0.05)
    lam, _ = part_d_sizes(100)
    S, mask = training_batch(lam, gen)
    rows = []
    for name, X in (('training-like batch (500)', S), ('the same mapped to kappa = 1e6, times 1.75', None)):
        if X is None:
            real = [C.power_map(x, 1e6) for x in lam]
            X = 1.75 * torch.cat([pad_to(x / x.max(dim=1, keepdim=True).values, DIM) for x in real]).float()
        for term in ('loss', 'loss_neu_penalty'):
            model.zero_grad()
            P, _, _ = model(X, model_input=None, normalize=True, mask=mask)
            d = compute_linsolve_loss(P, X, T, ARGS)
            d[term].backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            finite = all(bool(torch.isfinite(g).all()) for g in grads)
            norm = torch.sqrt(sum((g.double() ** 2).sum() for g in grads)).item()
            rows.append('| %s | %s | %d of %d | %.3g | %.3g | %s | %.3g |' % (
                name, term, int((d['neu_rho'] < 0).sum()), X.shape[0], d['neu_rho'].min().item(), d[term].item(),
                'yes' if finite else 'NO', norm))
    return rows


# ------------------------------------------------------------------------------------------- 5. the weight

def describe(rho, lobj):
    fail = rho < 1
    pen = torch.clamp(1 - rho, min=0) ** 2
    q = torch.quantile(rho[fail].double(), torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)) if fail.any() else None
    return '%.2f%% | %s | %.4g | %.4g | %.2f' % (
        100 * fail.double().mean().item(), '%.2f / %.2f / %.2f' % tuple(q.tolist()) if q is not None else '-',
        lobj.mean().item(), WEIGHT * pen.mean().item(), WEIGHT * pen.mean().item() / lobj.mean().item())


def model_terms(model, S, mask):
    with torch.no_grad():
        out = [compute_linsolve_loss(model(S[c], model_input=None, normalize=True,
                                           mask=None if mask is None else mask[c])[0], S[c], T, ARGS)
               for c in chunks(S.shape[0])]
    return torch.cat([d['neu_rho'] for d in out]), torch.cat([d['loss_obj_list'] for d in out])


def check_weight(models, gen):
    lam_a = C.part_a_draw()[640:]
    S_a = M.scaled_by_norm_estimate(lam_a).float()
    lam_d, sizes = part_d_sizes()
    S_d, mask_d = training_batch(lam_d, gen)
    kappa_d = torch.cat([C.kappa_of(x) for x in lam_d])
    rows, bands = [], []
    for name, model in models.items():
        rho, lobj = model_terms(model, S_a, None)
        rows.append('| %s | Part A held-out (640) | %s |' % (name, describe(rho, lobj)))
        rho, lobj = model_terms(model, S_d, mask_d)
        rows.append('| %s | Part D training sizes (10240) | %s |' % (name, describe(rho, lobj)))
        pen = torch.clamp(1 - rho, min=0) ** 2
        shares = [(pen[(kappa_d >= lo) & (kappa_d < hi)].sum() / pen.sum()).item() for lo, hi in ((0, 1e2), (1e2, 1e3), (1e3, math.inf))]
        bands.append('| %s | %s |' % (name, ' | '.join('%.0f%%' % (100 * s) for s in shares)))
    return rows, bands


def gradient_norms(models, gen, batches=8):
    rows = []
    lam, _ = part_d_sizes(100 * batches)
    for name, model in models.items():
        ratios, norms = {'L_reg': [], 'penalty': []}, []
        for b in range(batches):
            S, mask = training_batch([x[100 * b:100 * (b + 1)] for x in lam], gen)
            g = {}
            for term, key in (('L_obj', 'loss_obj'), ('L_reg', 'loss_reg'), ('penalty', 'loss_neu_penalty'), ('total', 'loss')):
                model.zero_grad()
                P, _, _ = model(S, model_input=None, normalize=True, mask=mask)
                compute_linsolve_loss(P, S, T, ARGS)[key].backward()
                g[term] = torch.sqrt(sum((p.grad.double() ** 2).sum() for p in model.parameters() if p.grad is not None)).item()
            for t in ratios:
                ratios[t].append(g[t] / g['L_obj'])
            norms.append((g['L_obj'], g['total']))
        med = lambda v: torch.tensor(v).median().item()  # noqa: E731
        rows.append('| %s | %.3g | %.3g | %.3g | %.3g |' % (name, med([n[0] for n in norms]), med(ratios['L_reg']),
                                                             med(ratios['penalty']), med([n[1] for n in norms])))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--models', nargs='*', default=[os.path.join(ROOT, 'job_summary', '2026-11-04', 'q1300_exact')])
    ap.add_argument('--seed', type=int, default=20261105)
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_neumann_penalty_checks.md'))
    a = ap.parse_args()

    models = {n: m.float() for n, (m, tr) in M.load_models(a.models).items() if tr == 'quadratic'}
    gen = lambda: torch.Generator().manual_seed(a.seed)  # noqa: E731

    floor_rows, worst = check_floor(gen())
    lines = ['# Checks of the per-matrix penalty against the floored Neumann series', '',
             'Written by `phase1_logm/tools/step1/neumann_penalty_checks.py` on %s. Loss %s; NEU_FLOOR = %.3g = 2^%.2f '
             '(src/utils/train_utils.py). Models: %s. See the tool\'s docstring for the checks; everything is in float32.'
             % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), LOSS, NEU_FLOOR, math.log2(NEU_FLOOR), ', '.join(models)),
             '', '## Hypotheses, stated before the runs', ''] + ['- ' + h for h in HYPOTHESES] + [
             '', '## 1. The floor', '',
             'The trainer\'s float32 residual of two exact methods. Rounding: the matrices whose float64 residual is '
             'below a thousandth of the float32 one; on those, the float32 residual is rounding alone.', '',
             '| Spectra | Method | float64 residual, largest | Rounding | float32 residual there: median / 99th '
             'percentile / largest |', '|---|---|---|---|---|']
    lines += floor_rows
    lines += ['', 'Largest float32 residual where it is rounding alone: %.3g = 2^%.2f. NEU_FLOOR = %.3g is %s it.'
              % (worst, math.log2(worst), NEU_FLOOR, 'at or above' if NEU_FLOOR >= worst else 'BELOW'), '',
              '## 2. The new loss is log_ratio_exp plus the penalty', '',
              'Model %s, a training-like batch (100 per training size, training scaling, padded).' % next(iter(models)),
              '', '| Check | Value |', '|---|---|']
    lines += check_loss(next(iter(models.values())), gen())
    lines += ['', '## 3. Zero on Chebyshev of degree %d (the composition of degree 5 x 3)' % CHEB_DEGREE, '',
              '| Spectra | Penalty (w = 1), mean | Matrices with rho < 1 | Smallest rho |', '|---|---|---|---|']
    lines += check_zero(gen())
    lines += ['', '## 4. The gradient where rho < 0', '',
              'A fresh model under exact with random weights (standard deviation 0.05) in the last-layer rows of the '
              'new coefficients, so that some residuals are above 1. Backward of the whole loss, then of the penalty '
              'alone.', '',
              '| Spectra | Term | Matrices with rho < 0 | Smallest rho | Term value | Gradients finite | Gradient norm |',
              '|---|---|---|---|---|---|---|']
    lines += check_gradient(gen())
    weight_rows, band_rows = check_weight(models, gen())
    lines += ['', '## 5. The weight', '',
              'Per model, float32: the share of matrices below the floored series (rho < 1), rho among those (10th / '
              'median / 90th percentile), the mean of L_obj, the mean of the penalty at w = %g, and their ratio. '
              'Part A\'s held-out spectra are scaled as in the trainer\'s held-out evaluation; Part D\'s training-size '
              'set as in training (random factor, padded).' % WEIGHT, '',
              '| Model | Spectra | rho < 1 | rho there | L_obj | Penalty | Penalty / L_obj |', '|---|---|---|---|---|---|---|']
    lines += weight_rows
    lines += ['', 'Where the penalty comes from, Part D\'s training-size set: share of the penalty by condition number.',
              '', '| Model | kappa below 1e2 | 1e2 to 1e3 | above 1e3 |', '|---|---|---|---|']
    lines += band_rows
    lines += ['', 'Gradient norms with respect to the network\'s parameters on 8 training-like batches of 500 (100 per '
              'size), median over the batches. The trainer clips the total gradient at norm 1.', '',
              '| Model | L_obj | L_reg / L_obj | Penalty / L_obj | Total |', '|---|---|---|---|---|']
    lines += gradient_norms(models, gen())

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('written', a.out)


if __name__ == '__main__':
    main()
