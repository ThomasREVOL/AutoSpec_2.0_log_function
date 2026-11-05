#!/usr/bin/env python
"""The learned polynomial on a dense grid of its interval (Part F of the step 1 baselines, asked by the head on
4 November).

Above kappa = 3e4 the models trained without the cond penalty score above the best composition at 10 products
(degree 5 x 3) at the eigenvalues. Is that a property of the polynomial on the whole interval, or of where the
eigenvalues sit? The second is possible for two reasons: the network sees only the 5 largest and 5 smallest
eigenvalues, and the rms rescaling divides the state after every step by its root mean square over all the
eigenvalues, so the polynomial applied depends on the whole spectrum.

For each model and spectrum (divided by the evaluation's norm estimate, as in Part A), the coefficients and every
step's scale are the ones computed from the real spectrum. The polynomial they define is evaluated by the same
recurrence (run_recurrence, src/model/logm_model.py) on the eigenvalues plus added points, with a mask that keeps
the added points out of the rms, so the scales stay the real spectrum's (checked: x P(x) at the eigenvalues is
unchanged). Residuals, all with the trainer's formula max |1 - x P(x) / max x P(x)| over a set of points:
  - at the eigenvalues: the trainer's residual;
  - on the interval [lambda_min, lambda_max]: the eigenvalues, a geometric grid of GRID points and the NODES
    Chebyshev nodes of the interval. x P(x) has degree 1025, and a polynomial of degree m is at most
    1 / cos(m pi / (2 NODES)) times its largest value at the nodes (Ehlich and Zeller), 1.003 here; so this is,
    to that factor, the residual of the worst spectrum inside the interval for this polynomial;
  - extended below, on [lambda_min / 2, lambda_max]: the same points plus the same grids on [lambda_min / 2,
    lambda_min): the residual if the smallest eigenvalue were up to twice smaller than the one the coefficients
    were computed for.
A third measure changes the spectrum and keeps the network's input: the 5 largest and 5 smallest eigenvalues kept,
the others replaced by a fill between them, lambda = top (bottom / top)^(t^eta) for t evenly spaced in (0, 1), the
generator's shape (src/utils/generate_eigenspectrum.py, make_spectrum) without its blend and jitter. eta = 1 is a
geometric fill; the generator draws eta between 2 and 4, which puts most eigenvalues near lambda_max. The
coefficients are the same (checked), the scales are the fill's, and the residual is at the fill's eigenvalues.
Since the fill's eigenvalues lie inside the interval, the residual they would get with the real spectrum's scales
is at most the interval residual: any loss beyond it comes from the scales.
The composition of degree 5 x 3 is Chebyshev of degree 124 on the exact interval: 1 - x P(x) = T_125(y(x)) /
T_125(y0), y(x) = (lambda_max + lambda_min - 2x) / (lambda_max - lambda_min), y0 = y(0). Since 125 is odd, its
residual on the interval equals its residual at the eigenvalues (checked); below lambda_min, 1 - x P(x) stays
between 0 and 1.

Scores as in Part A: log(residual) / (10 log(1 - 1/kappa)), kappa of the real spectrum; a residual above 1 gives
a negative score. Spectra: the held-out half of Part A's draw, by kappa band; Part C's sets at 1e5, 3e5 and 1e6
(mapped: the same 640 spectra mapped by lambda -> lambda^q; natural: the generator's own at dimension 2000, within
a factor 10^0.25 of the target, drawn with Part C's seed).

The hypotheses, stated before the run, are in HYPOTHESES below and at the top of the report.

    python phase1_logm/tools/step1/dense_grid.py [--models DIR ...] [--seed 20261103] [--out MD]

Writes phase1_logm/results/step1_dense_grid.md, and every matrix's numbers to --csv (default
job_summary/<today>/step1_dense_grid.csv, ignored by git).
"""
import argparse
import csv
import datetime
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
from model.logm_model import run_recurrence  # noqa: E402
import matrix_product_baselines as M  # noqa: E402
import condition_number as C  # noqa: E402

GRID = 10000
NODES = 20000
KEEP = 5                      # the network's input: the 5 largest and the 5 smallest eigenvalues
COMP = 125                    # the composition of degree 5 x 3: 1 - x P(x) = T_125(y(x)) / T_125(y0)
FILLS = [1, 2, 4]             # eta of the fills: geometric, and the generator's two ends
BANDS = [(0, 1e3), (1e3, 1e4), (1e4, 3e4), (3e4, 1e5)]
TARGETS = [1e5, 3e5, 1e6]
CHUNK = 16

HYPOTHESES = [
    "Code's, written before the run. The gain is the polynomial's, not the positions': the spectra are dense on a "
    "log scale (on Part A's held-out draw the largest gap between consecutive eigenvalues is a median 1.3% of "
    "log kappa, 2.0% at the 90th percentile), which leaves a degree-1024 polynomial little room to be small only at "
    "the eigenvalues. So the score on the interval is within 20% of the score at the eigenvalues in every set, and "
    "above kappa = 3e4 the models stay above the 5 x 3 composition on the interval wherever they are above it at the "
    "eigenvalues.",
    "The geometric fill changes the score by less than 20%: the rms scales depend on the interior, but only through "
    "one number per step.",
    "Below lambda_min the models do worse than the composition, whose x P(x) stays between 0 and 1 there, and some "
    "have a residual above 1 on [lambda_min / 2, lambda_max] (x P(x) changes sign below lambda_min).",
    "What the run can test: all three. The points resolve a polynomial of degree 1025 to 0.3% (the nodes) and show "
    "where it is worst; the fill keeps the network's input exactly, so only the scales and the positions change. It "
    "cannot say why the polynomial is good, nor whether a model trained on other spectra would behave the same.",
    "Added after a smoke test on 16 spectra and the geometric fill on Part A's 640, before the other fills were run "
    "and before the models trained with the cond penalty were added: the geometric fill (eta = 1) breaks the new "
    "models (a residual above 1 on 258 of the 343 matrices from kappa = 1e3 to 1e4 and on all 227 above 1e4), which "
    "refutes the second hypothesis. The generator draws eta between 2 and 4: on Part A's draw 41% of the eigenvalues "
    "lie in the top tenth of the log range and 3% in the bottom tenth, so a geometric interior is outside the "
    "training family. Hypothesis: within the family the fill keeps the score within 20% (eta = 2 and 4, the "
    "family's ends); the models trained with the cond penalty, whose polynomials are lower in score, break less "
    "under the geometric fill.",
    "Added on 4 November by Code, before the run on the models trained with state_norm exact (\"exact\" in their "
    "names, listed first; their hypotheses are in step1_exact_checks.md). Under exact the scales change only "
    "rounding, so a fill gives the same polynomial (step1_exact_checks.md, check 2) at the fill's eigenvalues, which "
    "lie in the interval: here a check on the trained models, whose fill score must be at least their interval "
    "score. The exact polynomial is as good on the interval as at the eigenvalues (median interval / eigenvalue ratio "
    "at least 0.95 in every set), and above kappa = 3e4 the share of matrices above the 5 x 3 composition is the "
    "same on the interval as at the eigenvalues, within 3 points; on [lambda_min / 2, lambda_max], residuals above "
    "1 on no more matrices than the rms models trained without the penalty.",
]


def points(lo, hi, nodes=NODES):
    """GRID geometric points and the Chebyshev nodes of [lo, hi], per spectrum; lo, hi: (B, 1)."""
    t = torch.linspace(0, 1, GRID, dtype=lo.dtype).unsqueeze(0)
    k = torch.arange(1, nodes + 1, dtype=lo.dtype).unsqueeze(0)
    cheb = (hi + lo) / 2 - (hi - lo) / 2 * torch.cos((2 * k - 1) * math.pi / (2 * nodes))
    return torch.cat([lo * (hi / lo) ** t, cheb], dim=1)


def polynomial_at(model, lam_s, extra):
    """x P(x) at the eigenvalues lam_s and at the extra points, with the coefficients and scales of lam_s alone."""
    with torch.no_grad():
        _, coeffs, _ = model(lam_s, model_input=None, coeff_only=True)
        x = torch.cat([lam_s, extra], dim=1)
        mask = torch.cat([torch.ones_like(lam_s), torch.zeros_like(extra)], dim=1)
        P, _ = run_recurrence(x, coeffs, model.state_norm, True, mask)
    return x * P, coeffs


def filled(lam_s, eta):
    """The KEEP largest and KEEP smallest eigenvalues kept, the others replaced by top (bottom / top)^(t^eta)."""
    n = lam_s.shape[1]
    top, bottom = lam_s[:, KEEP - 1:KEEP], lam_s[:, n - KEEP:n - KEEP + 1]
    t = torch.linspace(0, 1, n - 2 * KEEP + 2, dtype=lam_s.dtype)[1:-1].unsqueeze(0)
    return torch.cat([lam_s[:, :KEEP], top * (bottom / top) ** (t ** eta), lam_s[:, n - KEEP:]], dim=1)


def composition_delta(x, lo, hi):
    return M.cheb_T(COMP, (hi + lo - 2 * x) / (hi - lo)) / M.cheb_T(COMP, (hi + lo) / (hi - lo))


def composition(lam_raw):
    """The composition's residuals per spectrum: at the eigenvalues, on the interval, extended below; and the
    largest |log| difference at the eigenvalues from Part A's pe_delta (a check)."""
    lam_s = M.scaled_by_norm_estimate(lam_raw)
    out = {'eig': [], 'int': [], 'ext': []}
    worst = 0.0
    for ls in lam_s.split(CHUNK):
        n = ls.shape[1]
        lo, hi = ls.min(dim=1, keepdim=True).values, ls.max(dim=1, keepdim=True).values
        inside = points(lo, hi)
        x = torch.cat([ls, inside, points(lo / 2, lo)], dim=1)
        d = composition_delta(x, lo, hi)
        out['eig'].append(M.residual_from_delta(d[:, :n]))
        out['int'].append(M.residual_from_delta(d[:, :n + inside.shape[1]]))
        out['ext'].append(M.residual_from_delta(d))
        ref = M.residual_from_delta(M.pe_delta(ls, [5] * 3))
        worst = max(worst, (torch.log(out['eig'][-1]) - torch.log(ref)).abs().max().item())
    return {k: torch.cat(v) for k, v in out.items()}, worst


def measure(model, lam_raw):
    """The model's residuals per spectrum, where its worst interval point lies, and the checks."""
    lam_s = M.scaled_by_norm_estimate(lam_raw)
    out = {k: [] for k in ['eig', 'int', 'ext', 'where'] + ['fill_%d' % eta for eta in FILLS]}
    checks = {'mask': 0.0, 'fill_coeffs': 0.0}
    for ls in lam_s.split(CHUNK):
        n = ls.shape[1]
        lo, hi = ls.min(dim=1, keepdim=True).values, ls.max(dim=1, keepdim=True).values
        inside = points(lo, hi)
        extra = torch.cat([inside, points(lo / 2, lo)], dim=1)
        e, coeffs = polynomial_at(model, ls, extra)
        m = n + inside.shape[1]
        out['eig'].append(M.residual_from_e(e[:, :n]))
        out['int'].append(M.residual_from_e(e[:, :m]))
        out['ext'].append(M.residual_from_e(e))
        # where the interval's worst point lies: 0 at or below the 5th smallest eigenvalue (what the network sees at
        # the bottom), 2 at or above the 5th largest, 1 between
        ei = e[:, :m]
        dev = (1 - ei / ei.abs().max(dim=1, keepdim=True).values).abs()
        xw = torch.cat([ls, inside], dim=1).gather(1, dev.argmax(dim=1, keepdim=True)).squeeze(1)
        out['where'].append(torch.where(xw <= ls[:, n - KEEP], 0, torch.where(xw >= ls[:, KEEP - 1], 2, 1)))
        with torch.no_grad():
            p, _, _ = model(ls, model_input=None, normalize=True)
        checks['mask'] = max(checks['mask'], ((e[:, :n] - ls * p).abs().max(dim=1).values
                                              / (ls * p).abs().max(dim=1).values).max().item())
        for eta in FILLS:
            f = filled(ls, eta)
            ef, fcoeffs = polynomial_at(model, f, f[:, :0])
            out['fill_%d' % eta].append(M.residual_from_e(ef))
            checks['fill_coeffs'] = max(checks['fill_coeffs'], max((a - b).abs().max().item() for a, b in zip(coeffs, fcoeffs)))
    return {k: torch.cat(v) for k, v in out.items()}, checks


def node_check(model, lam_raw, num=CHUNK):
    """The interval residual with NODES and with 4 NODES nodes, on the first num spectra: largest ratio."""
    ls = M.scaled_by_norm_estimate(lam_raw[:num])
    lo, hi = ls.min(dim=1, keepdim=True).values, ls.max(dim=1, keepdim=True).values
    r = [M.residual_from_e(polynomial_at(model, ls, points(lo, hi, k))[0]) for k in (NODES, 4 * NODES)]
    return (r[1] / r[0]).max().item()


def mean(x):
    return '%.1f' % x.mean().item() if x.numel() else '-'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--models', nargs='*', default=[os.path.join(ROOT, 'job_summary', '2026-11-03', 'q1300_nocond')])
    ap.add_argument('--seed', type=int, default=20261103, help="Part C's seed, for its natural spectra")
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_dense_grid.md'))
    ap.add_argument('--csv', default=os.path.join(ROOT, 'job_summary', datetime.date.today().isoformat(), 'step1_dense_grid.csv'))
    a = ap.parse_args()

    models = {n: m for n, (m, tr) in M.load_models(a.models).items() if tr == 'quadratic'}
    for n, model in models.items():
        assert model.state_norm in ('rms', 'exact'), '%s: the mask keeps points out of the scale only for rms and exact' % n
    lam_a = C.part_a_draw()
    lam_a = lam_a[lam_a.shape[0] // 2:]
    kap_a = C.kappa_of(lam_a)
    pool = C.draw(a.seed + 2, C.NATURAL_DRAW, 2000)            # Part C's natural spectra of dimension 2000
    kap_p = C.kappa_of(pool)
    sets = [("Part A's draw, kappa %s" % C.band_name(lo, hi), lam_a[(kap_a >= lo) & (kap_a < hi)]) for lo, hi in BANDS]
    sets += [('mapped to %s' % C.target_label(t), C.power_map(lam_a, t)) for t in TARGETS]
    sets += [('natural, about %s' % C.target_label(t), pool[(kap_p >= t * 10 ** -0.25) & (kap_p < t * 10 ** 0.25)])
             for t in TARGETS]
    sets = [(name, lam) for name, lam in sets if lam.shape[0]]

    comp, comp_check = {}, 0.0
    for name, lam in sets:
        comp[name], w = composition(lam)
        comp_check = max(comp_check, w)
    comp_int_eig = max((comp[n]['int'] / comp[n]['eig']).max().item() for n, _ in sets)

    res, checks, csv_rows = {}, {'mask': 0.0, 'fill_coeffs': 0.0}, []
    for mname, model in models.items():
        for name, lam in sets:
            r, c = measure(model, lam)
            res[(mname, name)] = r
            for k in checks:
                checks[k] = max(checks[k], c[k])
            kap = C.kappa_of(lam)
            for i in range(lam.shape[0]):
                csv_rows.append([mname, name, i, lam.shape[1], '%.6g' % kap[i].item()]
                                + ['%.6e' % r[k][i].item() for k in ['eig', 'int', 'ext'] + ['fill_%d' % eta for eta in FILLS]]
                                + ['%.6e' % comp[name][k][i].item() for k in ('eig', 'ext')]
                                + [('bottom', 'interior', 'top')[int(r['where'][i])]])
    hardest = sets[-1][1] if 'natural' in sets[-1][0] else sets[len(BANDS) - 1][1]
    node_ratio = max(node_check(model, hardest) for model in models.values())

    lines = ['# Step 1: the learned polynomial on its whole interval', '',
             'Written by `phase1_logm/tools/step1/dense_grid.py` on %s. Models: %s. Scores as in '
             '`step1_matrix_product_baselines.md` (eigenvalue level, float64); see the tool\'s docstring for the points '
             'and the measures.' % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), ', '.join(models)), '',
             '## Hypotheses, stated before the run', ''] + ['- ' + h for h in HYPOTHESES] + ['']
    lines += ['## Checks', '',
              '- x P(x) at the eigenvalues, with the added points masked out of the rms, against the model\'s own '
              'forward pass: largest relative difference %.1e.' % checks['mask'],
              '- The fill keeps the network\'s input: largest difference between the coefficients %.1e.' % checks['fill_coeffs'],
              '- The composition by T_125 against Part A\'s pe_delta at the eigenvalues: largest |log residual '
              'difference| %.1e; its interval residual over its eigenvalue residual: at most %.6f.' % (comp_check, comp_int_eig),
              '- The interval residual with %d nodes against %d, on %d spectra of "%s": largest ratio %.6f.'
              % (4 * NODES, NODES, CHUNK, sets[-1][0] if 'natural' in sets[-1][0] else sets[len(BANDS) - 1][0], node_ratio), '']

    lines += ['## On the interval', '',
              'Mean scores. "Interval / eigenvalues" is the median over the matrices of the score on the interval over '
              'the score at the eigenvalues (1 = the polynomial is as good everywhere between the eigenvalues). "Above '
              '5 x 3" is the share of the matrices on which the model scores above the composition, at the eigenvalues '
              'and on the interval (the composition\'s score is the same on both). "Worst point" is where the interval '
              'residual is reached: at or below the 5th smallest eigenvalue, between, or at or above the 5th largest '
              '(shares of the matrices).', '']
    head = ('| Spectra | Matrices | Model: eigenvalues | interval | interval / eigenvalues | 5 x 3 | Above 5 x 3: '
            'eigenvalues | interval | Worst point: bottom / between / top |')
    for mname in models:
        lines += ['**%s**' % mname, '', head, '|---|---|---|---|---|---|---|---|---|']
        for name, lam in sets:
            r, c = res[(mname, name)], comp[name]
            s = {k: M.score(r[k], lam) for k in ('eig', 'int')}
            sc = M.score(c['eig'], lam)
            w = [100 * (r['where'] == j).double().mean().item() for j in range(3)]
            lines.append('| %s | %d | %s | %s | %.2f | %s | %.0f%% | %.0f%% | %.0f / %.0f / %.0f |' % (
                name, lam.shape[0], mean(s['eig']), mean(s['int']), (s['int'] / s['eig']).median().item(), mean(sc),
                100 * (s['eig'] > sc).double().mean().item(), 100 * (s['int'] > sc).double().mean().item(), *w))
        lines += ['']

    lines += ['## The fills, and below the interval', '',
              'Mean scores. The fills keep the network\'s input (the 5 largest and 5 smallest eigenvalues) and replace the '
              'others by top (bottom / top)^(t^eta): eta = 1 is geometric, 2 and 4 are the generator\'s ends. Below: the '
              'interval extended to [lambda_min / 2, lambda_max], with the real spectrum\'s coefficients and scales (kappa '
              'of the real spectrum, so a score below the interval\'s means a loss below lambda_min). "Residual above 1": '
              'the matrices on which x P(x) changes sign.', '']
    fill_head = ' | '.join('fill, eta = %d' % eta for eta in FILLS)
    for mname in models:
        lines += ['**%s**' % mname, '',
                  '| Spectra | Model: eigenvalues | %s | Residual above 1: %s | Below: model | residual above 1 | 5 x 3 |'
                  % (fill_head, ' | '.join('eta = %d' % eta for eta in FILLS)),
                  '|---|---|' + '---|' * (2 * len(FILLS)) + '---|---|---|']
        for name, lam in sets:
            r = res[(mname, name)]
            fills = ['fill_%d' % eta for eta in FILLS]
            lines.append('| %s | %s | %s | %s | %s | %d | %s |' % (
                name, mean(M.score(r['eig'], lam)), ' | '.join(mean(M.score(r[k], lam)) for k in fills),
                ' | '.join(str(int((r[k] > 1).sum())) for k in fills), mean(M.score(r['ext'], lam)),
                int((r['ext'] > 1).sum()), mean(M.score(comp[name]['ext'], lam))))
        lines += ['']

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    os.makedirs(os.path.dirname(a.csv), exist_ok=True)
    with open(a.csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['model', 'set', 'matrix', 'size', 'kappa', 'residual_eigenvalues', 'residual_interval',
                    'residual_extended_below'] + ['residual_fill_eta_%d' % eta for eta in FILLS]
                   + ['composition_5x3_residual_eigenvalues', 'composition_5x3_residual_extended_below', 'worst_interval_point'])
        w.writerows(csv_rows)
    print('\n'.join(lines))
    print('written', a.out)


if __name__ == '__main__':
    main()
