#!/usr/bin/env python
"""Step 1's speedup by condition number (meeting of 3 November, point 2; Part C of
sessions/tasks/2026-11-03_step1_baselines.md).

Measures, methods and counting as in matrix_product_baselines.py (Part A), at the eigenvalue level in float64.
kappa = lambda_max / lambda_min. Three parts:
  1. Part A's test draw (640 held-out spectra, dimension 1000) by kappa band: each method's mean score, and the
     trained models' speedup, their score over Chebyshev's of degree 10 (the trainer's reference) and over the
     Polar Express-style composition of degree 5 x 3 (the best composition at the same 10 products, Part A).
  2. Prescribed kappa: the same 640 spectra mapped by lambda -> lambda^q, q = log(kappa_target) / log(kappa),
     which keeps lambda_max = 1 and the spectrum's shape on a log scale, and gives kappa_target exactly; at
     1e3, 1e4, 1e5 and 1e6. Checked against natural spectra of about the same kappa (within a factor 10^0.25):
     from the generator at dimension 1000 for 1e3 and 1e4, at dimension 2000 for 1e5 and 1e6.
  3. The weighting: on training-like spectra (the generator at each training size, 1000 each, as the trainer
     keeps 1000 per size; each divided by a sketched norm estimate with the trainer's random factor in
     [1/1.75, 1.75]), each kappa band's share of the matrices and of L_obj, the trainer's objective term
     clamp(T log(1 - lambda_min/lambda_max) / log(residual), 0) = 1 / score (src/utils/train_utils.py, line
     106). The share of L_obj is also the band's share of the gradient of L_obj with respect to log(score).
The training range of kappa is measured on the same training-like spectra; above its maximum is out of
distribution.

Every draw reseeds the generator and its Sobol engine (src/utils/generate_eigenspectrum.py seeds both at 42
on import, and the trainer draws its training spectra from that state), so no spectrum here repeats a
training draw. Part A's draw is the exception, kept for comparison with Part A.

The hypotheses, stated before the run, are in HYPOTHESES below and at the top of the report.

    python phase1_logm/tools/step1/condition_number.py [--models DIR ...] [--seed 20261103] [--out MD]

Writes phase1_logm/results/step1_condition_number.md, and every matrix's numbers to --csv (default
job_summary/<today>/step1_condition_number.csv, ignored by git: about 20 MB).
"""
import argparse
import csv
import datetime
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import utils.generate_eigenspectrum as ges  # noqa: E402
from model.model import aq_norm  # noqa: E402
from utils.cheb_utils import chebyshev_iteration  # noqa: E402
import matrix_product_baselines as M  # noqa: E402

T = M.T
SIZES = [100, 200, 500, 1000, 2000]
PER_SIZE = 1000
TARGETS = [1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6]
NATURAL_DRAW = 5120
BANDS = [(0, 1e2), (1e2, 1e3), (1e3, 1e4), (1e4, 1e5), (1e5, 1e6), (1e6, math.inf)]
RANDPERM = 1.75

HYPOTHESES = [
    "The quadratic arm's speedup over Chebyshev of degree 10 grows with kappa (Part A: about 4, 9 and 21 times in "
    "the bands below 1e3, 1e3 to 1e4 and 1e4 to 1e5) and keeps growing to 1e5; at 1e6, the edge of the training "
    "range, it may stop. Its fraction of the optimum at 10 products also grows with kappa.",
    "Chebyshev of degree 10 and the composition depend almost only on kappa, so mapped and natural spectra of the "
    "same kappa give scores within about 10% for them; for the models the difference may be larger.",
    "The well-conditioned matrices carry a larger share of L_obj than of the matrices (Oleg's suspicion), by a "
    "factor of 3 or more for kappa below 1e3, since their scores are several times lower.",
    "Added on 4 November by the head, before the rerun with the models trained without the cond penalty (loss "
    "log_ratio_exp, listed first): without the penalty, the decline past kappa = 3e4 and the collapse above 1e5 "
    "disappear (under it, the loss balance of `step1_loss_balance.md` predicted a zero score at kappa = 1.2e5); the "
    "new models stay above the composition of degree 5 x 3 from 3e4 up to 1e6. (The first run compared the models "
    "with the composition of degree 2 x 6, called the optimum at 10 products; Part A's search shows that 5 x 3 is "
    "the best composition at that cost, so the comparison now uses it.)",
    "Added on 4 November by Code, before the rerun with the models trained with state_norm exact (\"exact\" in their "
    "names, listed first; their hypotheses are in step1_exact_checks.md). Under exact the polynomial depends only on "
    "the 10 eigenvalues the network sees, and Part F found the rms models' polynomials as good on the whole interval "
    "as at the eigenvalues. So the exact models stay above the 5 x 3 composition from 3e4 to 1e6 on both kinds of "
    "spectra, about 4 to 5 times it at natural 1e6 like the rms models; none falls below it on mapped spectra at 1e6 "
    "(the rms seed 8000: 0.58 times it); and from 1e5 each exact model's mapped ratio is within 20% of its natural "
    "one.",
]



def draw(seed, num, dim):
    """num spectra of dimension dim from the trainer's generator, with both of its random sources reseeded."""
    ges.GEN.manual_seed(seed)
    ges._SOBOL_ENGINE = torch.quasirandom.SobolEngine(dimension=5, scramble=True, seed=seed)
    torch.manual_seed(seed)
    return ges.generate_linsolve(num_batches=1, batch_size=num, dim=dim, dtype=torch.float64).view(-1, dim)


def part_a_draw():
    """Part A's spectra (matrix_product_baselines.test_spectra), drawn from the generator's state on import."""
    ges.GEN.manual_seed(ges.SEED)
    ges._SOBOL_ENGINE = torch.quasirandom.SobolEngine(dimension=5, scramble=True, seed=ges.SEED)
    return M.test_spectra(0)


def kappa_of(lam):
    return lam.max(dim=1).values / lam.min(dim=1).values


def power_map(lam, target):
    q = math.log(target) / torch.log(kappa_of(lam))
    return lam ** q.unsqueeze(1)


def training_like_scaled(lam, gen):
    """Divided by a sketched norm estimate (fresh sketches per chunk of 100, as the trainer's per batch) times
    the trainer's random factor (aq_2_randperm)."""
    n, out = lam.shape[1], []
    for chunk in lam.split(100):
        b = chunk.shape[0]
        proj = (torch.randn(n, M.SKETCH_DIM, generator=gen, dtype=torch.float64) / np.sqrt(M.SKETCH_DIM)).expand(b, -1, -1)
        theta = (torch.randn(n, 4 * M.SKETCH_DIM, generator=gen, dtype=torch.float64) / np.sqrt(4 * M.SKETCH_DIM)).expand(b, -1, -1)
        norm = aq_norm(chunk, proj, theta)
        scales = torch.rand(b, generator=gen, dtype=torch.float64) * (RANDPERM - 1) + 1
        invert = torch.rand(b, generator=gen) < 0.5
        scales[invert] = 1 / scales[invert]
        out.append(chunk / (norm * scales).unsqueeze(1))
    return torch.cat(out)


def methods_residuals(lam, models):
    """Residual per matrix for the references and the models (their input: lam divided by the evaluation's
    norm estimate, as in Part A)."""
    out = {
        'Chebyshev, degree 10 (the trainer\'s reference, 9 products)': M.residual_from_e(lam * chebyshev_iteration(lam, 10)),
        'Chebyshev, Paterson-Stockmeyer, degree 36 (10 products)': M.residual_from_e(lam * chebyshev_iteration(lam, 36)),
        'Newton-Schulz, 6 steps (10 products)': M.residual_from_delta(M.ns_delta(lam, 6)),
        'Polar Express-style, degree 2 x 6 (10 products)': M.residual_from_delta(M.pe_delta(lam, [2] * 6)),
        'Polar Express-style, degree 5 x 3 (10 products)': M.residual_from_delta(M.pe_delta(lam, [5] * 3)),
        'Neumann series, 1024 terms (18 products)': M.residual_from_delta(M.ns_delta(lam, 10)),
        'Chebyshev, degree 1023 (the composition, 18 products)': M.residual_from_delta(M.pe_delta(lam, [2] * 10)),
    }
    lam_scaled = M.scaled_by_norm_estimate(lam)
    for name, (model, _) in models.items():
        out[name] = M.model_residuals(model, lam_scaled, torch.float64)
    return out


CHEB = 'Chebyshev, degree 10 (the trainer\'s reference, 9 products)'
OPT = 'Polar Express-style, degree 5 x 3 (10 products)'


def band_masks(kappa):
    return [(kappa >= lo) & (kappa < hi) for lo, hi in BANDS]


def target_label(t):
    m, e = ('%.0e' % t).split('e')
    return '%se%d%s' % (m, int(e), ' (edge)' if t >= 1e6 else '')


def band_name(lo, hi):
    return '%s to %s' % ('%.0e' % lo if lo else '0', '%.0e' % hi if hi < math.inf else 'inf')


def mean_or_dash(x, mask, digits=1):
    return ('%.' + str(digits) + 'f') % x[mask].mean().item() if mask.any() else '-'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--models', nargs='*', default=[os.path.join(ROOT, 'job_summary', '2026-11-02', 'inference_ckpts')])
    ap.add_argument('--seed', type=int, default=20261103)
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_condition_number.md'))
    ap.add_argument('--csv', default=os.path.join(ROOT, 'job_summary', datetime.date.today().isoformat(), 'step1_condition_number.csv'))
    a = ap.parse_args()

    models = M.load_models(a.models)
    model_names = list(models)
    csv_rows = []
    lines = ['# Step 1 by condition number', '',
             'Written by `phase1_logm/tools/step1/condition_number.py` on %s, seed %d. Scores as in '
             '`step1_matrix_product_baselines.md` (held-out means, eigenvalue level, float64); kappa = lambda_max / '
             'lambda_min.' % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), a.seed), '',
             '## Hypotheses, stated before the run', '']
    lines += ['- ' + h for h in HYPOTHESES] + ['']

    # ---- the training range, from training-like spectra
    gen = torch.Generator().manual_seed(a.seed)
    train = {d: draw(a.seed + d, PER_SIZE, d) for d in SIZES}
    train_kappa = {d: kappa_of(lam) for d, lam in train.items()}
    kmax = max(k.max().item() for k in train_kappa.values())
    lines += ['## The training range', '',
              'Training-like spectra, %d at each training size (the trainer keeps 1000 per size):' % PER_SIZE, '',
              '| Size | kappa: min | median | 99th percentile | max |', '|---|---|---|---|---|']
    for d in SIZES:
        k = train_kappa[d]
        lines.append('| %d | %.3g | %.3g | %.3g | %.3g |' % (d, k.min(), k.median(), torch.quantile(k, 0.99), k.max()))
    lines += ['', 'Above about %.2g the spectra are out of the training distribution; the 1e6 band is the edge of the '
              'training range (only the largest training size reaches it).' % kmax, '']

    # ---- 1. Part A's draw by band
    lam_a = part_a_draw()
    lam_a = lam_a[lam_a.shape[0] // 2:]
    res_a = methods_residuals(lam_a, models)
    kap_a = kappa_of(lam_a)
    sc_a = {n: M.score(r, lam_a) for n, r in res_a.items()}
    masks = band_masks(kap_a)
    used = [i for i, m in enumerate(masks) if m.any()]
    head = '| Method | ' + ' | '.join(band_name(*BANDS[i]) for i in used) + ' |'
    sep = '|---|' + '---|' * len(used)
    lines += ['## 1. Part A\'s test draw, by condition number', '',
              'Held-out half of Part A\'s draw (640 spectra, dimension 1000). Mean score:', '', head, sep,
              '| (matrices) | ' + ' | '.join(str(int(masks[i].sum())) for i in used) + ' |']
    lines += ['| %s | %s |' % (n, ' | '.join(mean_or_dash(s, masks[i]) for i in used)) for n, s in sc_a.items()]
    lines += ['', 'The models\' speedup over Chebyshev of degree 10, and their score over the composition of degree 5 x 3 '
              '(the best composition at 10 products, Part A): ratios of the band means; in brackets, the share of the '
              'band\'s matrices on which the model scores above the composition.', '', head.replace('Method', 'Model'), sep]
    for n in model_names:
        lines.append('| %s, speedup | %s |' % (n, ' | '.join('%.1f' % (sc_a[n][masks[i]].mean() / sc_a[CHEB][masks[i]].mean()) for i in used)))
    for n in model_names:
        lines.append('| %s, over 5 x 3 | %s |' % (n, ' | '.join('%.2f (%.0f%%)' % (sc_a[n][masks[i]].mean() / sc_a[OPT][masks[i]].mean(),
                                                                                 100 * (sc_a[n] > sc_a[OPT])[masks[i]].double().mean())
                                                                for i in used)))
    lines += ['']

    # ---- 2. prescribed kappa, mapped and natural
    nat_1000 = draw(a.seed + 1, NATURAL_DRAW, 1000)
    nat_2000 = draw(a.seed + 2, NATURAL_DRAW, 2000)
    sets = {}
    for target in TARGETS:
        mapped = power_map(lam_a, target)
        pool = nat_1000 if target < 1e5 else nat_2000
        k = kappa_of(pool)
        natural = pool[(k >= target * 10 ** -0.25) & (k < target * 10 ** 0.25)]
        sets[target] = (mapped, natural)
    lines += ['## 2. Prescribed condition number', '',
              'Mapped: the 640 spectra of part 1 mapped to the target exactly. Natural: the generator\'s own spectra '
              'within a factor 10^0.25 of the target (the bands of adjacent targets touch), dimension 1000 below 1e5 and 2000 '
              'from 1e5. Mean score, mapped / natural. 1e6 is the edge of the training range; the mapped spectra keep '
              'dimension 1000, whose training spectra stop near 1e5, so from 1e5 on they are a size-condition pair the '
              'training never shows, while the natural ones are not.', '',
              '| Method | ' + ' | '.join(target_label(t) for t in TARGETS) + ' |', '|---|' + '---|' * len(TARGETS),
              '| (matrices, mapped / natural) | ' + ' | '.join('%d / %d' % (sets[t][0].shape[0], sets[t][1].shape[0]) for t in TARGETS) + ' |']
    scores2 = {}
    for target in TARGETS:
        for kind, lam in zip(('mapped', 'natural'), sets[target]):
            if lam.shape[0] == 0:
                continue
            for n, r in methods_residuals(lam, models).items():
                s = M.score(r, lam)
                scores2[(target, kind, n)] = s
                kap = kappa_of(lam)
                for i in range(lam.shape[0]):
                    csv_rows.append(['prescribed %.0e, %s' % (target, kind), i, lam.shape[1], '%.6g' % kap[i].item(), n,
                                     '%.6e' % r[i].item(), '%.6g' % s[i].item(), ''])
    for n in res_a:
        cells = []
        for t in TARGETS:
            m, nat = scores2.get((t, 'mapped', n)), scores2.get((t, 'natural', n))
            cells.append('%s / %s' % ('%.1f' % m.mean() if m is not None else '-', '%.1f' % nat.mean() if nat is not None else '-'))
        lines.append('| %s | %s |' % (n, ' | '.join(cells)))
    for title, ref, digits in (('Speedup over Chebyshev of degree 10', CHEB, 1),
                               ('Score over the composition of degree 5 x 3 (the best composition at 10 products)', OPT, 2)):
        lines += ['', '%s, mapped / natural:' % title, '',
                  '| Model | ' + ' | '.join(target_label(t) for t in TARGETS) + ' |', '|---|' + '---|' * len(TARGETS)]
        for n in model_names:
            cells = []
            for t in TARGETS:
                parts = []
                for kind in ('mapped', 'natural'):
                    s, c = scores2.get((t, kind, n)), scores2.get((t, kind, ref))
                    parts.append(('%.' + str(digits) + 'f') % (s.mean() / c.mean()) if s is not None else '-')
                cells.append(' / '.join(parts))
            lines.append('| %s | %s |' % (n, ' | '.join(cells)))
    lines += ['']

    # ---- 3. the weighting on training-like spectra
    lines += ['## 3. The weighting: each band\'s share of L_obj on training-like spectra', '',
              '%d spectra per training size; L_obj = 1 / score per matrix (0 where the residual is 1 or more), the '
              'trainer\'s formula. Share of the matrices, then each model\'s share of L_obj, by band:' % PER_SIZE, '']
    lam_t = {d: training_like_scaled(train[d], gen) for d in SIZES}
    kap_t = torch.cat([train_kappa[d] for d in SIZES])
    size_t = torch.cat([torch.full((PER_SIZE,), d) for d in SIZES])
    lobj = {}
    for n, (model, _) in models.items():
        parts = []
        for d in SIZES:
            r = M.model_residuals(model, lam_t[d], torch.float64)
            log_neumann = T * torch.log1p(-lam_t[d].min(dim=1).values / lam_t[d].max(dim=1).values)
            parts.append(torch.clamp(log_neumann / (torch.clamp(torch.log(r.clamp_min(M.EPS)), max=0.0) + 1e-8), min=0.0))
        lobj[n] = torch.cat(parts)
    masks_t = band_masks(kap_t)
    used_t = [i for i, m in enumerate(masks_t) if m.any()]
    lines += ['| | ' + ' | '.join(band_name(*BANDS[i]) for i in used_t) + ' |', '|---|' + '---|' * len(used_t),
              '| Matrices | ' + ' | '.join('%.1f%%' % (100 * masks_t[i].double().mean()) for i in used_t) + ' |']
    for n in model_names:
        total = lobj[n].sum()
        lines.append('| L_obj, %s | %s |' % (n, ' | '.join('%.1f%%' % (100 * lobj[n][masks_t[i]].sum() / total) for i in used_t)))
    lines += ['', 'Mean L_obj per matrix, by band (the factor by which a matrix of the band outweighs the average one is '
              'this over the overall mean):', '',
              '| Model | Overall | ' + ' | '.join(band_name(*BANDS[i]) for i in used_t) + ' |', '|---|---|' + '---|' * len(used_t)]
    for n in model_names:
        lines.append('| %s | %.4f | %s |' % (n, lobj[n].mean(), ' | '.join('%.4f' % lobj[n][masks_t[i]].mean() for i in used_t)))
    lines += ['', 'By training size (share of L_obj; every size has 20% of the matrices):', '',
              '| Model | ' + ' | '.join(str(d) for d in SIZES) + ' |', '|---|' + '---|' * len(SIZES)]
    for n in model_names:
        total = lobj[n].sum()
        lines.append('| %s | %s |' % (n, ' | '.join('%.1f%%' % (100 * lobj[n][size_t == d].sum() / total) for d in SIZES)))
    for n in model_names:
        for i in range(len(kap_t)):
            csv_rows.append(['training-like', i, int(size_t[i]), '%.6g' % kap_t[i].item(), n, '', '', '%.6g' % lobj[n][i].item()])
    lines += ['']

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    os.makedirs(os.path.dirname(a.csv), exist_ok=True)
    with open(a.csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['set', 'matrix', 'size', 'kappa', 'method', 'residual', 'score', 'L_obj'])
        w.writerows(csv_rows)
    print('\n'.join(lines))
    print('written', a.out)


if __name__ == '__main__':
    main()
