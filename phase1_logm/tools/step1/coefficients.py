#!/usr/bin/env python
"""The quadratic transition's coefficients, step by step, for the block-matrix slide (meeting of 3 November,
point 6; Part E of sessions/tasks/2026-11-03_step1_baselines.md).

For each quadratic model (the .pth files in --models whose name starts with 'quadratic'), on the held-out
half of Part A's test spectra (the same draw as matrix_product_baselines.py, divided by the trainer's norm
estimate), the 13 coefficients of each of the 10 steps, one set per spectrum. Reported:
  1. the coefficients that are redundant by construction: at the first steps some blocks are equal or
     linearly dependent (p2 = p3 = I at step 1), so their weights can be merged exactly; at the last step
     |c4| and rho do not change the score. Checked by merging them, spectrum by spectrum, and rerunning;
  2. the values: per model, the median over the spectra and the interquartile range; across models, the
     largest minus the smallest of the models' medians;
  3. the dependence on the spectrum: the score when every spectrum gets the model's median coefficients;
  4. zeroing, without retraining: one coefficient at one step (how many models keep 95% of their score), and
     one coefficient or group at every step. |c4| is a divisor: "zeroing" it means setting it to 1.
|c4| is reported, not c4: the step divides by |c4| + 1e-8. Every model's numbers go to the CSV.

No hypothesis is tested: the tables describe the trained models. Zeroing shows which coefficients these
models rely on, not which a model retrained without them could do without. The question of 4 November (the
head, no prediction) is whether the structure of the models trained with the cond penalty (at step 1,
a0 = a2 = a3 and b0 = b2 = b3; 12 coefficients removable exactly) survives without it; then (the head, same
day) whether it survives under state_norm exact, and how much of its score each model keeps with its median
coefficients.

    python phase1_logm/tools/step1/coefficients.py [--models DIR ...] [--seed 0] [--out MD]

Writes phase1_logm/results/step1_coefficients.md and step1_coefficients.csv.
"""
import argparse
import csv
import datetime
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
from model.logm_model import (COEFF_NAMES, block_rms, exact_step, quadratic_step, rescale_blocks, run_recurrence,  # noqa: E402
                              state_scale, unpack)
from matrix_product_baselines import load_models, scaled_by_norm_estimate, score, test_spectra  # noqa: E402

SYMBOLS = ['γ', 'η', 'α', 'β', '|c₄|', 'ρ', 'a₀', 'a₁', 'a₂', 'a₃', 'b₀', 'b₂', 'b₃']
IDX = {n: i for i, n in enumerate(COEFF_NAMES)}
# the terms of each part of the step, in order, with their weights; a term in the span of the earlier ones is merged
L_TERMS = [('A', 'beta'), ('I', 'a0'), ('p1', 'a1'), ('p2', 'a2'), ('p3', 'a3')]
R_TERMS = [('I', 'b0'), ('p2', 'b2'), ('p3', 'b3')]          # R's weight on p1 is fixed at 1
LIN_TERMS = [('p1', 'alpha'), ('p2', 'eta'), ('p3', 'gamma')]
GROUPS = [('a₀, a₂, a₃, b₀, b₂, b₃ (leaves the minimal form L = βA + a₁p₁, R = p₁)', ['a0', 'a2', 'a3', 'b0', 'b2', 'b3']),
          ('b₀, b₂, b₃ (R = p₁)', ['b0', 'b2', 'b3']),
          ('a₀, b₀ (the constants in L and R)', ['a0', 'b0']),
          ('γ, η (the linear step\'s p₃ and p₂ terms)', ['gamma', 'eta'])]
KEEP = 0.95

BLOCK_FORM = [
    "## The step in block-matrix form",
    "",
    "State (p₁, p₂, p₃), polynomials in A, starting at (A, I, I). One step, every right-hand side using the old "
    "blocks (phase1_logm/DESIGN_T57.md, section 1):",
    "",
    "```",
    "⎡p₁⎤     ⎡α/|c₄|  η/|c₄|  γ/|c₄|⎤ ⎡p₁⎤   ⎡1/|c₄|⎤",
    "⎢p₂⎥  ←  ⎢  1       0       0   ⎥ ⎢p₂⎥ + ⎢  0   ⎥ · L·R",
    "⎣p₃⎦     ⎣  ρ       0       1   ⎦ ⎣p₃⎦   ⎣  0   ⎦",
    "",
    "L = [β  a₀  a₁  a₂  a₃] · [A; I; p₁; p₂; p₃]",
    "R = [b₀  1  b₂  b₃]     · [I; p₁; p₂; p₃]",
    "```",
    "",
    "then the state is divided by its root mean square (rms; under state_norm exact, each block by its own rms, "
    "its scale kept apart, which changes only rounding). L·R is the step's one matrix product. The "
    "linear arm is the same step with a₀ to b₃ at zero, which leaves L·R = βA·p₁. P = p₁ after 10 steps.",
    "",
]


def model_score(model, lam, lam_raw, coeffs):
    with torch.no_grad():
        P, _ = run_recurrence(lam, coeffs, model.state_norm, True)
    e = P * lam
    e = e / e.abs().max(dim=1, keepdim=True).values
    return score((1 - e).abs().max(dim=1).values, lam_raw).mean().item()


def merge_redundant(model, lam, coeffs):
    """Merge, spectrum by spectrum, the weight of every term that lies in the span of the earlier terms of the
    same part (L, R or the linear part) into those terms' weights; at the last step set |c4| = 1 and rho = 0.
    Returns the merged coefficients and, per step, the number of coefficients removed (the same for every
    spectrum, or a list if not)."""
    coeffs = [c.clone() for c in coeffs]
    p1, p2, p3 = lam, torch.ones_like(lam), torch.ones_like(lam)
    logs = (torch.zeros_like(lam[:, :1]),) * 3          # 'exact': the blocks are p exp(l)
    removed = []
    for k, c in enumerate(coeffs):
        blocks = {'A': lam, 'I': torch.ones_like(lam), 'p1': p1, 'p2': p2, 'p3': p3}
        if model.state_norm == 'exact':                 # the terms as exact_step forms them, on its scale exp(m)
            m = torch.maximum(torch.maximum(logs[0], logs[1]), logs[2]).clamp_min(0)
            w = [torch.exp(l - m) for l in logs]
            blocks = {'A': torch.exp(-m) * lam, 'I': torch.exp(-m).expand_as(lam), 'p1': w[0] * p1, 'p2': w[1] * p2,
                      'p3': w[2] * p3}
        count = torch.zeros(lam.shape[0], dtype=torch.long)
        for terms in (L_TERMS, R_TERMS, LIN_TERMS):
            kept = []
            for block, weight in terms:
                v = blocks[block]
                if kept:
                    basis = torch.stack([blocks[b] for b, _ in kept], dim=2)            # (B, n, m)
                    x = torch.linalg.lstsq(basis, v.unsqueeze(2)).solution             # (B, m, 1)
                    rel = (basis @ x).squeeze(2).sub(v).norm(dim=1) / v.norm(dim=1)
                    dep = rel < 1e-9
                    if dep.any():
                        for j, (_, w) in enumerate(kept):
                            c[dep, IDX[w]] += c[dep, IDX[weight]] * x[dep, j, 0]
                        c[dep, IDX[weight]] = 0
                        count += dep.long()
                    if dep.all():
                        continue
                kept.append((block, weight))
        if k == len(coeffs) - 1:
            c[:, IDX['c4']] = 1
            c[:, IDX['rho']] = 0
            count += 2
        removed.append(int(count[0]) if (count == count[0]).all() else count.tolist())
        with torch.no_grad():
            if model.state_norm == 'exact':
                (p1, p2, p3), logs = exact_step(lam, (p1, p2, p3), logs, unpack(c), 1.0, torch.mul)
                (p1, p2, p3), logs = rescale_blocks((p1, p2, p3), logs, block_rms)
            else:
                p1, p2, p3 = quadratic_step(lam, p1, p2, p3, unpack(c), 1.0, torch.mul)
                s = state_scale(p1, p2, p3, model.state_norm)
                p1, p2, p3 = p1 / s, p2 / s, p3 / s
    return coeffs, removed


def table(values, fmt):
    """values: (T, 13) tensor."""
    out = ['| Step | ' + ' | '.join(SYMBOLS) + ' |', '|---|' + '---|' * len(SYMBOLS)]
    for k in range(values.shape[0]):
        out.append('| %d | %s |' % (k + 1, ' | '.join(fmt % v for v in values[k].tolist())))
    return out + ['']


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--models', nargs='*', default=[os.path.join(ROOT, 'job_summary', '2026-11-02', 'inference_ckpts')])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'phase1_logm', 'results', 'step1_coefficients.md'))
    a = ap.parse_args()

    models = {n: m for n, (m, tr) in load_models(a.models).items() if tr == 'quadratic'}
    names = list(models)
    lam_raw = test_spectra(a.seed)
    lam_raw = lam_raw[lam_raw.shape[0] // 2:]
    lam = scaled_by_norm_estimate(lam_raw)
    T = models[names[0]].T

    coeffs, quart, own, merged, fixed, per_step, all_steps = {}, {}, {}, {}, {}, {}, {}
    for name, model in models.items():
        with torch.no_grad():
            _, cs, _ = model(lam, model_input=None, coeff_only=True)
        coeffs[name] = cs
        c = torch.stack(cs).clone()                                   # (T, B, 13)
        c[:, :, IDX['c4']] = c[:, :, IDX['c4']].abs()
        quart[name] = torch.quantile(c, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=c.dtype), dim=1)  # (5, T, 13)
        own[name] = model_score(model, lam, lam_raw, cs)
        mc, removed = merge_redundant(model, lam, cs)
        merged[name] = (model_score(model, lam, lam_raw, mc), removed)
        fixed[name] = model_score(model, lam, lam_raw, [x.median(dim=0, keepdim=True).values.expand_as(x) for x in cs])
        grid = torch.zeros(T, len(COEFF_NAMES), dtype=torch.float64)
        for k in range(T):
            for j, cname in enumerate(COEFF_NAMES):
                z = [x.clone() for x in cs]
                z[k][:, j] = 1 if cname == 'c4' else 0
                grid[k, j] = model_score(model, lam, lam_raw, z) / own[name]
        per_step[name] = grid
        for label, group in [(s, [n]) for n, s in zip(COEFF_NAMES, SYMBOLS) if n != 'c4'] + GROUPS:
            z = [x.clone() for x in cs]
            for x in z:
                x[:, [IDX[g] for g in group]] = 0
            all_steps.setdefault(label, {})[name] = model_score(model, lam, lam_raw, z) / own[name]

    ref = names[0]
    lines = ['# The quadratic transition\'s coefficients, step by step', '',
             'Written by `phase1_logm/tools/step1/coefficients.py` on %s. Models (quadratic, %d steps): %s. Spectra: '
             'the held-out half of `matrix_product_baselines.py`\'s draw (seed %d, %d spectra of dimension 1000), '
             'divided by the trainer\'s norm estimate; each spectrum gets its own coefficients. Scores are held-out '
             'means, as in that file.'
             % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), T, ', '.join(names), a.seed, lam.shape[0]), '',
             'Question of 4 November (the head, no prediction): does the structure of the models trained with the cond '
             'penalty (at step 1, a₀ = a₂ = a₃ and b₀ = b₂ = b₃; 12 coefficients removable exactly) survive without it? '
             'Yes: see the next section. Then, the same day: does it survive under state_norm exact, and how much of '
             'its score does each model keep with its median coefficients? Code\'s answer before the run: it survives, '
             'since at step 1 every scale is 1 and the three weights still multiply the same block I; and the exact '
             'models keep less than the rms models trained without the penalty (13 to 57%), since their coefficients '
             'also set the polynomial\'s scale. The exact models ("exact" in their names) come first; the answers are in '
             'the next section and in "Dependence on the spectrum".', '']
    lines += BLOCK_FORM

    lines += ['## Redundant by construction', '',
              'At the first steps the blocks are low-degree polynomials of A and some are linearly dependent: at step 1, '
              'p₁ = A and p₂ = p₃ = I; at step 2, p₂ is a multiple of A and p₃ a combination of I and A; at step 3, p₃ is '
              'a combination of I, A and p₂. A weight on a dependent block can be merged into the others\' weights with '
              'the same result. At the last step only p₁ is used and the score ignores P\'s scale, so |c₄| and ρ do '
              'nothing. From step 4 on, no block is dependent.', '',
              '| Coefficients removable exactly, by step | ' + ' | '.join(str(k + 1) for k in range(T)) + ' | All |',
              '|---|' + '---|' * (T + 1)]
    for n in names:
        removed = merged[n][1]
        lines.append('| %s | %s | %s |' % (n, ' | '.join(str(r) if isinstance(r, int) else 'varies' for r in removed),
                                           sum(removed) if all(isinstance(r, int) for r in removed) else '-'))
    tied = {n: max((coeffs[n][0][:, IDX[x]] - coeffs[n][0][:, IDX[y]]).abs().max().item()
                   for x, y in (('a0', 'a2'), ('a0', 'a3'), ('b0', 'b2'), ('b0', 'b3'))) for n in names}
    untied = [n for n in names if tied[n] > 0]
    lines += ['',
              'Which: step 1, a₁ into β, a₂ and a₃ into a₀, b₂ and b₃ into b₀, γ into η; step 2, a₂ and a₃ into β and a₀ '
              '(and b₃ into b₀ and b₂); step 3, a₃ into β, a₀ and a₂; step %d, |c₄| and ρ. Merging them on every spectrum '
              'and rerunning gives the held-out mean score: %s (unmerged: %s).'
              % (T, ', '.join('%.6g' % merged[n][0] for n in names), ', '.join('%.6g' % own[n] for n in names)), '',
              'At step 1, a₀ = a₂ = a₃ and b₀ = b₂ = b₃ exactly on every spectrum in %d of the %d models%s. The three '
              'weights multiply the same block I, so they receive the same gradient, and they start equal (at zero) with '
              'the same weight decay; this holds whatever the loss.'
              % (len(names) - len(untied), len(names),
                 '' if not untied else ' (not in %s: largest difference %s)'
                 % (', '.join(untied), ', '.join('%.2g' % tied[n] for n in untied))), '']

    lines += ['## Values: %s' % ref, '', 'Median over the spectra.', '']
    lines += table(quart[ref][2], '%.3g')
    lines += ['Interquartile range over the spectra.', '']
    lines += table(quart[ref][3] - quart[ref][1], '%.2g')
    medians = torch.stack([quart[n][2] for n in names])
    lines += ['## Across the %d models' % len(names), '',
              'Largest minus smallest of the models\' medians. It is of the order of the values themselves: the models '
              'found different recurrences, so a median over the models would not describe any of them. Each model\'s '
              'own medians are in the section after the zeroing.', '']
    lines += table(medians.max(dim=0).values - medians.min(dim=0).values, '%.2g')

    iqr = {n: (quart[n][3] - quart[n][1]).median().item() for n in names}
    lines += ['## Dependence on the spectrum', '',
              'Within a model the coefficients vary from one spectrum to another by an interquartile range of %s (the '
              'median over the steps and coefficients, per model). With each model\'s median coefficients given to '
              'every spectrum, the held-out mean score becomes:' % ', '.join('%.2g' % iqr[n] for n in names), '',
              '| Model | Own coefficients | Median coefficients for every spectrum |', '|---|---|---|']
    lines += ['| %s | %.1f | %.1f |' % (n, own[n], fixed[n]) for n in names] + ['']

    keep = torch.stack([(per_step[n] >= KEEP).double() for n in names]).sum(dim=0)
    lines += ['## Zeroing, without retraining', '',
              'One coefficient at one step (|c₄| set to 1): the number of models, of %d, that keep at least %d%% of their '
              'held-out mean score. Each model\'s fraction is in the CSV.' % (len(names), round(100 * KEEP)), '']
    lines += table(keep, '%.0f')
    lines += ['One coefficient, or a group, at every step: the held-out mean score as a fraction of the model\'s own '
              '(1 = no change, 0 = the series\' level, below 0 = worse than the series).', '',
              '| Zeroed at every step | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for label, by_model in all_steps.items():
        lines.append('| %s | %s |' % (label, ' | '.join('%.2f' % by_model[n] for n in names)))
    lines += ['']

    for n in names[1:]:
        lines += ['## Values: %s' % n, '', 'Median over the spectra.', '']
        lines += table(quart[n][2], '%.3g')

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    with open(os.path.splitext(a.out)[0] + '.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['model', 'step', 'coefficient', 'min', 'q25', 'median', 'q75', 'max', 'score_fraction_zeroed_at_this_step'])
        for n in names:
            for k in range(T):
                for j, cname in enumerate(COEFF_NAMES):
                    w.writerow([n, k + 1, 'abs_c4' if cname == 'c4' else cname]
                               + ['%.6g' % v for v in quart[n][:, k, j].tolist()] + ['%.4f' % per_step[n][k, j].item()])
    print('\n'.join(lines))
    print('written', a.out)


if __name__ == '__main__':
    main()
