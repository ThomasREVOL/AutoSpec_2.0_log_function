#!/usr/bin/env python
"""Plan B stage 3 on the validation family (valfam_dense.py: 12 realistic dense matrices, neither T94 nor held-out,
frozen on 17 November before any stage 3 result), and the choice of mu by the rule written before any run
(phase1_logm/results/step2_plan_b.md, "Choosing mu"):
  among M seed 8000's runs with mu > 0, the value with the lowest median error ratio to the table over the family's
  matrices at kappa <= 1e4 (8 matrices: cifar_lap at 1e2 and 1e3, the two Shampoo factors at 1e2 to 1e4).
mu = 0 is reported next to the grid, not chosen among. If the lowest grid value wins, the output says so (head's caution).

Also every other copied arm (M seed 8100, K, P) on the same family: per kappa / table, at kappa <= 1e4, / K of the same
seed and mu, the worst matrix and divergences; this family is the third realistic one next to T94 and held-out
(stage3_eval.py). Each base's SHA-256 is checked against bases.json first: the family must be the frozen one.
Float32 dense recurrence, A rescaled with its true lambda_max (valfam_dense.errors), every stage 3 arm with the exact scale.

Arms are named <M|K|P>_mu<mu>[_lr<peak lr>] (run (b) at peak lr 1e-4: M_mu0_lr1e-4, ...); μ is chosen within each lr.

    python phase1_logm/tools/step2/stage3_select.py [--arms M_mu0 M_mu0_lr1e-4 ...]   (default: every s3_* folder)
Writes job_summary/2026-11-17/stage3_valfam.json and stage3_valfam.md.
"""
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stage3_eval as SE  # noqa: E402
import valfam_dense as VF  # noqa: E402

KAPS = VF.RD.KAPPAS
LOW = 3e4          # kappa <= 1e4 on the grid
SEL_SEED = 8000
TIE = 1.10         # head's tie rule (18 November): within 10% of the lowest median, the largest mu


def check_frozen():
    info = json.load(open(os.path.join(VF.WORK, 'bases.json')))
    for b in VF.BASES:
        h = hashlib.sha256(open(os.path.join(VF.WORK, b + '.npy'), 'rb').read()).hexdigest()
        if h != info[b + ' sha256']:
            raise SystemExit('%s.npy is not the frozen base (SHA-256 differs from bases.json)' % b)
    print('validation family: the 3 bases match bases.json')


def arms_found():
    return sorted(f[3:] for f in os.listdir(SE.OUT) if f.startswith('s3_') and os.path.isdir(os.path.join(SE.OUT, f)))


def parse(arm):
    """<M|K|P>_mu<value>[_lr<peak lr>] -> (features, mu as written, mu, lr tag ('' for the first runs at 1e-5))."""
    m = re.match(r'([MKP])_mu([^_]+)(_lr.+)?$', arm)
    if not m:
        raise SystemExit('arm %s: expected <M|K|P>_mu<value>[_lr<value>]' % arm)
    return m.group(1), m.group(2), float(m.group(2)), m.group(3) or ''


MOOT = {'': 'head, 17 November: the lr 1e-5 grid was cancelled after its first value; this choice is moot'}


def resolve(p):
    """A path the trainer logged: relative to src/ (where stage3.sbatch runs it), either separator."""
    p = p.replace('\\', '/')
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(SE.E.ROOT, 'src', p))


def load_stage3(arms):
    """{(arm, seed): dict(kind, called, usable)} from job_summary/2026-11-17/s3_<arm>: the L-BFGS model when its log
    says usable, else the plateau model (as stage3_eval.load_runs, but the logged scales and table paths are read
    relative to src/, and the logged s is checked against the scales file)."""
    runs = {}
    for arm in arms:
        folder = SE.J('2026-11-17', 's3_' + arm)
        for seed in SE.SEEDS:
            stem = os.path.join(folder, 'stage3_%s_seed_%d' % (arm, seed))
            if not os.path.exists(stem + '_stdout.log'):
                print('missing: %s seed %d' % (arm, seed))
                continue
            text = open(stem + '_stdout.log', errors='ignore').read()
            a = json.loads(re.search(r'Arguments: (\{.*\})', text).group(1))['stage3']
            scales, table = resolve(a['scales']), resolve(a['table'])
            s = json.load(open(scales))['s']
            if abs(s - a['s']) > 1e-9 * abs(s):
                raise SystemExit('%s seed %d: logged s %g, %s has %g' % (arm, seed, a['s'], scales, s))
            pl = re.search(r'^Plateau: .*usable: (True|False)', text, re.M)
            lb = re.search(r'^L-BFGS: best round .*usable: (True|False)', text, re.M)
            kind = 'lbfgs' if lb and lb.group(1) == 'True' and os.path.exists(stem + '_lbfgs_model.pth') else 'plateau'
            m = SE.TableCorrection(T=10, features=a['features'], hid=a['hid'], n_ritz=a['n_ritz'], scales_path=scales, table_path=table)
            m.load_state_dict(SE.torch.load('%s_%s_model.pth' % (stem, kind), map_location='cpu'))
            runs[(arm, seed)] = dict(kind=kind, called=SE.S3Called(m.to(SE.FE.device).eval()),
                                     usable=bool(pl and pl.group(1) == 'True'))
            print('%s seed %d: %s model (features %s, mu %g), plateau usable: %s' % (arm, seed, kind, a['features'], a['mu'],
                                                                                     runs[(arm, seed)]['usable']))
    return runs


def summarize(ratios):
    """ratios: [(kappa, ratio)] -> per kappa medians, the kappa <= 1e4 median, worst, count."""
    per = {'%.0e' % k: (float(np.median([r for x, r in ratios if abs(x / k - 1) < 0.5]))
                        if any(abs(x / k - 1) < 0.5 for x, _ in ratios) else None) for k in KAPS}
    low = [r for x, r in ratios if x < LOW]
    return dict(per_kappa=per, low=float(np.median(low)) if low else None, n_low=len(low),
                worst_low=float(max(low)) if low else None, worst=float(max(r for _, r in ratios)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', default=None)
    a = ap.parse_args()
    check_frozen()
    arms = a.arms or arms_found()
    if not arms:
        raise SystemExit('no s3_* folder in %s' % SE.OUT)
    runs = load_stage3(arms)
    models = {(arm, s): '%s s%d %s' % (arm, s, runs[(arm, s)]['kind']) for arm in arms for s in SE.SEEDS if (arm, s) in runs}
    res = VF.errors({k: runs[x]['called'] for x, k in models.items()})
    names = list(res)

    def ratios(k, ref='table'):
        return [(res[n][0], res[n][1][k] / res[n][1][ref]) for n in names]

    summ = {}
    for (arm, s), k in models.items():
        feat, mus, _, tag = parse(arm)
        row = dict(arm=arm, seed=s, kind=runs[(arm, s)]['kind'], usable=runs[(arm, s)]['usable'], over_table=summarize(ratios(k)),
                   diverged=sum(not (res[n][1][k] <= 1) for n in names))
        kk = ('K_mu' + mus + tag, s)
        if feat != 'K' and kk in models:
            row['over_K'] = summarize(ratios(k, models[kk]))
        summ[k] = row

    # the choice (rule written before any run), separately for each learning rate
    choices = {}
    for tag in sorted({parse(arm)[3] for arm, _ in models}):
        grid = sorted((parse(arm)[2], arm) for (arm, s) in models
                      if s == SEL_SEED and parse(arm)[0] == 'M' and parse(arm)[2] > 0 and parse(arm)[3] == tag)
        usable = [(mu, arm) for mu, arm in grid if runs[(arm, SEL_SEED)]['usable']]     # a run that is not usable is never chosen
        if usable:
            scores = [(summ[models[(arm, SEL_SEED)]]['over_table']['low'], mu, arm) for mu, arm in usable]
            lowest = min(scores)
            # tie rule (head, 18 November, before any lr 1e-4 result): the largest mu within 10% of the lowest median
            best = max((s for s in scores if s[0] <= TIE * lowest[0]), key=lambda s: s[1])
            choices[tag] = dict(arm=best[2], mu=best[1], score=best[0], lowest=dict(arm=lowest[2], mu=lowest[1], score=lowest[0]),
                                grid_arms=[arm for _, arm in grid],
                                scores=[dict(mu=mu, arm=arm, score=sc) for sc, mu, arm in sorted(scores, key=lambda x: x[1])],
                                not_usable=[arm for mu, arm in grid if (mu, arm) not in usable],
                                lowest_grid_value_chosen=best[1] == grid[0][0], complete=len(grid) == 5, note=MOOT.get(tag, ''))

    out = dict(errors={n: dict(kappa=res[n][0], **res[n][1]) for n in names}, summary=summ, choices=choices)
    json.dump(out, open(os.path.join(SE.OUT, 'stage3_valfam.json'), 'w'), indent=1)

    L = ['# Plan B stage 3 on the validation family', '',
         'Tool `phase1_logm/tools/step2/stage3_select.py`. Family `valfam_dense.py` (12 matrices: cifar_lap at κ = 1e2, 1e3; '
         'Shampoo factors L and R of a CIFAR-10 MLP at κ = 1e2 to 1e6), frozen 17 November, SHA-256 checked. Float32 dense '
         'recurrence, exact scale. Ratios are medians of per-matrix error ratios. "κ ≤ 1e4" covers 8 matrices.', '']
    for tag, choice in choices.items():
        L += ['## Choosing μ, peak lr %s (M seed %d; lowest median / table at κ ≤ 1e4 among μ > 0)' % (tag[3:] or '1e-5', SEL_SEED), '',
              '| μ | model | κ ≤ 1e4 | ' + ' | '.join('%.0e' % k for k in KAPS) + ' | worst at κ ≤ 1e4 |', '|---|---|---|' + '---|' * (len(KAPS) + 1)]
        mu0 = ('M_mu0' + tag, SEL_SEED)
        for arm in ([mu0[0]] if mu0 in models else []) + choice['grid_arms']:
            mu = parse(arm)[2]
            r = summ[models[(arm, SEL_SEED)]]['over_table']
            mark = ' (reference)' if mu == 0 else ''.join([' **chosen**' if arm == choice['arm'] else '',
                                                             ' (lowest)' if arm == choice['lowest']['arm'] else '',
                                                             ' (not usable)' if arm in choice['not_usable'] else ''])
            L.append('| %s%s | %s | %.3f | %s | %.2f |' % ('%g' % mu, mark,
                                                       models[(arm, SEL_SEED)], r['low'],
                                                       ' | '.join('—' if v is None else '%.2f' % v for v in r['per_kappa'].values()), r['worst_low']))
        L += ['', 'Chosen by the tie rule (the largest μ within %.0f%% of the lowest median): μ = %g (%s), median / table %.3f at '
              'κ ≤ 1e4; the lowest is μ = %g (%.3f).%s%s%s' % (
            100 * (TIE - 1), choice['mu'], choice['arm'], choice['score'], choice['lowest']['mu'], choice['lowest']['score'],
            ' **The lowest grid value was chosen** (head\'s caution: the σ-distance is a crude measure of harm).' if choice['lowest_grid_value_chosen'] else '',
            '' if choice['complete'] else ' **Grid incomplete (%d of 5 values): provisional.**' % len(choice['grid_arms']),
            (' **%s.**' % choice['note']) if choice['note'] else ''), '']
    L += ['## Every arm: median / table per κ and at κ ≤ 1e4; / K (same μ, same seed)', '',
          '| model | ratio | κ ≤ 1e4 | ' + ' | '.join('%.0e' % k for k in KAPS) + ' | worst | diverged |', '|---|---|---|' + '---|' * (len(KAPS) + 2)]
    for k, row in summ.items():
        for lab in ('over_table', 'over_K'):
            if lab not in row:
                continue
            r = row[lab]
            L.append('| %s | / %s | %.2f | %s | %.2f | %s |' % (k, 'table' if lab == 'over_table' else 'K', r['low'],
                                                            ' | '.join('—' if v is None else '%.2f' % v for v in r['per_kappa'].values()),
                                                            r['worst'], row['diverged'] if lab == 'over_table' else ''))
    L += ['', '## Per matrix at κ ≤ 1e4: error / table', '', '| matrix | table error | ' + ' | '.join(models.values()) + ' |',
          '|---|---|' + '---|' * len(models)]
    for n in names:
        kap, e = res[n]
        if kap < LOW:
            L.append('| %s | %.2e | %s |' % (n, e['table'], ' | '.join('%.2f' % (e[k] / e['table']) for k in models.values())))
    open(os.path.join(SE.OUT, 'stage3_valfam.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
