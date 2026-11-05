#!/usr/bin/env python
"""Step 1 (T59): does the quadratic transition train? One line per run, then one per arm.

For each backbone run under checkpoints/randnla/logm_backbone it reports the usability rule's
numbers (best held-out log ratio, median of the last 300 evaluations, the gap between them, the
collapses among them, when the best was last saved) and, as decided on 29 October before the
runs, the gap as a fraction of the best: the 0.5 gap was calibrated on the linear model, and a
quadratic model whose log ratios are several times larger may also swing more. That fraction is
the one to read when the quadratic arm's best is more than twice the linear arm's. It also gives
the size of the new coefficients at the end of training, which says whether the quadratic model
uses its quadratic terms or has turned back into a linear one.

Can be run while the jobs are still going; runs with fewer than 300 evaluations are marked.

    python phase1_logm/tools/step1/report_step1.py [--root DIR] [--tail N]
"""
import argparse
import os
import re
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from screen_models import GAP, TAIL_BB, parse_log  # the usability rule, defined in one place

RUN = re.compile(r'iter_(\d+)_(quadratic|linear)_(rms|l2|none|exact)_norm_.*_epochs_(\d+)/.*/seed_(\d+)$')
NEW = re.compile(r'New coefficients: mean \|a\| ([-0-9.eE+]+), mean \|b\| ([-0-9.eE+]+)')


def coefficient_sizes(path):
    """Mean |a| and |b| on the last 'New coefficients' line, and the largest mean |a| logged."""
    last, peak = None, 0.0
    with open(path, errors='ignore') as f:
        for line in f:
            m = NEW.search(line)
            if m:
                last = (float(m.group(1)), float(m.group(2)))
                peak = max(peak, last[0])
    return last, peak


def find_runs(root):
    for d, _, files in os.walk(root):
        m = RUN.search(d.replace(os.sep, '/'))
        if m and 'stdout.log' in files:
            yield dict(dir=d, T=int(m.group(1)), arm=m.group(2), norm=m.group(3), epochs=int(m.group(4)), seed=int(m.group(5)))


def measure(run, tail_len):
    log = parse_log(os.path.join(run['dir'], 'stdout.log'))
    if log is None:
        return None
    series = log['series']
    tail = series[-tail_len:]
    best, median = max(series), statistics.median(tail)
    coeffs, peak_a = coefficient_sizes(os.path.join(run['dir'], 'stdout.log'))
    last_best = log['last_best'] if log['last_best'] is not None else -1
    complete = len(series) >= tail_len
    late = last_best >= run['epochs'] // 10
    return dict(run, n=len(series), best=best, median=median, gap=best - median,
                rel=(best - median) / abs(best) if best else float('nan'),
                collapses=sum(v < 0 for v in tail), last_best=last_best, late=late, coeffs=coeffs, peak_a=peak_a,
                complete=complete, passes=complete and late and best - median < GAP)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', default=os.path.join(ROOT, 'checkpoints', 'randnla', 'logm_backbone'))
    ap.add_argument('--tail', type=int, default=TAIL_BB, help='evaluations whose median defines the plateau (the rule: %d)' % TAIL_BB)
    a = ap.parse_args()

    rows = [r for r in (measure(run, a.tail) for run in find_runs(a.root)) if r is not None]
    if not rows:
        print("no runs with held-out evaluations under %s" % a.root)
        return
    for key in sorted({(r['T'], r['norm']) for r in rows}):
        group = sorted((r for r in rows if (r['T'], r['norm']) == key), key=lambda r: (r['arm'], r['seed']))
        print("\nT = %d (%d matrix products), state normalisation '%s'; plateau = median of the last %d evaluations"
              % (key[0], key[0], key[1], a.tail))
        print("%-9s %5s %6s %9s %9s %7s %8s %9s %12s %18s  %s" % (
            'arm', 'seed', 'evals', 'best', 'plateau', 'gap', 'gap/best', 'collapses', 'last best', 'end |a|, |b|', 'rule (gap < %.1f)' % GAP))
        for r in group:
            coeffs = '%.3g, %.3g' % r['coeffs'] if r['coeffs'] else '-'
            verdict = ('passes' if r['passes'] else 'fails') if r['complete'] else 'too short so far'
            if r['complete'] and not r['late']:
                verdict += ' (best saved in the first tenth)'
            print("%-9s %5d %6d %9.3f %9.3f %7.3f %7.1f%% %9d %6d of %-4d %18s  %s" % (
                r['arm'], r['seed'], r['n'], r['best'], r['median'], r['gap'], 100 * r['rel'], r['collapses'],
                r['last_best'], r['epochs'], coeffs, verdict))

        arms = {arm: [r for r in group if r['arm'] == arm] for arm in ('linear', 'quadratic')}
        for arm, rs in arms.items():
            if rs:
                print("%-9s %d of %d seeds pass the rule; median best %.3f; gap/best %s" % (
                    arm, sum(r['passes'] for r in rs), len(rs), statistics.median(r['best'] for r in rs),
                    ', '.join('%.1f%%' % (100 * r['rel']) for r in rs)))
        if arms['linear'] and arms['quadratic']:
            ratio = statistics.median(r['best'] for r in arms['quadratic']) / statistics.median(r['best'] for r in arms['linear'])
            print("quadratic best / linear best = %.2f: %s" % (ratio, (
                "more than twice, so read the quadratic arm's gap as a fraction of its best, next to the linear arm's"
                if ratio > 2 else "not more than twice, so the 0.5 gap applies as it is")))


if __name__ == '__main__':
    main()
