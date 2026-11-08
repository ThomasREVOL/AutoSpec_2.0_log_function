#!/usr/bin/env python
"""The start of training, epoch by epoch, from the trainer's stdout logs (asked by the head on 6 November: seed 8100
of the log input plus penalty 0.3 never learned).

Per epoch, from src/train_logm_backbone.py's lines:
  - held-out: the held-out score (Residual Log Improvement) and its matrices with r > 1 (Failure cases);
  - train r > 1: the share of training matrices with r > 1 over the epoch ('# negative', summed over its logged steps);
  - L_obj, L_reg: the epoch means of the logged steps' Objective and Regularization Loss (each a 50-step running value);
  - penalty: the 'Neumann 1024-term series' line's epoch mean penalty, and the held-out matrices below the series
    (rho < 1); only in runs whose loss has the penalty;
  - |a|, |b|: the mean size of the new (quadratic) coefficients at the epoch's last logged step.
No gradient norm is logged.

    python phase1_logm/tools/step1/startup_trace.py LOG ... [--epochs 0 1 2 ...]
"""
import argparse
import os
import re
from collections import defaultdict

STEP = re.compile(r'^Training Step \d+ \| Epoch\s+(\d+) \| Loss: (\S+) \| Objective Loss: (\S+) \| Regularization Loss: (\S+) .*# negative: (\d+)/(\d+)')
HELD = re.compile(r'^Held-out Evaluation: Epoch\s+(\d+) .*objective\): (\S+) # Failure cases: (\d+)/(\d+)')
NEU = re.compile(r'^Neumann 1024-term series: epoch mean penalty (\S+) .*held-out (\d+)/(\d+)')
COEF = re.compile(r'^New coefficients: mean \|a\| (\S+), mean \|b\| (\S+)')


def trace(path):
    ep = defaultdict(lambda: defaultdict(list))
    epoch, last_held = 0, -1
    with open(path, errors='ignore') as f:
        for line in f:
            m = STEP.match(line)
            if m:
                epoch = int(m.group(1))
                e = ep[epoch]
                e['obj'].append(float(m.group(3))), e['reg'].append(float(m.group(4)))
                e['neg'].append(int(m.group(5))), e['n'].append(int(m.group(6)))
                continue
            m = HELD.match(line)
            if m:
                last_held = int(m.group(1))
                ep[last_held]['held'] = float(m.group(2))
                ep[last_held]['held_fail'] = '%s/%s' % (m.group(3), m.group(4))
                continue
            m = NEU.match(line)
            if m:
                ep[last_held]['pen'] = float(m.group(1))
                ep[last_held]['below'] = '%s/%s' % (m.group(2), m.group(3))
                continue
            m = COEF.match(line)
            if m:
                ep[epoch]['ab'] = '%s / %s' % (m.group(1), m.group(2))
    return ep


def fmt(x):
    return '%.3g' % x if abs(x) < 1e4 else '%.2e' % x


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--epochs', nargs='*', type=int, default=[0, 1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 300, 1299])
    a = ap.parse_args()
    for path in a.logs:
        ep = trace(path)
        print('## %s' % os.path.basename(path).replace('_stdout.log', ''))
        print()
        print('| Epoch | held-out | held-out r > 1 | train r > 1 | L_obj | L_reg | penalty | held-out below the series | |a| / |b| |')
        print('|---|---|---|---|---|---|---|---|---|')
        for k in a.epochs:
            if k not in ep:
                continue
            e = ep[k]
            obj = sum(e['obj']) / len(e['obj']) if e['obj'] else float('nan')
            reg = sum(e['reg']) / len(e['reg']) if e['reg'] else float('nan')
            neg = '%.1f%%' % (100 * sum(e['neg']) / sum(e['n'])) if e['n'] else '-'
            print('| %d | %s | %s | %s | %s | %s | %s | %s | %s |' % (
                k, fmt(e['held']) if 'held' in e else '-', e.get('held_fail', '-'), neg, fmt(obj), fmt(reg),
                fmt(e['pen']) if 'pen' in e else '-', e.get('below', '-'), e.get('ab', '-')))
        print()


if __name__ == '__main__':
    main()
