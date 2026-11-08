#!/usr/bin/env python
"""One line per run on how it left the low stage (stuck-seed task, 7 November), from the trainer's stdout logs.

Per run, from the held-out score per epoch (startup_trace.trace):
  - take-off: the first epoch whose held-out score is above 12 (Chebyshev 10's level) and stays above 12 for the next
    10 epochs (the head's definition); 'never' if none;
  - low-stage epochs: epochs before take-off with a held-out score in [0, 12];
  - collapses before / after take-off: epochs with a held-out score below 0;
  - the epochs at which the held-out score first passes 50 and 200;
  - the held-out score at epoch 10 and the median over epochs 0 to 9 of the train L_reg (the guard), which is about
    0.65 in the low stage;
  - the plateau median from the run's plateau.json, when present.

    python phase1_logm/tools/step1/takeoff_summary.py LOG ...
"""
import argparse
import json
import os
import statistics

from startup_trace import trace


def summary(path):
    ep = trace(path)
    held = {e: d['held'] for e, d in ep.items() if 'held' in d}
    epochs = sorted(held)
    take = None
    for e in epochs:
        window = [held.get(e + k) for k in range(11)]
        if all(v is not None and v > 12 for v in window):
            take = e
            break
    end = take if take is not None else epochs[-1] + 1
    low = sum(1 for e in epochs if e < end and 0 <= held[e] <= 12)
    col_before = sum(1 for e in epochs if e < end and held[e] < 0)
    col_after = sum(1 for e in epochs if e >= end and held[e] < 0)
    first = lambda t: next((e for e in epochs if held[e] > t), None)  # noqa: E731
    regs = [x for e in range(10) for x in ep[e]['reg']] if ep else []
    pj = path.replace('_stdout.log', '_plateau.json')
    med = None
    if os.path.exists(pj):
        try:
            med = json.load(open(pj)).get('median_held_out')
        except ValueError:      # an empty or partial plateau.json (a run stopped early)
            pass
    return dict(take=take, low=low, col_before=col_before, col_after=col_after, p50=first(50), p200=first(200),
                h10=held.get(10), reg0=statistics.median(regs) if regs else None, med=med)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    args = ap.parse_args()
    print('| run | take-off | low-stage epochs | collapses before / after | past 50 | past 200 | held-out at 10 '
          '| L_reg, epochs 0-9 | plateau median |')
    print('|---|---|---|---|---|---|---|---|---|')
    f = lambda x, p='%.3g': '-' if x is None else (p % x)  # noqa: E731
    for path in args.logs:
        s = summary(path)
        name = os.path.basename(path).replace('_stdout.log', '').replace('quadratic_e1300_exact_', '')
        print('| %s | %s | %d | %d / %d | %s | %s | %s | %s | %s |' % (
            name, 'never' if s['take'] is None else s['take'], s['low'], s['col_before'], s['col_after'],
            f(s['p50'], '%d'), f(s['p200'], '%d'), f(s['h10']), f(s['reg0']), f(s['med'], '%.1f')))


if __name__ == '__main__':
    main()
