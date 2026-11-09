#!/usr/bin/env python
"""Usability of Phase 1 backbone runs under the rule of src/utils/plateau.py, one line per run.

The rule, decided on 30 October 2026 for the runs after step 1: the cool-down of the learning-rate
schedule is every epoch whose learning rate is below a tenth of the highest so far, and the plateau
is its second half; a run is usable when no held-out evaluation in its plateau is a collapse (a log
ratio below 0); the model kept is the plateau's median model, chosen on the selection half of the
test set.

It reads stdout.log, so it also judges runs trained before the trainer saved plateau_model.pth; when
a run has a plateau.json, the two verdicts are checked against each other. Reliability (usable seeds
out of seeds trained) and quality (the median models' held-out log ratio) are reported separately.

The take-off condition (7 November 2026, quadratic arm only): the median model's held-out log ratio must
also be above Chebyshev of degree 10 on the run's test set. The line is the trainer's 'Take-off line'
(Chebyshev on the held-out half) when the log has it; a log from before has only the Chebyshev value on
the selection half (the 'Base-line' line), which is used instead. Reliability gives the reasons apart:
collapses, and no take-off.

Step 2 logs (src/train_logm_step2.py, from 9 November) are recognised by their first line. Their held-out
value is the digits gained over s_1024; a collapse is an evaluation with more than the run's collapse_share
(1%) of the held-out matrices worse than s_11; the take-off line is s_11's own value, for both arms.

A run with fewer held-out evaluations than its schedule has epochs (the _epochs_N of its path) is
unfinished: it has no plateau yet, so it is not judged and is left out of the reliability. The log
cannot tell a job still training from one that stopped. A copied log's name has no number of epochs,
so a copied log is judged as it is.

    python phase1_logm/tools/report_backbones.py [--root DIR]
    python phase1_logm/tools/report_backbones.py --check RUN_DIR    (exit 0 usable, 1 not usable, 2 no log, 3 unfinished)

--root is searched for stdout.log files: the checkpoint folder on the cluster, or a copy of the logs
named like quadratic_seed_6000_stdout.log.
"""
import argparse
import json
import os
import re
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from utils.plateau import in_plateau, judge  # the rule, defined in one place

EVAL = re.compile(r"^Evaluation: Epoch\s+(\d+) \|.*?objective\):\s*(\S+) #")
HELD = re.compile(r"^Held-out Evaluation: Epoch\s+(\d+) \|.*?objective\):\s*(\S+) #")
LR = re.compile(r"^Training Step \d+ \| Epoch\s+(\d+) \|.*\| LR: (\S+)$")
CHEB = re.compile(r"^Base-line:.*Chebyshev Log Improvement: (\S+)")
TAKEOFF = re.compile(r"^Take-off line.*: (\S+)$")
STEP2 = re.compile(r"^=====> Step 2 trainer")
STEP2_ARGS = re.compile(r"^=====> Arguments: (\{.*\})$")
WORSE11 = re.compile(r"^Held-out Evaluation: Epoch\s+(\d+) \|.*worse than s_11: (\d+)/(\d+)")
# the trainer's own cool-down start (logs since 30 October): the learning rate in the log has 6 decimals, so an epoch
# just below a tenth of the peak can print as exactly a tenth and be missed (8 November, the WARMUP=0.001 runs)
COOLDOWN = re.compile(r"^Plateau: epochs .*the cool-down starts at epoch (-?\d+)\)")


def arm(path):
    """'quadratic' or 'linear', from the run's path or a copied log's name; None if neither."""
    m = re.search(r'(quadratic|linear)_', path.replace(os.sep, '/'))
    return m.group(1) if m else None


def read_run(path):
    """The rule's verdict from one stdout.log, or None if it holds no evaluation."""
    selection, held_out, lr, cheb, takeoff_held, cooldown = {}, {}, {}, float('nan'), None, None
    step2, share, worse11 = False, 0.01, {}
    with open(path, errors='ignore') as f:
        for line in f:
            m = HELD.search(line) or EVAL.search(line)
            if m:
                (held_out if line.startswith('Held-out') else selection)[int(m.group(1))] = float(m.group(2))
                w = WORSE11.search(line)
                if w:
                    worse11[int(w.group(1))] = int(w.group(2)) / int(w.group(3))
                continue
            if STEP2.search(line):
                step2 = True
                continue
            m = STEP2_ARGS.search(line)
            if m:
                share = json.loads(m.group(1)).get('collapse_share', share)
                continue
            m = LR.search(line)
            if m:
                lr.setdefault(int(m.group(1)), float(m.group(2)))
                continue
            m = CHEB.search(line)
            if m and cheb != cheb:
                cheb = float(m.group(1))
                continue
            m = TAKEOFF.search(line)
            if m and takeoff_held is None:
                takeoff_held = float(m.group(1))
                continue
            m = COOLDOWN.search(line)
            if m:
                cooldown = int(m.group(1))
    epochs = sorted(set(selection) & set(held_out) & set(lr))
    if not epochs:
        return None
    lrs, plateau = [], []
    for e in epochs:
        lrs.append(lr[e])
        if in_plateau(lrs):
            plateau.append(e)
    if cooldown is not None and cooldown >= 0:      # the trainer's boundary, exact, when the log has it
        plateau = [e for e in epochs if e >= cooldown]

    # the take-off line, quadratic arm only: Chebyshev on the held-out half, or on the selection half in older logs
    takeoff = (takeoff_held if takeoff_held is not None else cheb) if arm(path) == 'quadratic' else None
    collapsed = None
    if step2:                                       # step 2: s_11 is the take-off line for both arms, and the collapse line
        takeoff = takeoff_held
        collapsed = [worse11.get(e, 0.0) > share for e in plateau]
    verdict = judge(plateau, [selection[e] for e in plateau], [held_out[e] for e in plateau],
                    takeoff=takeoff if takeoff == takeoff else None, collapsed=collapsed)
    # Chebyshev with the same number of matrix products, on the exact interval, on the run's own test set
    verdict.update(epochs=len(epochs), final=held_out[epochs[-1]], cheb=cheb)
    # fewer held-out evaluations than the schedule's epochs: no plateau yet, so no verdict
    schedule = schedule_epochs(path)
    if schedule and len(held_out) < schedule:
        verdict.update(usable=False, unfinished=(len(held_out), schedule))
    saved = os.path.join(os.path.dirname(path), 'plateau.json')
    if not os.path.exists(saved):                   # a copied log: <name>_stdout.log beside <name>_plateau.json
        saved = path[:-len('stdout.log')] + 'plateau.json'
    if os.path.exists(saved):
        with open(saved) as f:
            trainer = json.load(f)
        # a plateau.json from before the take-off condition holds the collapse rule's verdict alone
        rule = verdict['usable'] if 'took_off' in trainer else verdict['collapses'] == 0
        verdict['agrees'] = trainer['usable'] == rule and trainer['median_epoch'] == verdict['median_epoch']
    return verdict


def schedule_epochs(path):
    """The schedule's number of epochs, from the _epochs_N segment of the run's path; None for a copied log."""
    m = re.search(r'_epochs_(\d+)/', path.replace(os.sep, '/'))
    return int(m.group(1)) if m else None


def label(path):
    p = path.replace(os.sep, '/')
    arm, seed = re.search(r'(quadratic|linear)_', p), re.search(r'seed_(\d+)', p)
    steps = re.search(r'iter_(\d+)_', p)
    norm = re.search(r'iter_\d+_(?:quadratic|linear)_([a-z0-9]+)_norm_', p)
    name = os.path.basename(p)
    if name != 'stdout.log':           # a copied log: its file name says what it is
        return name.replace('_stdout.log', '')
    loss = re.search(r'/loss_([^/]+)/', p)
    loss = ', loss %s' % loss.group(1) if loss and loss.group(1) != 'log_ratio_exp_cond_8' else ''
    return '%s T=%s, %s, %s epochs%s, seed %s' % (arm.group(1) if arm else '?', steps.group(1) if steps else '?',
                                                norm.group(1) if norm else '?', schedule_epochs(p) or '?', loss,
                                                seed.group(1) if seed else '?')


def verdict_text(v):
    """'usable', or 'NOT usable' with its reasons."""
    if v['usable']:
        return 'usable'
    why = (['%d collapses' % v['collapses']] if v['collapses'] else []) + (['no take-off'] if v['took_off'] is False else [])
    return 'NOT usable (%s)' % ', '.join(why) if why else 'NOT usable'


def reasons(done):
    """The reasons the configuration's finished runs are not usable, counted apart (a run may have both)."""
    collapsed = sum(1 for v in done if v['collapses'])
    grounded = sum(1 for v in done if v['took_off'] is False)
    why = (['%d with collapses' % collapsed] if collapsed else []) + (['%d did not take off' % grounded] if grounded else [])
    return '   (%s)' % '; '.join(why) if why else ''


def check(run_dir):
    v = read_run(os.path.join(run_dir, 'stdout.log'))
    if v is None:
        print("PLATEAU CHECK  %s\n  no evaluation in stdout.log, so the run cannot be judged" % run_dir)
        return 2
    if 'unfinished' in v:
        print("PLATEAU CHECK  %s\n  unfinished: %d of %d epochs evaluated, so the run has no plateau yet" % ((run_dir,) + v['unfinished']))
        print("  verdict   UNFINISHED")
        return 3
    print("PLATEAU CHECK  %s" % run_dir)
    print("  plateau epochs %d to %d (%d evaluations), %d collapses; median model: epoch %d, held-out %.3f"
          % (v['first_epoch'], v['last_epoch'], v['evaluations'], v['collapses'], v['median_epoch'], v['median_held_out']))
    if v['took_off'] is not None:
        print("  take-off line %.3f: %s" % (v['takeoff_line'], 'passed' if v['took_off'] else 'NOT passed'))
    print("  verdict   %s" % ('USABLE' if v['usable'] else 'NOT USABLE'))
    return 0 if v['usable'] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', default=os.path.join(ROOT, 'checkpoints', 'randnla', 'logm_backbone'))
    ap.add_argument('--check', metavar='RUN_DIR', help='judge one run directory; exit 0 usable, 1 not usable, 2 no log, 3 unfinished')
    a = ap.parse_args()
    if a.check:
        raise SystemExit(check(a.check))

    rows = []
    for d, _, files in os.walk(a.root):
        for name in files:
            if name.endswith('stdout.log'):
                v = read_run(os.path.join(d, name))
                if v is not None:
                    rows.append((label(os.path.join(d, name)), os.path.join(d, name), v))
    if not rows:
        print("no runs with evaluations under %s" % a.root)
        return
    print("%-46s %7s %13s %6s %9s %10s %9s %8s %7s  %s" % ('run', 'epochs', 'plateau', 'evals', 'collapses', 'median at', 'held-out', 'final', 'x Cheb', 'verdict'))
    for name, _, v in sorted(rows):
        if 'unfinished' in v:
            print("%-46s %7d %13s %6s %9s %10s %9s %8.3f %7s  unfinished (%d of %d epochs)" % (
                (name, v['epochs'], '', '', '', '', '', v['final'], '') + v['unfinished']))
            continue
        agree = '' if 'agrees' not in v else ('  (plateau.json agrees)' if v['agrees'] else '  (DISAGREES with plateau.json)')
        print("%-46s %7d %6d to %4d %6d %9d %10d %9.3f %8.3f %7.1f  %s%s" % (
            name, v['epochs'], v['first_epoch'], v['last_epoch'], v['evaluations'], v['collapses'], v['median_epoch'],
            v['median_held_out'], v['final'], v['median_held_out'] / v['cheb'], verdict_text(v), agree))

    # one configuration = the runs that differ only by their seed: the same path once the seed is taken out
    groups = {}
    for name, path, v in rows:
        key = re.sub(r'seed_\d+', '', path.replace(os.sep, '/'))
        groups.setdefault(key, (re.sub(r'[ _,]*seed[ _]\d+', '', name), []))[1].append(v)
    print("\n%-40s %12s   %s" % ('configuration', 'reliability', 'quality: median model of the usable seeds, held-out log ratio'))
    for config, vs in sorted(groups.values(), key=lambda g: g[0]):
        done = [v for v in vs if 'unfinished' not in v]
        usable = sorted(v['median_held_out'] for v in done if v['usable'])
        waiting = '   (%d unfinished, not counted)' % (len(vs) - len(done)) if len(done) < len(vs) else ''
        print("%-40s %5d of %-4d   %s%s%s" % (config, len(usable), len(done), ', '.join('%.2f' % x for x in usable) or '-',
                                            reasons(done), waiting))

if __name__ == '__main__':
    main()
