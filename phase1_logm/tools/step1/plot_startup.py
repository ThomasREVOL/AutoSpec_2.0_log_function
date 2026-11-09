# -*- coding: utf-8 -*-
"""Start-up of the log-input runs, with and without the warm-up: held-out score per epoch (step 1's objective, the
inverse), epochs 0 to 400. Left: the 130-epoch warm-up, both arms (log input alone, and with the penalty at 0.3), 20
runs. Right: no warm-up (WARMUP=0.001), log input alone, 10 runs. The runs that did not train, or fell back for a long
time, are highlighted. Also prints the take-off epoch (first epoch above 12 that stays above it for the next 10
epochs, as takeoff_summary.py) and the plateau median of every run, to check against Code's tables.

Writes phase1_logm/results/step1_startup.png. Run from the repository root:
    python phase1_logm/tools/step1/plot_startup.py
"""
import glob
import json
import os
import re
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HELD = re.compile(r'^Held-out Evaluation: Epoch\s+(\d+) .*objective\): (\S+) # Failure cases')
JS = 'job_summary'
WARM = [f'{JS}/2026-11-06/q1300_inlog', f'{JS}/2026-11-07/q1300_inlog',
        f'{JS}/2026-11-06/q1300_inlog_neu03', f'{JS}/2026-11-07/q1300_inlog_neu03']
NOWARM = [f'{JS}/2026-11-08/q1300_inlog_w0001']
LINE = 12.0
EMAX = 400


def runs(folders):
    out = {}
    for f in folders:
        for log in sorted(glob.glob(os.path.join(f, '*_stdout.log'))):
            seed = int(re.search(r'seed_(\d+)', log).group(1))
            arm = 'penalty 0.3' if 'neu03' in log else 'alone'
            held = {}
            for line in open(log, encoding='utf-8', errors='replace'):
                m = HELD.match(line)
                if m:
                    held[int(m.group(1))] = float(m.group(2))
            pj = log.replace('_stdout.log', '_plateau.json')
            med = json.load(open(pj)).get('median_held_out') if os.path.exists(pj) else None
            out[(arm, seed)] = (held, med)   # the 8100 rerun of 7 November is identical; the later copy wins
    return out


def takeoff(held):
    for e in sorted(held):
        w = [held.get(e + k) for k in range(11)]
        if all(v is not None and v > LINE for v in w):
            return e
    return None


def main():
    warm, nowarm = runs(WARM), runs(NOWARM)
    for name, rs in (('warm-up 0.1', warm), ('no warm-up', nowarm)):
        print(name)
        for (arm, seed), (held, med) in sorted(rs.items()):
            print(f'  {arm:12s} {seed}  take-off {takeoff(held)}  plateau median {med:.1f}')
        tk = [takeoff(h) for h, _ in rs.values()]
        print('  never took off:', sum(t is None for t in tk), 'of', len(tk),
              '| median take-off (never = slowest):', statistics.median([t if t is not None else 10 ** 6 for t in tk]),
              '| median plateau median:', statistics.median([m for _, m in rs.values()]))

    ink, ink2, grid = '#14171C', '#4B5361', '#E3E6EA'
    blue, orange, grey2 = '#2a78d6', '#eb6834', '#9AA3AE'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15, 'axes.edgecolor': grey2,
                         'axes.labelcolor': ink2, 'xtick.color': ink2, 'ytick.color': ink2})
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.0), dpi=130, sharey=True)
    for ax, rs, title, bad in ((axes[0], warm, 'With the 130-epoch warm-up (20 runs)', {('penalty 0.3', 8100)}),
                               (axes[1], nowarm, 'Without the warm-up (10 runs)', {('alone', 8500), ('alone', 8300)})):
        if rs is warm:
            ax.axvspan(0, 130, color='#F1F3F5', zorder=0)
            ax.text(65, 4500, 'warm-up', ha='center', va='top', fontsize=12, color=ink2)
        for key, (held, _) in sorted(rs.items(), key=lambda kv: kv[0] in bad):
            ep = [e for e in sorted(held) if e <= EMAX]
            ys = [held[e] for e in ep]
            if key in bad:
                ax.plot(ep, ys, color=orange, lw=2.2, zorder=3)
            else:
                ax.plot(ep, ys, color=blue, lw=1.0, alpha=0.55, zorder=2)
        ax.axhline(LINE, color=ink, lw=1.2, ls='--', zorder=4)
        ax.set_yscale('symlog', linthresh=10)
        ax.set_yticks([-1000, -100, -10, 0, 12, 100, 1000])
        ax.set_yticklabels(['−1000', '−100', '−10', '0', '12', '100', '1000'])
        ax.set_ylim(-1500, 5000)
        ax.set_xlim(0, EMAX)
        ax.set_xlabel('epoch')
        ax.set_title(title, fontsize=15, color=ink, loc='left')
        ax.grid(axis='y', color=grid, lw=0.8)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('held-out score')
    axes[0].text(395, 14.5, 'Chebyshev 10', ha='right', va='bottom', fontsize=12, color=ink)
    axes[0].text(395, 5.2, 'did not train (seed 8100, penalty 0.3)', ha='right', va='top', fontsize=12, color=orange)
    axes[1].text(395, -650, 'did not train (seed 8500)', ha='right', va='bottom', fontsize=12, color=orange)
    axes[1].text(105, -650, 'fell back (seed 8300)', ha='center', va='bottom', fontsize=12, color=orange)
    for ax in axes:
        ax.text(5, -1400, 'flat state: residual exactly 2', ha='left', va='bottom', fontsize=11, color=ink2)
    axes[1].text(200, 1.5, 'residual exactly 1', ha='center', va='bottom', fontsize=11, color=ink2)
    axes[0].text(140, -650, 'seed 8600', ha='center', va='bottom', fontsize=11, color=blue)
    axes[0].text(395, 2600, 'blue: the other runs', ha='right', va='bottom', fontsize=12, color=blue)
    fig.tight_layout()
    out = 'phase1_logm/results/step1_startup.png'
    fig.savefig(out, facecolor='white')
    print('wrote', out)


if __name__ == '__main__':
    main()
