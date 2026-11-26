"""Random-matrix suite, item 2: figures from existing results only (no fitting, no evaluation).

Reads job_summary/2026-11-25/rmt_pool/results.json; writes job_summary/2026-11-25/rmt_figures/:
  dataset_main.png   median error of log A per κ on the dataset matrices (T94 + held-out; validation family)
  mismatch.png       mismatch ablation heatmap (one-family arms and the "everything" arm, per tested family)
  tail_index.png     error against the tail index ν for the three HTMP arms
  usage_dataset.md   which candidate groups the "everything" arm picks on the dataset matrices
"""
import json
import os
import re
from collections import Counter, defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
RES = os.path.join(ROOT, 'job_summary', '2026-11-25', 'rmt_pool', 'results.json')
OUT = os.path.join(ROOT, 'job_summary', '2026-11-25', 'rmt_figures')

SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
S = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']   # fixed categorical order
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'font.size': 10})


def fmt(x):
    return '%.1e' % x


def dataset_main(r):
    lines = [('everything', 'suite classifier (all families; method in focus)', S[0], 'o', 2.4, '-'),
             ('selector table, nearest rows', 'selector table, nearest rows (previous best)', S[1], 's', 1.4, '-'),
             ('case 2 classifier', 'case 2 classifier (two generators only)', S[2], 'D', 1.4, '-'),
             ('eigh float32', 'float32 eigh', S[3], 'v', 1.4, '-'),
             ('Chebyshev-PS (10)', 'Chebyshev-PS, 10 products', S[4], '^', 1.4, '-'),
             ('ISS (10)', 'ISS, 10 products', S[5], 'P', 1.4, '-'),
             ('series (1024 terms)', 'series, 1024 terms', S[6], 'X', 1.4, '-'),
             ('pool ceiling (at the eigenvalues)', 'pool ceiling (best of the 900 candidates per matrix)', INK2, None, 1.4, '--')]
    sets = [(('T94', 'held-out'), 'T94 + held-out (final test), 8 matrices per κ'),
            (('validation family',), 'validation family, 2 to 3 matrices per κ')]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True)
    for ax, (fams, title) in zip(axes, sets):
        x = [d for d in r['dense'] if d['family'] in fams]
        ks = sorted({d['kappa'] for d in x})
        on = np.array([abs(np.log10(k) - round(np.log10(k))) < 1e-9 for k in ks])
        for k in ks:
            if abs(np.log10(k) - round(np.log10(k))) < 1e-9:
                ax.axvline(k, color=GRID, lw=2.5, zorder=0)
        for key, lab, c, mk, lw, ls in lines:
            m = np.array([np.median([d['err'][key] for d in x if d['kappa'] == k]) for k in ks])
            ax.plot(ks, m, color=c, lw=lw, ls=ls, label=lab, zorder=3 if key == 'everything' else 2)
            if mk:
                ax.scatter(np.array(ks)[on], m[on], s=42, marker=mk, color=c, edgecolor=SURF, linewidth=1, zorder=4)
                ax.scatter(np.array(ks)[~on], m[~on], s=42, marker=mk, facecolor=SURF, edgecolor=c, linewidth=1.4, zorder=4)
            if key == 'everything':
                for k, v in zip(ks, m):
                    ax.annotate(fmt(v), (k, v), xytext=(0, -14), textcoords='offset points', ha='center', fontsize=7.5, color=INK,
                                zorder=5, bbox=dict(boxstyle='round,pad=0.15', fc=SURF, ec='none', alpha=0.85))
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('condition number κ (grey bands: κ on a table row)')
    axes[0].set_ylabel('median relative error of log A')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=lw, ls=ls, marker=mk, ms=7, mec=SURF) for _, _, c, mk, lw, ls in lines]
    fig.legend(h, [lb for _, lb, *_ in lines], loc='lower center', ncol=4, frameon=False, fontsize=9)
    fig.suptitle('Dataset matrices: median error of log A per κ. Filled markers: κ on a table row; open markers: between rows.\n'
                 'Numbers: the suite classifier\'s median error.', fontsize=11)
    fig.subplots_adjust(top=0.86, bottom=0.2, left=0.06, right=0.99, wspace=0.05)
    fig.savefig(os.path.join(OUT, 'dataset_main.png'), dpi=160)
    plt.close(fig)


def mismatch(r):
    mm = r['mismatch']
    rows = list(mm.keys())                                       # 8 one-family arms, then "everything"
    cols = [c for c in rows if c != 'everything']
    V = np.array([[mm[a][c] for c in cols] for a in rows])
    div = V > 1e3                                                # median error above 1: the arm diverges
    L = np.log10(np.clip(V, 1 / 30, 30))
    cmap = LinearSegmentedColormap.from_list('div', ['#1c5cab', '#86b6ef', '#f0efec', '#f2a7a6', '#b32d2d'])
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    ax.grid(False)
    im = ax.imshow(np.where(div, np.nan, L), cmap=cmap, norm=TwoSlopeNorm(vmin=-np.log10(30), vcenter=0, vmax=np.log10(30)), aspect='auto')
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            if div[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor='#383835', hatch='///', edgecolor=SURF, lw=0))
                ax.text(j, i, 'diverges', ha='center', va='center', fontsize=8.5, color=SURF, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.25', fc='#383835', ec='none'))
            else:
                v = V[i, j]
                ax.text(j, i, '%.2f' % v if v < 10 else '%.1f' % v, ha='center', va='center', fontsize=9,
                        color=SURF if abs(L[i, j]) > 1.0 else INK, fontweight='bold' if i == j else 'normal')
    ax.axhline(len(rows) - 1.5, color=INK, lw=1.5)
    short = {'Marchenko-Pastur': 'Marchenko-\nPastur', 'low rank plus noise': 'low rank\nplus noise', 'polynomial decay': 'polynomial\ndecay',
             'isolated-top spectra': 'isolated-top\nspectra', 'original-generator spectra': 'original-\ngenerator\nspectra'}
    ax.set_xticks(range(len(cols)), [short.get(c, c) for c in cols], fontsize=9)
    ax.set_yticks(range(len(rows)), ['only ' + a if a != 'everything' else 'everything (all families)' for a in rows], fontsize=9)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.set_xlabel('tested on (spectra of this family)')
    ax.set_ylabel('pool and classifier built on')
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    t = [1 / 30, 0.1, 0.3, 1, 3, 10, 30]
    cb.set_ticks(np.log10(t), labels=['1/30', '0.1', '0.3', '1', '3', '10', '30'])
    cb.set_label('median per-matrix ratio to the tested family\'s own arm (log scale)')
    fig.suptitle('Mismatch ablation: error of an arm built on one family, over the error of the tested family\'s own arm.\n'
                 '1 = as good as its own arm; above 1 = worse. Diverges: median error of log A above 1.', fontsize=11, y=0.985)
    fig.subplots_adjust(top=0.79, bottom=0.03, left=0.21, right=0.94)
    fig.savefig(os.path.join(OUT, 'mismatch.png'), dpi=160)
    plt.close(fig)


def tail_index(r):
    b = r['tail_index']['by ν']
    lo = np.array([x['nu'][0] for x in b])
    hi = np.array([x['nu'][1] for x in b])
    mid = np.sqrt(lo * hi)
    arms = [('everything', 'all families (everything arm)', S[0], 'o', 2.4),
            ('HTMP ν < 4 only', 'HTMP ν < 4 only (trained on heavier tails)', S[1], 's', 1.6),
            ('HTMP ν ≥ 4 only', 'HTMP ν ≥ 4 only (trained on lighter tails)', S[2], 'D', 1.6)]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.axvspan(lo.min(), 4, color='#f0efec', zorder=0)
    ax.axvline(4, color=INK2, ls='--', lw=1.2)
    ax.text(3.9, 0.97, 'ν < 4 (heavier tails)', transform=ax.get_xaxis_transform(), ha='right', va='top', color=INK2)
    ax.text(4.1, 0.97, 'ν ≥ 4 (lighter tails)', transform=ax.get_xaxis_transform(), ha='left', va='top', color=INK2)
    M = {}
    for key, lab, c, mk, lw in arms:
        M[key] = np.array([x[key] for x in b])
        ax.plot(mid, M[key], color=c, lw=lw, marker=mk, ms=7, mec=SURF, label=lab, zorder=3)
    for i in range(len(b)):                                       # out-of-distribution ratios, against the other side's own arm
        if hi[i] <= 4:
            v, ref, c = M['HTMP ν ≥ 4 only'][i], M['HTMP ν < 4 only'][i], S[2]
        else:
            v, ref, c = M['HTMP ν < 4 only'][i], M['HTMP ν ≥ 4 only'][i], S[1]
        ax.annotate('×%.1f' % (v / ref), (mid[i], v), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=8.5, color=INK)
    ax.set_xscale('log')
    ax.set_yscale('log')
    edges = sorted(set(lo) | set(hi))
    ax.set_xticks(edges, ['%g' % round(e, 1) for e in edges])
    ax.minorticks_off()
    lo_y, hi_y = ax.get_ylim()
    ax.set_ylim(lo_y, hi_y * 1.8)
    ax.set_xlabel('tail index ν of the HTMP test spectra (bins; markers at the bin centre)')
    ax.set_ylabel('median relative error of log A')
    ax.legend(frameon=False, loc='lower left', fontsize=9)
    ax.set_title('Heavy-tailed spectra: error against the tail index, three classifiers.\n'
                 'Numbers: out-of-distribution arm over the in-distribution arm in that bin (ratio of medians).', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'tail_index.png'), dpi=160)
    plt.close(fig)


def group_of(label):
    if label.startswith('Chebyshev'):
        return 'Chebyshev-PS (10)', 'Chebyshev'
    m = re.match(r'^(.*?)( row, log10| single fit)', label)
    fam, kind = m.group(1), 'row' if 'row' in m.group(2) else 'single fit'
    fam = {'isolated-top': 'isolated-top spectra', 'original-generator': 'original-generator spectra'}.get(fam, fam)
    return fam, kind


def usage(r):
    sets = [(('T94', 'held-out'), 'T94 + held-out'), (('validation family',), 'validation family')]
    cnt, n, cands = {}, {}, defaultdict(set)
    for fams, name in sets:
        x = [d for d in r['dense'] if d['family'] in fams]
        n[name] = len(x)
        cnt[name] = Counter()
        for d in x:
            lab = d['choice']['everything']
            g = group_of(lab)
            cnt[name][g] += 1
            cands[g].add(lab)
    groups = sorted(set(cnt['T94 + held-out']) | set(cnt['validation family']), key=lambda g: -(cnt['T94 + held-out'][g] + cnt['validation family'][g]))
    L = ['# Candidates the "everything" arm picks on the dataset matrices', '',
         'From `job_summary/2026-11-25/rmt_pool/results.json` (choice per matrix, dense float32, 12 κ, on and between rows). '
         'Groups never picked are left out; the pool has 900 candidates in 19 groups.', '',
         '| family | kind | T94 + held-out: picks (share of %d) | validation family: picks (share of %d) | distinct candidates picked |' % (n['T94 + held-out'], n['validation family']),
         '|---|---|---|---|---|']
    for g in groups:
        a, v = cnt['T94 + held-out'][g], cnt['validation family'][g]
        L.append('| %s | %s | %d (%.0f%%) | %d (%.0f%%) | %d |' % (g[0], g[1], a, 100 * a / n['T94 + held-out'], v, 100 * v / n['validation family'], len(cands[g])))
    tot = Counter()
    for name in cnt:
        for g, c in cnt[name].items():
            tot[g[1]] += c
    L += ['', 'All 126 matrices: %s; %d distinct candidates picked.' % (', '.join('%s %d' % (k, c) for k, c in tot.most_common()),
                                                                           sum(len(s) for s in cands.values()))]
    with open(os.path.join(OUT, 'usage_dataset.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    with open(RES, encoding='utf-8') as f:
        r = json.load(f)
    dataset_main(r)
    mismatch(r)
    tail_index(r)
    usage(r)
