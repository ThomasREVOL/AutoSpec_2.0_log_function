#!/usr/bin/env python
"""What the backbone's training spectra actually look like (worklist items C and A).

Six training sets are compared, each at the five training dimensions:

    original     the generator before M30. It rebuilt its Sobol engine from a
                 fixed seed on every call, so four of the five shape parameters
                 were the same for every spectrum. Regenerated here by handing
                 the current generator a fresh engine on each call, which is the
                 only difference in its code (M31 changed which random stream a
                 few draws come from, not their distribution).
    corrected    the current generator, clean.
    gap 0.5      the "gap" spike mode, the one every spiked model so far was
    gap 0.9      trained on: in that fraction of spectra, the one to four
                 smallest eigenvalues are divided by one factor between 1 and 10.
    cluster 0.5  the "cluster" spike mode (item A): the 10 to 30 smallest
    cluster 0.9  eigenvalues bent down by a profile that starts at 1 at the bulk
                 and levels off at a floor, with the same bound of 10 on how far
                 the smallest one drops.

A set is read from the cache the models were trained on when it exists
(data/randnla/linsolve_train_datasets/train/dtype_single/shift_0.0[_spike_X[_cluster]]),
and regenerated otherwise; the printed table says which. Every spectrum is
normalised so that its largest eigenvalue is 1, so kappa(A) = 1 / smallest.

The figure has eight panels:
  (a) shape: the spread of log eigenvalue against relative position, at dim 1000
  (b) condition number: kappa(A) against dimension, median and 5 to 95%
  (c) gap injection: the smallest 40 eigenvalues of three spectra, before and
      after the gap step
  (d) separation: for each spectrum, the largest ratio between neighbouring
      eigenvalues among its 20 smallest. The unspiked distribution sits around
      1.4, and anything above about 3 is a clearly separated outlier
  (e) cluster injection: the same three spectra, before and after the cluster step
  (f) tail shape: the smallest 40 eigenvalues at dim 1000, each divided by the
      40th smallest, median over spectra. A clean tail is nearly flat, a gap
      tail stays flat and then drops in its last few entries, and a cluster
      tail descends smoothly and levels off at the bottom.
  (g) head shape: the largest 40 eigenvalues at dim 1000, each divided by the
      largest, median over spectra: the end the backbone's other five inputs
      come from (worklist T16)
  (h) head separation: as (d), at the top, among the 20 largest eigenvalues

It also prints, per set and dimension, the share of the paper's structural
term that the hardest 5% of a 500-spectrum batch carry. That term's pull on a
sample is proportional to kappa(P), and a good preconditioner has kappa(P)
close to kappa(A), so this share is how strongly the hardest spectra dominate
the term. A scale-free (log) term would give them 5%.

Usage, from the repository root (CPU is enough, a few minutes):
    python tools/plot_training_spectra.py --out figures/training_spectra
writes figures/training_spectra.png and prints the summary table.
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "src")
import utils.generate_eigenspectrum as G   # noqa: E402

DIMS = [100, 200, 500, 1000, 2000]
CACHE = "data/randnla/linsolve_train_datasets/train/dtype_single"
# name, cache directory (None: always regenerate), spike ratio, spike mode
SETS = [("original", None, 0.0, "gap"), ("corrected", "shift_0.0", 0.0, "gap"),
        ("gap 0.5", "shift_0.0_spike_0.5", 0.5, "gap"), ("gap 0.9", "shift_0.0_spike_0.9", 0.9, "gap"),
        ("cluster 0.5", "shift_0.0_spike_0.5_cluster", 0.5, "cluster"),
        ("cluster 0.9", "shift_0.0_spike_0.9_cluster", 0.9, "cluster")]
COLOURS = {"original": "#7a7a7a", "corrected": "#1f5fa8", "gap 0.5": "#d08a1c", "gap 0.9": "#b8322a",
           "cluster 0.5": "#4fa37a", "cluster 0.9": "#1d6b45"}
BATCH, TOP, TAIL, WINDOW = 500, 0.05, 20, 40


def regenerate(n, dim, spike, mode, original, seed):
    torch.manual_seed(seed)
    G.GEN.manual_seed(seed)
    fresh = G.sobol_hyper_samples
    if original:
        # the pre-M30 behaviour: a new engine from the same seed on every call
        G.sobol_hyper_samples = lambda k, engine=None: fresh(
            k, engine=torch.quasirandom.SobolEngine(dimension=5, scramble=True, seed=G.SEED))
    else:
        G._SOBOL_ENGINE = torch.quasirandom.SobolEngine(dimension=5, scramble=True, seed=G.SEED)
    try:
        return G.generate_linsolve(num_batches=1, batch_size=n, dim=dim, spike_ratio=spike,
                                   spike_mode=mode).reshape(n, dim)
    finally:
        G.sobol_hyper_samples = fresh


def load(name, sub, spike, mode, dim, n, rng):
    if sub is not None:
        files = sorted(glob.glob(os.path.join(CACHE, sub, "dim_%d_*.pt" % dim)))
        if files:
            X = torch.load(files[0], map_location="cpu")
            X = X.reshape(-1, X.shape[-1]).float()
            assert X.shape[-1] == dim, "%s: expected dim %d, got %s" % (files[0], dim, tuple(X.shape))
            keep = rng.choice(X.shape[0], size=min(n, X.shape[0]), replace=False)
            return X[np.sort(keep)].numpy(), "cache, %d of %d" % (len(keep), X.shape[0])
    X = regenerate(n, dim, spike, mode, original=(name == "original"), seed=1000 + dim)
    return X.numpy(), "regenerated, %d" % n


def stats(X):
    X = np.sort(X, axis=1)[:, ::-1]
    X = X / X[:, :1]
    kappa = 1.0 / X[:, -1]
    tail = X[:, -(TAIL + 1):]
    gap = (tail[:, :-1] / tail[:, 1:]).max(axis=1)
    drop = X[:, -WINDOW] / X[:, -1]             # how far the tail falls over its last 40 entries
    k = kappa[: len(kappa) // BATCH * BATCH].reshape(-1, BATCH) if len(kappa) >= BATCH else kappa[None]
    top = max(1, int(round(TOP * k.shape[1])))
    ks = np.sort(k, axis=1)[:, ::-1]
    share = float(np.mean(ks[:, :top].sum(axis=1) / ks.sum(axis=1)))
    return X, kappa, gap, drop, share


def example_panel(ax, mode, dim=1000, seeds=(11, 12, 13)):
    """The same clean spectra before and after one spike step."""
    step = G._add_low_spikes if mode == "gap" else G._add_low_cluster
    for j, seed in enumerate(seeds):
        clean = regenerate(1, dim, 0.0, "gap", original=False, seed=seed)[0]
        G.GEN.manual_seed(seed)
        spiked = step(clean.clone())
        spiked = torch.sort(spiked, descending=True).values
        spiked = spiked / spiked[0]
        moved = int((spiked != clean).sum())
        g = float(clean[-1] / spiked[-1])
        idx = np.arange(dim - 40, dim)
        off = 10.0 ** (-1.0 * j)          # stack the three examples vertically
        c = ["#1f5fa8", "#2a8a5a", "#6b3fa0"][j]
        ax.semilogy(idx, clean[-40:].numpy() * off, "-", color=c, lw=1.2)
        ax.semilogy(idx, spiked[-40:].numpy() * off, "o", color=c, ms=3.2, mfc="none")
        ax.annotate("%d moved, smallest / %.1f" % (moved, g), (idx[-1], float(spiked[-1]) * off),
                    textcoords="offset points", xytext=(-4, -12), ha="right", fontsize=8, color=c)
    ax.set_title("(%s) %s injection, smallest 40 eigenvalues at dim %d\n"
                 "line: clean spectrum, circles: same spectrum after the %s step"
                 % ("c" if mode == "gap" else "e", mode, dim, mode), fontsize=9)
    ax.set_xlabel("eigenvalue index")
    ax.set_ylabel("eigenvalue (examples offset by 10x)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="figures/training_spectra", help="output path without extension")
    ap.add_argument("--n", type=int, default=2000, help="spectra per set and dimension")
    ap.add_argument("--shape_dim", type=int, default=1000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    R = {}
    print("%-11s %5s  %-22s | %9s %9s %9s  %8s  %8s  %9s  %11s" % (
        "set", "dim", "source", "kappa p5", "median", "p95", "in 1e2-5", "gap > 3", "top-5% pull",
        "tail drop"))
    for name, sub, spike, mode in SETS:
        for dim in DIMS:
            X, src = load(name, sub, spike, mode, dim, args.n, rng)
            X, kappa, gap, drop, share = stats(X)
            R[name, dim] = (X, kappa, gap, drop, share)
            q = np.percentile(kappa, [5, 50, 95])
            print("%-11s %5d  %-22s | %9.3g %9.3g %9.3g  %7.1f%%  %7.1f%%  %8.1f%%  %11.1f" % (
                name, dim, src, q[0], q[1], q[2], 100 * np.mean((kappa >= 1e2) & (kappa <= 1e5)),
                100 * np.mean(gap > 3), 100 * share, float(np.median(drop))))
        print()
    print("tail drop: median of (%dth smallest / smallest); read it at dim 500 and above" % WINDOW)

    fig, axes = plt.subplots(4, 2, figsize=(12, 18.5))
    ax = axes[0, 0]
    for name in ("original", "corrected"):
        X = R[name, args.shape_dim][0]
        L = np.log10(X)
        t = np.linspace(0, 1, X.shape[1])
        p5, p25, p50, p75, p95 = np.percentile(L, [5, 25, 50, 75, 95], axis=0)
        c = COLOURS[name]
        ax.fill_between(t, p5, p95, color=c, alpha=0.18, lw=0)
        ax.fill_between(t, p25, p75, color=c, alpha=0.35, lw=0)
        ax.plot(t, p50, color=c, lw=1.5, label="%s: median, 25-75%%, 5-95%%" % name)
    ax.set_title("(a) spectrum shape at dim %d, clean sets" % args.shape_dim, fontsize=9)
    ax.set_xlabel("relative position i / (d - 1)")
    ax.set_ylabel("log10 eigenvalue (largest = 1)")
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[0, 1]
    ax.axhspan(2, 5, color="#e8e2c8", alpha=0.6, lw=0, label="paper's stated range 1e2 to 1e5")
    for j, (name, _, _, _) in enumerate(SETS):
        q = np.array([np.percentile(np.log10(R[name, d][1]), [5, 50, 95]) for d in DIMS])
        x = np.arange(len(DIMS)) + (j - (len(SETS) - 1) / 2) * 0.1
        ax.errorbar(x, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o-", ms=4, lw=1.2,
                    capsize=3, color=COLOURS[name], label=name)
    ax.set_xticks(range(len(DIMS)))
    ax.set_xticklabels([str(d) for d in DIMS])
    ax.set_title("(b) condition number by training dimension: median and 5 to 95%", fontsize=9)
    ax.set_xlabel("training dimension")
    ax.set_ylabel("log10 kappa(A)")
    ax.legend(fontsize=8, loc="upper left")

    example_panel(axes[1, 0], "gap")

    ax = axes[1, 1]
    bins = np.logspace(0, np.log10(12), 60)
    for name, _, _, _ in SETS:
        g = np.concatenate([R[name, d][2] for d in DIMS])
        ax.hist(g, bins=bins, histtype="step", lw=1.4, color=COLOURS[name], density=True,
                label="%s: %.0f%% above 3" % (name, 100 * np.mean(g > 3)))
    ax.axvline(3, color="k", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("(d) largest neighbour ratio among the %d smallest eigenvalues, all dims" % TAIL, fontsize=9)
    ax.set_xlabel("max lambda_i / lambda_(i+1)")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)

    example_panel(axes[2, 0], "cluster")

    ax = axes[2, 1]
    for name in ("corrected", "gap 0.9", "cluster 0.9"):
        X = R[name, args.shape_dim][0][:, -WINDOW:]
        T = np.log10(X / X[:, :1])
        med, lo, hi = np.percentile(T, [50, 25, 75], axis=0)
        k = np.arange(WINDOW) - WINDOW + 1
        ax.fill_between(k, lo, hi, color=COLOURS[name], alpha=0.18, lw=0)
        ax.plot(k, med, "o-", ms=2.5, lw=1.3, color=COLOURS[name], label="%s: median, 25-75%%" % name)
    ax.set_title("(f) tail shape at dim %d: the smallest %d eigenvalues over the %dth smallest"
                 % (args.shape_dim, WINDOW, WINDOW), fontsize=9)
    ax.set_xlabel("position from the smallest eigenvalue (0 = smallest)")
    ax.set_ylabel("log10 eigenvalue / %dth smallest" % WINDOW)
    ax.legend(fontsize=8, loc="lower left")

    # (g), (h): the top of the spectrum, where the backbone's other five inputs come from (worklist T16)
    ax = axes[3, 0]
    for name in ("corrected", "gap 0.9", "cluster 0.9"):
        X = R[name, args.shape_dim][0][:, :WINDOW]      # sorted descending, largest = 1
        med, lo, hi = np.percentile(np.log10(X), [50, 25, 75], axis=0)
        k = np.arange(WINDOW)
        ax.fill_between(k, lo, hi, color=COLOURS[name], alpha=0.18, lw=0)
        ax.plot(k, med, "o-", ms=2.5, lw=1.3, color=COLOURS[name], label="%s: median, 25-75%%" % name)
    ax.set_title("(g) head shape at dim %d: the largest %d eigenvalues over the largest"
                 % (args.shape_dim, WINDOW), fontsize=9)
    ax.set_xlabel("position from the largest eigenvalue (0 = largest)")
    ax.set_ylabel("log10 eigenvalue / largest")
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[3, 1]
    bins = np.logspace(0, np.log10(12), 60)
    for name, _, _, _ in SETS:
        g = np.concatenate([(lambda H: (H[:, :-1] / H[:, 1:]).max(axis=1))(R[name, d][0][:, :TAIL + 1]) for d in DIMS])
        ax.hist(g, bins=bins, histtype="step", lw=1.4, color=COLOURS[name], density=True,
                label="%s: median %.3f" % (name, float(np.median(g))))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("(h) largest neighbour ratio among the %d largest eigenvalues, all dims" % TAIL, fontsize=9)
    ax.set_xlabel("max lambda_i / lambda_(i+1)")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out + ".png", dpi=160)
    print("wrote %s.png" % args.out)


if __name__ == "__main__":
    main()
