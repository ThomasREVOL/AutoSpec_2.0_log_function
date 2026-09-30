#!/usr/bin/env python
"""What the backbone's training spectra actually look like (worklist item C).

Four training sets are compared, each at the five training dimensions:

    original    the generator before M30. It rebuilt its Sobol engine from a
                fixed seed on every call, so four of the five shape parameters
                were the same for every spectrum. Regenerated here by handing
                the current generator a fresh engine on each call, which is the
                only difference in its code (M31 changed which random stream a
                few draws come from, not their distribution).
    corrected   the current generator, clean. Read from the training cache.
    spike 0.5   the current generator with isolated low eigenvalues injected
    spike 0.9   into that fraction of spectra. Read from the training cache.

A set is read from the cache the models were trained on when it exists
(data/randnla/linsolve_train_datasets/train/dtype_single/shift_0.0[_spike_X]),
and regenerated otherwise; the printed table says which. Every spectrum is
normalised so that its largest eigenvalue is 1, so kappa(A) = 1 / smallest.

The figure has four panels:
  (a) shape: the spread of log eigenvalue against relative position, at dim 1000
  (b) condition number: kappa(A) against dimension, median and 5 to 95%
  (c) injection: the smallest 40 eigenvalues of three spectra, before and
      after the spike step, which is exactly what training sees
  (d) separation: for each spectrum, the largest ratio between neighbouring
      eigenvalues among its 20 smallest. The unspiked distribution sits around
      1.4, and anything above about 3 is a clearly separated outlier
      (generate_eigenspectrum.py, comment in _add_low_spikes).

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
SETS = [("original", None, 0.0), ("corrected", "shift_0.0", 0.0),
        ("spike 0.5", "shift_0.0_spike_0.5", 0.5), ("spike 0.9", "shift_0.0_spike_0.9", 0.9)]
COLOURS = {"original": "#7a7a7a", "corrected": "#1f5fa8", "spike 0.5": "#d08a1c", "spike 0.9": "#b8322a"}
BATCH, TOP, TAIL = 500, 0.05, 20


def regenerate(n, dim, spike, original, seed):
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
        return G.generate_linsolve(num_batches=1, batch_size=n, dim=dim, spike_ratio=spike).reshape(n, dim)
    finally:
        G.sobol_hyper_samples = fresh


def load(name, sub, spike, dim, n, rng):
    if sub is not None:
        files = sorted(glob.glob(os.path.join(CACHE, sub, "dim_%d_*.pt" % dim)))
        if files:
            X = torch.load(files[0], map_location="cpu")
            X = X.reshape(-1, X.shape[-1]).float()
            assert X.shape[-1] == dim, "%s: expected dim %d, got %s" % (files[0], dim, tuple(X.shape))
            keep = rng.choice(X.shape[0], size=min(n, X.shape[0]), replace=False)
            return X[np.sort(keep)].numpy(), "cache, %d of %d" % (len(keep), X.shape[0])
    X = regenerate(n, dim, spike, original=(name == "original"), seed=1000 + dim)
    return X.numpy(), "regenerated, %d" % n


def stats(X):
    X = np.sort(X, axis=1)[:, ::-1]
    X = X / X[:, :1]
    kappa = 1.0 / X[:, -1]
    tail = X[:, -(TAIL + 1):]
    gap = (tail[:, :-1] / tail[:, 1:]).max(axis=1)
    k = kappa[: len(kappa) // BATCH * BATCH].reshape(-1, BATCH) if len(kappa) >= BATCH else kappa[None]
    top = max(1, int(round(TOP * k.shape[1])))
    ks = np.sort(k, axis=1)[:, ::-1]
    share = float(np.mean(ks[:, :top].sum(axis=1) / ks.sum(axis=1)))
    return X, kappa, gap, share


def example_panel(ax, dim=1000, seeds=(11, 12, 13)):
    """The same clean spectrum before and after _add_low_spikes."""
    for j, seed in enumerate(seeds):
        clean = regenerate(1, dim, 0.0, original=False, seed=seed)[0]
        G.GEN.manual_seed(seed)
        spiked = G._add_low_spikes(clean.clone())
        spiked = torch.sort(spiked, descending=True).values
        spiked = spiked / spiked[0]
        moved = int((spiked != clean).sum())
        g = float(clean[-1] / spiked[-1])
        idx = np.arange(dim - 40, dim)
        off = 10.0 ** (-1.0 * j)          # stack the three examples vertically
        c = ["#1f5fa8", "#2a8a5a", "#6b3fa0"][j]
        ax.semilogy(idx, clean[-40:].numpy() * off, "-", color=c, lw=1.2)
        ax.semilogy(idx, spiked[-40:].numpy() * off, "o", color=c, ms=3.2, mfc="none")
        ax.annotate("%d moved, / %.1f" % (moved, g), (idx[-1], float(spiked[-1]) * off),
                    textcoords="offset points", xytext=(-4, -12), ha="right", fontsize=8, color=c)
    ax.set_title("(c) spike injection, smallest 40 eigenvalues at dim %d\n"
                 "line: clean spectrum, circles: same spectrum after the spike step" % dim, fontsize=9)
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
    print("%-10s %5s  %-22s | %9s %9s %9s  %8s  %8s  %9s" % (
        "set", "dim", "source", "kappa p5", "median", "p95", "in 1e2-5", "gap > 3", "top-5% pull"))
    for name, sub, spike in SETS:
        for dim in DIMS:
            X, src = load(name, sub, spike, dim, args.n, rng)
            X, kappa, gap, share = stats(X)
            R[name, dim] = (X, kappa, gap, share)
            q = np.percentile(kappa, [5, 50, 95])
            print("%-10s %5d  %-22s | %9.3g %9.3g %9.3g  %7.1f%%  %7.1f%%  %8.1f%%" % (
                name, dim, src, q[0], q[1], q[2], 100 * np.mean((kappa >= 1e2) & (kappa <= 1e5)),
                100 * np.mean(gap > 3), 100 * share))
        print()

    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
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
    for j, (name, _, _) in enumerate(SETS):
        q = np.array([np.percentile(np.log10(R[name, d][1]), [5, 50, 95]) for d in DIMS])
        x = np.arange(len(DIMS)) + (j - 1.5) * 0.12
        ax.errorbar(x, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o-", ms=4, lw=1.2,
                    capsize=3, color=COLOURS[name], label=name)
    ax.set_xticks(range(len(DIMS)))
    ax.set_xticklabels([str(d) for d in DIMS])
    ax.set_title("(b) condition number by training dimension: median and 5 to 95%", fontsize=9)
    ax.set_xlabel("training dimension")
    ax.set_ylabel("log10 kappa(A)")
    ax.legend(fontsize=8, loc="upper left")

    example_panel(axes[1, 0])

    ax = axes[1, 1]
    bins = np.logspace(0, np.log10(12), 60)
    for name, _, _ in SETS:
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

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out + ".png", dpi=160)
    print("wrote %s.png" % args.out)


if __name__ == "__main__":
    main()
