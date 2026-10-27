#!/usr/bin/env python
"""Re-derive the two counted claims that the Chebyshev coefficient fix invalidated.

Both are counts read off a plot rather than ratios from a solver, so the
re-run of the board and the probe sweep does not refresh them.

  B2  "AutoSpec leaves one eigenvalue near the difficult end of the spectrum;
       Chebyshev leaves 574 of 6084."  Needs a full-spectrum npz, i.e. one
       produced with --full_spectrum, where the evaluation points are the
       matrix's own eigenvalues rather than a uniform grid.

  B8  "Chebyshev has eleven turning points at the same cost and AutoSpec has
       ten, so one oscillation is spent above the largest eigenvalue."  Needs a
       fine grid; the plot script's default of 2000 points is too coarse to
       separate adjacent extrema reliably, so regenerate with --grid 200000.

Usage
-----
    python tools/recount_b2_b8.py --placement /tmp/fs_nostruct.npz /tmp/fs_cond8.npz ~/hist_paper.npz
    python tools/recount_b2_b8.py --turning   /tmp/fine_nostruct.npz /tmp/fine_cond8.npz

Nothing is written; every number is printed.
"""
import argparse
import os

import numpy as np


def load(path):
    d = np.load(os.path.expanduser(path), allow_pickle=True)
    for k in ("grid", "r_autospec", "r_chebyshev", "lambda_min", "lambda_max"):
        if k not in d.files:
            raise SystemExit("%s: missing %r -- not a plot_residual_polynomial npz"
                             % (path, k))
    return d


def preconditioned(d, which):
    """lambda * P(lambda), normalised by its own maximum over the spectrum.

    r = 1 - lambda P(lambda) by construction, so this inverts that. Restricted
    to [lambda_min, lambda_max]: outside the spectral interval the polynomial
    grows without bound and would dominate the normalisation.
    """
    g = np.asarray(d["grid"], dtype=float)
    lo, hi = float(d["lambda_min"]), float(d["lambda_max"])
    m = (g >= lo) & (g <= hi)
    ap = 1.0 - np.asarray(d["r_%s" % which], dtype=float)[m]
    return g[m], np.abs(ap) / np.abs(ap).max()


def placement(paths, fractions):
    print("\nB2 -- where the preconditioned eigenvalues land")
    print("   counts are of DISTINCT eigenvalues at which the polynomial was")
    print("   evaluated, not weighted by multiplicity; the original 574 was")
    print("   taken with multiplicity, so compare the two methods with each")
    print("   other rather than against that figure.\n")
    head = "%-26s %8s" % ("run", "points") + "".join("%12s" % ("< %g" % f) for f in fractions)
    print(head); print("-" * len(head))
    for p in paths:
        d = load(p)
        for which, label in (("autospec", "AutoSpec"), ("chebyshev", "Chebyshev")):
            g, ap = preconditioned(d, which)
            cells = "".join("%12d" % int((ap < f).sum()) for f in fractions)
            print("%-26s %8d%s" % ("%s  %s" % (os.path.basename(p)[:14], label),
                                   g.size, cells))


def turning(paths):
    print("\nB8 -- turning points and oscillations inside the spectrum")
    print("   turning points: sign changes of the first difference of |lambda P|")
    print("   crossings:      sign changes of the residual r = 1 - lambda P\n")
    head = "%-30s %10s %11s" % ("run", "turning", "crossings")
    print(head); print("-" * len(head))
    for p in paths:
        d = load(p)
        g = np.asarray(d["grid"], dtype=float)
        lo, hi = float(d["lambda_min"]), float(d["lambda_max"])
        m = (g >= lo) & (g <= hi)
        for which, label in (("autospec", "AutoSpec"), ("chebyshev", "Chebyshev")):
            r = np.asarray(d["r_%s" % which], dtype=float)[m]
            ap = np.abs(1.0 - r)
            dv = np.diff(ap)
            dv = dv[dv != 0.0]
            turns = int((np.sign(dv[1:]) != np.sign(dv[:-1])).sum())
            rr = r[r != 0.0]
            cross = int((np.sign(rr[1:]) != np.sign(rr[:-1])).sum())
            print("%-30s %10d %11d" % ("%s  %s" % (os.path.basename(p)[:16], label),
                                       turns, cross))
    print("\n   a coarse grid merges adjacent extrema and undercounts; if these")
    print("   numbers move when the grid is refined, the grid is still too coarse")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--placement", nargs="+", metavar="NPZ")
    ap.add_argument("--turning", nargs="+", metavar="NPZ")
    ap.add_argument("--fractions", nargs="+", type=float,
                    default=[0.10, 0.25], help="thresholds as a fraction of the max")
    a = ap.parse_args()
    if not a.placement and not a.turning:
        raise SystemExit("give --placement and/or --turning")
    if a.placement:
        placement(a.placement, a.fractions)
    if a.turning:
        turning(a.turning)


if __name__ == "__main__":
    main()
