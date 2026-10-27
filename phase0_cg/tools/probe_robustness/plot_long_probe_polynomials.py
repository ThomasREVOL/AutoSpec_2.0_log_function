#!/usr/bin/env python
"""Figure for the long-probe check (worklist D91, F18): what a longer probe does to each polynomial.

For one matrix (thermal1 by default) and two probe lengths (200 steps plain, 1,000 steps
reorthogonalised, as in D70), the preconditioned values mu = lambda P(lambda), relative to their
maximum, of Chebyshev of degree 11 and of AutoSpec without L_struct, built exactly as in
tools/check_long_probe.py (whose helpers it imports). Three panels on one log scale: Chebyshev
inside the spectrum (from the 10th smallest eigenvalue to the largest), AutoSpec on the same
range, and both near the 10 smallest true eigenvalues, which are marked.

Two steps, so the figure can be restyled without the cluster:
  python -u tools/plot_long_probe_polynomials.py --compute ~/autospec_project/long_probe_curves.npz   # cluster: torch, the model, the matrix
  python tools/plot_long_probe_polynomials.py --plot long_probe_curves.npz --out long_probe_polynomials.png   # anywhere: numpy, matplotlib
"""
import argparse
import os
import sys

import numpy as np

PROBES = [(200, False), (1000, True)]
KS = 10


def compute(out, prob):
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import check_long_probe as c

    os.environ["AUTOSPEC_SCALE_MARGIN"] = "1.0"
    os.environ["AUTOSPEC_LEGACY_INPUT_SCALING"] = "0"
    ckpt = c.model_path("log_ratio_exp")
    assert ckpt, "model without L_struct not found"
    A = c.load_suitesparse(c.LOC, prob, "cpu")
    B = c.Jacobi(A)
    cc = A.to("cpu")
    Asp = sp.csc_matrix((cc.values().numpy(), cc.row_indices().numpy(), cc.ccol_indices().numpy()), shape=tuple(A.shape))
    d = 1.0 / np.sqrt(Asp.diagonal())
    T = (sp.diags(d) @ Asp @ sp.diags(d)).tocsc()
    small = np.sort(spla.eigsh(T, k=KS + 10, sigma=0.0, which="LM", return_eigenvectors=False))[:KS]
    lmax = float(np.max(spla.eigsh(T, k=1, which="LA", return_eigenvectors=False)))
    g_in = np.linspace(small[-1], lmax, 20001)                      # inside the spectrum
    g_lo = np.geomspace(small[0] / 2, 4 * small[-1], 4001)          # around the smallest eigenvalues
    g_all = np.concatenate([np.geomspace(small[0], lmax, 20001), g_in])   # for each curve's maximum
    res = dict(problem=prob, small=small, lmax=lmax, g_in=g_in, g_lo=g_lo)
    for P, reorth in PROBES:
        os.environ["AUTOSPEC_PROBE_REORTH"] = "1" if reorth else "0"
        pr = c.compute_spectral_probe(A, m=P, k=20, seed=42, B=B)
        lo, hi = float(pr.theta_small[0]), float(pr.theta_large[0])
        mi = c.build_model_input_from_probe(pr)
        r = c.infer_coefficients_from_model_input(mi, checkpoint_path=ckpt, degree=None, backbone_input_dim=None,
                                                  num_coeffs=None, model_device="cpu")
        cf = torch.tensor(np.asarray(r.coeffs, dtype=float), dtype=torch.float64)
        mu_c = lambda g: g * c.on(c.Chebyshev, g, degree=11, lambda_min=lo, lambda_max=hi, B=None)
        mu_a = lambda g: g * c.on(c.AutoSpec, g / r.scaling_factor, coeffs=cf, B=None)
        for lab, f in (("cheb", mu_c), ("auto", mu_a)):
            top = np.max(np.abs(f(g_all)))
            res[f"{lab}_{P}_in"] = f(g_in) / top
            res[f"{lab}_{P}_lo"] = f(g_lo) / top
            res[f"{lab}_{P}_at_small"] = f(small) / top
        res[f"ritz_{P}"] = np.array([lo, hi])
        print(f"probe {P}: Ritz [{lo:.3e}, {hi:.4f}]  lowest inside: Chebyshev {res[f'cheb_{P}_in'].min():.5f}, "
              f"AutoSpec {res[f'auto_{P}_in'].min():.5f}", flush=True)
    np.savez(out, **res)
    print("saved", out)


def plot(src, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    z = np.load(src, allow_pickle=True)
    SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
    COL = {"cheb": "#2a78d6", "auto": "#eb6834"}          # categorical slots 1 and 2 of the reference palette
    NAME = {"cheb": "Chebyshev, degree 11", "auto": "AutoSpec, no L$_{struct}$"}
    STY = {200: dict(lw=1.6, alpha=0.5), 1000: dict(lw=2.0, alpha=1.0)}
    small, lmax = z["small"], float(z["lmax"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig = plt.figure(figsize=(12.5, 6.8), facecolor=SURF)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.2, 1.2, 0.95], wspace=0.07, hspace=0.24)
    ref = fig.add_subplot(gs[0, 0])
    grid = {(0, 0): ref}
    for rc in ((0, 1), (1, 0), (1, 1)):
        grid[rc] = fig.add_subplot(gs[rc], sharex=ref, sharey=ref)
    zoom = fig.add_subplot(gs[:, 2], sharey=ref)
    for ax in list(grid.values()) + [zoom]:
        ax.set_facecolor(SURF)
        ax.set_yscale("log")
        ax.set_ylim(1.5e-4, 1.8)
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.tick_params(length=0)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)

    # small multiples: rows = probe length, columns = method; inside the spectrum, linear in lambda
    for r, P in enumerate((200, 1000)):
        for c, lab in enumerate(("cheb", "auto")):
            ax = grid[(r, c)]
            y = z[f"{lab}_{P}_in"]
            ax.plot(z["g_in"], y, color=COL[lab], lw=2.0, solid_capstyle="round")
            # reference: the polynomial's own value at the 10th smallest eigenvalue (the panel's left end)
            ax.axhline(y[0], color=INK2, lw=0.8, zorder=1)
            # the deepest of its dips inside the spectrum
            dips = [j for j in range(1, len(y) - 1) if y[j] < y[j - 1] and y[j] <= y[j + 1]]
            j = min(dips, key=lambda k: y[k])
            ax.plot(z["g_in"][j], y[j], "o", ms=7, color=COL[lab], mec=SURF, mew=1.5, zorder=3)
            # the two numbers above the panel, so no label crosses a curve
            ax.text(0, 1.03, f"10th smallest {y[0]:.4f}   ·   deepest dip {y[j]:.4f}",
                    transform=ax.transAxes, color=INK, fontsize=9, va="bottom")
            if r == 0:
                ax.set_title(NAME[lab], color=INK, loc="left", fontsize=11.5, pad=22)
            if r == 1:
                ax.set_xlabel(r"eigenvalue $\lambda$, 10th smallest to largest")
            else:
                plt.setp(ax.get_xticklabels(), visible=False)
            if c == 1:
                plt.setp(ax.get_yticklabels(), visible=False)
            else:
                ax.set_ylabel(f"{P:,}-step probe\n" + r"$\lambda P(\lambda)$ / its maximum", color=INK2)
    ref.set_xlim(0, lmax * 1.01)

    # full-height column: both methods around the smallest eigenvalues, log in lambda
    for lab in ("cheb", "auto"):
        for P in (200, 1000):
            zoom.plot(z["g_lo"], z[f"{lab}_{P}_lo"], color=COL[lab], **STY[P])
    for lam in small:
        zoom.axvline(lam, color=GRID, lw=1.0, zorder=0)
    zoom.plot(small, z["auto_1000_at_small"], "o", ms=9, mfc="none", mec=COL["auto"], mew=1.6, zorder=3)
    zoom.plot(small, z["cheb_1000_at_small"], "o", ms=4, color=COL["cheb"], zorder=4)
    zoom.set_xscale("log")
    zoom.set_xlim(z["g_lo"][0], z["g_lo"][-1])
    zoom.xaxis.set_minor_formatter(NullFormatter())
    zoom.set_xlabel(r"eigenvalue $\lambda$ (log scale); grey lines: the 10 smallest")
    zoom.set_title("Both, around the 10 smallest eigenvalues", color=INK, loc="left", fontsize=11.5, pad=22)
    zoom.text(0, 1.012, "both probe lengths: the four curves nearly coincide", transform=zoom.transAxes, color=INK, fontsize=9, va="bottom")
    zoom.yaxis.tick_right()

    handles = [Line2D([], [], color=COL[l], lw=2, label=NAME[l]) for l in ("cheb", "auto")]
    handles += [Line2D([], [], color=INK2, **STY[200], label="200-step probe (right panel)"),
                Line2D([], [], color=INK2, **STY[1000], label="1,000-step probe (right panel)"),
                Line2D([], [], color=INK2, lw=0.8, label="grey line: value at the 10th smallest eigenvalue"),
                Line2D([], [], color=INK2, lw=0, marker="o", ms=7, label="dot: the deepest dip")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07), labelcolor=INK)
    fig.suptitle(f"{z['problem'].item().split('/')[-1]}: a longer probe deepens both polynomials' dips, but only Chebyshev's sink below its value at the 10th smallest eigenvalue",
                 x=0.125, ha="left", color=INK, fontsize=12.5, y=1.01)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURF)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", metavar="NPZ")
    ap.add_argument("--problem", default="Schmid/thermal1")
    ap.add_argument("--plot", metavar="NPZ")
    ap.add_argument("--out", default="long_probe_polynomials.png")
    a = ap.parse_args()
    if a.compute:
        compute(a.compute, a.problem)
    if a.plot:
        plot(a.plot, a.out)
