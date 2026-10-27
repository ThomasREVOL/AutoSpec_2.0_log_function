#!/usr/bin/env python
"""Give the backbone the exact extreme eigenvalues: do its dips then sink like Chebyshev's? (worklist T49)

Oleg, 23 October, on the long-probe check (D91): AutoSpec without L_struct also avoids clusters of
small preconditioned eigenvalues; why? Hypothesis: the network never sees the isolated smallest
eigenvalues (at 1,000 probe steps the embedding's smallest estimate is still 8 to 19 times above
the probe's smallest Ritz value), so the backbone builds its polynomial as if the spectrum started
higher, as Chebyshev does with a raised lower bound. Alternative: the backbone itself learned not
to dig below the bottom of the spectrum, from training spectra without isolated outliers.

The test bypasses the embedding. The backbone was trained on exact extreme eigenvalues; at
inference it reads 5 + 5 values, either from the embedding (the evaluated path) or, with
approx_inference=False, straight from the 80-value input (slots 0 to 4, the largest, and 55 to 59,
the smallest). Four polynomials per matrix, all from the same 1,000-step reorthogonalised probe
(seed 42, Jacobi), the model without L_struct of D91:
  A   AutoSpec as evaluated: probe, embedding, backbone
  B   the backbone fed the probe's own 5 largest and 5 smallest Ritz values
  C   the backbone fed the exact 5 largest and 5 smallest eigenvalues of D^-1/2 A D^-1/2
  Ch  Chebyshev of degree 11 on the exact interval [lambda_1, lambda_max]
For each: mu = lambda P(lambda) over its maximum at the smallest and at the 10th smallest
eigenvalue, and the deepest dip inside the spectrum (above the 10th smallest). If C's dips sink to
the level of lambda_1, the embedding's estimates are the reason; if they stay above its value at the
10th smallest eigenvalue, the backbone learned it. A is computed twice, through inference.py and
through this file's own normalisation, which checks that the bypass is set up as the evaluation is.

Usage, from the repository root (CPU, about 30 minutes, mostly parabolic_fem):
  python -u tools/check_exact_backbone_input.py --compute ~/autospec_project/t49_curves.npz > ~/autospec_project/t49.txt
  python tools/check_exact_backbone_input.py --plot t49_curves.npz --out t49_exact_inputs.png
"""
import argparse
import os
import sys

import numpy as np

MATRICES = ["Schmid/thermal1", "AMD/G2_circuit", "Wissgott/parabolic_fem"]
K = 5
VARS = (("A", "AutoSpec as evaluated (probe, embedding)"),
        ("B", "backbone fed the probe's Ritz values"),
        ("C", "backbone fed the exact eigenvalues"),
        ("Ch", "Chebyshev 11 on the exact interval"))


def stats(g_in, mu_in, mu1, mu10):
    dips = [j for j in range(1, len(mu_in) - 1) if mu_in[j] < mu_in[j - 1] and mu_in[j] <= mu_in[j + 1]]
    j = min(dips, key=lambda k: mu_in[k]) if dips else int(np.argmin(mu_in))
    return mu_in[j], g_in[j], mu1, mu10


def compute(out):
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "probe_robustness"))
    import check_long_probe as c
    from evaluation.evaluation_python.autospec.inference import obtain_coefficients

    os.environ["AUTOSPEC_SCALE_MARGIN"] = "1.0"
    os.environ["AUTOSPEC_LEGACY_INPUT_SCALING"] = "0"
    os.environ["AUTOSPEC_PROBE_REORTH"] = "1"
    ckpt = c.model_path("log_ratio_exp")
    assert ckpt, "model without L_struct not found"
    print(f"model no L_struct: {ckpt.split('/checkpoints/randnla/')[-1]}")
    model = c.load_autospec_model(checkpoint_path=ckpt, device="cpu")

    def coeffs(mi, bypass):
        # the normalisation of infer_coefficients_from_model_input (our models' convention)
        s = float(mi[0])
        x = mi.clone().to(torch.float64)
        h = x.numel() // 4
        x[:h] /= s; x[2 * h:3 * h] /= s; x[3 * h:] /= s
        with torch.no_grad():
            co = obtain_coefficients(model, x.to(torch.float32), approx_inference=not bypass)
        return np.asarray(co, dtype=float), s

    res = {"matrices": np.array(MATRICES)}
    for prob in MATRICES:
        tag = prob.split("/")[-1]
        A = c.load_suitesparse(c.LOC, prob, "cpu")
        B = c.Jacobi(A)
        cc = A.to("cpu")
        Asp = sp.csc_matrix((cc.values().numpy(), cc.row_indices().numpy(), cc.ccol_indices().numpy()), shape=tuple(A.shape))
        d = 1.0 / np.sqrt(Asp.diagonal())
        T = (sp.diags(d) @ Asp @ sp.diags(d)).tocsc()
        small = np.sort(spla.eigsh(T, k=20, sigma=0.0, which="LM", return_eigenvectors=False))[:10]
        large = np.sort(spla.eigsh(T, k=K, which="LA", return_eigenvectors=False))[::-1]
        pr = c.compute_spectral_probe(A, m=1000, k=20, seed=42, B=B)
        mi = c.build_model_input_from_probe(pr)
        h = mi.numel() // 4

        rA = c.infer_coefficients_from_model_input(mi, checkpoint_path=ckpt, degree=None, backbone_input_dim=None,
                                                   num_coeffs=None, model_device="cpu")
        coA, sA = coeffs(mi, bypass=False)
        assert np.allclose(np.asarray(rA.coeffs, dtype=float), coA, rtol=1e-5, atol=1e-6), "own normalisation differs from inference.py"
        coB, sB = coeffs(mi, bypass=True)
        mx = mi.clone()
        mx[:K] = torch.as_tensor(large[:K].copy(), dtype=mx.dtype)
        mx[3 * h - K:3 * h] = torch.as_tensor(small[:K][::-1].copy(), dtype=mx.dtype)   # descending, smallest last, as the probe block
        coC, sC = coeffs(mx, bypass=True)

        lmax = float(large[0])
        g_in = np.linspace(small[-1], lmax, 20001)
        g_all = np.concatenate([np.geomspace(small[0], lmax, 20001), g_in])
        auto = lambda co, s: (lambda g: g * c.on(c.AutoSpec, g / s, coeffs=torch.as_tensor(co, dtype=torch.float64), B=None))
        cheb = lambda g: g * c.on(c.Chebyshev, g, degree=11, lambda_min=float(small[0]), lambda_max=lmax, B=None)
        fs = {"A": auto(coA, sA), "B": auto(coB, sB), "C": auto(coC, sC), "Ch": cheb}

        est_l, est_s = c.embedding_estimates(model, mi)
        print(f"\n=================== {prob}  n={A.shape[0]}")
        print(f"true smallest 5   : {c.fmt(small[:K])}      10th smallest {small[-1]:.3e}")
        print(f"true largest 5    : {c.fmt(large[:K])}")
        print(f"A  embedding gives: small {c.fmt(np.sort(est_s))}  large {c.fmt(est_l)}")
        print(f"B  probe Ritz     : small {c.fmt(np.sort(mi[3 * h - K:3 * h].numpy()))}  large {c.fmt(mi[:K].numpy())}")
        print(f"   {'polynomial':44s} {'mu(l1)':>9s} {'mu(l10)':>9s} {'deepest dip':>12s} {'at':>7s}   dip against mu(l10)")
        res[f"{tag}_small"], res[f"{tag}_lmax"], res[f"{tag}_g_in"] = small, lmax, g_in
        for v, name in VARS:
            f = fs[v]
            top = np.max(np.abs(f(g_all)))
            mu_in = f(g_in) / top
            mu_s = f(small) / top
            dip, at, mu1, mu10 = stats(g_in, mu_in, mu_s[0], mu_s[-1])
            res[f"{tag}_{v}_in"], res[f"{tag}_{v}_small"] = mu_in, mu_s
            print(f"   {v:3s}{name:41s} {mu1:9.5f} {mu10:9.4f} {dip:12.5f} {at:7.3f}   "
                  f"{'BELOW, ' + format(mu10 / dip, '.1f') + ' times lower' if dip < mu10 else 'above'}", flush=True)
    np.savez(out, **res)
    print("\nsaved", out)


def plot(src, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    z = np.load(src, allow_pickle=True)
    SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
    COL = {"Ch": "#2a78d6", "A": "#eb6834", "C": "#1baf7a"}     # reference palette slots 1, 2, 3
    NAME = {"Ch": "Chebyshev 11, exact interval", "A": "AutoSpec as evaluated (1,000-step probe)",
            "C": "AutoSpec backbone, exact eigenvalues as input"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    mats = [m.split("/")[-1] for m in z["matrices"]]
    fig, axes = plt.subplots(1, len(mats), figsize=(4.4 * len(mats), 4.4), sharey=True, facecolor=SURF)
    for ax, tag in zip(np.atleast_1d(axes), mats):
        ax.set_facecolor(SURF); ax.set_yscale("log"); ax.set_ylim(1.5e-4, 1.8)
        ax.grid(True, color=GRID, lw=0.8); ax.tick_params(length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        g = z[f"{tag}_g_in"]
        parts = []
        for v in ("Ch", "A", "C"):
            y = z[f"{tag}_{v}_in"]
            ax.plot(g, y, color=COL[v], lw=1.8 if v != "A" else 2.2, alpha=0.95)
            dips = [j for j in range(1, len(y) - 1) if y[j] < y[j - 1] and y[j] <= y[j + 1]]
            j = min(dips, key=lambda k: y[k]) if dips else int(np.argmin(y))
            ax.plot(g[j], y[j], "o", ms=6, color=COL[v], mec=SURF, mew=1.3, zorder=3)
            parts.append(f"{v}: dip {y[j]:.4f}, 10th smallest {z[f'{tag}_{v}_small'][-1]:.4f}")
        ax.set_title(tag, color=INK, loc="left", fontsize=11.5, pad=34)
        ax.text(0, 1.02, "\n".join(parts), transform=ax.transAxes, color=INK, fontsize=8, va="bottom")
        ax.set_xlabel(r"eigenvalue $\lambda$, 10th smallest to largest")
    np.atleast_1d(axes)[0].set_ylabel(r"$\lambda P(\lambda)$ / its maximum")
    handles = [Line2D([], [], color=COL[v], lw=2, label=f"{v}: {NAME[v]}") for v in ("Ch", "A", "C")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), labelcolor=INK)
    fig.suptitle("Given the exact eigenvalues, the backbone's dips deepen about twofold but stay 19 to 32 times above Chebyshev's",
                 x=0.06, ha="left", color=INK, fontsize=12.5, y=1.08)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURF)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", metavar="NPZ")
    ap.add_argument("--plot", metavar="NPZ")
    ap.add_argument("--out", default="t49_exact_inputs.png")
    a = ap.parse_args()
    if a.compute:
        compute(a.compute)
    if a.plot:
        plot(a.plot, a.out)
