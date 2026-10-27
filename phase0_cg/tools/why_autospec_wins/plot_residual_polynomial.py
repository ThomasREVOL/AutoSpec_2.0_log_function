"""Residual polynomials on an operator with known spectrum -- the paper's Figure 4, in Python.

Reproduces what evaluation_matlab/experiments/run_laplacian_spectrum_diagnostics.m
produces, without MATLAB. It also avoids that path's limitation: the MATLAB-side
loader hardcodes mlp_block="mlp_norm" (a single linear layer) and loads with
strict=True, so it cannot read a relu_mlp_norm checkpoint. inference.py infers the
block type from the state dict, so both old and new models work here.

What it computes, for a matrix A with a known spectrum:

    P(.)      the learned polynomial, evaluated on a grid of lambda
    r(lambda) = 1 - lambda * P(lambda / s)     the residual polynomial
    lambda * P(lambda / s)                     eigenvalues of the preconditioned operator

where s is the probe-derived scaling factor, matching what the solver does:
    A_autospec = A / s ;  M = AutoSpec(A_autospec, coeffs)

The recurrence itself is not reimplemented -- the same AutoSpec and Chebyshev
classes the solver uses are applied to a diagonal operator built from the grid,
so what is plotted is exactly what the solver would apply.

Usage
-----
    # verify first: reproduce a saved coefficient set from its saved probe
    python tools/plot_residual_polynomial.py --self-test \
        --checkpoint ~/m30_checkpoints/seed_6000_42/embedding_model.pth \
        --probe   .../Schmid_thermal1_b_randn_autospec_input_spectral_probe.npy \
        --coeffs  .../Schmid_thermal1_b_randn_autospec_inferred_coeffs.npy

    # then the plot
    python tools/plot_residual_polynomial.py \
        --checkpoint ~/m30_checkpoints/seed_6000_42/embedding_model.pth \
        --out ~/laplacian_figure4
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

import torch  # noqa: E402
import scipy.io as sio  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import eigsh  # noqa: E402

from evaluation.evaluation_python.autospec.inference import (  # noqa: E402
    infer_coefficients_from_matrix,
    infer_coefficients_from_probe_file,
)
from evaluation.evaluation_python.precond.autospec import AutoSpec  # noqa: E402
from evaluation.evaluation_python.precond.Chebyshev import Chebyshev  # noqa: E402

from evaluation.evaluation_python.precond.Jacobi import Jacobi  # noqa: E402


def jacobi_scaled(A_sp):
    """D^{-1/2} A D^{-1/2}: symmetric, and similar to the A D^{-1} the recurrence
    sees when B is Jacobi, so it carries exactly the same spectrum."""
    d = A_sp.diagonal().copy()
    d[d == 0] = 1.0
    r = sp.diags(1.0 / np.sqrt(d))
    return sp.csc_matrix(r @ A_sp @ r)

def dense_eigenvalues(T_sp):
    """Every distinct eigenvalue of T, with how many times each occurs. The
    multiplicities are what the histogram weights by, and discarding them made
    every eigenvalue count once. Dense and O(n^3), so it is opt-in."""
    return np.unique(np.linalg.eigvalsh(T_sp.toarray()), return_counts=True)

DEFAULT_MATRIX = "src/evaluation/evaluation_matlab/test_matrices/laplacian.mat"


def load_mat_operator(path):
    """Read a SuiteSparse-style .mat Problem struct into a torch sparse CSC tensor."""
    d = sio.loadmat(path)
    A = d["Problem"][0, 0]["A"]
    A = sp.csc_matrix(A).astype(np.float64)
    name = str(d["Problem"][0, 0]["name"][0]) if "name" in d["Problem"].dtype.names else path
    t = torch.sparse_csc_tensor(
        torch.from_numpy(A.indptr.astype(np.int64)),
        torch.from_numpy(A.indices.astype(np.int64)),
        torch.from_numpy(A.data),
        size=A.shape, dtype=torch.float64,
    )
    return t, A, name


def diag_operator(values, device, dtype=torch.float64):
    """A diagonal matrix over `values`, so applying a preconditioner to the all-ones
    vector evaluates the underlying scalar polynomial at each value independently."""
    n = values.numel()
    idx = torch.arange(n + 1, dtype=torch.int64)
    return torch.sparse_csc_tensor(
        idx, torch.arange(n, dtype=torch.int64), values.to(dtype),
        size=(n, n), dtype=dtype, device=device,
    )


def polynomial_on_grid(precond_cls, grid, device, **kwargs):
    """Evaluate the polynomial a preconditioner represents, at every point of `grid`."""
    D = diag_operator(grid, device)
    M = precond_cls(D, **kwargs)
    ones = torch.ones(grid.numel(), dtype=torch.float64, device=device)
    return M.apply(ones).cpu().numpy().astype(float)


def self_test(args):
    """Reproduce a saved coefficient set from its saved probe. Fails loudly if the
    pipeline here does not match the one that produced the evaluation results."""
    saved = np.load(args.coeffs, allow_pickle=True)
    saved = saved.item() if saved.dtype == object and saved.shape == () else saved
    ref_coeffs = np.asarray(saved["coeffs"], dtype=float)
    ref_scale = float(saved["scaling_factor"])

    got = infer_coefficients_from_probe_file(
        args.probe, checkpoint_path=args.checkpoint,
        degree=args.degree, num_coeffs=args.num_coeffs,
        backbone_input_dim=args.backbone_input_dim, model_device=args.device,
    )
    new_coeffs = np.asarray(got.coeffs, dtype=float).reshape(ref_coeffs.shape)
    dc = np.abs(new_coeffs - ref_coeffs).max()
    scale = max(float(np.abs(ref_coeffs).max()), 1e-30)
    rel = dc / scale
    ds = abs(float(got.scaling_factor) - ref_scale)

    print(f"\n  max |coeff difference| = {dc:.3e}   (largest coefficient: {scale:.3e})")
    print(f"  relative difference    = {rel:.3e}   [float32 epsilon is ~1.2e-07]")
    print(f"  |scaling difference|   = {ds:.3e}")
    ok = rel < 1e-5 and ds < 1e-5
    print("  SELF-TEST PASSED -- this pipeline reproduces the saved coefficients"
          if ok else
          "  SELF-TEST FAILED -- do not trust the plot until this matches")
    return 0 if ok else 1

def compare(args):
    """Overlay several saved runs on one pair of axes.

    Takes "label=path.npz" pairs and draws every AutoSpec variant against a
    single Chebyshev reference. No model is loaded and no probe is run: this
    only re-reads what earlier plot runs already wrote.

    Each run's preconditioned spectrum is divided by sqrt(max*min) first. Nothing
    in training pins the scale of P -- the loss normalises autospec_pa by its max
    before measuring anything -- so runs drift to scales differing by orders of
    magnitude, while CG is invariant to scaling the preconditioner. Without this
    the plot would compare an artifact. After it, each curve's vertical extent is
    exactly log kappa(AP), which is the quantity that matters.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = []
    for spec in args.compare:
        if "=" not in spec:
            raise ValueError(f'expected "LABEL=FILE.npz", got {spec!r}')
        label, path = spec.split("=", 1)
        runs.append((label.strip(),
                     np.load(os.path.expanduser(path.strip()), allow_pickle=True)))

    g = runs[0][1]["grid"]
    for label, d in runs[1:]:
        if d["grid"].shape != g.shape or not np.allclose(d["grid"], g):
            raise ValueError(f"{label}: grid differs from the first run -- every run "
                             "must be evaluated on the same spectrum")

    def prepare(r, P):
        """Centred preconditioned spectrum, its condition number, kappa(P), and the
        raw scale that was divided out."""
        ap = np.abs(1.0 - r)
        centre = float(np.sqrt(ap.max() * ap.min()))
        Pa = np.abs(P)
        p_centre = float(np.sqrt(Pa.max() * Pa.min()))
        return (ap / centre, Pa / p_centre,
                ap.max() / ap.min(), Pa.max() / Pa.min(), centre)

    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.6))
    print(f"\n{'run':<28}{'kappa(AP)':>11}{'kappa(P)':>11}{'raw scale':>12}")
    print("-" * 62)
    series = [(lab, d["r_autospec"], d["P_autospec"], None) for lab, d in runs]
    series.append(("Chebyshev", runs[0][1]["r_chebyshev"],
                   runs[0][1]["P_chebyshev"], "k--"))
    for label, r, P, style in series:
        ap, pn, ka, kp, centre = prepare(r, P)
        print(f"{label:<28}{ka:11.1f}{kp:11.1f}{centre:12.3f}")
        args_p = (g, pn, style) if style else (g, pn)
        ax[2].plot(*args_p, **(dict(lw=1.1) if style else dict(lw=1.4)))
        kw = dict(lw=1.1) if style else dict(lw=1.4)
        args_ = (g, ap, style) if style else (g, ap)
        ax[1].plot(*args_, **kw)
        args_ = (g, 1.0 - ap, style) if style else (g, 1.0 - ap)
        ax[0].plot(*args_, label=f"{label}   kappa(AP)={ka:.1f}, kappa(P)={kp:.0f}", **kw)

    ax[0].axhline(0.0, lw=0.6, color="0.6")
    ax[0].set_ylabel("1 - mu P(mu),  P rescaled to centre the spectrum on 1")
    ax[0].set_title("Residual polynomials, scale-normalised")
    ax[0].legend(loc="lower left", fontsize=7.5, framealpha=.9)
    ax[1].axhline(1.0, lw=0.6, color="0.6")
    ax[1].set_yscale("log")
    ax[1].set_ylabel("lambda P(lambda) / sqrt(max*min)")
    ax[1].set_title("Preconditioned spectrum, scale-normalised")
    ax[2].axhline(1.0, lw=0.6, color="0.6")
    ax[2].set_yscale("log")
    ax[2].set_ylabel("P(mu) / sqrt(max*min)")
    ax[2].set_title("The preconditioner itself, scale-normalised")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("lambda")
        a.axvline(1.0, lw=0.9, color="0.45", ls=":", zorder=0)
        a.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=160)
    print(f"\nfigure written to {args.out}.png")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", help="embedding model.pth (not needed with --compare)")
    ap.add_argument("--matrix", default=DEFAULT_MATRIX, help=".mat file with a Problem struct")
    ap.add_argument("--degree", type=int, default=10, help="recurrence steps; Chebyshev uses degree+1")
    ap.add_argument("--allow_even_cheb", action="store_true", help="permit an even --cheb_degree. ONLY for comparing polynomial shapes at matched matrix-vector count; such a preconditioner is indefinite above the probe interval and must never be used for a solver comparison")
    ap.add_argument("--cheb_degree", type=int, default=None, help="Chebyshev degree; must be ODD. Default is --degree + 1 snapped down to odd, matching AutoSpec's matrix-vector count")
    ap.add_argument("--num_coeffs", type=int, default=None, help="left unset, the checkpoint decides")
    ap.add_argument("--backbone_input_dim", type=int, default=5)
    ap.add_argument("--probe_iters", type=int, default=200)
    ap.add_argument("--probe_k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grid", type=int, default=2000, help="points at which to evaluate")
    ap.add_argument("--full_spectrum", action="store_true", help="evaluate at every eigenvalue of T (dense, O(n^3)) instead of a uniform grid -- matches the MATLAB diagnostics")
    ap.add_argument("--spectrum_file", help="npy of T's eigenvalues, to skip the dense solve; checked against the Lanczos extremes before use")
    ap.add_argument("--probe_extremes", action="store_true", help="take the spectral interval from the Lanczos probe instead of eigsh -- needed on large matrices where eigsh(SA) stalls")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--autospec_B", default="diag_inv", help="first-level preconditioner, as passed to eval_autospec.sh")
    ap.add_argument("--out", default="residual_polynomial")
    ap.add_argument("--self-test", action="store_true", dest="self_test")
    ap.add_argument("--probe", help="saved *_input_spectral_probe.npy (self-test)")
    ap.add_argument("--coeffs", help="saved *_inferred_coeffs.npy (self-test)")
    ap.add_argument("--compare", nargs="+", metavar="LABEL=FILE.npz", help="overlay saved runs on one figure instead of computing a new one")
    args = ap.parse_args()

    # Chebyshev's degree must be ODD. At even degree the polynomial changes sign
    # just outside the probe interval, the preconditioner becomes indefinite and
    # CG's guarantees are void. degree+1 is odd for the 10-layer model (11) but
    # even for the 15-layer one (16), so the default cannot be trusted blindly.
    cheb_deg = args.cheb_degree if args.cheb_degree is not None else args.degree + 1
    if cheb_deg % 2 == 0:
        if args.cheb_degree is not None and args.allow_even_cheb:
            print(f"[parity] EVEN Chebyshev degree {cheb_deg} at your request: "
                  f"{cheb_deg - 1} matvecs, matching AutoSpec exactly. This "
                  f"preconditioner is indefinite above the probe interval, so "
                  f"the figure compares polynomial shapes only -- never quote "
                  f"solver numbers from this setting.")
        elif args.cheb_degree is not None:
            ap.error(f"--cheb_degree must be odd (got {cheb_deg}); "
                     f"bracket with {cheb_deg - 1} and {cheb_deg + 1}, or pass "
                     f"--allow_even_cheb for a shape-only comparison")
        else:
            print(f"[parity] Chebyshev degree {cheb_deg} would be even; using "
                  f"{cheb_deg - 1}. Rerun with --cheb_degree {cheb_deg + 1} "
                  f"for the upper bracket.")
            cheb_deg -= 1

    if args.compare:
        sys.exit(compare(args))
    if not args.checkpoint:
        ap.error("--checkpoint is required unless --compare is given")

    if args.self_test:
        if not (args.probe and args.coeffs):
            ap.error("--self-test needs --probe and --coeffs")
        sys.exit(self_test(args))


    A_t, A_sp, name = load_mat_operator(args.matrix)
    print(f"matrix: {name}  n={A_sp.shape[0]}  nnz={A_sp.nnz}")

    # The solver applies AutoSpec on top of a first-level preconditioner B, and
    # the recurrence is a polynomial in T = A B, not in A. With B = Jacobi, T is
    # similar to D^{-1/2} A D^{-1/2} -- that is the spectrum this figure is over.
    B = None if args.autospec_B == "identity" else Jacobi(A_t)
    T_sp = A_sp if B is None else jacobi_scaled(A_sp)
    print(f"operator: A B  with B = {args.autospec_B}")

    res = infer_coefficients_from_matrix(
        A_t.to(args.device), checkpoint_path=args.checkpoint, degree=args.degree,
        backbone_input_dim=args.backbone_input_dim, num_coeffs=args.num_coeffs,
        probe_iters=args.probe_iters, probe_k=args.probe_k, seed=args.seed,
        model_device=args.device, B=B,
    )
    coeffs = np.asarray(res.coeffs, dtype=float)
    s = float(res.scaling_factor)

    if args.probe_extremes:
        # eigsh(which="SA") converges very slowly on a large ill-conditioned
        # operator. The Lanczos probe already estimated both ends, and it is what
        # the solver itself uses to build the Chebyshev baseline, so taking the
        # interval from there is both faster and more faithful to the solve.
        lo, hi = float(res.lambda_min), float(res.lambda_max)
        print(f"spectrum from the Lanczos probe: [{lo:.6e}, {hi:.6e}]  kappa={hi/lo:.3e}")
    else:
        lo = float(eigsh(T_sp, k=1, which="SA", return_eigenvectors=False)[0])
        hi = float(eigsh(T_sp, k=1, which="LA", return_eigenvectors=False)[0])
        print(f"exact spectrum: [{lo:.6e}, {hi:.6e}]  kappa={hi/lo:.3e}")

    coeffs = np.asarray(res.coeffs, dtype=float)
    s = float(res.scaling_factor)
    print(f"scaling factor = {s:.6e}   (probe: lambda_min = {res.lambda_min:.6e}, "
          f"lambda_max = {res.lambda_max:.6e})")
    print(f"mu = lambda/s spans [{lo/s:.3e}, {hi/s:.3e}]  "
          "-- must lie inside [0, 1] or the polynomial is out of its domain")

    # Every branch binds both g and mult. The previous version set mult once,
    # after the block and indented inside the else, so --full_spectrum left it
    # unbound and only crashed on the path nothing had exercised yet.
    if args.spectrum_file:
        g, mult = np.unique(np.load(args.spectrum_file), return_counts=True)
        print(f"evaluating at {g.size} eigenvalues from {args.spectrum_file}")
        if not (abs(g[0] - lo) < 1e-6 * hi and abs(g[-1] - hi) < 1e-6 * hi):
            raise ValueError(f"supplied spectrum spans [{g[0]:.6e}, {g[-1]:.6e}] "
                             f"but T's is [{lo:.6e}, {hi:.6e}]")
    elif args.full_spectrum:
        g, mult = dense_eigenvalues(T_sp)
        print(f"evaluating at all {g.size} distinct eigenvalues of T, "
              f"{int(mult.sum())} with multiplicity")
    else:
        g = np.linspace(lo, hi, args.grid)
        mult = np.ones(g.size)
    is_spectrum = bool(args.spectrum_file or args.full_spectrum)    
    # Figure 4b plots eigenvalues normalised so the largest is 1. This makes the
    # x-axis comparable across matrices, and puts the reference line at exactly
    # lambda_max instead of near it.
    gn = g / hi

    
    grid = torch.from_numpy(g)

    # Both polynomials are evaluated on a diagonal operator holding the
    # eigenvalues of T, with B=None -- that operator already *is* T, so no
    # further first-level preconditioner applies.
    #
    # AutoSpec: CG runs on T/s, so the polynomial's variable is mu = lambda/s.
    P_auto = polynomial_on_grid(
        AutoSpec, grid / s, args.device,
        coeffs=torch.tensor(coeffs, dtype=torch.float64), B=None)

    # Chebyshev: built on the unscaled operator from the same probe estimates
    # the solver uses -- not from the exact eigenvalues.
    P_cheb = polynomial_on_grid(
        Chebyshev, grid, args.device,
        degree=cheb_deg,
        lambda_min=res.lambda_min,

        lambda_max=res.lambda_max, B=None)

    mu = g / s
    r_auto = 1.0 - mu * P_auto
    r_cheb = 1.0 - g * P_cheb

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(11, 4.2))
        ka = (1 - r_auto).max() / max((1 - r_auto).min(), 1e-30)
        kc = (1 - r_cheb).max() / max((1 - r_cheb).min(), 1e-30)
        
        
        # ---- Figure 4a: is AutoSpec a Chebyshev polynomial in disguise? ----
        # The paper claims AutoSpec trained without the structural term can be
        # post-fitted by an affine shift and scale, C(lambda) = a r(b lambda + c) + d,
        # onto a Chebyshev polynomial. Fit those four parameters against Chebyshev's
        # own residual and plot both; if the claim holds the curves coincide.
        #
        # x is the Chebyshev-normalised variable t = (2 lambda - (hi + lo))/(hi - lo),
        # which spans [-1, 1] across the spectrum. Outside it both polynomials grow
        # steeply, which is what the paper's [-2, 2] range exists to show.
        from scipy.optimize import least_squares

        mid, rad = 0.5 * (hi + lo), 0.5 * (hi - lo)
        t_ext = np.linspace(-2.0, 2.0, 1600)
        lam_ext = mid + rad * t_ext

        Pa_ext = polynomial_on_grid(
            AutoSpec, torch.from_numpy(lam_ext) / s, args.device,
            coeffs=torch.tensor(coeffs, dtype=torch.float64), B=None)
        Pc_ext = polynomial_on_grid(
            Chebyshev, torch.from_numpy(lam_ext), args.device,
            degree=cheb_deg, lambda_min=res.lambda_min,
            lambda_max=res.lambda_max, B=None)
        ra_ext = 1.0 - (lam_ext / s) * Pa_ext
        rc_ext = 1.0 - lam_ext * Pc_ext

        def _affine(p, lam):
            a, b, c, d = p
            return a * np.interp(b * lam + c, lam_ext, ra_ext,
                                 left=ra_ext[0], right=ra_ext[-1]) + d

        lam_fit = np.linspace(lo, hi, 800)
        rc_fit = np.interp(lam_fit, lam_ext, rc_ext)
        fit = least_squares(lambda p: _affine(p, lam_fit) - rc_fit,
                            x0=np.array([1.0, 1.0, 0.0, 0.0]), max_nfev=20000)
        C_ext = _affine(fit.x, lam_ext)
        misfit = float(np.sqrt(np.mean((_affine(fit.x, lam_fit) - rc_fit) ** 2)))
        print(f"affine fit: a={fit.x[0]:.4f} b={fit.x[1]:.4f} "
              f"c={fit.x[2]:.4e} d={fit.x[3]:.4f}   rms misfit = {misfit:.4e}")

        np.savez(args.out + ".npz", grid=g, P_autospec=P_auto, P_chebyshev=P_cheb,
                 r_autospec=r_auto, r_chebyshev=r_cheb, coeffs=coeffs,
                 scaling_factor=s, lambda_min=lo, lambda_max=hi, matrix=str(name),
                 t_ext=t_ext, r_auto_ext=ra_ext, r_cheb_ext=rc_ext,
                 # provenance: which model and settings produced this curve, so a
                 # saved run can be regenerated without reconstructing the command
                 argv=" ".join(sys.argv),
                 checkpoint=str(args.checkpoint), degree=int(args.degree),
                 cheb_degree=int(cheb_deg), probe_iters=int(args.probe_iters),
                 probe_k=int(args.probe_k), autospec_B=str(args.autospec_B))


        ax[0].semilogy(t_ext, np.abs(C_ext), color="C1",
                       label=f"AutoSpec ({args.degree + 1} matvecs), "
                             f"kappa(AP) = {ka:.1f}")
        ax[0].semilogy(t_ext, np.abs(rc_ext), "--", color="C0",
                       label=f"Chebyshev ({cheb_deg - 1} matvecs), "
                             f"kappa(AP) = {kc:.1f}")
        ax[0].axvline(-1.0, lw=0.8, color="0.6", ls=":")
        ax[0].axvline(1.0, lw=0.8, color="0.6", ls=":")
        ax[0].set_xlim(-2.0, 2.0)
        ax[0].set_ylim(1e-3, 1e7)
        ax[0].set_xlabel("normalised lambda   (spectrum spans [-1, 1])")
        ax[0].set_ylabel("|C(lambda)|,  AutoSpec affine-fitted")
        ax[0].set_title(f"Post-fitted residual polynomials -- {name}", fontsize=11)
        ax[0].grid(alpha=.25)

        # Figure 4b convention, panel (b) of the paper: the actual preconditioned
        # eigenvalues as points, both axes linear and both spanning [0, 1].
        #
        # lambda P(lambda) is defined only up to an overall constant -- scaling
        # the preconditioner leaves the Krylov space, and therefore CG, unchanged.
        # The two methods normalise differently: Chebyshev pins its residual to 1
        # at the origin, AutoSpec has no such constraint and carries a learned
        # scaling factor. Plotting them raw puts one cloud five times above the
        # other for a reason no solver can see. Dividing each by its own maximum
        # is what the paper does, and it makes the panel compare spread rather
        # than offset.
        pa_a = np.abs(1.0 - r_auto)
        pa_c = np.abs(1.0 - r_cheb)
        na1 = pa_a / pa_a.max()
        nc1 = pa_c / pa_c.max()

        # A continuous curve would imply the operator has a spectrum everywhere
        # between the eigenvalues, which it does not. Fall back to a line only
        # when the x values are a synthetic grid rather than a real spectrum.
        # Colours match the paper's Figure 4: AutoSpec orange, Chebyshev blue.
        if is_spectrum:
            ax[1].plot(gn, na1, "o", ms=2.4, alpha=.55, mew=0, color="C1",
                       label=f"AutoSpec, kappa(AP) = {ka:.1f}")
            ax[1].plot(gn, nc1, "s", ms=2.4, alpha=.55, mew=0, color="C0",
                       label=f"Chebyshev, kappa(AP) = {kc:.1f}")
        else:
            ax[1].plot(gn, na1, color="C1",
                       label=f"AutoSpec, kappa(AP) = {ka:.1f}")
            ax[1].plot(gn, nc1, "--", color="C0",
                       label=f"Chebyshev, kappa(AP) = {kc:.1f}")

        ax[1].set_xscale("linear"); ax[1].set_yscale("linear")
        ax[1].set_xlabel("lambda / lambda_max")
        ax[1].set_ylabel("lambda P(lambda) / max")
        ax[1].set_xlim(-0.02, 1.02)
        ax[1].set_ylim(-0.02, 1.05)
        ax[1].set_title("Preconditioned spectrum", fontsize=11)
        ax[1].grid(alpha=.25)
        
                # --- third panel: where the preconditioned eigenvalues actually sit ---
        if is_spectrum:
            # Same normalisation as the middle panel -- each method divided by its
            # own maximum -- so the two can be read against each other. This panel
            # previously centred on sqrt(max*min) while the middle one used the
            # max, and both were labelled "normalised".
            na = pa_a / pa_a.max()
            nc = pa_c / pa_c.max()
            edges = np.logspace(np.log10(min(na.min(), nc.min())),
                                np.log10(max(na.max(), nc.max())), 45)
            ax[2].hist(na, bins=edges, weights=mult, histtype="step", lw=1.6,
                       color="C1",
                       label=f"AutoSpec   kappa = {pa_a.max()/pa_a.min():.1f}")
            ax[2].hist(nc, bins=edges, weights=mult, histtype="step", lw=1.3, ls="--",
                       color="C0",
                       label=f"Chebyshev  kappa = {pa_c.max()/pa_c.min():.1f}")
            ax[2].set_xscale("log"); ax[2].set_yscale("log")
            ax[2].set_xlabel("lambda P(lambda) / max")
            ax[2].set_ylabel("eigenvalues per bin")
            ax[2].set_title("Where the preconditioned spectrum sits")
            ax[2].grid(alpha=.25)
        else:
            ax[2].text(0.5, 0.5,
                       "no histogram --\nthe evaluation points are a uniform grid,\n"
                       "not this matrix's eigenvalues",
                       ha="center", va="center", fontsize=9, color="0.45",
                       transform=ax[2].transAxes)
            ax[2].set_xticks([]); ax[2].set_yticks([])

        # One legend for the whole figure. All three panels carry the same two
        # series in the same two colours, so three boxes repeated the same key
        # three times and each one sat on top of its own curve.
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9.5,
                   frameon=False)
        fig.savefig(args.out + ".png", dpi=160, bbox_inches="tight")
        print(f"figure written to {args.out}.png")
    except ImportError:
        print("matplotlib unavailable -- data saved, plot skipped")


if __name__ == "__main__":
    main()
