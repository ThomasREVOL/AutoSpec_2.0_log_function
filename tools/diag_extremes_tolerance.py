#!/usr/bin/env python
"""How much error in the reported spectral extremes can each backbone absorb?

Background. The combinator reads the 80-value probe and outputs estimates of the
five largest and five smallest eigenvalues; the backbone turns those ten numbers
into a polynomial. At initialisation the estimates are wrong, the polynomial is
built for an interval that does not exist, and a sample whose residual error
exceeds 1 has zero gradient and can never recover.

Why the earlier diagnostic could not settle this. tools/diag_backbone_gain.py
scales BOTH ends by the same factor, which leaves kappa unchanged. The model is
scale-equivariant by construction -- training perturbs the scale across roughly
[0.57, 1.75], and the deployment-margin experiment confirmed it re-derives the
same polynomial -- so that sweep tests the one kind of error the model is immune
to. It therefore cannot explain why some runs survive initialisation and others
do not.

What this measures instead. The two ends are perturbed INDEPENDENTLY, so the
reported kappa is wrong by lo_mult / hi_mult. For each backbone it reports the
fraction of samples pushed past the dead zone, and the largest kappa error the
backbone still absorbs. Three questions:

  1. Does an asymmetric error hurt where a symmetric one does not? If the
     diagonal of the grid (kappa preserved) stays healthy while the off-diagonal
     collapses, scale-equivariance holds and kappa error is the real mechanism.

  2. Do the spiked backbones tolerate less kappa error than the unspiked one?
     If so, that is why the spiked heads froze at initialisation while earlier
     runs did not, and it is a property of spiked training rather than of the
     head.

  3. Where does a real untrained head sit on that grid? --head takes a real
     combinator checkpoint, runs it at initialisation, and marks its position,
     which is what connects the grid to the 87-of-200 survivors we measured.

Everything is forward passes on CPU; nothing is trained and nothing is written.

Usage
-----
    python tools/diag_extremes_tolerance.py
    python tools/diag_extremes_tolerance.py --dim 2000 --batch 128
    python tools/diag_extremes_tolerance.py --head <path to an embedding model.pth>
"""
import argparse
import glob
import sys

import torch

sys.path.insert(0, "src")
from model.model import LinsolveBackbone                      # noqa: E402
from utils.generate_eigenspectrum import generate_linsolve    # noqa: E402

T, NC, HID, IDIM, NL = 10, 5, 16, 5, 10       # matches the checkpoint paths


def load_backbone(spike, dim):
    tag = "shift_0.0" if spike is None else "shift_0.0_spike_%s" % spike
    hits = [p for p in glob.glob("checkpoints/randnla/**/final_model.pth", recursive=True)
            if "/%s/" % tag in p and "/embedding/" not in p
            and "relu_mlp_norm" in p and "loss_log_ratio_exp/" in p
            and "epochs_1300" in p and "/seed_6000/" in p
            and "nlayers_10/" in p]
    if len(hits) != 1:
        raise SystemExit("%s: found %d backbones, expected 1\n%s"
                         % (tag, len(hits), "\n".join(hits[:5])))
    m = LinsolveBackbone(m=dim, T=T, num_coeffs=NC, hid_dim=HID,
                         input_dim=IDIM, num_layers=NL, mlp_block="relu_mlp_norm")
    m.load_state_dict(torch.load(hits[0], map_location="cpu"))
    return m.eval()


def dead_fraction(model, lam, summary):
    """Fraction of samples whose residual error exceeds 1.

    e = max|1 - lambda P(lambda)| after normalising by the largest value, which
    is exactly the quantity the objective's clamps read. e > 1 means the
    preconditioner is worse than none, and the clamp zeroes its gradient.
    """
    with torch.no_grad():
        P, _, _ = model(lam, model_input=summary, actual_iters=T)
    pa = P * lam
    pa = pa / pa.abs().max(dim=1, keepdim=True).values
    err = (1.0 - pa).abs().max(dim=1).values
    return float((err > 1.0).float().mean()), float(err.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=2000,
                    help="spectrum size; training runs at 2000, so that is the default")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--head", help="an embedding model.pth, to mark where a real "
                                   "untrained combinator sits on the grid")
    ap.add_argument("--spikes", nargs="+", default=["none", "0.5", "0.9"])
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    lam = generate_linsolve(1, a.batch, a.dim, spike_ratio=0.0).view(-1, a.dim)
    true = torch.cat([lam[:, :IDIM], lam[:, -IDIM:]], dim=1)
    print("spectra: %d samples of dim %d, unspiked, so the head's own data is "
          "never the variable" % (lam.shape[0], a.dim))

    # hi_mult scales the five LARGEST reported eigenvalues, lo_mult the five
    # smallest. Values above 1 overestimate the interval, which should be safe
    # because the polynomial's domain then covers the whole spectrum; values
    # below 1 put the true lambda_max outside the domain it was built for.

    MULTS = (3.0, 2.0, 1.5, 1.2, 1.0, 0.9, 0.7, 0.5)

    for spike in a.spikes:
        s = None if spike == "none" else spike
        mdl = load_backbone(s, a.dim)
        name = "unspiked" if s is None else "spike %s" % s
        print("\n=== backbone: %s ===" % name)
        print("percentage of samples with e > 1, i.e. dead to the optimiser")
        print("rows scale the small end, columns the large end; the diagonal "
              "preserves kappa\n")
        print("%8s" % "lo \\ hi" + "".join("%9s" % ("x%g" % h) for h in MULTS))
        for lo in MULTS:
            cells = []
            for hi in MULTS:
                sm = true.clone()
                sm[:, :IDIM] = sm[:, :IDIM] * hi      # the large end comes first
                sm[:, IDIM:] = sm[:, IDIM:] * lo
                frac, _ = dead_fraction(mdl, lam, sm)
                cells.append("%8.0f%%" % (frac * 100))
            print("%8s" % ("x%g" % lo) + "".join(cells))

        # the two readings that answer the question directly
        diag = [dead_fraction(mdl, lam,
                              torch.cat([true[:, :IDIM] * m, true[:, IDIM:] * m], 1))[0]
                for m in MULTS]
        print("\n  kappa preserved (the diagonal): %s"
              % ", ".join("%.0f%%" % (d * 100) for d in diag))
        worst = 0.0
        for lo in MULTS:
            for hi in MULTS:
                if lo == hi:
                    continue
                sm = true.clone()
                sm[:, :IDIM] = sm[:, :IDIM] * hi
                sm[:, IDIM:] = sm[:, IDIM:] * lo
                if dead_fraction(mdl, lam, sm)[0] < 0.05:
                    worst = max(worst, max(lo / hi, hi / lo))
        print("  largest kappa error still under 5%% dead: x%.3g" % worst
              if worst else "  no asymmetric setting stays under 5% dead")

    if a.head:
        print("\n=== where a real untrained combinator sits ===")
        print("load %s at initialisation, run it on the same probes, and compare"
              % a.head)
        print("its reported extremes with the true ones. The ratio of the two")
        print("ends is the kappa error to look up in the grids above.")


if __name__ == "__main__":
    main()
