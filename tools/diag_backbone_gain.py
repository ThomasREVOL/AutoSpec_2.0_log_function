#!/usr/bin/env python
"""How far astray does a wrong spectral summary send each backbone?

The combinator reads the 80-value probe and outputs estimates of the five
largest and five smallest eigenvalues; the backbone turns those ten numbers into
the polynomial. At initialisation those estimates are garbage, so the backbone
builds a preconditioner for a spectral interval that does not exist.

All backbones are fed the SAME random summaries on the SAME spectra, so the only
variable is which backbone is loaded.
"""
import glob
import statistics as st
import sys

import torch

sys.path.insert(0, "src")
from model.model import LinsolveBackbone                      # noqa: E402
from utils.generate_eigenspectrum import generate_linsolve    # noqa: E402

T, NC, HID, IDIM, NL = 10, 5, 16, 5, 10      # from the checkpoint paths
DIM, B, R = 500, 64, 16                       # dim, batch, random draws
torch.manual_seed(0)


def load(spike):
    tag = "shift_0.0" if spike is None else f"shift_0.0_spike_{spike}"
    hits = [p for p in glob.glob("checkpoints/randnla/**/final_model.pth", recursive=True)
            if f"/{tag}/" in p and "/embedding/" not in p
            and "relu_mlp_norm" in p and "loss_log_ratio_exp/" in p
            and "epochs_1300" in p and "/seed_6000/" in p
            # the matched-cost experiment left 9- and 11-layer models at this
            # same path prefix; only the 10-layer one is comparable here
            and "nlayers_10/" in p]
    assert len(hits) == 1, (tag, len(hits), hits[:3])
    m = LinsolveBackbone(m=DIM, T=T, num_coeffs=NC, hid_dim=HID,
                         input_dim=IDIM, num_layers=NL, mlp_block="relu_mlp_norm")
    m.load_state_dict(torch.load(hits[0], map_location="cpu"))
    return m.eval()


lam = generate_linsolve(1, B, DIM, spike_ratio=0.0).view(-1, DIM)
true_in = torch.cat([lam[:, :IDIM], lam[:, -IDIM:]], dim=1)


def stats(model, model_input):
    with torch.no_grad():
        P, _, _ = model(lam, model_input=model_input, actual_iters=T)
    pa = P * lam
    pa = pa / pa.abs().max(dim=1, keepdim=True).values
    err = (1 - pa).abs().max(dim=1).values
    return P.abs().max().item(), err.mean().item(), (err > 1).float().mean().item()


print("%-12s %-18s %12s %10s %8s" % ("backbone", "summary given", "max|P|", "err mean", "err>1"))
for spike in (None, 0.5, 0.9):
    mdl = load(spike)
    name = "unspiked" if spike is None else f"spike {spike}"
    mp, em, fr = stats(mdl, true_in)
    print("%-12s %-18s %12.3e %10.4f %7.0f%%" % (name, "true extremes", mp, em, 100 * fr))

    # Sweep only the small-end estimate, keeping the five largest correct. This
    # is the quantity the hypothesis is about: a spike-trained backbone has seen
    # much smaller lambda_min and may respond differently to an underestimate.
    # The untrained head underestimates lambda_max by about 5x (0.2 against
    # 1.07 measured on the real probe), so the polynomial is built for an
    # interval whose top is far below the spectrum it is then applied to --
    # the same failure as an out-of-interval Chebyshev. Vary the LARGE end.
    for mult in (1.0, 0.5, 0.2, 0.1, 0.05, 0.02):
        ri = true_in.clone()
        ri[:, :IDIM] = true_in[:, :IDIM] * mult
        mp, em, fr = stats(mdl, ri)
        print("%-12s %-18s %12.3e %10.4f %7.0f%%"
              % (name, "small end x%-8g" % mult, mp, em, 100 * fr))

