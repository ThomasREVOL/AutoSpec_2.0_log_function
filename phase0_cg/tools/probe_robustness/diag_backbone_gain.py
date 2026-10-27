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


def stats(model, lam, model_input):
    with torch.no_grad():
        P, _, _ = model(lam, model_input=model_input, actual_iters=T)
    pa = P * lam
    pa = pa / pa.abs().max(dim=1, keepdim=True).values
    err = (1 - pa).abs().max(dim=1).values
    return P.abs().max().item(), err.mean().item(), (err > 1).float().mean().item()


# Training runs at dim 2000; the first version of this script only looked at
# 500, which may be why it could not reproduce the healthy run's 87/200.
for dim in (500, 2000):
    lam = generate_linsolve(1, B, dim, spike_ratio=0.0).view(-1, dim)
    true_in = torch.cat([lam[:, :IDIM], lam[:, -IDIM:]], dim=1)
    print("\n=== dim %d ===" % dim)
    print("%-12s %-18s %12s %10s %8s" % ("backbone", "large end", "max|P|", "err mean", "err>1"))
    for spike in (None, 0.5, 0.9):
        mdl = load(spike)
        name = "unspiked" if spike is None else f"spike {spike}"
        # fine steps: the real head sits near x0.19, and the cliff was somewhere
        # between x1 and x0.5 at dim 500
        for mult in (1.0, 0.5, 0.2, 0.1, 0.02):
            ri = true_in.clone()
            ri = ri * mult                      # BOTH ends -- kappa preserved
            mp, em, fr = stats(mdl, lam, ri)
            print("%-12s %-18s %12.3e %10.4f %7.0f%%"
                  % (name, "x%-8g" % mult, mp, em, fr * 100))
