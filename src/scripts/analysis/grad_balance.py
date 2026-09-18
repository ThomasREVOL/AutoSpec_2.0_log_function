#!/usr/bin/env python
"""Measure how much each loss term pulls on the model.

The main objective and the worst-case guard are summed. If the guard's
gradient dominates, the main objective is being outvoted and the model
stops improving on it -- which looks like a bad objective and is a scale
problem.
"""
import sys
import types

import torch

sys.path.insert(0, "src")
from utils.train_utils import compute_linsolve_loss

# The omega weight is a divisor like cond's. log(omega) is O(1) where
# cond's penalty is kappa(P)/T**3, so the two need very different divisors to
# contribute equally -- hence the wide range. M35's criterion: pick the omegap
# weight whose structural gradient norm matches cond_8's, since that version
# demonstrably works.
NAMES = ["log_ratio_exp", "log_ratio_exp_cond_8", "log_ratio_exp_cond_16", "log_ratio_exp_cond_32",
         "log_ratio_exp_omegap_8", "log_ratio_exp_omegap_16", "log_ratio_exp_omegap_32",
         "log_ratio_exp_omegap_64", "log_ratio_exp_omegap_128"]




def main():
    torch.manual_seed(0)
    B, n, T = 64, 400, 10
    lam = torch.sort(torch.rand(B, n) * 0.999 + 1e-3, dim=1, descending=True).values
    args = types.SimpleNamespace(normalize="max", cond_eps=1e-8,
                                 cond_relative="True", loss="x")

    # One fixed input for every row, or the comparison measures the random draw
    # rather than the loss.
    X0 = torch.rand(B, n) + 0.5

    print("%-30s %11s %11s %11s %10s"
          % ("loss", "|d obj|", "|d reg|", "|d struct|", "obj/struct"))
    for name in NAMES:
        X = X0.clone().requires_grad_(True)
        d = compute_linsolve_loss(X, lam, T, args, loss_name=name)
        go = torch.autograd.grad(d["loss_obj"], X, retain_graph=True)[0]
        gr = torch.autograd.grad(d["loss_reg"], X, retain_graph=True)[0]
        ns = 0.0
        # kappa and omega are alternative structural terms and never co-occur,
        # so whichever is present is "the" structural term for this loss
        struct = d.get("loss_cond_penalty")
        if struct is None:
            struct = d.get("loss_omega_penalty")
        if struct is not None:
            gs = torch.autograd.grad(struct, X, retain_graph=True)[0]
            ns = float(gs.norm())
        no, nr = float(go.norm()), float(gr.norm())
        print("%-30s %11.4e %11.4e %11.4e %10s"
              % (name, no, nr, ns, ("%.1f" % (no / ns)) if ns > 0 else "--"))


if __name__ == "__main__":
    main()
