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

NAMES = ["log_ratio_exp", "log_ratio_exp_wobj_neumann", "log_ratio_exp_wobj", "log_ratio_exp_wobj_neumann_10", "log_ratio_exp_wobj_neumann_50"]


def main():
    torch.manual_seed(0)
    B, n, T = 64, 400, 10
    lam = torch.sort(torch.rand(B, n) * 0.999 + 1e-3, dim=1, descending=True).values
    args = types.SimpleNamespace(normalize="max", cond_eps=1e-8,
                                 cond_relative="True", loss="x")

    print("%-30s %12s %12s %12s" % ("loss", "|d obj|", "|d reg|", "obj/reg"))
    for name in NAMES:
        X = (torch.rand(B, n) + 0.5).requires_grad_(True)
        d = compute_linsolve_loss(X, lam, T, args, loss_name=name)
        go = torch.autograd.grad(d["loss_obj"], X, retain_graph=True)[0]
        gr = torch.autograd.grad(d["loss_reg"], X, retain_graph=True)[0]
        no, nr = float(go.norm()), float(gr.norm())
        print("%-30s %12.4e %12.4e %12.3f"
              % (name, no, nr, no / max(nr, 1e-30)))


if __name__ == "__main__":
    main()
