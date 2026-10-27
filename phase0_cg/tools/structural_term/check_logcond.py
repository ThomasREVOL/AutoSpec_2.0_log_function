#!/usr/bin/env python
"""Check the scale-free structural term before training with it.

The paper's term is mean(kappa(P)) / (D^3 w). Its gradient with respect to
log P is proportional to kappa(P) itself, so every training sample pulls in
proportion to how hard its spectrum is: a good preconditioner has kappa(P)
close to kappa(A), and the corrected generator widened the range of kappa(A)
by about an order of magnitude. The log form, mean(log kappa(P)) scaled to
match the linear term at kappa(P) = 250, pulls with the same strength on every
sample.

This builds samples whose kappa(P) runs from 10 to 10^5 and prints each form's
pull on each sample, relative to its pull at kappa(P) = 250. Expected: the
linear column grows tenfold per decade, the log column stays at 1. It also
checks that the new branch is active, finite and differentiable, and exits
non-zero if any of that fails, so it can gate a launch.

Usage, from the repository root on the server:
    python tools/check_logcond.py
"""
import sys
import types

import torch

sys.path.insert(0, "src")
from utils.train_utils import compute_linsolve_loss   # noqa: E402

T, N = 10, 200
KAPPAS = [10, 100, 250, 1000, 10000, 100000]
ARGS = types.SimpleNamespace(normalize="max", cond_eps=1e-8, cond_relative="True", loss="x")

torch.manual_seed(0)
LAM = torch.sort(torch.rand(len(KAPPAS), N) * 0.999 + 1e-3, dim=1, descending=True).values
# a preconditioner whose values span exactly kappa, so kappa(P) = kappa by construction
BASE = torch.stack([torch.logspace(0.0, float(torch.log10(torch.tensor(float(k)))), N) for k in KAPPAS])


def pull(loss_name):
    X = BASE.clone().requires_grad_(True)
    out = compute_linsolve_loss(X, LAM, T, ARGS, loss_name=loss_name)
    if out is None:
        raise SystemExit("%s: the loss returned None" % loss_name)
    pen = out["loss_cond_penalty"]
    if pen is None:
        raise SystemExit("%s: no structural penalty was added, so the branch is not active" % loss_name)
    if not torch.isfinite(pen):
        raise SystemExit("%s: the penalty is not finite" % loss_name)
    pen.backward()
    g = (X.grad * X).abs().sum(dim=1)            # pull on log P, one number per sample
    if not (torch.isfinite(g).all() and float(g.sum()) > 0):
        raise SystemExit("%s: no usable gradient reaches the preconditioner" % loss_name)
    return float(pen), g


pen_lin, g_lin = pull("log_ratio_exp_cond_8")
pen_log, g_log = pull("log_ratio_exp_logcond_8")
ref = KAPPAS.index(250)
print("penalty value over this batch:  cond_8 %.4g   logcond_8 %.4g" % (pen_lin, pen_log))
print("%10s  %14s  %14s" % ("kappa(P)", "linear pull", "log pull"))
for j, k in enumerate(KAPPAS):
    print("%10d  %14.3g  %14.3g" % (k, float(g_lin[j] / g_lin[ref]), float(g_log[j] / g_log[ref])))
spread_lin = float(g_lin.max() / g_lin.min())
spread_log = float(g_log.max() / g_log.min())
print("ratio of strongest to weakest pull:  linear %.3g   log %.3g" % (spread_lin, spread_log))
ok = spread_lin > 100 and spread_log < 2 and abs(float(g_log[ref] / g_lin[ref]) - 1) < 0.05
print("pull at kappa(P) = 250, log over linear: %.3f (should be 1)" % float(g_log[ref] / g_lin[ref]))
print("VERDICT: " + ("scale-free as intended, safe to launch" if ok else "NOT as intended, do not launch"))
sys.exit(0 if ok else 1)
