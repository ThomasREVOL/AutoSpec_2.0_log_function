"""Usage, from the repository root: python phase1_logm/tools/step1/loss_balance.py [--models DIR ...]

Does step 1's loss, log_ratio_exp_cond_8, reward the most accurate polynomial? Written by the head on
3 November while preparing the local checks of the rescaling experiment.

Per matrix the loss is L_obj + L_reg + L_struct (src/utils/train_utils.py, compute_linsolve_loss):
L_obj = 10 log(1 - 1/kappa) / log r, L_reg = exp(15 (r - 1)), L_struct = cond(P) / (10^3 * 8), with r the
residual max |1 - lambda P| after lambda P is scaled to a maximum of 1, and cond(P) = max |P| / min |P| on
the eigenvalues. A polynomial with residual r has cond(P) >= (1 - r) kappa, with equality when the whole
error sits at lambda_min. On that bound, and ignoring L_obj, L_reg + L_struct is smallest at
r* = 1 + ln(kappa / 120000) / 15. This prediction was written down before the comparison below was computed.

Writes phase1_logm/results/step1_loss_balance.md. Same test draw as matrix_product_baselines.py (seed 0,
held-out half, 640 spectra of dimension 1000, divided by the trainer's norm estimate), float64.
"""
import argparse
import datetime
import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import matrix_product_baselines as mpb  # noqa: E402
from utils.cheb_utils import chebyshev_iteration  # noqa: E402
from utils.train_utils import compute_linsolve_loss  # noqa: E402

T = 10
BANDS = [(0, 1e3), (1e3, 3e3), (3e3, 1e4), (1e4, 3e4), (3e4, 1e5)]
ARGS = types.SimpleNamespace(loss='log_ratio_exp_cond_8', normalize='max', cond_relative='True', cond_eps=1e-8)


def residual_and_cond(P, A):
    pa = P * A
    pa = pa / pa.abs().max(1, keepdim=True).values
    return (1 - pa).abs().max(1).values, P.abs().max(1).values / P.abs().min(1).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='*', default=[os.path.join(ROOT, 'job_summary', '2026-11-02', 'inference_ckpts')])
    a = ap.parse_args()
    lam = mpb.scaled_by_norm_estimate(mpb.test_spectra(0)[640:])
    A = torch.sort(lam, dim=1, descending=True).values  # the trainer's order: lambda_max first
    kappa = A[:, 0] / A[:, -1]
    r_star = (1 + torch.log(kappa / 120000) / 15).clamp(max=1.0)
    log_neu = T * torch.log(1 - 1 / kappa)

    methods = {}
    for name, (model, _) in mpb.load_models(a.models).items():
        if name.startswith('quadratic'):
            with torch.no_grad():
                methods[name] = model(A, model_input=None, normalize=True)[0]
    methods['Chebyshev degree 63 (the composition at 10 products, score 349)'] = chebyshev_iteration(A, 63)
    methods['Chebyshev degree 124 (the composition with degree-5 steps, 10 products)'] = chebyshev_iteration(A, 124)

    out = ["# Does step 1's loss reward the most accurate polynomial?", "",
           f"Written by `phase1_logm/tools/step1/loss_balance.py` on {datetime.datetime.now():%Y-%m-%d %H:%M}. "
           "Part A's held-out draw (640 spectra of dimension 1000, seed 0), float64. See the tool's docstring for "
           "the loss terms and the prediction r* = 1 + ln(kappa / 120000) / 15, written before this run.", "",
           "## 1. The trainer's loss, per method (held-out means)", "",
           "| Method | Score | Loss | L_obj | L_reg | L_struct (cond penalty) | L_obj + L_reg |",
           "|---|---|---|---|---|---|---|"]
    per_band = {}
    for name, P in methods.items():
        d = compute_linsolve_loss(P, A, T, ARGS)
        r, pc = residual_and_cond(P, A)
        score = (torch.log(r) / log_neu).mean().item()
        out.append(f"| {name} | {score:.1f} | {d['loss'].item():.3f} | {d['loss_obj'].item():.4f} | "
                   f"{d['loss_reg'].item():.4f} | {d['loss_cond_penalty'].item():.3f} | "
                   f"{(d['loss_obj'] + d['loss_reg']).item():.4f} |")
        per_band[name] = (r, pc, 1 / (torch.log(r) / log_neu), pc / (T ** 3 * 8))

    out += ["", "## 2. By condition number: residual, the balance point r*, and cond(P) against its bound", "",
            "Medians per band. On the bound, cond(P) / kappa equals 1 - r.", ""]
    for name, (r, pc, lobj, lstruct) in per_band.items():
        out += [f"**{name}**", "",
                "| kappa | matrices | r | r* | 1 - r | cond(P) / kappa | L_obj / L_struct |", "|---|---|---|---|---|---|---|"]
        for lo, hi in BANDS:
            s = (kappa >= lo) & (kappa < hi)
            if s.any():
                out.append(f"| {lo:.0e} to {hi:.0e} | {int(s.sum())} | {r[s].median():.3f} | {r_star[s].median():.3f} | "
                           f"{(1 - r[s]).median():.3f} | {(pc[s] / kappa[s]).median():.3f} | "
                           f"{(lobj[s] / lstruct[s]).median():.3g} |")
        out.append("")

    path = os.path.join(ROOT, 'phase1_logm', 'results', 'step1_loss_balance.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nWritten to {path}")


if __name__ == '__main__':
    main()
