"""Step 2 on realistic spectrum shapes (task sessions/tasks/2026-11-11_realistic_training.md): a copy of
train_logm_step2.py with two options, so the step 2 trainer itself is unchanged.
  --realistic_share rho: in each training size, the last rho of the kept batches are replaced by spectra of
    src/utils/realistic_spectra.py (isolated tops, bulk at a ridge, kappa log-uniform in [1e1, 1e6]), drawn with their
    own generator (seed + 2). The test set (usability rule, plateau) is the generator's, as in step 2.
  --input_mode extremes | interval: the network reads the 5 largest and 5 smallest eigenvalues (as in step 2), or
    lambda_max five times and lambda_min five times (the interval input of phase1_logm/results/step2_realistic_dense.md),
    in training and in evaluation.
The log's first line keeps the step 2 prefix, so report_backbones.py reads these runs as step 2 runs.

Step 2 trainer's own description, unchanged otherwise:
From train_logm_backbone.py (step 1), with:
  - the target log lambda, X = q1 exp(l1) under state_norm='exact' (the true scale), the loss of
    src/utils/logm_loss.py: log r + w max(0, log r)^2, r = e_rec / e_ser against s_1024 floored at delta_f;
  - the scaling of section 2: each spectrum divided by 2 est, est = lambda_max * u, u uniform in [1 - eps, 1 + eps];
  - evaluation per epoch on the selection and held-out halves (640 spectra each, dimension 1000): the digits gained over
    s_1024 (mean -log10 r, the objective), and the matrices worse than s_1024 and worse than s_11;
  - the usability rule (src/utils/plateau.py): the plateau of D114, a collapse being an evaluation with more than 1% of
    the held-out matrices worse than s_11, and the take-off line, the series s_11's own objective on the held-out half,
    for both arms;
  - the range of the states logged at each evaluation (degeneration, section 5), with an optional hinge, off by default.

Same seed, same spectra and starting network as step 1: the model is built and the spectra generated with the same
calls in the same order, and the global random draws of step 1's sketch loop are repeated (and discarded), so that the
same subset of training spectra is kept. The scale factors u come from their own generator (seed + 1). Every scaling
used here is possible at inference from the matrices alone: est is a randomized norm estimate of A, and the exact
state's block scales are Frobenius norms (Oleg's condition, 9 November).
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.optim as optim

from utils.generate_eigenspectrum import generate_linsolve
from utils.realistic_spectra import generate_realistic
from utils.train_utils import get_cosine_schedule_with_warmup, set_seed
from model.logm_model import NUM_LINEAR, QuadraticBackbone, run_exact
from model.logm_moments import MomentBackbone
from utils.logm_utils import pad_to, padding_mask
from utils.plateau import in_plateau, judge as judge_plateau
from utils.logm_loss import (DELTA_F, MATCHED_TERMS, REFERENCE_TERMS, chebyshev_log, compute_logm_loss, log_rec_error,
                             log_reference_error, range_hinge, scale_factor, state_ranges)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LN10 = math.log(10)


def parse_args():
    p = argparse.ArgumentParser(description='Step 2: the recurrence trained on log(A)')
    p.add_argument('--eval_dim', type=int, default=1000)
    p.add_argument('--T', type=int, default=10)
    p.add_argument('--sketch_dim', type=int, default=10, help="only to repeat step 1's random draws")
    p.add_argument('--dataset_size', type=int, default=10000)
    p.add_argument('--bs', type=int, default=500)
    p.add_argument('--epochs', type=int, default=1300)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--warmup', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=8000)
    p.add_argument('--hid_dim', type=int, default=16)
    p.add_argument('--input_dim', type=int, default=5)
    p.add_argument('--mlp_block', type=str, default='relu_mlp_norm')
    p.add_argument('--transition', type=str, default='quadratic', choices=['quadratic', 'linear'])
    p.add_argument('--input_transform', type=str, default='log', choices=['none', 'log'])
    p.add_argument('--data_dir', type=str, default='../data/logm_step2')
    p.add_argument('--dtype', type=str, default='single', choices=['single', 'double'])
    p.add_argument('--scale_eps', type=float, default=0.5, help='u uniform in [1 - eps, 1 + eps]; A / (2 lambda_max u)')
    p.add_argument('--penalty_weight', type=float, default=0.3, help='w in log r + w max(0, log r)^2')
    p.add_argument('--collapse_share', type=float, default=0.01, help='a collapse: more than this share of held-out matrices worse than s_11')
    p.add_argument('--takeoff_epoch', type=int, default=150, help='a warning if the held-out objective has not passed the take-off line by then')
    p.add_argument('--range_tau', type=float, default=12.0, help='decades; the states range above which a matrix counts as degenerate')
    p.add_argument('--range_quantile', type=float, default=0.1, help='the low end of the range: a quantile of |q_t| (0: the minimum)')
    p.add_argument('--range_hinge_weight', type=float, default=0.0, help='w_R of the hinge sum_t max(0, R_t - tau)^2; 0, the default, is off')
    p.add_argument('--stop_after', type=int, default=0, help='smoke runs: stop after this many epochs (0: never)')
    p.add_argument('--realistic_share', type=float, default=0.5, help='share of each size\'s kept batches replaced by realistic spectra')
    p.add_argument('--input_mode', type=str, default='extremes', choices=['extremes', 'interval'])
    p.add_argument('--moments', type=int, default=0, help='K > 0: the network also reads log tr(A^k)/n, k = 1..K (src/model/logm_moments.py)')
    return p.parse_args()


INPUT_MODE = 'extremes'


def run_name(a):
    hinge = '' if a.range_hinge_weight == 0 else f'_rangehinge_{a.range_hinge_weight:g}_tau_{a.range_tau:g}'
    return (f"{a.transition}_T{a.T}_exact_input_{a.input_transform}/{a.mlp_block}_hid_{a.hid_dim}/w_{a.penalty_weight:g}"
            f"_eps_{a.scale_eps:g}{hinge}/real_{a.realistic_share:g}_in_{a.input_mode}{'_mom%d' % a.moments if a.moments else ''}/ds_{a.dataset_size}_bs_{a.bs}_epochs_"
            f"{a.epochs}/lr_{a.lr}_warmup_{a.warmup}_wd_{a.weight_decay}/dtype_{a.dtype}/seed_{a.seed}")


def network_input(lam):
    """What the network reads: the spectrum itself (its 5 largest and 5 smallest are taken by the model), or the
    interval, lambda_max and lambda_min five times each. pad_to keeps the largest and smallest at the two ends."""
    if INPUT_MODE == 'extremes':
        return lam
    x = lam.clone()
    x[:, :5] = lam[:, :1]
    x[:, -5:] = lam[:, -1:]
    return x


def forward(model, lam, mask):
    """The coefficients from the network, then the exact recurrence: q1, l1 and every step's q1."""
    _, coeffs, _ = model(lam, model_input=network_input(lam), coeff_only=True, mask=mask)   # mask: for the moments
    return run_exact(lam, coeffs, mask)


def train_model():
    a = parse_args()
    set_seed(a.seed)
    dtype = torch.float32 if a.dtype == 'single' else torch.float64
    T, bs = a.T, a.bs
    steps_per_epoch = a.dataset_size // bs

    ckpt_root = os.environ.get('CKPT_SRC_DIR', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'checkpoints', 'randnla', 'logm_step2')))
    save_dir = os.path.join(ckpt_root, run_name(a))
    os.makedirs(save_dir, exist_ok=True)
    stdout_file = open(os.path.join(save_dir, 'stdout.log'), 'w')
    stderr_file = open(os.path.join(save_dir, 'stderr.log'), 'w')
    sys.stdout, sys.stderr = stdout_file, stderr_file
    global INPUT_MODE
    INPUT_MODE = a.input_mode
    print(f"=====> Step 2 trainer (train_logm_step2r.py: realistic share {a.realistic_share:g}, input {a.input_mode}, "
          f"moments {a.moments}). "
          f"Saving logs and models to {save_dir}")
    print(f"=====> Arguments: {json.dumps(vars(a))}")
    print(f"=====> delta_f = {DELTA_F:.6g}, reference s_{REFERENCE_TERMS}, cost-matched series s_{MATCHED_TERMS}")

    # the same model construction as step 1 (same seed, same starting network)
    if a.moments:
        model = MomentBackbone(T=T, n_moments=a.moments, hid_dim=a.hid_dim, input_dim=a.input_dim, mlp_block=a.mlp_block,
                               transition=a.transition, state_norm='exact', input_transform=a.input_transform).to(device=device, dtype=dtype)
    else:
        model = QuadraticBackbone(T=T, hid_dim=a.hid_dim, input_dim=a.input_dim, mlp_block=a.mlp_block, transition=a.transition,
                                  state_norm='exact', input_transform=a.input_transform).to(device=device, dtype=dtype)
    print(model)
    optimizer = optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    if a.warmup == 0.0:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.epochs, eta_min=0.00001)
    else:
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(a.epochs * a.warmup),
                                                    num_training_steps=a.epochs, eta_min=1e-5)

    # ---------------------------------------------------------------- training spectra, as step 1 draws them
    dims = [100, 200, 500, 1000, 2000]
    target_dim, num_copies, subset_factor = dims[-1], 20, 10
    u_gen = torch.Generator().manual_seed(a.seed + 1)
    real_gen = torch.Generator().manual_seed(a.seed + 2)

    def spectra_for(dim):
        path = os.path.join(a.data_dir, f'train/dtype_{a.dtype}/shift_0.0/dim_{dim}_dataset_size_{a.dataset_size}_bs_{bs}.pt')
        if os.path.exists(path):
            return torch.load(path, map_location=device)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        s = generate_linsolve(num_batches=steps_per_epoch, batch_size=bs, dim=dim, device=device, shift_ratio=0.0, dtype=dtype)
        torch.save(s, path)
        return s

    rows = []
    for dim in dims:
        s = spectra_for(dim)
        nb = s.shape[0]
        s = s.reshape(-1, s.shape[-1])
        s = s[torch.randperm(s.shape[0], device=device)].view(nb, bs, -1)[: nb // subset_factor]
        kappa = s[..., 0] / s[..., -1]
        print(f"Dimension {dim}: {tuple(s.shape)}, condition numbers {kappa.min().item():.3g} to {kappa.max().item():.3g}, median {kappa.median().item():.3g}")
        n_realistic = int(round(a.realistic_share * s.shape[0]))     # the last n_realistic kept batches become realistic
        for _ in range(num_copies):
            for bi, batch in enumerate(s):
                if bi >= s.shape[0] - n_realistic:                    # a fresh realistic batch for every copy
                    batch = generate_realistic(1, bs, dim, real_gen, device=device, dtype=dtype)[0]
                # step 1's random draws, repeated so that the next dimension keeps the same subset; discarded
                torch.randn(dim, a.sketch_dim, device=device, dtype=dtype)
                torch.randn(dim, a.sketch_dim * 4, device=device, dtype=dtype)
                torch.rand(bs, device=device, dtype=dtype)
                torch.rand(bs, device=device, dtype=dtype)
                scale = scale_factor(batch[:, :1].cpu().double(), a.scale_eps, u_gen).to(device)     # 2 est, (bs, 1)
                lam = (batch.double() / scale)
                mask = torch.ones_like(lam)
                log_e_ser = log_reference_error(lam, mask, REFERENCE_TERMS)
                log_e_11 = log_reference_error(lam, mask, MATCHED_TERMS)
                n_real = torch.full((bs, 1), float(dim), device=device, dtype=torch.float64)
                rows.append(torch.cat([pad_to(lam, target_dim), n_real, log_e_ser[:, None], log_e_11[:, None]], dim=1).to(dtype))
    train = torch.stack(rows)                                       # (batches, bs, target_dim + 3)
    print(f"Training set: {tuple(train.shape)} (scaled eigenvalues padded to {target_dim}, real dimension, log e_ser, log e_11)")

    # ---------------------------------------------------------------- test set: 1280 spectra, the scale drawn with seed 12345
    test_path = os.path.join(a.data_dir, f'eval/dtype_{a.dtype}/shift_0.0/dim_{a.eval_dim}_dataset_size_80.pt')
    if os.path.exists(test_path):
        test = torch.load(test_path, map_location=device)
    else:
        os.makedirs(os.path.dirname(test_path), exist_ok=True)
        test = generate_linsolve(num_batches=40, batch_size=32, dim=a.eval_dim, device=device, shift_ratio=0.0, dtype=dtype)
        torch.save(test, test_path)
    test = test.reshape(-1, a.eval_dim).double()
    test_lam = test / scale_factor(test[:, :1].cpu(), a.scale_eps, torch.Generator().manual_seed(12345)).to(device)
    test_mask = torch.ones_like(test_lam)
    test_log_ser = log_reference_error(test_lam, test_mask, REFERENCE_TERMS)
    test_log_11 = log_reference_error(test_lam, test_mask, MATCHED_TERMS)
    n_eval = test_lam.shape[0] // 2
    halves = {'selection': slice(0, n_eval), 'held-out': slice(n_eval, None)}

    # references, printed once: s_11, and Chebyshev of log on the exact interval at degree 11 and 36 (float64)
    lo, hi = test_lam[:, -1:], test_lam[:, :1]
    ref = {'s_11': test_log_11 - test_log_ser}
    for deg in (11, 36):
        e = ((chebyshev_log(test_lam, lo, hi, deg) - torch.log(test_lam)) ** 2).sum(1)
        ref[f'Chebyshev {deg}'] = torch.log(torch.maximum(e, test_mask.sum(1) * DELTA_F ** 2)) - test_log_ser
    for name, lr_ in ref.items():
        for half, sl in halves.items():
            x = lr_[sl]
            print(f"Reference {name} on the {half} half: digits over s_{REFERENCE_TERMS} {(-x / LN10).mean().item():.6f} "
                  f"| worse than s_{REFERENCE_TERMS}: {(x > 0).sum().item()}/{x.numel()}")
    takeoff_line = (-ref['s_11'][halves['held-out']] / LN10).mean().item()
    print(f"Take-off line (the series s_11 on the held-out half): {takeoff_line:.6f}")
    test_lam, test_mask = test_lam.to(dtype), test_mask.to(dtype)

    # ---------------------------------------------------------------- training
    epoch_lrs, plateau, collapsed_flags = [], [], []
    all_step, took_off_at, best = 0, None, (-float('inf'), -1)
    for epoch in range(a.epochs):
        nb, _, width = train.shape
        flat = train.view(-1, width)
        train = flat[torch.randperm(flat.shape[0])].view(nb, bs, width)
        model.train()
        sums = {'loss': 0.0, 'penalty': 0.0, 'hinge': 0.0, 'worse': 0, 'n': 0, 'steps': 0}
        for batch in train:
            lam, n_real = batch[:, :target_dim], batch[:, target_dim]
            log_e_ser = batch[:, target_dim + 1]
            mask = padding_mask(n_real, target_dim, dtype=batch.dtype)
            optimizer.zero_grad()
            q1, l1, states = forward(model, lam, mask)
            out = compute_logm_loss(q1, l1, lam, mask, log_e_ser, a.penalty_weight)
            loss = out['loss']
            if a.range_hinge_weight > 0:
                h = range_hinge(states, mask, a.range_tau, a.range_quantile)
                loss = loss + a.range_hinge_weight * h
                sums['hinge'] += h.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            sums['loss'] += loss.item()
            sums['penalty'] += out['penalty'].item()
            sums['worse'] += int((out['log_r'] > 0).sum())
            sums['n'] += lam.shape[0]
            sums['steps'] += 1
            if all_step % 50 == 0:
                curr_lr = scheduler.get_last_lr()[0]
                with torch.no_grad():
                    new = torch.stack([c[:, NUM_LINEAR:] for c in model(lam, model_input=network_input(lam), coeff_only=True, mask=mask)[1]])
                print(f"Training Step {all_step} | Epoch {epoch:4d} | Loss: {loss.item():.6f} | log r median "
                      f"{out['log_r'].median().item():.4f} | penalty {out['penalty'].item():.6f} | digits over s_{REFERENCE_TERMS} "
                      f"{(-out['log_r'] / LN10).mean().item():.4f} | worse than s_{REFERENCE_TERMS}: {int((out['log_r'] > 0).sum())}/{lam.shape[0]} "
                      f"| l1 max {l1.max().item():.3g} | new coefficients mean |a| {new[..., :4].abs().mean().item():.4g}, "
                      f"|b| {new[..., 4:].abs().mean().item():.4g} | LR: {curr_lr:.6e}")
            optimizer.step()
            all_step += 1

        # ------------------------------------------------------------ evaluation
        model.eval()
        res = {}
        with torch.no_grad():
            for half, sl in halves.items():
                lam, mask = test_lam[sl], test_mask[sl]
                q1, l1, states = forward(model, lam, mask)
                log_r = (log_rec_error(q1, l1, lam, mask).double() - test_log_ser[sl])
                worse_11 = int((log_r + test_log_ser[sl] > test_log_11[sl]).sum())
                R = state_ranges(states, mask, a.range_quantile).max(dim=1).values
                Rmin = state_ranges(states, mask, 0.0).max(dim=1).values
                res[half] = dict(obj=(-log_r / LN10).mean().item(), worse=int((log_r > 0).sum()), worse_11=worse_11,
                                 n=lam.shape[0], R=R, Rmin=Rmin)
        s, h = res['selection'], res['held-out']
        print("=" * 100)
        print(f"Evaluation: Epoch {epoch:4d} | Loss: {sums['loss'] / sums['steps']:.6f} | Digits over s_{REFERENCE_TERMS} "
              f"(objective): {s['obj']:.6f} # worse than s_{REFERENCE_TERMS}: {s['worse']}/{s['n']} | worse than s_11: "
              f"{s['worse_11']}/{s['n']} | training: penalty {sums['penalty'] / sums['steps']:.6f}, worse than "
              f"s_{REFERENCE_TERMS} {sums['worse']}/{sums['n']}" + (f", range hinge {sums['hinge'] / sums['steps']:.6g}" if a.range_hinge_weight > 0 else ''))
        print("=" * 100)
        print(f"Held-out Evaluation: Epoch {epoch:4d} | Digits over s_{REFERENCE_TERMS} (objective): {h['obj']:.6f} # worse "
              f"than s_{REFERENCE_TERMS}: {h['worse']}/{h['n']} | worse than s_11: {h['worse_11']}/{h['n']}")
        R = torch.cat([s['R'], h['R']])
        Rmin = torch.cat([s['Rmin'], h['Rmin']])
        print(f"States' range (decades, max over steps; {a.range_quantile:g} quantile as the low end): median {R.median().item():.2f}, "
              f"max {R.max().item():.2f}; matrices above tau = {a.range_tau:g}: {int((R > a.range_tau).sum())}/{R.numel()} "
              f"| with the minimum: median {Rmin.median().item():.2f}, max {Rmin.max().item():.2f}")

        # take-off: the first epoch of 10 in a row above the line; a warning at takeoff_epoch if not yet
        if h['obj'] > takeoff_line:
            took_off_at = epoch if took_off_at is None else took_off_at
        elif took_off_at is not None and epoch - took_off_at < 10:
            took_off_at = None
        if epoch == a.takeoff_epoch and (took_off_at is None or epoch - took_off_at < 10):
            print(f"WARNING: no take-off by epoch {epoch}: the held-out objective {h['obj']:.4f} is not above the "
                  f"take-off line {takeoff_line:.4f} for 10 epochs in a row")

        epoch_lrs.append(scheduler.get_last_lr()[0])
        if in_plateau(epoch_lrs):
            plateau.append((epoch, s['obj'], h['obj'], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
            collapsed_flags.append(h['worse_11'] > a.collapse_share * h['n'])
        if s['obj'] > best[0]:
            best = (s['obj'], epoch)
            torch.save(model.state_dict(), os.path.join(save_dir, 'curr_best_model.pth'))
        scheduler.step()
        stdout_file.flush()
        stderr_file.flush()
        if a.stop_after and epoch + 1 >= a.stop_after:
            print(f"Stopped after {a.stop_after} epochs (smoke run)")
            break

    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))
    # the usability rule (src/utils/plateau.py): the plateau of D114; a collapse is a plateau evaluation with more than
    # collapse_share of the held-out matrices worse than s_11; the median model must beat the take-off line s_11
    verdict = judge_plateau([p[0] for p in plateau], [p[1] for p in plateau], [p[2] for p in plateau],
                            takeoff=takeoff_line, collapsed=collapsed_flags)
    if verdict['evaluations']:
        torch.save(plateau[verdict['index']][3], os.path.join(save_dir, 'plateau_model.pth'))
    print(f"Plateau: epochs {verdict['first_epoch']} to {verdict['last_epoch']} ({verdict['evaluations']} evaluations; "
          f"the cool-down starts at epoch {verdict['cooldown_first_epoch']}), {verdict['collapses']} collapses | "
          f"median model: epoch {verdict['median_epoch']}, held-out {verdict['median_held_out']:.6f} | "
          f"take-off line {verdict['takeoff_line']}, took off: {verdict['took_off']} | usable: {verdict['usable']}")
    with open(os.path.join(save_dir, 'plateau.json'), 'w') as f:
        json.dump(verdict, f, indent=2)


if __name__ == '__main__':
    train_model()
